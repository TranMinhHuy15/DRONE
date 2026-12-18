"""Read-only audit of the supplied drone project; output goes to audit-evidence."""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import io
import json
import os
import pickle
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(r'C:\Users\Admin\Downloads\drone-paper-audit-2026-11-22')
PROJECT = ROOT / 'archives/drone-xsim_nb06_2026-11-22/drone-xsim_nb06_2026-11-22/drone-xsim'
OUTPUT = PROJECT.parent / 'outputs'
EVIDENCE = Path(__file__).parent
if EVIDENCE.name != 'audit-results':
    EVIDENCE = EVIDENCE / 'audit-evidence'
EVIDENCE.mkdir(exist_ok=True)
sys.path.insert(0, str(PROJECT))
os.environ['GPD_REPO'] = str(ROOT / 'upstream/gym-pybullet-drones')
os.environ['MJ_REPO'] = str(ROOT / 'upstream/MuJoCo-drones-gym')
os.environ['CRAZYFLOW_REPO'] = str(ROOT / 'upstream/crazyflow')
os.environ.setdefault('SCIPY_ARRAY_API', '1')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import numpy as np


def read_torch_state_dict(blob):
    """Read tensor arrays with an explicit allowlist; never import torch or arbitrary pickle globals."""
    z = zipfile.ZipFile(io.BytesIO(blob))
    root = next(n[:-len('data.pkl')] for n in z.namelist() if n.endswith('/data.pkl'))
    def rebuild(storage, offset, shape, stride, *unused):
        base = storage
        assert offset >= 0 and all(v >= 0 for v in shape)
        end = offset + sum((v-1)*s for v,s in zip(shape,stride)) if all(shape) else offset
        assert 0 <= end < max(len(base),1)
        return np.lib.stride_tricks.as_strided(base[offset:], shape=shape,
            strides=tuple(s*base.dtype.itemsize for s in stride), writeable=False).copy()
    class TensorReader(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'collections' and name == 'OrderedDict':
                from collections import OrderedDict
                return OrderedDict
            if module == 'torch._utils' and name in ('_rebuild_tensor_v2','_rebuild_tensor'):
                return rebuild
            if module == 'torch' and name in ('FloatStorage','LongStorage','DoubleStorage'):
                return np.dtype({'FloatStorage':'float32','LongStorage':'int64','DoubleStorage':'float64'}[name])
            raise pickle.UnpicklingError(f'Unapproved pickle global: {module}.{name}')
        def persistent_load(self, pid):
            kind, dtype, key, location, count = pid
            assert kind == 'storage'
            data = np.frombuffer(z.read(root+'data/'+key), dtype=dtype)
            assert len(data) == count
            return data
    return TensorReader(io.BytesIO(z.read(root+'data.pkl'))).load()


def save(name, obj):
    def cast(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, Path):
            return str(v)
        raise TypeError(type(v).__name__)
    (EVIDENCE / name).write_text(json.dumps(obj, indent=2, default=cast, ensure_ascii=False), encoding='utf-8')


def static():
    from xsim_core.params import cf2x_pybullet, cf2x_L250_crazyflow
    from xsim_core.policy_io import NumpyPolicy
    from experiments.evaluate import run_episode
    from types import SimpleNamespace

    result = {'ast_valid': [], 'runs': {}, 'source_mismatches': [], 'rpm_envelope': []}
    for path in sorted(PROJECT.rglob('*.py')):
        ast.parse(path.read_text(encoding='utf-8'))
        result['ast_valid'].append(str(path.relative_to(PROJECT)))
    for path in sorted((OUTPUT / 'runs').glob('*/policy.npz')):
        folder = path.parent
        report = json.loads((folder / 'result.json').read_text())
        model = NumpyPolicy(path)
        with zipfile.ZipFile(folder / 'final.zip') as z:
            model_data = json.loads(z.read('data'))
            weights = read_torch_state_dict(z.read('policy.pth'))
        prefixes = ['mlp_extractor.policy_net.0','mlp_extractor.policy_net.2','action_net']
        weight_error=max(float(np.abs(weights[p+'.weight']-w).max()) for p,w in zip(prefixes,model.W))
        bias_error=max(float(np.abs(weights[p+'.bias']-b).max()) for p,b in zip(prefixes,model.b))
        log = json.loads((folder / 'progress.json').read_text())
        result['runs'][folder.name] = dict(
            steps_report=report['result']['steps'], steps_checkpoint=model_data['num_timesteps'],
            steps_npz=model.meta['steps'], actor_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            checkpoint_actor_max_difference=max(weight_error,bias_error),
            actor_shapes=[list(w.shape) for w in model.W], normalizer_finite=bool(np.isfinite(model.mean).all() and np.isfinite(model.var).all()),
            normalizer_min_variance=float(model.var.min()),
            actions_finite=bool(np.isfinite(model(np.zeros((20,22)))).all()),
            reported_sps=report['result']['steps_per_s_overall'],
            segments=log['segments'], val_rows=len(report['val_rows']))
    notebook = json.loads((ROOT / 'user-materials/06_xsim (2).ipynb').read_text(encoding='utf-8'))
    source = ''.join(notebook['cells'][4]['source'])
    payload = None
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'PKG_B64' for t in node.targets):
            payload = ast.literal_eval(node.value)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as z:
        for name in z.namelist():
            if name.endswith('/'):
                continue
            local = PROJECT / name
            if local.exists() and local.read_bytes() != z.read(name):
                result['source_mismatches'].append(name)
    params = {'pyb': cf2x_pybullet(G_=9.8), 'mj': cf2x_pybullet(), 'cf': cf2x_L250_crazyflow()}
    for src, p in params.items():
        for tgt, q in params.items():
            umin, umax = p.hover_rpm * .8, p.hover_rpm * 1.2
            result['rpm_envelope'].append(dict(src=src,tgt=tgt,hover_src=p.hover_rpm,hover_tgt=q.hover_rpm,
                u_min=umin,u_max=umax,max_thrust_to_weight=float(4*q.thrust(min(umax,q.rpm_max))/(q.mass*q.g)),
                hover_rpm_reachable=bool(umin <= q.hover_rpm <= umax)))
    class LateCrashEnv:
        p_ref = np.array([0.,0.,1.])
        s = SimpleNamespace(pos=np.array([0.,0.,1.]))
        def reset(self, seed=None):
            self.k = 0
            return np.zeros(22), {}
        def step(self, action):
            self.k += 1
            return np.zeros(22), 0., self.k == 600, False, {'crash': self.k == 600}
    result['late_crash_metric_example'] = run_episode(LateCrashEnv(), lambda o: np.zeros(4), 0)
    class Ideal50HzEnv(LateCrashEnv):
        max_steps = 500
        policy_freq = 50
        def step(self,action):
            self.k += 1
            return np.zeros(22),1.,False,self.k == self.max_steps,{'crash':False}
    result['ideal_50hz_metric_example'] = run_episode(Ideal50HzEnv(),lambda o: np.zeros(4),0)
    from scipy.spatial.transform import Rotation
    file=ROOT/'upstream/MuJoCo-drones-gym/multi_drone_mujoco/envs/base_aviary.py'
    source=ast.parse(file.read_text(encoding='utf-8'))
    method=next(n for n in ast.walk(source) if isinstance(n,ast.FunctionDef) and n.name=='_integrateQ')
    namespace={'np':np}
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(file),'exec'),namespace)
    w=np.array([2.,1.,4.]); q=np.array([1.,0.,0.,0.])
    for _ in range(500):q=namespace['_integrateQ'](None,q,w,.001)
    expected=Rotation.from_rotvec(w*.5)
    actual=Rotation.from_quat(q[[1,2,3,0]])
    result['mujoco_upstream_quaternion_error_deg']=float(np.degrees((expected.inv()*actual).magnitude()))
    result['p1_hours_exact'] = sum(5*2e6/r['reported_sps']/3600 for r in result['runs'].values())
    from scipy.stats import beta
    result['binomial_lower_95_20_of_20'] = float(beta.ppf(.025,20,1))
    result['binomial_lower_95_10_of_10'] = float(beta.ppf(.025,10,1))
    save('static.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('ast_valid','runs','rpm_envelope')},indent=1))
    print('AST files:',len(result['ast_valid']),'portable policy/checkpoint runs:',len(result['runs']))


def idsia():
    import pandas as pd
    from scipy.spatial.transform import Rotation
    files=sorted((ROOT/'upstream/nanodrone-sysid-benchmark/data/test').glob('melon*.csv'))
    groups=[pd.read_csv(f) for f in files]
    H=50
    cols={'p':['x','y','z'],'v':['vx','vy','vz'],'q':['qx','qy','qz','qw'],'w':['wx','wy','wz']}
    arr=[{k:g[v].to_numpy() for k,v in cols.items()} for g in groups]
    def geo(a,b,shortest=False):
        # Quaternion relative angle, computed independently through scalar product.
        dot=np.sum(a*b,axis=-1)
        if shortest:dot=np.abs(dot)
        return 2*np.arccos(np.clip(dot,-1,1))
    truth={k:np.concatenate([a[k][1:len(a[k])-H+1] for a in arr]) for k in cols}
    pred={k:np.concatenate([a[k][:len(a[k])-H] for a in arr]) for k in cols}
    metrics={}; clean={}
    for h in range(1,H+1):
        n=len(truth['p'])-h+1
        metrics[h]={k:float((geo(truth[k][h-1:h-1+n],pred[k][:n]) if k=='q' else np.linalg.norm(truth[k][h-1:h-1+n]-pred[k][:n],axis=1)).mean()) for k in cols}
        clean[h]={}
        for k in cols:
            errors=[]
            for a in arr:
                m=len(a[k])-H
                errors.append(geo(a[k][h:h+m],a[k][:m],True) if k=='q' else np.linalg.norm(a[k][h:h+m]-a[k][:m],axis=1))
            clean[h][k]=float(np.concatenate(errors).mean())
    reported={1:{'p':.0143,'v':.0329,'q':.0071,'w':.0796},10:{'p':.1430,'v':.3182,'q':.0692,'w':.3596},50:{'p':.6797,'v':1.4749,'q':.3041,'w':.8837}}
    res=dict(test_rows=[len(g) for g in groups],fixed_windows=[len(g)-H for g in groups],
             upstream={h:metrics[h] for h in reported},clean={h:clean[h] for h in reported},
             max_relative_difference=max(abs(metrics[h][k]/v-1) for h,row in reported.items() for k,v in row.items()),
             cumulative={k:sum(row[k] for row in metrics.values()) for k in cols},
             max_shortest_rotation_angle=float(max((Rotation.from_quat(a['q'][:-H]).inv()*Rotation.from_quat(a['q'][H:])).magnitude().max() for a in arr)))
    save('idsia-independent.json',res)
    print(json.dumps(res,indent=1))


def nanobench():
    import pandas as pd
    folder=ROOT/'upstream/nanobench-iros2026/datasets/dataset'
    files=sorted(folder.glob('*.csv'))
    seen={}; unique=[]; duplicates=[]
    for f in files:
        digest=hashlib.sha256(f.read_bytes()).hexdigest()
        if digest in seen:duplicates.append(dict(file=f.name,original=seen[digest]))
        else:seen[digest]=f.name;unique.append(f)
    rows=[];total=0
    for f in unique:
        d=pd.read_csv(f);total+=len(d)
        motors=d[[f'motor_motor_m{i}' for i in range(1,5)]].to_numpy()
        error=np.linalg.norm(d[['px','py','pz']].to_numpy()-d[['est_stateEstimate_x','est_stateEstimate_y','est_stateEstimate_z']].to_numpy(),axis=1)
        reasons=[]
        if (motors>65535).any():reasons.append('pwm_out_of_range')
        if ((d.pwr_pm_vbat<2.8)|(d.pwr_pm_vbat>4.3)).mean()>.001:reasons.append('voltage_range')
        if np.median(error)>.1:reasons.append('estimator_disagrees_with_vicon')
        if (d.pz>.3).mean()<.2:reasons.append('little_airborne_time')
        rows.append(dict(file=f.name,rows=len(d),excluded_by_current_rule=bool(reasons),reasons=reasons))
    res=dict(files=len(files),unique=len(unique),duplicate_files=len(duplicates),duplicates=duplicates,
             selected_by_current_rule=sum(not r['excluded_by_current_rule'] for r in rows),
             excluded=[r for r in rows if r['excluded_by_current_rule']],rows=rows,
             warning='These flags reproduce the notebook selection rule; estimator disagreement alone does not establish corrupted plant/ground-truth data.')
    save('nanobench-independent.json',res)
    print(json.dumps({k:v for k,v in res.items() if k not in ('rows','duplicates')},indent=1))


def runtime(sim,episodes):
    from envs.xsim_gym import XSimEnv
    from xsim_core.policy_io import NumpyPolicy
    from experiments.evaluate import evaluate
    from adapters import make_adapter
    from xsim_core.conventions import State
    from tests import g1
    output={'sim':sim,'episodes':episodes,'own_validation':{},'g1':[]}
    for cfg in ('conv','phys'):
        a=make_adapter(sim,cfg)
        g1.ROWS.clear()
        g1.t_motor_signs(a);g1.t_hover(a);g1.t_freefall(a);g1.t_free_rotation(a);g1.t_reset_timing(a)
        output['g1'].extend(g1.ROWS)
        a.close()
    for action in ('rpm','ctbr'):
        name=f'{sim}_conv_{action}_s0'
        policy=NumpyPolicy(OUTPUT/'runs'/name/'policy.npz')
        env=XSimEnv(sim,action=action)
        start=time.perf_counter()
        agg,rows=evaluate(env,policy,list(range(10000,10000+episodes)))
        original=json.loads((OUTPUT/'runs'/name/'result.json').read_text())['val_rows'][:episodes]
        output['own_validation'][action]=dict(aggregate=agg,rows=rows,seconds=time.perf_counter()-start,
            max_rmse_difference=float(max(abs(a['rmse']-b['rmse']) for a,b in zip(rows,original))),
            saved_rows=original)
        env.close()
        print(sim,action,json.dumps(agg),flush=True)
    save('runtime-'+sim+'.json',output)


def lag_diagnostic():
    """Exploratory falsification: fixed MuJoCo plant, only a named command-to-rotor filter changes."""
    from adapters import make_adapter
    from envs.xsim_gym import XSimEnv
    from experiments.evaluate import evaluate
    from xsim_core.policy_io import NumpyPolicy
    class Filter:
        def __init__(self,base,tau):self.base,self.tau=base,tau
        def __getattr__(self,key):return getattr(self.base,key)
        def reset(self,s):
            self.u=np.full(4,self.base.params.hover_rpm)
            return self.base.reset(s)
        def step_rotor(self,u):
            u=np.asarray(u,float)
            if self.tau:
                tau=np.where(u>self.u,self.tau,self.tau*100/136)
                self.u=u+(self.u-u)*np.exp(-self.base.dt/tau)
            else:self.u=u
            return self.base.step_rotor(self.u)
        def step_rotor_n(self,u,n):
            for _ in range(n):s=self.step_rotor(u)
            return s
    rows=[]
    for src in ('pyb','cf'):
        for action in ('rpm','ctbr'):
            p=NumpyPolicy(OUTPUT/'runs'/f'{src}_conv_{action}_s0'/'policy.npz')
            for tau in (0.,.05,.136):
                a=Filter(make_adapter('mj','phys'),tau)
                e=XSimEnv('mj','phys',action=action,adapter=a)
                agg,episodes=evaluate(e,p,[10000,10001,10002])
                e.close()
                row=dict(src=src,action=action,target='mj/phys',calib='target',tau_up=tau,tau_down=tau*100/136,
                         **agg,episodes=episodes)
                rows.append(row)
                print(json.dumps({k:v for k,v in row.items() if k!='episodes'}),flush=True)
    save('lag-diagnostic.json',dict(type='exploratory audit, not a confirmatory experiment',
         note='First-order filter at 500 Hz; not a full reconstruction of Crazyflow nonlinear motor dynamics.',rows=rows))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('section',choices=['static','idsia','nanobench','mj','cf','lag']);ap.add_argument('--episodes',type=int,default=3)
    args=ap.parse_args()
    if args.section=='static':static()
    elif args.section=='idsia':idsia()
    elif args.section=='nanobench':nanobench()
    elif args.section=='lag':lag_diagnostic()
    else:runtime(args.section,args.episodes)

if __name__=='__main__':main()
