"""Verify the original ZIP directly; never change the supplied archive or project."""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.abc
import io
import json
from pathlib import Path
import sys
import types
import zipfile

ZIP = Path(r'C:\Users\Admin\Downloads\drone-xsim_nb06_2026-11-22.zip')
OUT = Path(__file__).parent / 'audit-evidence'
OUT.mkdir(exist_ok=True)
RUNS = ('pyb_conv_rpm_s0','pyb_conv_ctbr_s0')

def content(z, suffix):
    matches=[n for n in z.namelist() if n.endswith(suffix)]
    assert len(matches)==1,(suffix,matches)
    return z.read(matches[0])

def policy_class(z):
    module=types.ModuleType('zip_numpy_policy')
    source=content(z,'/drone-xsim/xsim_core/policy_io.py')
    exec(compile(source,'ZIP/xsim_core/policy_io.py','exec'),module.__dict__)
    return module.NumpyPolicy

def inventory(z):
    assert z.testzip() is None
    result={}
    for run in RUNS:
        prefix=next(n[:-len('result.json')] for n in z.namelist() if n.endswith('/'+run+'/result.json'))
        files=[n[len(prefix):] for n in z.namelist() if n.startswith(prefix)]
        ckpts=sorted((f for f in files if f.startswith('ckpt_') and f.endswith('.zip')),key=lambda x:int(x[5:-4]))
        checkpoints={}
        for name in ckpts+['final.zip']:
            with zipfile.ZipFile(io.BytesIO(z.read(prefix+name))) as model:
                assert model.testzip() is None
                required=['data','policy.pth','policy.optimizer.pth']
                assert all(n in model.namelist() for n in required)
                data=json.loads(model.read('data'))
                checkpoints[name]=dict(timesteps=data['num_timesteps'],required_members_present=True,
                    observation_shape=str(data['observation_space'])[:160],action_shape=str(data['action_space'])[:160])
        logrows={}
        monitor_rows={}
        for f in files:
            if f.startswith('logs/') and f.endswith('progress.csv'):
                rows=list(csv.DictReader(io.StringIO(z.read(prefix+f).decode())))
                logrows[f]=dict(rows=len(rows),last_timesteps=rows[-1].get('time/total_timesteps') if rows else None)
            if f.startswith('monitor/') and f.endswith('.csv'):
                lines=[line for line in z.read(prefix+f).decode().splitlines() if line and not line.startswith('#')]
                rows=[r for r in csv.reader(lines) if r and r[0]!='r']
                assert all(len(r)>=3 and float(r[1])>0 for r in rows)
                [tuple(float(v) for v in r[:3]) for r in rows]
                monitor_rows[f]=len(rows)
        result[run]=dict(checkpoints=checkpoints,normalizers=sorted(f for f in files if f.startswith('vecnorm_')),
            monitor_files=len([f for f in files if f.startswith('monitor/')]),monitor_episode_rows=monitor_rows,logs=logrows,
            report=json.loads(z.read(prefix+'result.json'))['result'])
    return result

def numpy_only(z):
    class BlockTrainingLibraries(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            if fullname.split('.')[0] in ('torch','stable_baselines3'):
                raise ModuleNotFoundError('Deliberately blocked for NumPy-only inference: '+fullname)
    guard=BlockTrainingLibraries();sys.meta_path.insert(0,guard)
    import numpy as np
    Policy=policy_class(z)
    results={}
    for run in RUNS:
        actor=Policy(io.BytesIO(content(z,'/'+run+'/policy.npz')))
        rng=np.random.default_rng(123)
        obs=rng.normal(actor.mean,np.sqrt(actor.var)*2,size=(2048,22)).astype(np.float32)
        actions=actor(obs)
        assert actions.shape==(2048,4) and np.isfinite(actions).all()
        assert np.all(np.abs(actions)<=1)
        assert 'torch' not in sys.modules and 'stable_baselines3' not in sys.modules
        results[run]=dict(shapes=[list(w.shape) for w in actor.W],obs_mean_shape=list(actor.mean.shape),
            obs_var_shape=list(actor.var.shape),test_actions_shape=list(actions.shape),finite=True,within_action_bounds=True,
            torch_imported=False,sb3_imported=False,meta=actor.meta)
    return results

def load_sb3(z):
    import numpy as np
    import torch
    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
    torch.set_num_threads(1)
    Policy=policy_class(z)
    class ShapeEnv(gym.Env):
        def __init__(self):
            self.observation_space=gym.spaces.Box(-np.inf,np.inf,(22,),np.float32)
            self.action_space=gym.spaces.Box(-1.,1.,(4,),np.float32)
        def reset(self,*,seed=None,options=None):
            super().reset(seed=seed)
            return np.zeros(22,np.float32),{}
        def step(self,action):
            return np.zeros(22,np.float32),0.,False,True,{}
    result={}
    for run in RUNS:
        prefix=next(n[:-len('result.json')] for n in z.namelist() if n.endswith('/'+run+'/result.json'))
        names=sorted(f[len(prefix):] for f in z.namelist() if f.startswith(prefix) and f.endswith('.zip'))
        checks={}
        for name in names:
            model=PPO.load(io.BytesIO(z.read(prefix+name)),device='cpu')
            state=model.policy.optimizer.state_dict()['state']
            moments=all(torch.isfinite(v).all().item() for s in state.values() for v in s.values() if torch.is_tensor(v))
            checks[name]=dict(load_ok=True,timesteps=model.num_timesteps,optimizer_parameter_states=len(state),
                optimizer_finite=moments,critic_exists=hasattr(model.policy,'value_net'))
            norm_name='vecnorm_final.pkl' if name=='final.zip' else f'vecnorm_{model.num_timesteps}.pkl'
            norm_path=OUT/('zip-recheck-'+run+'-'+norm_name)
            norm_path.write_bytes(z.read(prefix+norm_name))
            checkpoint_norm=VecNormalize.load(str(norm_path),DummyVecEnv([ShapeEnv]))
            assert checkpoint_norm.obs_rms.mean.shape==(22,)
            assert np.isfinite(checkpoint_norm.obs_rms.mean).all() and np.isfinite(checkpoint_norm.obs_rms.var).all()
            checks[name]['matching_vecnormalize_load_ok']=True
            checks[name]['obs_normalizer_count']=float(checkpoint_norm.obs_rms.count)
            checkpoint_norm.close()
        model=PPO.load(io.BytesIO(z.read(prefix+'final.zip')),device='cpu')
        normfile=OUT/('zip-recheck-'+run+'-vecnorm.pkl')
        normfile.write_bytes(z.read(prefix+'vecnorm_final.pkl'))
        env=VecNormalize.load(str(normfile),DummyVecEnv([ShapeEnv]))
        env.training=False;env.norm_reward=False
        actor=Policy(io.BytesIO(z.read(prefix+'policy.npz')))
        rng=np.random.default_rng(123)
        obs=rng.normal(actor.mean,np.sqrt(actor.var)*2,size=(2048,22)).astype(np.float32)
        normalized=env.normalize_obs(obs)
        sb3_actions,_=model.predict(normalized,deterministic=True)
        numpy_actions=actor(obs)
        error=float(np.abs(sb3_actions-numpy_actions).max())
        assert error<1e-6
        assert np.array_equal(actor.mean,env.obs_rms.mean) and np.array_equal(actor.var,env.obs_rms.var)
        with torch.no_grad():values=model.policy.predict_values(torch.as_tensor(normalized))
        assert torch.isfinite(values).all().item()
        result[run]=dict(models=checks,vecnormalize_load_ok=True,normalization_exact_match=True,
            parity_observations=2048,parity_max_absolute_error=error,critic_predictions_finite=True)
        env.close()
    return dict(torch=torch.__version__,sb3=__import__('stable_baselines3').__version__,runs=result,
        scope='Model and normalization loaded without constructing a PyBullet environment; no engine rollout or new training.')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['numpy','sb3']);args=ap.parse_args()
    with zipfile.ZipFile(ZIP) as z:
        result=dict(archive=str(ZIP),sha256=hashlib.sha256(ZIP.read_bytes()).hexdigest(),
            zip_crc_ok=z.testzip() is None)
        if args.mode=='numpy':
            result['inventory']=inventory(z);result['numpy_only']=numpy_only(z)
        else:result['sb3_load']=load_sb3(z)
    path=OUT/('zip-recheck-'+args.mode+'.json')
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    if args.mode=='numpy':
        print(json.dumps({'zip_crc_ok':result['zip_crc_ok'],'runs':{k:{'checkpoint_count':len(v['checkpoints'])-1,
            'monitor_files':v['monitor_files'],'log_segments':len(v['logs']),'final_steps':v['checkpoints']['final.zip']['timesteps']} for k,v in result['inventory'].items()},'numpy_only':True},indent=1))
    else:print(json.dumps(result['sb3_load'],indent=1))
    print('Saved:',path)

if __name__=='__main__':main()
