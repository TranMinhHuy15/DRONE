"""Create a design and data inventory without changing the existing project."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import html
import json
from pathlib import Path
import re
import subprocess
import math

import numpy as np
import pandas as pd
import yaml


def safe(v):
    if isinstance(v,dict):return {str(k):safe(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [safe(x) for x in v]
    if isinstance(v,np.generic):return safe(v.item())
    if isinstance(v,float) and not math.isfinite(v):return None
    if isinstance(v,Path):return str(v)
    return v


def describe_csv(path,position,velocity):
    d=pd.read_csv(path)
    t=d['t'].to_numpy(float);dt=np.diff(t);pos=d[position].to_numpy(float);vel=d[velocity].to_numpy(float)
    return d,dict(rows=len(d),duration_s=float(t[-1]-t[0]),dt_median_ms=float(np.median(dt)*1000),
        dt_max_ms=float(dt.max()*1000),columns=d.columns.tolist(),z_min_m=float(np.nanmin(pos[:,2])),
        z_max_m=float(np.nanmax(pos[:,2])),speed_p95_mps=float(np.nanpercentile(np.linalg.norm(vel,axis=1),95)))


def longest_low_segment(d):
    """Screening only: reported z is not a calibrated rotor-to-floor height."""
    q=d[['qx','qy','qz','qw']].to_numpy(float);q=q/np.linalg.norm(q,axis=1,keepdims=True)
    cos=1-2*(q[:,0]**2+q[:,1]**2)
    t=d.t.to_numpy(float);dt=np.median(np.diff(t))
    u=d[[f'motor_motor_m{i}' for i in range(1,5)]].to_numpy(float)
    mask=(d.pz.to_numpy()>=.05)&(d.pz.to_numpy()<=.2)&(np.abs(d.vz.to_numpy())<.1)
    mask &= np.linalg.norm(d[['vx','vy']].to_numpy(),axis=1)<.2
    mask &= cos>np.cos(np.radians(10))
    mask &= ((u>=0)&(u<=65535)).all(axis=1)
    mask &= (u>7000).all(axis=1)&((u>30000).sum(axis=1)>=3)
    mask &= (d.pwr_pm_vbat.to_numpy()>=2.8)&(d.pwr_pm_vbat.to_numpy()<=4.3)
    best=0.;start=None
    for i,ok in enumerate(mask):
        if i and t[i]-t[i-1]>2.5*dt:start=None
        if ok:
            if start is None:start=i
            best=max(best,float(t[i]-t[start]))
        else:start=None
    return dict(screen_samples=int(mask.sum()),longest_contiguous_s=best,
        note='Screen only: 0.05<=reported z<=0.2 m, slow translation, tilt<10 deg, all PWM>7000, at least 3 PWM>30000, 2.8<=Vbat<=4.3. Thresholds are screening assumptions, not a validated ground-effect protocol.')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project-root',type=Path,default=Path(r'D:\uav-drone-project'))
    ap.add_argument('--output-dir',type=Path,default=Path(__file__).parent/'mechanism-design')
    args=ap.parse_args();root=args.project_root;bundle=root/'drone-paper-audit-2026-11-22'
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    nano=bundle/'upstream/nanobench-iros2026';ids=bundle/'upstream/nanodrone-sysid-benchmark'
    prior=json.loads((bundle/'audit-results/nanobench-independent.json').read_text(encoding='utf-8'))
    old_flags={r['file']:r['reasons'] for r in prior['rows']}
    files=sorted((nano/'datasets/dataset').glob('*.csv'));seen={};stats_cache={};records=[]
    for p in files:
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        canonical=seen.setdefault(digest,p.name)
        metadata_path=p.with_name(p.stem+'_metadata.yaml')
        m=yaml.safe_load(metadata_path.read_text(encoding='utf-8'))
        if digest not in stats_cache:
            d,stats=describe_csv(p,['px','py','pz'],['vx','vy','vz'])
            stats['battery_min_V']=float(d.pwr_pm_vbat.min());stats['battery_max_V']=float(d.pwr_pm_vbat.max())
            stats['low_altitude_screen']=longest_low_segment(d)
            stats_cache[digest]=stats
        records.append(dict(file=p.name,path=str(p),sha256=digest,canonical_csv=canonical,is_byte_duplicate=p.name!=canonical,
            trajectory_id=m.get('trajectory_id'),trajectory_type=m.get('trajectory_type'),category_metadata=m.get('category'),
            params=m.get('params'),metadata_controller=m.get('controller'),
            controller_filename_hint='mell' if '_mell_' in p.name else None,
            controller_identity_verified=False,crazyflie_id=m.get('crazyflie_id'),firmware=m.get('firmware_version'),
            prior_selection_reasons=old_flags.get(canonical),**stats_cache[digest]))
    groups=[]
    for family in sorted({r['trajectory_type'] for r in records}):
        rs=[r for r in records if r['trajectory_type']==family];us=[r for r in rs if not r['is_byte_duplicate']]
        params=[]
        for r in rs:
            if r['params'] not in params:params.append(r['params'])
        groups.append(dict(family=family,csv_files=len(rs),unique_byte_contents=len(us),
            selected_by_previous_rule=sum(not (r['prior_selection_reasons'] or []) for r in us),
            actual_duration_min_s=min(r['duration_s'] for r in us),actual_duration_max_s=max(r['duration_s'] for r in us),
            metadata_param_variants=params,examples=[r['file'] for r in us[:2]]))
    main_records=[]
    for p in sorted((ids/'data').glob('*/*.csv')):
        if p.read_bytes().startswith(b'version https://git-lfs'):raise RuntimeError('Main IDSIA data remains a pointer: '+str(p))
        _,stats=describe_csv(p,['x','y','z'],['vx','vy','vz'])
        main_records.append(dict(file=p.name,split=p.parent.name,family=p.name.split('_')[0],
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),**stats))
    names=subprocess.check_output(['git','-C',str(ids),'ls-tree','-r','--name-only','f17f6b3'],text=True).splitlines()
    dev_paths=[p for p in names if p.startswith('data/real/raw/parquets/') and p.endswith('.parquet')]
    sample=out/'raw-idsia-dev/multisine_20251017_run1.parquet';dev=pd.read_parquet(sample)
    dev_info=dict(file=str(sample),sha256=hashlib.sha256(sample.read_bytes()).hexdigest(),rows=len(dev),columns=dev.columns.tolist(),
        dt_median_ms=float(np.median(np.diff(dev.t))*1000),
        motor_commands='m1_thrust..m4_thrust, normalized uint16 commands (divided by 65535); NOT commanded mechanical RPM',
        rotor_observations='m1_erpm..m4_erpm; electrical RPM, conversion to mechanical RPM requires verified pole-pair count',
        preprocessing='100 Hz nearest-neighbor resampling in upstream bag_to_csv.py; this is not raw sensor-rate timing',
        logged_yaw_equals_collective_fraction=float(np.mean(dev.torch_yaw.to_numpy()==dev.thrust.to_numpy())),
        mocap_quaternion_valid_fraction=dev[['qx_mocap','qy_mocap','qz_mocap','qw_mocap']].notna().mean().to_dict(),
        cautions=['Near-duplicate yaw-command channel is suspicious; audit before yaw-torque identification.',
                  'One sample schema was inspected; do not assume signal quality is identical in all 21 files.',
                  'Mechanical rotor tau, static command-to-RPM mapping, timestamp offset and command delay may be coupled.'])
    task3=list((nano/'benchmarks/task3_stateEst').glob('*/*.csv'))
    inventory=dict(project_root=str(root),commits=dict(nanobench='934a1ab92c458cad99c9278a5cb63bf68af6e56c',
        idsia_main='2d921b57d166fe2debe08a5d39bd07297c5abc39',idsia_dev='f17f6b30aa656abdcc1765ea0a416ca9edee8977'),
        nanobench=dict(csv_files=len(records),unique_byte_contents=len(seen),groups=groups,files=records,
            task3_auxiliary_files=len(task3),task3_controller_folder_counts=dict(Counter(p.parent.name for p in task3)),
            note='Do not add Task3 counts to root flight counts as independently verified flights; cross-export flight provenance is not established.'),
        idsia_main=dict(files=main_records,counts_by_family_split=dict(Counter(r['split']+'/'+r['family'] for r in main_records))),
        idsia_dev=dict(raw_parquet_paths=dev_paths,counts_by_family=dict(Counter(Path(p).stem.split('_')[0] for p in dev_paths)),verified_sample=dev_info))
    (out/'trajectory-inventory.json').write_text(json.dumps(safe(inventory),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(nanobench_families=[{k:g[k] for k in ('family','csv_files','unique_byte_contents','selected_by_previous_rule')} for g in groups],
        idsia_main=inventory['idsia_main']['counts_by_family_split'],idsia_dev=inventory['idsia_dev']['counts_by_family'],
        max_low_altitude_screen_s=max(r['low_altitude_screen']['longest_contiguous_s'] for r in records),
        low_altitude_unique_files_with_1s=sum(r['low_altitude_screen']['longest_contiguous_s']>=1 for r in records if not r['is_byte_duplicate'])),indent=1))

if __name__=='__main__':main()
