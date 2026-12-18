import pandas as pd, numpy as np, glob, os, hashlib, json, sys
R='/mnt/user-data/uploads/raw-idsia-dev'; M='/mnt/user-data/uploads/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data'
raw={os.path.basename(f)[:-4]:pd.read_csv(f) for f in sorted(glob.glob(R+'/*.csv'))}
def sha(f): return hashlib.sha256(open(f,'rb').read()).hexdigest()
man=json.load(open(R+'/manifest.json')); mh={d['name']:d['sha256'] for d in man}
for k in raw: assert sha(f'{R}/{k}.csv')==mh[k], k
rows=[]
for f in sorted(glob.glob(M+'/*/*.csv')):
    name=os.path.basename(f)[:-4]; split=f.split('/')[-2]; m=pd.read_csv(f); n=len(m); fam=name.split('_')[0]
    best=None
    for rn,r in raw.items():
        if not rn.startswith(fam): continue
        if len(r)<n: continue
        a=m[['x','y','z']].values
        for o in range(0,len(r)-n+1):
            b=r[['x','y','z']].values[o:o+n]
            if np.isnan(b).any(): continue
            c=np.mean([np.corrcoef(a[:,i],b[:,i])[0,1] for i in range(3)])
            if best is None or c>best[2]: best=(rn,o,c)
    rn,o,c=best; r=raw[rn].iloc[o:o+n].reset_index(drop=True)
    # second best (ambiguity)
    rmse=float(np.sqrt(np.nanmean((m[['x','y','z']].values-r[['x','y','z']].values)**2)))
    E=r[[f'm{i}_erpm' for i in range(1,5)]].values; W=m[[f'm{i}_rads' for i in range(1,5)]].values
    glitch=(E>2.0e5)|(E<1e3)|~np.isfinite(E)
    Ec=np.where(glitch,np.nan,E)
    ratio=np.nanmedian(Ec/(W*60/(2*np.pi)))  # eRPM per RPM
    # lag between erpm and m_rads (motor1) in samples
    e1=pd.Series(Ec[:,0]).interpolate().bfill().ffill().values; w1=W[:,0]
    lags=range(-20,21); cc=[np.corrcoef(np.roll(e1,-L)[30:-30],w1[30:-30])[0,1] for L in lags]
    U=r[[f'm{i}_thrust' for i in range(1,5)]].values
    rows.append(dict(main=name,split=split,rows=n,raw_run=rn,offset=o,pos_corr=round(c,5),pos_rmse_m=round(rmse,4),
      erpm_per_rpm=round(float(ratio),3),erpm_glitch_pct=round(100*glitch.mean(),3),erpm_vs_rads_best_lag=list(lags)[int(np.argmax(cc))],erpm_vs_rads_corr=round(max(cc),4),
      vbat_min=round(r.Vbat.min(),3),vbat_max=round(r.Vbat.max(),3),cmd_sat_hi_pct=round(100*(U>=0.9999).mean(),3),cmd_floor_pct=round(100*(U<=0.1526).mean(),3),
      rads_max=round(float(W.max()),1),rpm_max=round(float(W.max()*60/2/np.pi)),sha256_main=sha(f)[:16]))
T=pd.DataFrame(rows); T.to_csv('/home/claude/b/idsia_main_raw_map.csv',index=False)
pd.set_option('display.width',250); print(T.drop(columns=['sha256_main']).to_string(index=False))
used=set(T.raw_run); print('raw not used:',[k for k in raw if k not in used])
print('dup raw used:',T.raw_run.value_counts()[T.raw_run.value_counts()>1].to_dict())
