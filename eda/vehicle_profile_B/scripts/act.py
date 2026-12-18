import pandas as pd, numpy as np
R='/mnt/user-data/uploads/raw-idsia-dev'; M='/mnt/user-data/uploads/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data'
T=pd.read_csv('/home/claude/b/idsia_main_raw_map.csv'); T=T[T.split=='train']
kF=3.72e-8; rows=[]; allW=[];
for _,t in T.iterrows():
    m=pd.read_csv(f'{M}/train/{t.main}.csv'); r=pd.read_csv(f'{R}/{t.raw_run}.csv').iloc[t.offset:t.offset+len(m)].reset_index(drop=True)
    W=m[[f'm{i}_rads' for i in range(1,5)]].values; U=r[[f'm{i}_thrust' for i in range(1,5)]].values
    E=r[[f'm{i}_erpm' for i in range(1,5)]].values; E=np.where((E>2e5)|(E<1e3),np.nan,E)/6*2*np.pi/60
    V=np.repeat(r.Vbat.values[:,None],4,1)
    rows.append(pd.DataFrame(dict(W=W.ravel(),Wraw=E.ravel(),U=U.ravel(),V=V.ravel(),flight=t.main)))
D=pd.concat(rows); F=kF*D.W**2
print('train rotor samples',len(D))
print('rads max %.1f  rpm max %.0f  F max %.4f N'%(D.W.max(),D.W.max()*60/2/np.pi,F.max()))
for thr in (0.17,0.2,0.22):
    print(f'frac F>{thr}: {100*(F>thr).mean():.3f}%')
print('quantiles RPM (main, filtered):',(D.W.quantile([.5,.99,.999,1])*60/2/np.pi).round(0).to_dict())
print('quantiles RPM (raw eRPM/6):',(D.Wraw.quantile([.5,.99,.999,1])*60/2/np.pi).round(0).to_dict())
S=D[D.U>=0.9999]
print('saturated-cmd samples',len(S), 'pct', round(100*len(S)/len(D),3))
S=S.assign(rpm=S.Wraw*60/2/np.pi, Vb=pd.cut(S.V,[3.2,3.4,3.5,3.6,3.7,4.1]))
print(S.groupby('Vb',observed=True).rpm.describe(percentiles=[.5,.9])[['count','50%','90%','max']].round(0).to_string())
# fraction of high-force samples that coincide with saturated command
hi=F>0.2; print('of F>0.2 samples, share with cmd saturated: %.1f%%'%(100*(D.U[hi]>=0.9999).mean()))
print('of F>0.2 samples, share where raw eRPM also >= equiv: %.1f%%'%(100*((kF*D.Wraw[hi]**2)>0.2).mean()))
