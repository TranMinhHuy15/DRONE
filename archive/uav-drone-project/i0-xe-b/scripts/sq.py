import pandas as pd, numpy as np, glob, os
R='/mnt/user-data/uploads/raw-idsia-dev'; M='/mnt/user-data/uploads/uav-drone-project/drone-paper-audit-2026-11-22/upstream/nanodrone-sysid-benchmark/data/train'
raw={k:pd.read_csv(f'{R}/{k}.csv') for k in [f'square_20251017_run{i}' for i in range(1,6)]}
for i in range(1,5):
    m=pd.read_csv(f'{M}/square_20251017_run{i}.csv'); n=len(m); W=m.m1_rads.values*60/2/np.pi*6+m.m2_rads.values*60/2/np.pi*6
    out=[]
    for rn,r in raw.items():
        E=r[['m1_erpm','m2_erpm']].values; E=np.where((E>2e5)|(E<1e3),np.nan,E); e=pd.Series(E.sum(1)).interpolate().bfill().ffill().values
        best=(0,-2,9)
        for o in range(0,len(r)-n+1):
            c=np.corrcoef(W,e[o:o+n])[0,1]
            if c>best[1]:
                rm=np.sqrt(np.mean((m[['x','y','z']].values-r[['x','y','z']].values[o:o+n])**2)); best=(o,c,rm)
        out.append((rn[-4:],best[0],round(best[1],4),round(best[2],4)))
    print(f'main square_run{i}:',sorted(out,key=lambda x:-x[2]))
print({k:len(v) for k,v in raw.items()})
