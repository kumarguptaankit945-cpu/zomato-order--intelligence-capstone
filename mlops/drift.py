"""KS and PSI drift report for the six specified numeric inputs and weather."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import ks_2samp
R=Path(__file__).resolve().parents[1]; ref=pd.read_csv(R/'data/train.csv'); test=pd.read_csv(R/'data/test.csv'); shifted=test.copy()
# Shift distance and set heavy_rain to exactly 25% of rows, including missing weather among relabel candidates.
shifted['distance_km']=shifted.distance_km+4
n_target=round(.25*len(shifted)); current=int((shifted.weather=='heavy_rain').sum()); need=max(0,n_target-current)
candidates=np.flatnonzero(shifted.weather.to_numpy()!='heavy_rain'); rng=np.random.default_rng(42); chosen=rng.choice(candidates,size=need,replace=False)
shifted.loc[shifted.index[chosen],'weather']='heavy_rain'
NUM=['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used']; CATS=['clear','rain','heavy_rain','missing']
def psi_counts(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float); pa=a/a.sum(); pb=b/b.sum(); pa=np.where(pa==0,1e-4,pa); pb=np.where(pb==0,1e-4,pb); return float(np.sum((pb-pa)*np.log(pb/pa)))
def numeric_row(name,a,b):
    a=pd.to_numeric(a,errors='coerce').dropna().to_numpy(); b=pd.to_numeric(b,errors='coerce').dropna().to_numpy()
    qs=np.quantile(a,np.linspace(0,1,11)); edges=np.unique(qs)
    if len(edges)<=1: bins=1; psi=0.
    else:
        edges[0]=-np.inf; edges[-1]=np.inf
        ah=np.histogram(a,bins=edges)[0]; bh=np.histogram(b,bins=edges)[0]; bins=len(edges)-1; psi=psi_counts(ah,bh)
    ks=ks_2samp(a,b)
    status='significant drift' if psi>.2 else 'monitor' if psi>=.1 else 'no drift'
    return {'feature':name,'bins':bins,'KS_statistic':ks.statistic,'KS_pvalue':ks.pvalue,'PSI':psi,'status':status}
def make_table(other):
    rows=[numeric_row(c,ref[c],other[c]) for c in NUM]
    a=ref.weather.fillna('missing').astype(str); b=other.weather.fillna('missing').astype(str)
    ca=a.value_counts().reindex(CATS,fill_value=0).to_numpy(); cb=b.value_counts().reindex(CATS,fill_value=0).to_numpy()
    psi=psi_counts(ca,cb); rows.append({'feature':'weather','bins':4,'KS_statistic':np.nan,'KS_pvalue':np.nan,'PSI':psi,'status':'significant drift' if psi>.2 else 'monitor' if psi>=.1 else 'no drift'})
    return pd.DataFrame(rows)
normal=make_table(test); shifted_table=make_table(shifted)
normal.to_csv(R/'reports/drift_test.csv',index=False); shifted_table.to_csv(R/'reports/drift_shifted.csv',index=False)
print('unshifted drift table:'); print(normal.to_string(index=False)); print('\nshifted drift table:'); print(shifted_table.to_string(index=False)); print(f'heavy_rain_rows={int((shifted.weather=="heavy_rain").sum())}/{len(shifted)}')
