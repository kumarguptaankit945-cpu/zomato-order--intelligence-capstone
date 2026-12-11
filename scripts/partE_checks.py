from pathlib import Path
import pandas as pd
from sklearn.metrics import mean_squared_error
import numpy as np
R=Path(__file__).resolve().parents[1]
tr=pd.read_csv(R/'data/train.csv'); te=pd.read_csv(R/'data/test.csv')
assert tr.cancelled.isin([0,1]).all(); assert te.cancelled.isin([0,1]).all(); assert tr.cancelled.mean()>=.05
print(f'data_gate=PASS train_rows={len(tr)} minority_share={tr.cancelled.mean():.4f}')
# Drift diagnostic baseline and shifted scenario
rows=[]
for c in ['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used']:
 a=tr[c].dropna(); b=te[c].dropna(); edges=np.unique(np.quantile(a,np.linspace(0,1,11)))
 if len(edges)<2: psi=0.; bins=1
 else:
  bins=len(edges)-1; ah=np.histogram(a,bins=edges)[0]/len(a); bh=np.histogram(b,bins=edges)[0]/len(b); ah=np.where(ah==0,1e-4,ah); bh=np.where(bh==0,1e-4,bh); psi=float(np.sum((bh-ah)*np.log(bh/ah)))
 rows.append((c,bins,psi,'significant drift' if psi>.2 else 'monitor' if psi>=.1 else 'no drift'))
pd.DataFrame(rows,columns=['feature','bins','PSI','status']).to_csv(R/'reports/drift_test.csv',index=False)
print('drift_report=reports/drift_test.csv')
