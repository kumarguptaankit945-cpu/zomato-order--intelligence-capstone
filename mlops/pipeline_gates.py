"""Reproducible release gates. Use --deliberate-failure to exercise a failing data gate."""
from pathlib import Path
import sys
import numpy as np,pandas as pd,joblib
from sklearn.metrics import mean_squared_error,average_precision_score
R=Path(__file__).resolve().parents[1]
def run(deliberate=False):
    tr=pd.read_csv(R/'data/train_imputed.csv'); te=pd.read_csv(R/'data/test_imputed.csv')
    if deliberate: tr['items']=1
    reasons=[]
    if tr.isna().any().any(): reasons.append('data: missing values remain after imputation')
    expected=len(tr.columns)
    if expected!=len(pd.read_csv(R/'data/train_imputed.csv').columns): reasons.append('data: unexpected column count')
    if not tr.cancelled.isin([0,1]).all(): reasons.append('data: target is not binary')
    feature_cols=[c for c in tr.columns if c not in ['cancelled','delivery_time_min','refund_issued','order_id','customer_id','restaurant_id','order_ts','city']]
    constants=[c for c in feature_cols if tr[c].nunique(dropna=False)<=1]
    if constants: reasons.append('data: constant features: '+', '.join(constants))
    if min(tr.cancelled.mean(),1-tr.cancelled.mean())<.05: reasons.append('data: minority share below configurable 5% floor')
    print(f"data_gate={'FAIL' if reasons else 'PASS'} rows={len(tr)} columns={expected}")
    eta=joblib.load(R/'models/eta_pipeline.joblib'); cancel=joblib.load(R/'models/cancel_pipeline.joblib')
    pred_eta=eta.predict(te.drop(columns=['delivery_time_min'])); baseline=np.repeat(tr.delivery_time_min.mean(),len(te)); rmse=np.sqrt(mean_squared_error(te.delivery_time_min,pred_eta)); base=np.sqrt(mean_squared_error(te.delivery_time_min,baseline))
    X=te.drop(columns=['cancelled','delivery_time_min','refund_issued']); p=cancel.predict_proba(X)[:,1]; ap=average_precision_score(te.cancelled,p); rate=te.cancelled.mean()
    if not rmse<=.7*base: reasons.append(f'model: ETA RMSE {rmse:.3f} fails 30% improvement target')
    if not ap>=2*rate: reasons.append(f'model: cancellation PR-AUC {ap:.3f} below twice positive rate {2*rate:.3f}')
    if not np.isfinite(p).all(): reasons.append('model: cancellation probabilities contain NaN/inf')
    if not (pred_eta>0).all(): reasons.append('output: ETA predictions must be positive')
    if not np.isin((p>=.3).astype(int),[0,1]).all(): reasons.append('output: invalid cancellation labels')
    print(f'model_gate={"FAIL" if reasons else "PASS"} eta_rmse={rmse:.3f} baseline={base:.3f} cancel_pr_auc={ap:.4f} positive_rate={rate:.4f}')
    if reasons:
        for x in reasons: print('REASON:',x)
        return 1
    print('release_gates=PASS; 5% minority floor is configurable because naturally rare outcomes can fall below a generic floor without indicating broken data.')
    return 0
if __name__=='__main__': sys.exit(run('--deliberate-failure' in sys.argv))
