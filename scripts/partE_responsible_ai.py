"""Part E fairness, privacy inventory and human oversight tables."""
from pathlib import Path
import json
import numpy as np,pandas as pd,joblib
from sklearn.metrics import confusion_matrix
R=Path(__file__).resolve().parents[1]; te=pd.read_csv(R/'data/test.csv'); model=joblib.load(R/'models/cancel_pipeline.joblib'); threshold=float(json.loads((R/'models/cancel_threshold.json').read_text())['threshold'])
X=te.drop(columns=['cancelled','delivery_time_min','refund_issued']); prob=model.predict_proba(X)[:,1]; pred=(prob>=threshold).astype(int); y=te.cancelled.to_numpy()
rows=[]
for city in sorted(te.city.dropna().unique()):
    m=(te.city==city).to_numpy(); yy=y[m]; pp=pred[m]; tn,fp,fn,tp=confusion_matrix(yy,pp,labels=[0,1]).ravel()
    rows.append({'city':city,'n':int(m.sum()),'positives':int(yy.sum()),'selection_rate':float(pp.mean()),'TPR':float(tp/(tp+fn)) if tp+fn else np.nan,'FPR':float(fp/(fp+tn)) if fp+tn else np.nan,'precision':float(tp/(tp+fp)) if tp+fp else 0.})
fair=pd.DataFrame(rows); fair.to_csv(R/'reports/partE_fairness.csv',index=False)
sel=fair.selection_rate; tpr=fair.TPR.dropna(); dp=float(sel.max()-sel.min()); eo=float(tpr.max()-tpr.min()) if len(tpr) else np.nan; ratio=float(sel.min()/sel.max()) if sel.max() else np.nan
# Privacy inventory for all six generated CSVs and two JSON sources.
privacy=[]
def add(file,columns):
    for c in columns:
        low=c.lower()
        if low.endswith('_id') or low in ['order_id','customer_id','restaurant_id','user_id','ticket_id','doc_id']:
            kind='direct identifier'; decision='Do not log; use random request IDs only.'; reason='Stable row/entity key can enable linkage.'
        elif low in ['city','order_ts','rating','monthly_orders','avg_order_value_inr','promo_share','late_night_share','items','order_value_inr','distance_km','prep_time_min','rider_load','weather','payment_mode','promo_used','delivery_time_min','cancelled','refund_issued','category','text','cuisine','price_tier','avg_prep_min','help_center','question','expected_doc_id']:
            kind='quasi-identifier' if low not in ['category','text','question','expected_doc_id','cuisine','weather','payment_mode'] else 'non-identifying'; decision='Aggregate or minimise; exclude from request logs.'; reason='May contribute to linkage or reveal behaviour/content.'
        else: kind='non-identifying'; decision='No raw prediction logging needed.'; reason='Not directly identifying in this synthetic dataset.'
        privacy.append({'file':file,'column_or_key':c,'classification':kind,'decision':decision,'reason':reason})
for f in ['restaurants.csv','customers.csv','orders.csv','anomaly_truth.csv','interactions.csv','tickets.csv']:
    df=pd.read_csv(R/'data'/f); add(f,df.columns)
for f in ['help_center.json','golden_set.json']:
    obj=json.loads((R/'data'/f).read_text()); keys=sorted(set(k for d in obj for k in d.keys())) if isinstance(obj,list) and obj and isinstance(obj[0],dict) else ['array entries']; add(f,keys)
pd.DataFrame(privacy).to_csv(R/'reports/partE_privacy_inventory.csv',index=False)
# Threshold-derived operational bands and expected counts/cost per 1,000 test-like orders.
low=max(0.,threshold*.5); bands=[('Low risk',0,low,'No action'),('Medium risk',low,threshold,'Proactive confirmation message'),('High risk',threshold,1.000001,'Human support agent')]
counts=[]
for name,lo,hi,action in bands:
    m=(prob>=lo)&(prob<hi); n=int(m.sum()); false_pos=int(((y==0)&m).sum()); false_neg=int(((y==1)&(~m)).sum()) if name=='Low risk' else 0
    counts.append({'band':name,'lower_bound':lo,'upper_bound_exclusive':hi,'orders_per_1000':1000*n/len(te),'action':action,'observed_FP_cost_per_1000_INR':1000*15*false_pos/len(te),'observed_FN_cost_per_1000_INR':1000*120*false_neg/len(te)})
pd.DataFrame(counts).to_csv(R/'reports/partE_oversight.csv',index=False)
report=['# Part E — Responsible AI results','',f'Cancellation threshold from Part B: {threshold:.3f}.','', '## Fairness by city','', '| City | N | Positives | Selection rate | TPR | FPR | Precision |','|---|---:|---:|---:|---:|---:|---:|']
for _,r in fair.iterrows(): report.append(f"| {r.city} | {r.n} | {r.positives} | {r.selection_rate:.4f} | {r.TPR:.4f} | {r.FPR:.4f} | {r.precision:.4f} |")
report += ['',f'Demographic parity difference (max-min selection rate): {dp:.4f}. Equal-opportunity difference (max-min TPR): {eo:.4f}. Selection ratio (minimum/maximum selection rate): {ratio:.4f}; below 0.80 is flagged. City-level positive counts are small, so rates have substantial sampling uncertainty. A possible mitigation is to audit calibration and error rates by city and add city-specific monitoring; changing thresholds by city may improve parity but can increase operational cost and complicate consistent treatment.','', '## Privacy inventory','',f'Complete column/key inventory: `partE_privacy_inventory.csv` ({len(privacy)} entries). Prediction logs should store no direct or quasi-identifiers. Pseudonymisation replaces an identifier with a stable token that can be re-linked using a separately protected key; anonymisation removes the ability to reasonably re-identify a person.','', '## Human oversight','', '| Risk band | Probability range | Orders / 1,000 | Action | Observed FP cost / 1,000 (INR) | Observed FN cost / 1,000 (INR) |','|---|---|---:|---|---:|---:|']
for r in counts: report.append(f"| {r['band']} | [{r['lower_bound']:.3f}, {r['upper_bound_exclusive']:.3f}) | {r['orders_per_1000']:.1f} | {r['action']} | {r['observed_FP_cost_per_1000_INR']:.2f} | {r['observed_FN_cost_per_1000_INR']:.2f} |")
report += ['', 'The low/medium/high boundaries are derived from the cost-selected threshold: half the threshold and the threshold itself. Counts and costs are empirical estimates on the held-out test sample, scaled to 1,000 orders.']
(R/'reports/partE_responsible_ai.md').write_text('\n'.join(report)+'\n')
print(f'fairness_cities={len(fair)} dp_difference={dp:.4f} eo_difference={eo:.4f} selection_ratio={ratio:.4f} privacy_entries={len(privacy)}')
