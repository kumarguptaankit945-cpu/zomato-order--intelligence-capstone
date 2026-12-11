"""Part C: clustering, anomaly detection and item-based collaborative filtering."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial.distance import cdist, squareform, pdist
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support, mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
R=Path(__file__).resolve().parents[1]; rng=np.random.default_rng(42)
cust=pd.read_csv(R/'data/customers.csv'); orders=pd.read_csv(R/'data/train.csv'); test=pd.read_csv(R/'data/test.csv'); inter=pd.read_csv(R/'data/interactions.csv'); truth=pd.read_csv(R/'data/anomaly_truth.csv')
# Segmentation: K=2..7 and exact Dunn index from pairwise Euclidean distances.
cols=['monthly_orders','avg_order_value_inr','promo_share','late_night_share']; scaler=StandardScaler(); Z=scaler.fit_transform(cust[cols])
_distance_matrix=squareform(pdist(Z,metric='euclidean'))
def dunn(X,labels):
    groups=np.unique(labels); max_intra=0.; min_inter=np.inf
    for g in groups:
        ix=np.flatnonzero(labels==g)
        if len(ix)>1: max_intra=max(max_intra,float(_distance_matrix[np.ix_(ix,ix)].max()))
    for i,g in enumerate(groups):
        ix=np.flatnonzero(labels==g)
        for h in groups[i+1:]:
            jx=np.flatnonzero(labels==h); min_inter=min(min_inter,float(_distance_matrix[np.ix_(ix,jx)].min()))
    return min_inter/max_intra if max_intra else 0.
ks=[]; models={}
for k in range(2,8):
    km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(Z); models[k]=km
    ks.append({'k':k,'inertia':km.inertia_,'dunn_index':dunn(Z,km.labels_)})
chosen=3; km=models[chosen]; cust['segment']=km.labels_
# Business names based on original-space centroids, sorted into stable labels.
profiles=cust.groupby('segment')[cols].mean(); profiles['size']=cust.groupby('segment').size()
# label clusters based on relative spending/frequency/promo/night tendencies
names={}
for seg,row in profiles.iterrows():
    if row['monthly_orders']>=profiles.monthly_orders.quantile(.66): name='Frequent Loyalists'
    elif row['avg_order_value_inr']>=profiles.avg_order_value_inr.quantile(.66): name='Premium Explorers'
    else: name='Value Seekers'
    names[int(seg)]=name
pca=PCA(n_components=4,random_state=42).fit(Z); coords=pca.transform(km.cluster_centers_)
segrows=[]
for seg,row in profiles.iterrows():
    action={'Frequent Loyalists':'Reward repeat orders with a tiered loyalty benefit.','Premium Explorers':'Promote curated premium restaurant bundles.','Value Seekers':'Offer targeted weekday coupons with minimum basket thresholds.'}[names[int(seg)]]
    segrows.append({'segment':int(seg),'business_name':names[int(seg)],'size':int(row['size']),**{c:float(row[c]) for c in cols},'action':action,'pca1':coords[int(seg),0],'pca2':coords[int(seg),1]})
pd.DataFrame(segrows).to_csv(R/'reports/customer_segments.csv',index=False)
# Anomaly methods on cleaned combined orders. Fill numeric values with combined median.
all_orders=pd.concat([orders,test],ignore_index=True); all_orders=all_orders.drop_duplicates('order_id').copy()
truth_ids=set(truth.order_id); y=np.array([int(v in truth_ids) for v in all_orders.order_id]); value=all_orders.order_value_inr.astype(float)
med=value.median(); val=value.fillna(med); mean=val.mean(); std=val.std(ddof=0)
zflag=(np.abs((val-mean)/(std if std else 1))>3).astype(int)
q1,q3=val.quantile([.25,.75]); iqr=q3-q1; lo=q1-1.5*iqr; hi=q3+1.5*iqr; iqrflag=((val<lo)|(val>hi)).astype(int)
feat=['items','order_value_inr','distance_km','prep_time_min','rider_load']; X=all_orders[feat].apply(pd.to_numeric,errors='coerce'); X=X.fillna(X.median())
def score(name,pred):
    pr,re,f1,_=precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
    return {'method':name,'flagged':int(np.sum(pred)),'true_positives':int(np.sum((pred==1)&(y==1))),'precision':pr,'recall':re,'f1':f1}
anom=[score('Z-score |z|>3',zflag.to_numpy()),score('IQR 1.5x',iqrflag.to_numpy())]
iso_preds={}
for c in [.005,.01,.02]:
    model=IsolationForest(contamination=c,random_state=42); pred=(model.fit_predict(X)==-1).astype(int); iso_preds[c]=pred; anom.append(score(f'Isolation Forest {c:.3f}',pred))
# Collaborative filtering with a fixed 80/20 random rating split.
idx=rng.permutation(len(inter)); cut=int(.8*len(inter)); train=inter.iloc[idx[:cut]].copy(); held=inter.iloc[idx[cut:]].copy()
users=sorted(inter.user_id.unique()); rests=sorted(inter.restaurant_id.unique())
def fit_item(train_df):
    mat=train_df.pivot_table(index='user_id',columns='restaurant_id',values='rating').reindex(index=users,columns=rests)
    means=mat.mean(axis=1); global_mean=float(train_df.rating.mean()); centered=mat.sub(means,axis=0).fillna(0)
    sim=cosine_similarity(centered.T); return mat,means,global_mean,sim
mat,means,global_mean,sim=fit_item(train)
rest_ix={r:i for i,r in enumerate(rests)}
def predict_one(u,r,mat,means,gmean,sim):
    if u not in mat.index or pd.isna(means.get(u,np.nan)): return gmean
    mu=float(means[u]); rated=mat.loc[u].dropna(); candidates=[]
    for ri,rv in rated.items():
        s=float(sim[rest_ix[r],rest_ix[ri]])
        if s>0: candidates.append((s,int(ri),float(rv)-mu))
    candidates=sorted(candidates,key=lambda x:(-x[0],x[1]))[:10]
    if not candidates:return mu
    return mu+sum(s*centered for s,_,centered in candidates)/sum(abs(s) for s,_,_ in candidates)
# global mean baseline and item CF test RMSE
base=np.repeat(global_mean,len(held)); pred=np.array([predict_one(int(u),int(r),mat,means,global_mean,sim) for u,r in zip(held.user_id,held.restaurant_id)])
base_rmse=float(np.sqrt(mean_squared_error(held.rating,base))); cf_rmse=float(np.sqrt(mean_squared_error(held.rating,pred)))
# refit on all ratings for recommendations; exclude all restaurants rated by each user
full,fullmeans,fullglobal,fullsim=fit_item(inter); recs={}
for u in [1,2,3]:
    rated=set(inter.loc[inter.user_id==u,'restaurant_id']); candidates=[]
    for r in rests:
        if r not in rated: candidates.append((round(predict_one(u,r,full,fullmeans,fullglobal,fullsim),6),r))
    recs[str(u)]=[{'restaurant_id':r,'predicted_rating':p} for p,r in sorted(candidates,key=lambda z:(-z[0],z[1]))[:5]]
sparsity=1-len(inter)/(len(users)*len(rests))
# Report assembly
lines=['# Part C — Customer segmentation, anomaly detection and restaurant recommendation','', '## 1. K-means selection','', 'StandardScaler was fit on the four behavioural columns. K-means used `n_init=10` and `random_state=42`. Dunn index is the minimum inter-cluster distance divided by the maximum within-cluster distance, computed from Euclidean pairwise distances.','', '| K | Within-cluster sum of squares | Dunn index |','|---:|---:|---:|']
for x in ks: lines.append(f"| {x['k']} | {x['inertia']:.3f} | {x['dunn_index']:.5f} |")
lines += ['',f'Chosen K: **{chosen}**. This is a compact three-segment solution; use the inertia elbow together with Dunn separation rather than treating either statistic as a standalone rule.','', '## 2. Segment profiles and PCA','', '| Segment | Business name | Size | Monthly orders | Avg value (INR) | Promo share | Late-night share | Action |','|---:|---|---:|---:|---:|---:|---:|---|']
for x in segrows: lines.append(f"| {x['segment']} | {x['business_name']} | {x['size']} | {x['monthly_orders']:.2f} | {x['avg_order_value_inr']:.2f} | {x['promo_share']:.3f} | {x['late_night_share']:.3f} | {x['action']} |")
lines += ['', 'PCA explained-variance ratios: '+', '.join(f'{v:.5f}' for v in pca.explained_variance_ratio_)+f". Components needed for 95% variance: {int(np.argmax(np.cumsum(pca.explained_variance_ratio_)>=.95)+1)}.",'', '| Segment | PCA coordinate 1 | PCA coordinate 2 |','|---:|---:|---:|']
for x in segrows: lines.append(f"| {x['segment']} | {x['pca1']:.5f} | {x['pca2']:.5f} |")
lines += ['', 'PCA is a linear projection and may not preserve nonlinear relationships between customer behaviours. The two-dimensional view also discards variance, so cluster separation in the plot is not a complete measure of segment quality.','', '## 3. Anomaly detection','',f"The combined cleaned order table has {len(all_orders)} unique orders; `order_value_inr` skewness={val.skew():.3f}. Missing numeric inputs for Isolation Forest were imputed with combined medians.",'', '| Method | Flagged | True positives | Precision | Recall | F1 |','|---|---:|---:|---:|---:|---:|']
for x in anom: lines.append(f"| {x['method']} | {x['flagged']} | {x['true_positives']} | {x['precision']:.4f} | {x['recall']:.4f} | {x['f1']:.4f} |")
lines += ['', '### Isolation Forest contamination sensitivity','', '| Contamination | Flagged | True positives | Precision | Recall | F1 |','|---:|---:|---:|---:|---:|---:|']
for c in [.005,.01,.02]:
    x=score(f'{c}',iso_preds[c]); lines.append(f"| {c:.3f} | {x['flagged']} | {x['true_positives']} | {x['precision']:.4f} | {x['recall']:.4f} | {x['f1']:.4f} |")
best_anom=max(anom,key=lambda x:x['f1'])
lines += ['',f"Deploy **{best_anom['method']}** as the initial detector because it has the highest F1 in this run; confirm alert volume with operations before activation. A z-score can fail when a heavily skewed distribution or many extreme observations inflate the mean and standard deviation, masking anomalies; the measured skewness ({val.skew():.3f}) and comparison table indicate whether that risk is material here.",'', '## 4. Item-based collaborative filtering','',f'Interaction matrix dimensions: {len(users)} users x {len(rests)} restaurants; observed ratings={len(inter)}; sparsity={sparsity:.4%}. Ratings were split 80/20 using seed 42. Training-user means and positive-similarity top-10 neighbours were used exactly as specified.','', '| Predictor | Test RMSE |','|---|---:|',f'| Global training mean | {base_rmse:.5f} |',f'| Item-based cosine | {cf_rmse:.5f} |','', 'Top five unrated recommendations after refitting on all ratings:','']
for u,items in recs.items(): lines.append(f"- User {u}: "+', '.join(f"{z['restaurant_id']} ({z['predicted_rating']:.6f})" for z in items))
lines += ['', 'The interaction matrix is sparse, so most user-restaurant pairs have no direct rating. Item-based similarity can borrow preference information from a user’s rated restaurants, but users with very few ratings fall back to their own mean and may receive tied scores.']
(R/'reports/partC_customer_intelligence.md').write_text('\n'.join(lines)+'\n')
pd.DataFrame(ks).to_csv(R/'reports/partC_k_selection.csv',index=False); pd.DataFrame(anom).to_csv(R/'reports/partC_anomaly_metrics.csv',index=False)
print(f'partC_kmeans_rows={len(ks)} segments={chosen} anomaly_methods={len(anom)} sparsity={sparsity:.4f} global_RMSE={base_rmse:.4f} item_RMSE={cf_rmse:.4f}')
print('recommendations='+str(recs))
