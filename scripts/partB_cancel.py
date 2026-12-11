import json
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.preprocessing import FunctionTransformer,OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.metrics import precision_recall_curve,average_precision_score,precision_score,recall_score,f1_score,confusion_matrix,roc_auc_score
from src.features import build_features
R=Path(__file__).resolve().parents[1]; tr=pd.read_csv(R/'data/train.csv'); te=pd.read_csv(R/'data/test.csv'); freq=tr.restaurant_id.value_counts().to_dict(); y=tr.cancelled; yt=te.cancelled
X=tr.drop(columns=['cancelled','delivery_time_min','refund_issued']); Xt=te.drop(columns=['cancelled','delivery_time_min','refund_issued']); feat=build_features(X,freq); drop=['order_id','customer_id','order_ts','city']; feat=feat.drop(columns=drop,errors='ignore'); nums=feat.select_dtypes(include='number').columns.tolist(); cats=feat.select_dtypes(exclude='number').columns.tolist()
prep=ColumnTransformer([('n',Pipeline([('i',SimpleImputer(strategy='median')),('s',StandardScaler())]),nums),('c',Pipeline([('i',SimpleImputer(strategy='most_frequent')),('o',OneHotEncoder(handle_unknown='ignore'))]),cats)])
pipe=Pipeline([('features',FunctionTransformer(build_features,kw_args={'freq_counts':freq},validate=False)),('prep',prep),('model',RandomForestClassifier(n_estimators=250,min_samples_leaf=5,class_weight='balanced',random_state=42,n_jobs=-1))])
cv=StratifiedKFold(5,shuffle=True,random_state=42); oof=cross_val_predict(pipe,X,y,cv=cv,method='predict_proba',n_jobs=1)[:,1]
# Cost per order: FN INR 120, FP INR 15. Threshold selected only on OOF training predictions.
thresholds=np.linspace(.05,.8,76); costs=[]
for t in thresholds:
 p=oof>=t; fn=((y==1)&(~p)).sum(); fp=((y==0)&p).sum(); costs.append((120*fn+15*fp)/len(y))
th=float(thresholds[int(np.argmin(costs))]); pipe.fit(X,y); prob=pipe.predict_proba(Xt)[:,1]; pred=prob>=th
joblib.dump(pipe,R/'models/cancel_pipeline.joblib',compress=3); json.dump({'threshold':th,'fn_cost_inr':120,'fp_cost_inr':15},open(R/'models/cancel_threshold.json','w'),indent=2)
cm=confusion_matrix(yt,pred); ap=average_precision_score(yt,prob)
with open(R/'reports/partB_cancel_risk.md','w') as f: f.write(f'# Part B Stage 2 — Cancellation risk\n\nPositive class: cancelled=1. Train counts: {y.value_counts().to_dict()}; test counts: {yt.value_counts().to_dict()}. Never-cancel accuracy={1-yt.mean():.4f}; no-skill PR-AUC={yt.mean():.4f}. Accuracy hides minority failures; PR-AUC focuses on positive-class retrieval and is more informative for rare cancellations.\n\nLeakage: `refund_issued` occurs after outcome; `delivery_time_min` is not available at order time. Both excluded.\n\nOOF cost-optimal threshold={th:.3f}; expected OOF cost/order={min(costs):.3f} INR. Test confusion matrix [[TN,FP],[FN,TP]]:\n\n`{cm.tolist()}`\n\nTest PR-AUC={ap:.4f}; precision={precision_score(yt,pred,zero_division=0):.4f}; recall={recall_score(yt,pred,zero_division=0):.4f}; F1={f1_score(yt,pred,zero_division=0):.4f}; test cost per 1,000 orders={1000*(120*cm[1,0]+15*cm[0,1])/len(yt):.2f} INR.\n')
print(f'cancel_threshold={th:.3f} PR_AUC={ap:.4f} precision={precision_score(yt,pred,zero_division=0):.3f} recall={recall_score(yt,pred,zero_division=0):.3f}')
