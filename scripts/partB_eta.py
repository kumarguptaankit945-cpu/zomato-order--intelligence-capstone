import json, hashlib
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.preprocessing import FunctionTransformer,OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from src.features import build_features
R=Path(__file__).resolve().parents[1]; tr=pd.read_csv(R/'data/train.csv'); te=pd.read_csv(R/'data/test.csv'); freq=tr.restaurant_id.value_counts().to_dict()
exclude=['order_id','customer_id','order_ts','city','delivery_time_min','cancelled','refund_issued']; X=tr.drop(columns=['delivery_time_min']); y=tr.delivery_time_min; Xt=te.drop(columns=['delivery_time_min']); yt=te.delivery_time_min
sample=build_features(X,freq); drop=exclude+['order_ts']; Xf=sample.drop(columns=drop,errors='ignore'); nums=Xf.select_dtypes(include='number').columns.tolist(); cats=Xf.select_dtypes(exclude='number').columns.tolist()
prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),nums),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore',drop='first'))]),cats)])
base=Pipeline([('features',FunctionTransformer(build_features,kw_args={'freq_counts':freq},validate=False)),('prep',prep),('model',Ridge())])
search=GridSearchCV(base,{'model__alpha':[.01,.1,1,10,100,1000]},cv=5,scoring='neg_root_mean_squared_error',n_jobs=-1); search.fit(X,y); model=search.best_estimator_; pred=model.predict(Xt)
mean_pred=np.repeat(y.mean(),len(yt)); baseline=np.sqrt(mean_squared_error(yt,mean_pred)); rmse=np.sqrt(mean_squared_error(yt,pred)); mae=mean_absolute_error(yt,pred); r2=r2_score(yt,pred)
joblib.dump(model,R/'models/eta_pipeline.joblib',compress=3); sha=hashlib.sha256((R/'models/eta_pipeline.joblib').read_bytes()).hexdigest()
alpha=search.best_params_['model__alpha']; model_size=(R/'models/eta_pipeline.joblib').stat().st_size
with open(R/'reports/partB_eta_model.md','w') as f:
 f.write(f"""# Part B Stage 1 — ETA regression

Target: delivery_time_min; regression; RMSE in minutes. Training-mean baseline test RMSE: **{baseline:.3f}**. Required final RMSE: at most **{.7*baseline:.3f}** (30% improvement). Chosen Ridge alpha={alpha}. Test RMSE={rmse:.3f}; MAE={mae:.3f}; R²={r2:.4f}. Meets target: **{rmse<=.7*baseline}**.

Features exclude identifiers, timestamp raw text, city, target, cancellation label and post-outcome refund_issued. Prep time and rider load are retained as operational inputs available after restaurant acceptance/dispatch; verify whether the ETA is shown at that stage. Restaurant frequency counts are training-only.

Model SHA-256: `{sha}`; size={model_size} bytes. Never load joblib from an untrusted source.
""")
log=pd.DataFrame([{'run_id':'FINAL','model':'Ridge','data_version':hashlib.sha256((R/'data/train.csv').read_bytes()).hexdigest(),'params_json':json.dumps(search.best_params_),'cv_rmse_mean':-search.best_score_,'cv_rmse_std':'','val_rmse':'','test_rmse':rmse,'test_mae':mae,'test_r2':r2,'notes':'Test evaluated after model selection'}]); log.to_csv(R/'experiments/experiment_log.csv',index=False)
print(f'ETA baseline_RMSE={baseline:.3f} model_RMSE={rmse:.3f} MAE={mae:.3f} R2={r2:.3f}')
