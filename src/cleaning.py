import pandas as pd
NUMERIC_IMPUTE=['distance_km','prep_time_min','rider_load']
def missing_count(df): return int(df[['distance_km','prep_time_min','rider_load','weather']].isna().sum().sum())
def clean_orders(df):
 log=[]
 def record(step,x): log.append({'step':step,'rows':len(x),'missing_cells':missing_count(x)})
 x=df.drop_duplicates().copy(); record('1 remove exact duplicates',x)
 for c in x.select_dtypes(include='object'): x[c]=x[c].astype(str).str.strip()
 x['city']=x.city.str.title().replace({'Bangalore':'Bengaluru'}); x['weather']=x.weather.replace('NA',pd.NA); record('2 standardise strings',x)
 x['order_value_inr']=x.order_value_inr.astype(str).str.replace(r'[^0-9.]','',regex=True).replace('',pd.NA).astype(float)
 a=x.order_ts.astype(str); year=a.str.match(r'^\d{4}-'); x.loc[year,'order_ts']=pd.to_datetime(a[year],format='%Y-%m-%d %H:%M'); x.loc[~year,'order_ts']=pd.to_datetime(a[~year],format='%d/%m/%Y %H:%M'); record('3 correct types',x)
 x=x[(x['items']>=1)&(x.distance_km.isna()|(x.distance_km>0))].copy(); record('4 remove impossible values',x)
 return x,log
def flag_outliers(train,test):
 q1,q3=train.order_value_inr.quantile([.25,.75]); iqr=q3-q1; lo,hi=q1-1.5*iqr,q3+1.5*iqr
 for d in (train,test): d['is_value_outlier']=((d.order_value_inr<lo)|(d.order_value_inr>hi)).astype(int)
 return train,test
def impute_train_test(train,test):
 tr=train.copy(); te=test.copy()
 for c in tr.select_dtypes(include='number').columns:
  if tr[c].isna().any():
   v=tr[c].median(); tr[c]=tr[c].fillna(v); te[c]=te[c].fillna(v)
 mode=tr.weather.mode().iloc[0]; tr['weather']=tr.weather.fillna(mode); te['weather']=te.weather.fillna(mode)
 assert not tr.isna().any().any() and not te.isna().any().any()
 return tr,te
