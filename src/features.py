import numpy as np, pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def build_features(df,freq_counts):
 x=df.copy(); x['order_ts']=pd.to_datetime(x.order_ts); x['hour']=x.order_ts.dt.hour; x['peak_hour']=x.hour.between(19,21).astype(int)
 x['hour_sin']=np.sin(2*np.pi*x.hour/24); x['hour_cos']=np.cos(2*np.pi*x.hour/24)
 x['restaurant_order_frequency']=x.restaurant_id.map(freq_counts).fillna(0)
 x['rain_flag']=x.weather.isin(['rain','heavy_rain']).astype(int); x['distance_rain_interaction']=x.distance_km*x.rain_flag
 x['distance_band']=pd.cut(x.distance_km,[-np.inf,3,8,np.inf],labels=['short','medium','long']).astype(str)
 rest=pd.read_csv(ROOT/'data/restaurants.csv'); x=x.merge(rest,on='restaurant_id',how='left',suffixes=('','_restaurant'))
 return x
