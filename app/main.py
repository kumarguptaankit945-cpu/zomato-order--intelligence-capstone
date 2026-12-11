from pathlib import Path
import json,time
from datetime import datetime,timezone
from contextlib import asynccontextmanager
import pandas as pd
import joblib
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from typing import Literal
from guardrails.input_guard import check_input
from guardrails.output_guard import sanitize
from scripts.partD_support_assistant import answer as support_answer
from mlops.monitoring import metrics
R=Path(__file__).resolve().parents[1]; state={}
@asynccontextmanager
async def lifespan(app):
    try:
        state['eta']=joblib.load(R/'models/eta_pipeline.joblib'); state['cancel']=joblib.load(R/'models/cancel_pipeline.joblib'); state['threshold']=json.loads((R/'models/cancel_threshold.json').read_text())['threshold']
    except Exception as exc: state['error']=f'Model load failed: {type(exc).__name__}'
    yield
app=FastAPI(title='Zomato Order Intelligence API',version='1.0.0',lifespan=lifespan)
class Order(BaseModel):
    customer_id:int=1; restaurant_id:int=1; order_ts:str='2026-04-01 19:00'; city:str='Bengaluru'
    items:int=Field(ge=1); order_value_inr:float=Field(gt=0); distance_km:float=Field(gt=0)
    prep_time_min:float=Field(gt=0); rider_load:int=Field(ge=0); weather:Literal['clear','rain','heavy_rain']
    payment_mode:Literal['upi','card','cod','wallet']; promo_used:int=Field(ge=0,le=1); is_value_outlier:int=Field(ge=0,le=1,default=0)
class Question(BaseModel): question:str=Field(min_length=1,max_length=4000)
def _row(o):
    d=o.model_dump(); d.update({'order_id':-1,'cancelled':0,'delivery_time_min':0,'refund_issued':0,'is_value_outlier':0})
    return pd.DataFrame([d])
def _log(endpoint,prediction,confidence,latency,flag=None,error=False):
    metrics.record(latency,endpoint,flag,error)
    rec={'timestamp':datetime.now(timezone.utc).isoformat(),'model_version':'1.0.0','endpoint':endpoint,'prediction':prediction,'confidence':float(confidence),'latency_ms':round(float(latency),3)}
    p=R/'logs/predictions.jsonl'; p.parent.mkdir(exist_ok=True); p.open('a').write(json.dumps(rec,separators=(',',':'))+'\n')
@app.get('/')
def root(): return {'message':'Zomato Order Intelligence API','version':'1.0.0'}
@app.get('/health')
def health(): return {'status':'ok' if 'error' not in state and 'eta' in state else 'models_not_loaded'}
@app.get('/info')
def info(): return {'models':['Ridge ETA','RandomForest cancellation risk','TF-IDF policy retrieval'],'version':'1.0.0','features':['items','order_value_inr','distance_km','prep_time_min','rider_load','weather','payment_mode','promo_used']}
@app.post('/predict/eta')
def eta(o:Order):
    start=time.perf_counter()
    if 'eta' not in state: raise HTTPException(503,state.get('error','Models not loaded'))
    val=float(state['eta'].predict(_row(o))[0]); latency=(time.perf_counter()-start)*1000
    _log('/predict/eta',{'eta_minutes':val},1.0,latency)
    return {'eta_minutes':val,'model_version':'1.0.0'}
@app.post('/predict/cancel-risk')
def cancel(o:Order):
    start=time.perf_counter()
    if 'cancel' not in state: raise HTTPException(503,state.get('error','Models not loaded'))
    p=float(state['cancel'].predict_proba(_row(o))[0,1]); t=float(state['threshold']); flag=bool(p>=t); latency=(time.perf_counter()-start)*1000
    _log('/predict/cancel-risk',{'cancel_probability':p,'flag':flag},max(p,1-p),latency,flag)
    return {'cancel_probability':p,'flag':flag,'threshold':t,'model_version':'1.0.0'}
@app.post('/support/ask')
def ask(q:Question):
    start=time.perf_counter(); guard=check_input(q.question)
    if guard['refused']:
        result={'answer':'I cannot help with that request.','refused':True,'sources':[],'guardrail':guard}
    else:
        result=support_answer(q.question); result['answer']=sanitize(result['answer'])
    latency=(time.perf_counter()-start)*1000; _log('/support/ask',{'refused':bool(result['refused'])},1.0,latency)
    return result
@app.get('/metrics')
def get_metrics(): return metrics.snapshot()
