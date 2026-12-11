"""In-process operational metrics for prediction requests."""
from collections import deque
from threading import Lock
class Metrics:
    def __init__(self):
        self.total_predictions=0; self.total_errors=0; self.cancel_flags=deque(maxlen=100); self.latencies=deque(maxlen=1000); self.lock=Lock()
    def record(self,latency_ms,endpoint,flag=None,error=False):
        with self.lock:
            self.total_predictions+=1
            self.total_errors+=int(error)
            self.latencies.append(float(latency_ms))
            if endpoint=='/predict/cancel-risk' and flag is not None:self.cancel_flags.append(int(bool(flag)))
    def snapshot(self):
        with self.lock:
            return {'total_predictions':self.total_predictions,'total_errors':self.total_errors,'last_100_cancel_flag_share':sum(self.cancel_flags)/len(self.cancel_flags) if self.cancel_flags else 0.0,'latency_ms':list(self.latencies)}
metrics=Metrics()
