"""PyTorch cancellation challenger, matching Part B Stage 3 tasks 17-21."""
from pathlib import Path
import json, copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, precision_score, recall_score, confusion_matrix
import joblib

R=Path(__file__).resolve().parents[1]
torch.manual_seed(42); np.random.seed(42)
device=torch.device('cpu')
tr=pd.read_csv(R/'data/train.csv'); te=pd.read_csv(R/'data/test.csv')
pipe=joblib.load(R/'models/cancel_pipeline.joblib')
# Reuse the exact preprocessing fitted by the Stage 2 pipeline.
X=tr.drop(columns=['cancelled','delivery_time_min','refund_issued']); y=tr.cancelled.to_numpy(dtype=np.float32)
Xt=te.drop(columns=['cancelled','delivery_time_min','refund_issued']); yt=te.cancelled.to_numpy(dtype=np.int64)
prep=pipe.named_steps['prep']; Xp=prep.transform(pipe.named_steps['features'].transform(X))
Xtp=prep.transform(pipe.named_steps['features'].transform(Xt))
if hasattr(Xp,'toarray'): Xp=Xp.toarray()
if hasattr(Xtp,'toarray'): Xtp=Xtp.toarray()
Xp=np.asarray(Xp,dtype=np.float32); Xtp=np.asarray(Xtp,dtype=np.float32)
X_train,X_val,y_train,y_val=train_test_split(Xp,y,test_size=.2,random_state=42,stratify=y)

class CancelMLP(nn.Module):
    def __init__(self,n_features):
        super().__init__()
        self.fc1=nn.Linear(n_features,64); self.bn1=nn.BatchNorm1d(64)
        self.fc2=nn.Linear(64,32); self.bn2=nn.BatchNorm1d(32)
        self.out=nn.Linear(32,1); self.relu=nn.ReLU()
        for layer in (self.fc1,self.fc2,self.out): nn.init.kaiming_normal_(layer.weight,nonlinearity='relu' if layer is not self.out else 'linear'); nn.init.zeros_(layer.bias)
    def forward(self,x):
        x=self.relu(self.bn1(self.fc1(x))); x=self.relu(self.bn2(self.fc2(x))); return self.out(x).squeeze(1)

model=CancelMLP(Xp.shape[1]).to(device)
linear_formula=(Xp.shape[1]*64+64)+(64*32+32)+(32*1+1)+(64+64)+(32+32)
parameter_count=sum(p.numel() for p in model.parameters())
assert linear_formula==parameter_count
pos_weight=torch.tensor([(y_train==0).sum()/max(1,(y_train==1).sum())],dtype=torch.float32)
loss_fn=nn.BCEWithLogitsLoss(pos_weight=pos_weight); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=3)
train_ds=TensorDataset(torch.tensor(X_train),torch.tensor(y_train))
loader=DataLoader(train_ds,batch_size=256,shuffle=True)
val_x=torch.tensor(X_val); val_y=y_val.astype(int)
best=-1; best_state=None; patience=0; history=[]
for epoch in range(1,61):
    model.train(); losses=[]
    for xb,yb in loader:
        opt.zero_grad(); logits=model(xb); loss=loss_fn(logits,yb); loss.backward(); opt.step(); losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad(): val_prob=torch.sigmoid(model(val_x)).cpu().numpy()
    val_ap=average_precision_score(val_y,val_prob); scheduler.step(val_ap); lr=opt.param_groups[0]['lr']
    history.append((epoch,float(np.mean(losses)),val_ap,lr))
    if val_ap>best+1e-5:
        best=val_ap; best_state=copy.deepcopy(model.state_dict()); patience=0
    else: patience+=1
    if patience>=8: break
model.load_state_dict(best_state)
model.eval()
with torch.no_grad(): val_logits=model(val_x).numpy().copy()
# Checkpoint save/reload and deterministic logits equality.
checkpoint=R/'models/cancel_mlp.pt'; torch.save(model.state_dict(),checkpoint)
reloaded=CancelMLP(Xp.shape[1]).to(device); reloaded.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)); reloaded.eval()
with torch.no_grad(): reload_logits=reloaded(val_x).numpy()
assert np.max(np.abs(val_logits-reload_logits))<1e-6
with torch.no_grad(): test_prob=torch.sigmoid(reloaded(torch.tensor(Xtp))).numpy()
threshold=float(json.load(open(R/'models/cancel_threshold.json'))['threshold'])
# Compare against Stage 2 model using exactly its cost-selected threshold.
stage2=pipe.predict_proba(Xt)[:,1]

def metrics(p):
    pred=(p>=threshold).astype(int); cm=confusion_matrix(yt,pred,labels=[0,1]); cost=1000*(120*cm[1,0]+15*cm[0,1])/len(yt)
    return average_precision_score(yt,p),precision_score(yt,pred,zero_division=0),recall_score(yt,pred,zero_division=0),cost,cm.tolist()
a=metrics(stage2); b=metrics(test_prob)
lines=['# Part B Stage 3 — PyTorch neural challenger','',f'Input features: {Xp.shape[1]}. Architecture: Linear({Xp.shape[1]},64) -> BatchNorm -> ReLU -> Linear(64,32) -> BatchNorm -> ReLU -> Linear(32,1). Kaiming initialisation; BCEWithLogitsLoss with positive-class weight; Adam; DataLoader batch size 256; ReduceLROnPlateau; early stopping patience 8; max 60 epochs.','',f'Parameter count by formula: {linear_formula}; parameter count from PyTorch: {parameter_count}; assertion passed.','',f'Best validation PR-AUC: {best:.5f}. Epochs run: {len(history)}. Checkpoint reload maximum logit difference: {np.max(np.abs(val_logits-reload_logits)):.3g}.','', '| Epoch | Train loss | Validation PR-AUC | Learning rate |','|---:|---:|---:|---:|']
for e,l,ap,lr in history: lines.append(f'| {e} | {l:.5f} | {ap:.5f} | {lr:.7g} |')
lines += ['',f'Cost threshold from Stage 2 training OOF predictions: {threshold:.3f}.','', '| Model | Test PR-AUC | Precision | Recall | Cost / 1,000 orders (INR) |','|---|---:|---:|---:|---:|',f'| Stage 2 model | {a[0]:.4f} | {a[1]:.4f} | {a[2]:.4f} | {a[3]:.2f} |',f'| PyTorch MLP | {b[0]:.4f} | {b[1]:.4f} | {b[2]:.4f} | {b[3]:.2f} |','',f'Stage 2 confusion matrix: `{a[4]}`; PyTorch confusion matrix: `{b[4]}`.','',('Recommendation: serve the Stage 2 model because it has the stronger measured test PR-AUC and/or lower operating cost, while its tree-based structure is easier to explain with feature attributions.' if (a[0]>=b[0] and a[3]<=b[3]) else 'Recommendation: compare the PR-AUC and operating cost above before deployment; retain Stage 2 as the default unless the challenger provides a clear cost and recall improvement. The neural model is less directly interpretable and requires additional monitoring.')]
(R/'reports/partB_neural_challenger.md').write_text('\n'.join(lines)+'\n')
print(f'neural_parameters={parameter_count} formula={linear_formula} epochs={len(history)} val_PR_AUC={best:.4f} reload_max_diff={np.max(np.abs(val_logits-reload_logits)):.2g}')
print(f'neural_test_PR_AUC={b[0]:.4f} precision={b[1]:.3f} recall={b[2]:.3f} cost_per_1000={b[3]:.2f}; stage2_PR_AUC={a[0]:.4f} cost_per_1000={a[3]:.2f}')
