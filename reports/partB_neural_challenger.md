# Part B Stage 3 — PyTorch neural challenger

Input features: 35. Architecture: Linear(35,64) -> BatchNorm -> ReLU -> Linear(64,32) -> BatchNorm -> ReLU -> Linear(32,1). Kaiming initialisation; BCEWithLogitsLoss with positive-class weight; Adam; DataLoader batch size 256; ReduceLROnPlateau; early stopping patience 8; max 60 epochs.

Parameter count by formula: 4609; parameter count from PyTorch: 4609; assertion passed.

Best validation PR-AUC: 0.19183. Epochs run: 29. Checkpoint reload maximum logit difference: 0.

| Epoch | Train loss | Validation PR-AUC | Learning rate |
|---:|---:|---:|---:|
| 1 | 1.29497 | 0.13731 | 0.001 |
| 2 | 1.16739 | 0.15577 | 0.001 |
| 3 | 1.10857 | 0.16606 | 0.001 |
| 4 | 1.07291 | 0.17129 | 0.001 |
| 5 | 1.04397 | 0.17464 | 0.001 |
| 6 | 1.01776 | 0.17833 | 0.001 |
| 7 | 1.00354 | 0.18201 | 0.001 |
| 8 | 0.98296 | 0.17763 | 0.001 |
| 9 | 0.96156 | 0.17845 | 0.001 |
| 10 | 0.94361 | 0.18556 | 0.001 |
| 11 | 0.93348 | 0.18433 | 0.001 |
| 12 | 0.91441 | 0.18664 | 0.001 |
| 13 | 0.90120 | 0.18361 | 0.001 |
| 14 | 0.88765 | 0.18522 | 0.001 |
| 15 | 0.86921 | 0.18437 | 0.001 |
| 16 | 0.85242 | 0.18854 | 0.001 |
| 17 | 0.84187 | 0.18480 | 0.001 |
| 18 | 0.82723 | 0.19074 | 0.001 |
| 19 | 0.81752 | 0.19116 | 0.001 |
| 20 | 0.81229 | 0.18212 | 0.001 |
| 21 | 0.78582 | 0.19183 | 0.001 |
| 22 | 0.77770 | 0.18299 | 0.001 |
| 23 | 0.76315 | 0.18193 | 0.001 |
| 24 | 0.74813 | 0.18258 | 0.001 |
| 25 | 0.72950 | 0.18657 | 0.0005 |
| 26 | 0.70730 | 0.18408 | 0.0005 |
| 27 | 0.69885 | 0.17926 | 0.0005 |
| 28 | 0.68729 | 0.18031 | 0.0005 |
| 29 | 0.68015 | 0.17707 | 0.00025 |

Cost threshold from Stage 2 training OOF predictions: 0.300.

| Model | Test PR-AUC | Precision | Recall | Cost / 1,000 orders (INR) |
|---|---:|---:|---:|---:|
| Stage 2 model | 0.1913 | 0.2143 | 0.4252 | 4903.85 |
| PyTorch MLP | 0.1981 | 0.0873 | 0.7717 | 7882.53 |

Stage 2 confusion matrix: `[[2067, 198], [73, 54]]`; PyTorch confusion matrix: `[[1240, 1025], [29, 98]]`.

Recommendation: compare the PR-AUC and operating cost above before deployment; retain Stage 2 as the default unless the challenger provides a clear cost and recall improvement. The neural model is less directly interpretable and requires additional monitoring.
