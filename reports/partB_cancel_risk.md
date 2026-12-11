# Part B Stage 2 — Cancellation risk

Positive class: cancelled=1. Train counts: {0: 9062, 1: 506}; test counts: {0: 2265, 1: 127}. Never-cancel accuracy=0.9469; no-skill PR-AUC=0.0531. Accuracy hides minority failures; PR-AUC focuses on positive-class retrieval and is more informative for rare cancellations.

Leakage: `refund_issued` occurs after outcome; `delivery_time_min` is not available at order time. Both excluded.

OOF cost-optimal threshold=0.300; expected OOF cost/order=5.241 INR. Test confusion matrix [[TN,FP],[FN,TP]]:

`[[2067, 198], [73, 54]]`

Test PR-AUC=0.1913; precision=0.2143; recall=0.4252; F1=0.2850; test cost per 1,000 orders=4903.85 INR.
