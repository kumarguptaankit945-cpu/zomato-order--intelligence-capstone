# Model card — Cancellation risk

- Intended use: prioritise proactive confirmation for orders at risk of cancellation.
- Training data: synthetic order records; cancellation is the positive class.
- Costs: false negative INR 120; false positive INR 15. Threshold selected on training out-of-fold predictions; observed test PR-AUC 0.1913 and cost approximately INR 4,903.85 per 1,000 orders in the recorded run.
- Limitations: synthetic patterns, rare positives, changing customer behaviour, proxy effects across cities.
- Ethical considerations: do not automatically deny service; use human review for high-impact actions and monitor city-level error rates.
