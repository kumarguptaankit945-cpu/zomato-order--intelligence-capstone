# Part E — Serving, MLOps, monitoring and responsible AI

## API and packaging

`app/main.py` provides `GET /`, `GET /health`, `GET /info`, `GET /metrics`, `POST /predict/eta`, `POST /predict/cancel-risk` and `POST /support/ask`. Pydantic validates request bodies; models are loaded once through the FastAPI lifespan. Both prediction pipelines are loaded from `models/` and use the same persisted feature-building/preprocessing path as training.

API/offline equivalence was checked on five complete test rows with tolerance `1e-9`. The invalid `items=0` request returned 422, and an injection attempt was refused. See `docs/verification_log.md` for command output. Requirements are pinned; `.gitignore`, `.dockerignore` and Dockerfile are included. Docker was not available in the execution environment, so the image build and container health check remain unverified.

## Release gates

`mlops/pipeline_gates.py` implements data, model and output gates. The normal run passed. A deliberate failure set the `items` feature to a constant and exited with status 1, reporting `data: constant features: items`. The 5% minority-share floor is configurable because a naturally rare event may fall below a generic threshold without indicating broken data.

## Structured logging and monitoring

Each prediction writes a JSONL record with timestamp, model version, endpoint, prediction, confidence and latency. Raw request bodies, identifiers and personal data are not logged. The log file is gitignored; 20 sample lines are reproduced in `docs/verification_log.md`. The API monitoring module tracks prediction/error counters, the last-100 cancellation-flag share and a latency sample distribution. The 200-request test measured P50 46.377 ms, P95 76.780 ms and P99 111.951 ms. P99 is important because tail latency can affect a subset of customers even when average latency looks acceptable.

## Drift detection

`mlops/drift.py` computes two-sample KS statistics and quantile-bin PSI for six numeric inputs, plus four-category weather PSI. Unshifted test data has no feature with PSI above 0.2. In the shifted test copy, `distance_km` PSI is 5.9922 (significant drift); weather PSI is 0.2302 because heavy_rain is set to 25% of rows. See `reports/drift_test.csv` and `reports/drift_shifted.csv`. Retraining should be considered when a key feature has PSI above 0.2 or model performance/fairness degrades, after checking for data-pipeline errors and confirming the shift is persistent.

## Responsible AI

Per-city selection rate, TPR, FPR and precision are in `reports/partE_fairness.csv`. Demographic parity difference is 0.0113, equal-opportunity difference is 0.3024 and selection ratio is 0.8981. Positive counts by city are small, so these rates are noisy. A mitigation is city-level calibration/error monitoring and human review; city-specific thresholds may improve parity but can increase cost and make treatment less consistent.

The full generated-data privacy inventory is `reports/partE_privacy_inventory.csv`. Prediction logs intentionally avoid direct identifiers and quasi-identifiers. Pseudonymisation replaces an identifier with a token that can be re-linked using a separately protected key; anonymisation removes the ability to reasonably re-identify a person.

The three risk bands, probability ranges, actions and observed costs per 1,000 orders are in `reports/partE_oversight.csv`. The cut points are derived from the Part B cost-selected threshold and half that threshold.

## Remaining limitation

Docker verification remains outstanding. The model cards, decision records and risk register are in `docs/`; review and rewrite the analysis in your own words before submitting.
