# Model card — ETA

- Intended use: estimated delivery duration for operational planning and customer communication.
- Training data: synthetic order records generated with seed 2026; split seed 42.
- Target: `delivery_time_min`; observed test RMSE 4.503 minutes, MAE 3.333 minutes, R² 0.876 (see `reports/partB_eta_model.md`; rerun to reproduce).
- Limitations: synthetic data, limited cities/weather, no live traffic or rider GPS, potential subgroup error differences.
- Ethical considerations: do not use ETA as a measure of rider performance; monitor city and distance error gaps.
