# Part B Stage 1 — ETA regression

Target: delivery_time_min; regression; RMSE in minutes. Training-mean baseline test RMSE: **12.769**. Required final RMSE: at most **8.938** (30% improvement). Chosen Ridge alpha=10. Test RMSE=4.503; MAE=3.333; R²=0.8756. Meets target: **True**.

Features exclude identifiers, timestamp raw text, city, target, cancellation label and post-outcome refund_issued. Prep time and rider load are retained as operational inputs available after restaurant acceptance/dispatch; verify whether the ETA is shown at that stage. Restaurant frequency counts are training-only.

Model SHA-256: `913082537a1ae12ea57af65570ed3d793c595cfd0d86e4164dec6665168862be`; size=3550 bytes. Never load joblib from an untrusted source.
