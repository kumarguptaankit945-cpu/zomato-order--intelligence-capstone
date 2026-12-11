# Part E — Responsible AI results

Cancellation threshold from Part B: 0.300.

## Fairness by city

| City | N | Positives | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 481 | 28 | 0.0998 | 0.4643 | 0.0773 | 0.2708 |
| Delhi | 457 | 21 | 0.1050 | 0.3810 | 0.0917 | 0.1667 |
| Hyderabad | 432 | 16 | 0.1088 | 0.6250 | 0.0889 | 0.2128 |
| Mumbai | 518 | 31 | 0.1023 | 0.3226 | 0.0883 | 0.1887 |
| Pune | 504 | 31 | 0.1111 | 0.4194 | 0.0909 | 0.2321 |

Demographic parity difference (max-min selection rate): 0.0113. Equal-opportunity difference (max-min TPR): 0.3024. Selection ratio (minimum/maximum selection rate): 0.8981; below 0.80 is flagged. City-level positive counts are small, so rates have substantial sampling uncertainty. A possible mitigation is to audit calibration and error rates by city and add city-specific monitoring; changing thresholds by city may improve parity but can increase operational cost and complicate consistent treatment.

## Privacy inventory

Complete column/key inventory: `partE_privacy_inventory.csv` (38 entries). Prediction logs should store no direct or quasi-identifiers. Pseudonymisation replaces an identifier with a stable token that can be re-linked using a separately protected key; anonymisation removes the ability to reasonably re-identify a person.

## Human oversight

| Risk band | Probability range | Orders / 1,000 | Action | Observed FP cost / 1,000 (INR) | Observed FN cost / 1,000 (INR) |
|---|---|---:|---|---:|---:|
| Low risk | [0.000, 0.150) | 620.0 | No action | 9117.89 | 4916.39 |
| Medium risk | [0.150, 0.300) | 274.7 | Proactive confirmation message | 3844.06 | 0.00 |
| High risk | [0.300, 1.000) | 105.4 | Human support agent | 1241.64 | 0.00 |

The low/medium/high boundaries are derived from the cost-selected threshold: half the threshold and the threshold itself. Counts and costs are empirical estimates on the held-out test sample, scaled to 1,000 orders.
