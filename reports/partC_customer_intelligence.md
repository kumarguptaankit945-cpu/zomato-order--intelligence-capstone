# Part C — Customer segmentation, anomaly detection and restaurant recommendation

## 1. K-means selection

StandardScaler was fit on the four behavioural columns. K-means used `n_init=10` and `random_state=42`. Dunn index is the minimum inter-cluster distance divided by the maximum within-cluster distance, computed from Euclidean pairwise distances.

| K | Within-cluster sum of squares | Dunn index |
|---:|---:|---:|
| 2 | 3587.043 | 0.17405 |
| 3 | 900.643 | 0.33418 |
| 4 | 811.791 | 0.01084 |
| 5 | 741.751 | 0.01377 |
| 6 | 702.149 | 0.02817 |
| 7 | 667.213 | 0.02817 |

Chosen K: **3**. This is a compact three-segment solution; use the inertia elbow together with Dunn separation rather than treating either statistic as a standalone rule.

## 2. Segment profiles and PCA

| Segment | Business name | Size | Monthly orders | Avg value (INR) | Promo share | Late-night share | Action |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | Premium Explorers | 338 | 5.08 | 647.27 | 0.150 | 0.402 | Promote curated premium restaurant bundles. |
| 1 | Value Seekers | 842 | 3.06 | 280.62 | 0.101 | 0.054 | Offer targeted weekday coupons with minimum basket thresholds. |
| 2 | Frequent Loyalists | 620 | 9.01 | 421.31 | 0.451 | 0.097 | Reward repeat orders with a tiered loyalty benefit. |

PCA explained-variance ratios: 0.53411, 0.40457, 0.03370, 0.02762. Components needed for 95% variance: 3.

| Segment | PCA coordinate 1 | PCA coordinate 2 |
|---:|---:|---:|
| 0 | 1.43396 | 2.23046 |
| 1 | -1.51058 | 0.03981 |
| 2 | 1.26972 | -1.27002 |

PCA is a linear projection and may not preserve nonlinear relationships between customer behaviours. The two-dimensional view also discards variance, so cluster separation in the plot is not a complete measure of segment quality.

## 3. Anomaly detection

The combined cleaned order table has 11960 unique orders; `order_value_inr` skewness=10.457. Missing numeric inputs for Isolation Forest were imputed with combined medians.

| Method | Flagged | True positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score |z|>3 | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR 1.5x | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| Isolation Forest 0.010 | 120 | 118 | 0.9833 | 0.9833 | 0.9833 |
| Isolation Forest 0.020 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

### Isolation Forest contamination sensitivity

| Contamination | Flagged | True positives | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.010 | 120 | 118 | 0.9833 | 0.9833 | 0.9833 |
| 0.020 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Deploy **Z-score |z|>3** as the initial detector because it has the highest F1 in this run; confirm alert volume with operations before activation. A z-score can fail when a heavily skewed distribution or many extreme observations inflate the mean and standard deviation, masking anomalies; the measured skewness (10.457) and comparison table indicate whether that risk is material here.

## 4. Item-based collaborative filtering

Interaction matrix dimensions: 2996 users x 80 restaurants; observed ratings=19694; sparsity=91.7832%. Ratings were split 80/20 using seed 42. Training-user means and positive-similarity top-10 neighbours were used exactly as specified.

| Predictor | Test RMSE |
|---|---:|
| Global training mean | 1.17712 |
| Item-based cosine | 0.96936 |

Top five unrated recommendations after refitting on all ratings:

- User 1: 71 (2.469076), 58 (2.343936), 56 (2.288605), 46 (2.282392), 6 (2.278685)
- User 2: 42 (4.781524), 68 (4.723649), 10 (4.698831), 8 (4.680101), 59 (4.644614)
- User 3: 1 (4.000000), 11 (4.000000), 12 (4.000000), 13 (4.000000), 14 (4.000000)

The interaction matrix is sparse, so most user-restaurant pairs have no direct rating. Item-based similarity can borrow preference information from a user’s rated restaurants, but users with very few ratings fall back to their own mean and may receive tied scores.
