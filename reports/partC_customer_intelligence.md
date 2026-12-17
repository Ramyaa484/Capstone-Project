# Part C - Customer Intelligence

## Task 22 - Customer Segmentation

- Customer count: 1800
- Standardisation: StandardScaler
- K-Means initialisations: 10
- Random seed: 42
- Candidate K values: 2 to 7
- Dunn index formula verification: PASSED

### Clustering Features

- monthly_orders
- avg_order_value_inr
- promo_share
- late_night_share

### K-Means Evaluation

| K | WCSS | Dunn Index | WCSS Reduction (%) |
|---|---:|---:|---:|
| 2 | 3587.042519 | 0.174048 | N/A |
| 3 | 900.642647 | 0.334182 | 74.891777 |
| 4 | 811.790502 | 0.010842 | 9.865416 |
| 5 | 741.751326 | 0.013770 | 8.627740 |
| 6 | 702.148664 | 0.028165 | 5.339075 |
| 7 | 667.213076 | 0.028165 | 4.975526 |

### Cluster Selection

K = 3 is selected because WCSS decreases by 74.89% from K = 2 to K = 3, followed by much smaller reductions. K = 3 also achieves the highest Dunn index of 0.334182.

### Customer Segment Profiles

| Cluster | Segment | Size | Monthly orders | Average value INR | Promo share | Late-night share | Action |
|---|---|---:|---:|---:|---:|---:|---|
| 0 | Premium Late-Night Customers |338 |5.0760 | 647.2679 | 0.1501 | 0.4016 | Offer premium late-night meal bundles. |
| 1 | Occasional Budget Customers |842 |3.0630 | 280.6185 | 0.1008 | 0.0545 | Offer affordable meal combos to increase frquency. |
| 2 | Frequent Promotion Seekers |620 |9.0079 | 421.3138 | 0.4508 | 0.0974 | Introduce targeted loyalty rewards and coupons. |

### Principal Component Analysis

| Component | Explained variance | Cumulative variance |
|---|---:|---:|
| PC1 | 0.534105 |0.534105 |
| PC2 | 0.404573 |0.938679 |
| PC3 | 0.033699 |0.972378 |
| PC4 | 0.027622 |1.000000 |

Total explained variance: 1.0000000000

Components needed for 95% variance: 3

### Two-Dimensional PCA Centroids

| Cluster | PC1 | PC2 |
|---|---:|---:|
| 0 | 1.433960 |2.230463 |
| 1 | -1.510578 |0.039807 |
| 2 | 1.269723 |-1.270023 |

### PCA Limitations

PCA captures linear relationships and may missnonlinear customer behaviour patterns. The first two components retain only 93.87% of the variance, so a two-dimensional representation loses some behavioural information.

## Anomaly Detection

Combined cleaned orders: 11960

Ground-truth anomalies present: 120

Missing numeric features were median-imputedon the combined cleaned dataset.

Ground truth was used only for evaluation.

### Three-Method Comparison

| Method | Flagged | True_Positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Z-score | 120 | 120 | 1.000000 | 1.000000 | 1.000000 |
| IQR | 156 | 120 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest (0.01) | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |

### Isolation Forest Contamination Sensitivity

| Method | Flagged | True_Positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Isolation Forest (0.005) | 60 | 60 | 1.000000 | 0.500000 | 0.666667 |
| Isolation Forest (0.01) | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |
| Isolation Forest (0.02) | 240 | 120 | 0.500000 | 1.000000 | 0.666667 |

Training order-value skewness: 10.577801

IQR lower fence: -583.500000

IQR upper fence: 2052.500000

### Deployment Recommendation

I recommend deploying the Z-score rule initially because it achieved precision, recall and F1 of 1.0, detecting all 120 injected anomalies. Isolation Forest at contamination 0.01 is a useful secondary detector with F1 of 0.975. The training order-value skewness of 10.5778 indicates strong positive skew. Extreme values can inflate the mean and standard deviation, masking other anomalies. Although strong skew is present here, the injected anomalies remain detectable and no masking failures were observed. Production performance should be monitored because synthetic results may not generalise to real orders.

## Restaurant Recommendation

Ratings: 19694; users: 2996; restaurants: 80.
Matrix sparsity: 0.917832 (91.78%).

Training ratings: 15755; test ratings: 3939 (seed 42).

User means and item cosine similarities are fitted on training ratings only. Unrated centred entries are zero for cosine similarity. Predictions use up to 10 positively similar rated neighbours, with ties broken by smaller restaurant ID. The weighted centred ratings are divided by the sum of absolute similarities and added to the user mean. With no positive neighbour, use the user mean; with no training ratings, use the global training mean.

| Method | Test RMSE |
|---|---:|
| Global mean | 1.175105 |
| Item-based | 1.005450 |

Item-based RMSE is lower. Despite 91.78% sparsity, shared ratings provide useful preference signals that the global mean ignores; sparse overlap can still make individual predictions unreliable.

### Top-five recommendations after refitting on all ratings

| User | Rank | Restaurant ID | Predicted rating |
|---:|---:|---:|---:|
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4.000000 |
| 3 | 2 | 11 | 4.000000 |
| 3 | 3 | 12 | 4.000000 |
| 3 | 4 | 13 | 4.000000 |
| 3 | 5 | 14 | 4.000000 |
