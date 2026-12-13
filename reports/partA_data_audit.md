# Part A — Data cleaning and audit

## Cleaning and missing-value log

| Stage | Rows | Missing cells across distance_km, prep_time_min, rider_load, weather |
|---|---:|---:|
| After cleaning step 1: exact duplicates | 12000 | 1200 |
| After cleaning step 2: standardised strings | 12000 | 1440 |
| After cleaning step 3: corrected data types | 12000 | 1440 |
| After cleaning step 4: removed impossible values | 11960 | 1437 |
| After training-set IQR outlier flagging (train) | 9568 | 1148 |
| After training-set IQR outlier flagging (test) | 2392 | 289 |
| After train-only imputation (train) | 9568 | 0 |
| After train-only imputation (test) | 2392 | 0 |

## Train-only statistics

- IQR fences for `order_value_inr`: lower = -589.000, upper = 2059.000.
- Outliers flagged: train = 124; test = 30. Rows were retained.
- Numeric medians learned from training only: `{'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0}`.
- Weather mode learned from training only: `clear`.
- Imputation was applied to train and test using training-set statistics only.

## Assertions

- Cleaned rows: **11,960**.
- Training rows: **9,568**; test rows: **2,392**.
- Duplicate, city, item-count, distance, timestamp-window and numeric-value assertions passed.
- No exploratory statistics or imputation values were computed from the test set.
