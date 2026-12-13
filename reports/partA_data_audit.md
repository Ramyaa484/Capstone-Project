# Part A — Data cleaning and audit

## Cleaning and missing-value log

| Stage | Rows | Missing cells across distance_km, prep_time_min, rider_load, weather |
|---|---:|---:|
| Raw dataset before cleaning | 12400 | 1245 |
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


## Statistical Analysis

```text
Dataset merging successful
Merged rows: 9568

City and weather summary:
                      mean_delivery_time  order_count  cancellation_rate
city      weather                                                       
Bengaluru clear                51.683033         1332           0.059309
          heavy_rain           65.616429          140           0.164286
          rain                 57.987857          420           0.052381
Delhi     clear                51.387730         1304           0.052147
          heavy_rain           64.714094          149           0.134228
          rain                 57.213203          409           0.046455
Hyderabad clear                51.418014         1249           0.056845
          heavy_rain           65.838655          119           0.117647
          rain                 56.650411          365           0.063014
Mumbai    clear                51.495473         1502           0.073236
          heavy_rain           64.611290          186           0.134409
          rain                 58.149884          431           0.074246
Pune      clear                51.621429         1372           0.051020
          heavy_rain           67.693827          162           0.160494
          rain                 57.215187          428           0.056075

Percentage of deliveries above 60 minutes:
city
Bengaluru    30.285412
Delhi        30.719656
Hyderabad    29.197923
Mumbai       30.108542
Pune         30.020387
Name: delivery_time_min, dtype: float64

NumPy mean delivery matrix:
[[51.68303303 65.61642857 57.98785714]
 [51.38773006 64.71409396 57.21320293]
 [51.41801441 65.83865546 56.65041096]
 [51.4954727  64.61129032 58.14988399]
 [51.62142857 67.69382716 57.21518692]]

Maximum absolute differences:
Late delivery percentage: 0.0
Mean delivery time: 1.0658141036401503e-13
Pandas and NumPy verification PASSED

--- Exploratory Data Analysis ---

Skewness comparison:
          Feature  Original skewness  Log transformed skewness
delivery_time_min           0.717260                 -0.073006
  order_value_inr          10.577801                  0.674052

Top three correlated features:
distance_km      0.782005
prep_time_min    0.370282
rider_load       0.191450
Name: delivery_time_min, dtype: float64

Exploratory analysis completed successfully

--- Data Quality Assessment ---

Data quality table (raw dataset):
   Dimension                                  Defect  Affected rows                      Cleaning step
    Accuracy            Impossible items or distance             40   Step 4: Remove impossible values
Completeness            Missing values or literal NA           1432   Step 2 and train-only imputation
 Consistency Inconsistent city, date or price format           4574 Steps 2 and 3: Standardise formats
  Timeliness      Invalid or out-of-range timestamps              0    Step 3 and timestamp validation

Data quality assessment completed successfully

--- Hypothesis Testing ---

Test 1: Weather and delivery time
Shapiro-Wilk normality tests
Clear: W=0.965823 p=2.17467e-09
Rain: W=0.982344, p=9.23174e-06
Selected test: Mann-Whitney U
H0: Delivery time distributions are equal
H1: Delivery time distributions differ
Test statistic: 5216525.000000
P-value: 3.26992e-65
Significance level: 0.05
Clear mean: 51.52 minutes
Rain mean: 57.47 minutes
Decision: Reject H0
Business: Investigate weather-specific ETA adjustments.
Type I error: Conclude a weather difference exists when it does not.
Type II error: Miss a real weather difference.

Test 2: Delivery time across cities
Selected test: Kruskal-Wallis
H0: City delivery time distributions are equal
H1: At least one city distribution differs
Test statistic: 2.993592
P-value: 0.558898
Significance level: 0.05
Decision: Fail to reject H0
Business: No sufficient evidence of city differences.

Test 3: Payment mode and cancellation
H0: Payment mode and cancellation are independent
H1: Payment mode and cancellation are associated

Observed frequencies:
cancelled        0    1
payment_mode           
card          1841   96
cod           1574  247
upi           4653  245
wallet         874   38

Expected frequencies:
cancelled           0       1
payment_mode                 
card          1810.27  126.73
cod           1701.86  119.14
upi           4577.54  320.46
wallet         852.33   59.67
Chi-square statistic: 182.224912
Degrees of freedom: 3
P-value: 2.91723e-39
Significance level: 0.05
Minimum expected count: 59.67
Decision: Reject H0
Business: Investigate payment-related cancellation patterns.
Association does not imply causation.

Test 4: 95% confidence interval
Sample size: 9568
Mean delivery time: 53.9166
Standard deviation: 14.5575
Standard error: 0.1488
95% confidence interval: (53.6249, 54.2083) minutes
Interpretation: In repeated sampling, approximately 95%
of intervals constructed this way would contain the true mean,
assuming the sampling conditions are satisfied.

Hypothesis testing completed successfully

--- City Normality Verification ---
     City  Shapiro W      P-value         Decision
Bengaluru   0.967306 4.114129e-09 Reject normality
    Delhi   0.972356 4.151173e-08 Reject normality
Hyderabad   0.982734 1.173830e-05 Reject normality
   Mumbai   0.975618 2.111929e-07 Reject normality
     Pune   0.960063 2.122224e-10 Reject normality

City normality verification completed successfully

```
