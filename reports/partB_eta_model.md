# Part B – Stage 1: Delivery Time Prediction (ETA)

## 1. Problem Framing

The business objective is to provide customers with reliable estimated delivery times.

- Target variable: `delivery_time_min`
- Problem type: Supervised regression
- Primary evaluation metric: Root Mean Squared Error (RMSE), measured in minutes
- Secondary metrics: Mean Absolute Error (MAE) and R-squared
- Baseline: Predict the training-set mean delivery time for every order.
- Success criterion: Reduce test RMSE by at least 30% compared with the baseline.

The baseline test RMSE was 14.7496 minutes.

## 2. Feature Engineering and Preprocessing

Feature engineering is implemented in `src/features.py` using the `build_features()` function.

The engineered features include:

- Restaurant metadata obtained by joining restaurant records.
- Order hour extracted from the order timestamp.
- Peak-hour indicator.
- Cyclical hour encoding using sine and cosine.
- Restaurant frequency encoding using training-order counts.
- Interaction between delivery distance and rainy weather.
- Distance bands representing short, medium, long and very long distances.

Restaurant frequency counts do not use the target variable. The final pipeline stores counts calculated from the full training dataset. Unknown restaurant IDs receive a frequency of zero.

Numerical features are imputed using the median and transformed using StandardScaler. Categorical features are imputed using the most frequent category and one-hot encoded.

Linear-family models use `drop="first"` to avoid perfect multicollinearity. Unknown categories are ignored.

### Leakage Register

| Excluded column | Reason |
|---|---|
| order_id | Unique identifier with no intended predictive meaning |
| customer_id | Raw customer identifier |
| restaurant_id | Replaced by frequency encoding and restaurant metadata |
| order_ts | Replaced by engineered temporal features |
| delivery_time_min | Prediction target |
| cancelled | Outcome information unavailable at prediction time |
| refund_issued | Post-order outcome that would introduce leakage |
| is_value_outlier | Audit flag excluded from the predictive feature set |

The model retains `prep_time_min` under the assumption that an estimated preparation time is available when the ETA is generated. Actual completed preparation time must not be used for an earlier prediction.

The model retains `rider_load` under the assumption that the current rider workload is available at prediction time.

These assumptions must be enforced during model serving.

### Design Matrix Verification

| Check | Result |
|---|---:|
| Transformed features | 32 |
| Columns including intercept | 33 |
| Matrix rank | 33 |

The design matrix has full column rank.

## 3. Validation Protocol

The original Part A training and test split was preserved.

| Dataset | Orders |
|---|---:|
| Full training dataset | 9,568 |
| Model fitting subset | 7,654 |
| ETA validation subset | 1,914 |
| Reserved test dataset | 2,392 |

An 80/20 split of the training dataset was used for model fitting and validation with random state 42.

Five-fold cross-validation was used for hyperparameter selection. Model selection was based on validation RMSE rather than test performance.

After selecting the final model, it was refitted on all 9,568 training orders. Test metrics were recorded for the selected model only in the experiment log.

## 4. Linear Regression and KNN

Linear regression achieved a validation RMSE of 4.7871 minutes.

### Largest Linear Regression Coefficients

| Feature | Coefficient |
|---|---:|
| Heavy rain | 14.2187 |
| Standardised distance | 11.7337 |
| Rain | 6.0821 |

Clear weather is the reference weather category.

Holding other transformed features constant, heavy rain and rain have positive coefficients relative to clear weather.

A one-standard-deviation increase in the standardised distance feature corresponds to an increase of 11.7337 minutes in the linear component of the prediction. The distance interaction and distance-band features also contribute to the overall prediction.

### KNN Cross-Validation

| k | Mean CV RMSE |
|---:|---:|
| 3 | 7.810639 |
| 5 | 7.403046 |
| 7 | 7.256083 |
| 9 | 7.206897 |
| 11 | 7.160816 |
| 13 | 7.145275 |
| 15 | 7.159881 |
| 17 | 7.160869 |
| 19 | 7.165962 |
| 21 | 7.197731 |
| 23 | 7.208473 |
| 25 | 7.226400 |
| 27 | 7.248230 |
| 29 | 7.270379 |
| 31 | 7.300260 |

The optimal number of neighbours was 13. Smaller values can produce higher variance, while larger values may excessively smooth local patterns.

## 5. Regularisation

Ridge, Lasso and ElasticNet were evaluated using eight logarithmically spaced alpha values from 0.0001 to 1000.

ElasticNet additionally evaluated L1 ratios of 0.2, 0.5 and 0.8.

| Model | Best alpha | L1 ratio | CV RMSE | Validation RMSE |
|---|---:|---:|---:|---:|
| Ridge | 1.0 | — | 4.807923 | 4.786716 |
| Lasso | 0.01 | — | 4.802800 | 4.782590 |
| ElasticNet | 0.001 | 0.8 | 4.807096 | 4.786008 |

Lasso achieved the lowest validation RMSE.

### Regularisation Grid Results

| Alpha | Ridge CV RMSE | Lasso CV RMSE |
|---:|---:|---:|
| 0.0001 | 4.808013 | 4.807909 |
| 0.001 | 4.808013 | 4.807011 |
| 0.01 | 4.808012 | 4.802800 |
| 0.1 | 4.808001 | 4.853522 |
| 1 | 4.807923 | 6.004770 |
| 10 | 4.809361 | 13.501908 |
| 100 | 4.909228 | 14.619195 |
| 1000 | 5.616782 | 14.619195 |

| Alpha | ElasticNet L1=0.2 | L1=0.5 | L1=0.8 |
|---:|---:|---:|---:|
| 0.0001 | 4.807942 | 4.807928 | 4.807916 |
| 0.001 | 4.807925 | 4.807448 | 4.807096 |
| 0.01 | 4.843185 | 4.823277 | 4.807705 |
| 0.1 | 5.310662 | 5.187033 | 5.018431 |
| 1 | 7.727367 | 7.179366 | 6.484549 |
| 10 | 13.328747 | 13.681856 | 13.732315 |
| 100 | 14.619195 | 14.619195 | 14.619195 |
| 1000 | 14.619195 | 14.619195 | 14.619195 |

Large regularisation strengths increased prediction error, indicating underfitting.

### Lasso Feature Selection

The final Lasso model set nine coefficients exactly to zero:

- `numeric__items`
- `numeric__price_tier`
- `numeric__hour_sin`
- `numeric__hour_cos`
- `categorical__city_Mumbai`
- `categorical__payment_mode_cod`
- `categorical__payment_mode_wallet`
- `categorical__cuisine_Pizza`
- `categorical__distance_band_short`

Lasso uses an L1 penalty, which can shrink coefficients exactly to zero. Ridge uses an L2 penalty, which generally shrinks coefficients without setting them exactly to zero.

A zeroed dummy coefficient indicates no additional contribution relative to its reference category, conditional on the remaining features. It does not establish that the original variable is universally irrelevant.

## 6. Tree-Based Models

### Random Forest

Randomised hyperparameter search evaluated 20 configurations using five-fold cross-validation, resulting in 100 candidate-fold fits.

Best configuration:

| Parameter | Value |
|---|---:|
| n_estimators | 100 |
| max_depth | 12 |
| min_samples_split | 5 |
| min_samples_leaf | 2 |
| max_features | 0.8 |

| Metric | Initial model | Tuned model |
|---|---:|---:|
| Training RMSE | 3.7332 | 3.1319 |
| Validation RMSE | 5.2486 | 5.2088 |
| OOB R-squared | 0.8674 | 0.8686 |
| Validation R-squared | 0.8654 | 0.8675 |

The tuned model achieved a cross-validation RMSE of 5.3324.

The similarity between OOB and validation R-squared indicates consistent performance estimates. However, the difference between training and validation RMSE suggests some overfitting.

### Impurity-Based Feature Importance

| Feature | Importance |
|---|---:|
| Distance | 0.550213 |
| Preparation time | 0.136493 |
| Short distance band | 0.060855 |
| Distance-rain interaction | 0.053292 |
| Average preparation time | 0.028759 |

### Permutation-Based Feature Importance

| Feature | Mean importance | Standard deviation |
|---|---:|---:|
| Distance | 8.828879 | 0.111164 |
| Preparation time | 2.902795 | 0.099692 |
| Distance-rain interaction | 1.096399 | 0.040887 |
| Rider load | 0.725586 | 0.039893 |
| Peak hour | 0.617543 | 0.035788 |

Impurity importance measures improvements in tree splits, whereas permutation importance measures performance deterioration after shuffling a feature. Correlated features and the number of possible split points can cause the rankings to differ.

### XGBoost

XGBoost was trained using early stopping on the ETA validation subset.

| Metric | Result |
|---|---:|
| Best iteration | 178 |
| Best number of trees | 179 |
| Training RMSE | 4.4720 |
| Validation RMSE | 4.9142 |
| Validation R-squared | 0.8820 |

Early stopping limits unnecessary boosting iterations and helps control overfitting.

## 7. Model Comparison and Selection

| Model | Validation RMSE |
|---|---:|
| Lasso | 4.7826 |
| ElasticNet | 4.7860 |
| Ridge | 4.7867 |
| Linear regression | 4.7871 |
| XGBoost | 4.9142 |
| Random Forest | 5.2088 |
| KNN | 6.9039 |

Lasso with alpha 0.01 was selected because it achieved the lowest validation RMSE. Its sparse coefficients and small artifact size also support efficient deployment.

The performance differences among the leading linear models are small, so the results do not establish that Lasso is substantially superior in every possible dataset.

## 8. Final Test Evaluation

| Metric | Result |
|---|---:|
| Test orders | 2,392 |
| Baseline RMSE | 14.7496 minutes |
| Final RMSE | 4.9162 minutes |
| MAE | 3.5292 minutes |
| R-squared | 0.8889 |
| RMSE improvement | 66.6693% |
| Required improvement | 30% |

The final model exceeded the required improvement criterion.

The average absolute prediction error is approximately 3.53 minutes. RMSE is approximately 4.92 minutes and places greater emphasis on large prediction errors.

The model explains approximately 88.89% of the observed variance in delivery times on the test dataset.

## 9. Residual and Segment Analysis

Residuals are calculated as actual delivery time minus predicted delivery time.

| Metric | Result |
|---|---:|
| Residual mean | -0.0432 minutes |
| Residual standard deviation | 4.9170 minutes |

The residual mean is close to zero, indicating little overall average prediction bias.

### Performance by City

| City | Orders | RMSE | Residual SD |
|---|---:|---:|---:|
| Bengaluru | 518 | 4.6166 | 4.6207 |
| Delhi | 450 | 4.7424 | 4.7467 |
| Hyderabad | 426 | 4.9195 | 4.9252 |
| Mumbai | 525 | 4.8184 | 4.8230 |
| Pune | 473 | 5.4698 | 5.4636 |

Bengaluru achieved the lowest RMSE, while Pune had the highest city-level RMSE.

### Performance by Distance Band

The diagnostic analysis uses three distance bands. The long and very-long engineered feature bands are combined for reporting.

| Distance band | Orders | RMSE | Residual SD |
|---|---:|---:|---:|
| Short: up to 3 km | 950 | 3.5884 | 3.5869 |
| Medium: above 3 to 6 km | 866 | 4.1516 | 4.1538 |
| Long: above 6 km | 485 | 5.2418 | 5.2472 |
| Distance missing | 91 | 13.7983 | 13.8390 |
| Total | 2,392 | — | — |

The residual spread increases across the three distance bands, suggesting greater uncertainty for longer deliveries.

Orders with missing distance have substantially higher prediction errors and represent the least reliable segment.

Customers could be shown wider ETA ranges for longer deliveries and orders with missing distance. Such ranges should be calibrated and validated before deployment.

## 10. Experiment Tracking

Experiments are recorded in `experiments/experiment_log.csv`.

| Verification | Result |
|---|---|
| Total experiment records | 77 |
| Minimum required records | 12 |
| FINAL records | 1 |
| Training data hashes match | True |
| Non-final test metrics empty | True |

The experiment log records model configurations, cross-validation results, validation performance where evaluated, dataset version and final test metrics.

Training dataset SHA-256:

`6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`

## 11. Saved Model Artifact

- Artifact: `models/eta_pipeline.joblib`
- Final model: Lasso
- Alpha: 0.01
- Maximum iterations: 20000
- Model size: 0.0076 MB
- Maximum permitted size: 25 MB
- Save and reload verification: PASSED

Model SHA-256:

`cff4e0ee173c18bbc02932e72714b481d321cc845cf770f6a9594e8cbfc8d937`

The saved pipeline includes feature engineering, preprocessing and the trained regression model.

Joblib artifacts must never be loaded from untrusted sources because deserialisation can execute arbitrary code.

## 12. Limitations and Business Recommendations

The model was trained and evaluated using synthetic data, so its performance may not generalise to real-world delivery operations.

Prediction reliability decreases for longer deliveries and is particularly poor when distance information is missing.

The availability of preparation-time estimates and current rider workload must be verified before deployment.

Future improvements should include better distance-data collection, calibrated prediction intervals, monitoring of segment-level errors and validation using real operational data.

## 13. Reproducibility

Run the following commands from the repository root in PowerShell:

```powershell
$env:PYTHONPATH = "."
python scripts/partB_eta_model.py
python scripts/partB_eta_diagnostics.py
```

The training script generates the model artifact and experiment log. The diagnostic script evaluates the saved model and reports residual statistics, segment performance, zero coefficients and the model hash.

## 14. Conclusion

The selected Lasso model achieved a test RMSE of 4.9162 minutes, representing a 66.6693% improvement over the baseline.

The model satisfies the measured RMSE improvement and artifact-size requirements. Its low prediction error, compact artifact and interpretable coefficients make it a suitable candidate for the subsequent serving stage, subject to the documented limitations.