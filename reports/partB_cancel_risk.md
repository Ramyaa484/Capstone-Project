# Part B – Stage 2: Cancellation Risk Prediction

## Objective

Develop a leakage-safe binary classification model to predict order cancellation and minimize business costs through probability threshold tuning.

Random seed: 42.

## Task 9 – Class Imbalance

| Dataset | Non-cancelled | Cancelled | Total |
|---|---:|---:|---:|
| Training | 8942 | 626 | 9568 |
| Test | 2235 | 157 | 2392 |

- Training cancellation rate: 6.5426%
- Test cancellation rate: 6.5635%
- Class imbalance ratio: 14.2843:1
- Dummy classifier accuracy: 93.4365%
- No-skill PR-AUC: 0.065635

Accuracy alone is misleading because a classifier predicting every order as non-cancelled achieves high accuracy while failing to identify cancellations. PR-AUC is therefore used as the primary model selection metric.

## Task 10 – Leakage Audit

The intentionally leaky logistic regression achieved a test ROC-AUC of 0.997811.

Outcome-dependent information, including delivery time and refund status, must not be used for cancellation prediction.

The leaky model was used for demonstration only and was excluded from final model selection.

Preparation time and rider workload are retained under the assumption that estimated preparation time and current rider workload are available at prediction time.

## Task 11 – Logistic Regression

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Default Logistic Regression | 0.650000 | 0.082803 | 0.146893 | 0.333148 | 0.804605 |
| Balanced Logistic Regression | 0.163585 | 0.732484 | 0.267442 | 0.329187 | 0.806917 |

### Default Logistic Regression Confusion Matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 2228 | 7 |
| Positive | 144 | 13 |

### Balanced Logistic Regression Confusion Matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 1647 | 588 |
| Positive | 42 | 115 |

Manual precision, recall and F1 calculations matched the library results.

Class weighting improved recall but reduced precision by increasing false positives.

## Task 12 – Resampling Inside Validation

Five-fold stratified cross-validation was performed using the training dataset.

| Model | Precision | Recall | F1 | Mean PR-AUC | PR-AUC SD | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Default Logistic Regression | 0.505641 | 0.052686 | 0.094904 | 0.264956 | 0.035175 | 0.779090 |
| SMOTE Logistic Regression | 0.155965 | 0.691759 | 0.254480 | 0.253101 | 0.030150 | 0.774705 |
| Balanced Logistic Regression | 0.152703 | 0.678959 | 0.249239 | 0.252614 | 0.029200 | 0.776276 |
| Balanced Random Forest | 0.392362 | 0.089511 | 0.143524 | 0.222244 | 0.029480 | 0.753766 |
| Weighted XGBoost | 0.221401 | 0.177359 | 0.196395 | 0.166645 | 0.008726 | 0.702670 |

SMOTE was applied inside training folds only.

Default Logistic Regression achieved the highest mean cross-validation PR-AUC.

The difference between the two leading models was 0.011855, which is smaller than the winning model's fold standard deviation of 0.035175. This indicates a near-tie rather than conclusive superiority.

Default Logistic Regression was selected using the highest mean cross-validation PR-AUC. Test results were not used for this selection.

## Task 13 – Decision Tree and Pruning

| Metric | Unpruned Tree | Pruned Tree |
|---|---:|---:|
| Training PR-AUC | 1.000000 | 0.215655 |
| Test PR-AUC | 0.077915 | 0.222755 |
| Train-test gap | 0.922085 | -0.007100 |
| Depth | 22 | 4 |
| Leaves | 743 | 15 |

The unpruned decision tree showed severe overfitting. Restricting tree depth to four improved test PR-AUC and substantially reduced the train-test gap.

Signed train-test gap reduction: 0.929185.

### Root Gini Verification

Gini impurity is calculated as:

Gini = 1 - (p0² + p1²)

- Manual root Gini: 0.12229160957371832
- Library root Gini: 0.12229160957371843

The values agree within floating-point precision.

The pruned tree uses distance, rider workload, payment mode, order value and weather in its decision rules. Numeric split thresholds are in transformed feature space and must not be interpreted directly as original measurement units.

## Task 14 – Business Cost Threshold Tuning

Business cost assumptions:

- False negative: INR 120
- False positive: INR 15

Cost per 1000 orders:

Cost = (120 × FN + 15 × FP) / N × 1000

A total of 9568 out-of-fold training probabilities were generated and 91 candidate thresholds were evaluated.

| Threshold | OOF Cost per 1000 Orders (INR) |
|---|---:|
| 0.13 | 5675.17 |
| 0.10 | 5689.28 |
| 0.12 | 5708.09 |
| 0.09 | 5711.22 |
| 0.11 | 5756.69 |
| 0.14 | 5788.04 |
| 0.08 | 5819.40 |
| 0.15 | 5882.11 |
| 0.16 | 5947.95 |
| 0.17 | 6005.96 |

Selected threshold: 0.13.

### Test Set Comparison

| Metric | Default Threshold | Tuned Threshold |
|---|---:|---:|
| Threshold | 0.50 | 0.13 |
| True negatives | 2228 | 2000 |
| False positives | 7 | 235 |
| False negatives | 144 | 76 |
| True positives | 13 | 81 |
| Precision | 0.650000 | 0.256329 |
| Recall | 0.082803 | 0.515924 |
| Cost per 1000 orders (INR) | 7267.98 | 5286.37 |

- Cost savings per 1000 orders: INR 1981.61
- Percentage cost reduction: 27.26%

The tuned threshold reduces missed cancellations from 144 to 76. Although false positives increase, the overall estimated business cost decreases.

Threshold selection was performed exclusively using training out-of-fold predictions.

## Task 15 – SHAP Explainability

Weighted XGBoost was used as a separate explanation model.

SHAP matrix shape: (2392, 37).

SHAP base value: -0.021857496351003647.

### Global Feature Importance

| Rank | Feature | Mean Absolute SHAP |
|---:|---|---:|
| 1 | distance_km | 0.783518 |
| 2 | order_value_inr | 0.712015 |
| 3 | rider_load | 0.654865 |
| 4 | payment_mode_cod | 0.475516 |
| 5 | prep_time_min | 0.425278 |

### Local Explanations

| Risk Group | Order ID | Actual | XGBoost Probability |
|---|---:|---:|---:|
| Highest | 101619 | 1 | 0.990752 |
| Median | 103782 | 0 | 0.031229 |
| Lowest | 103575 | 0 | 0.000054 |

#### Highest-Risk Order: 101619

| Feature | SHAP Contribution |
|---|---:|
| rider_load | 4.577792 |
| payment_mode_cod | 1.670267 |
| order_value_inr | -0.780824 |

Rider workload and the cash-on-delivery indicator increased the model's predicted risk, while order value contributed negatively.

#### Median-Risk Order: 103782

| Feature | SHAP Contribution |
|---|---:|
| hour | -0.656012 |
| order_value_inr | -0.648601 |
| distance_rain_interaction | -0.455711 |

These three features contributed negatively to the predicted risk.

#### Lowest-Risk Order: 103575

| Feature | SHAP Contribution |
|---|---:|
| order_value_inr | -2.288694 |
| distance_km | -1.457463 |
| restaurant_frequency | -1.186796 |

These three features contributed negatively to the predicted risk.

### SHAP Additivity Verification

| Risk Group | Base + SHAP Sum | Raw Model Output | Absolute Error |
|---|---:|---:|---:|
| Highest | 4.6740828 | 4.674079418 | 0.00000333786 |
| Median | -3.434682 | -3.434681892 | 0.000000 |
| Lowest | -9.828239 | -9.828245163 | 0.000005722046 |

All three additivity checks passed.

SHAP contributions explain XGBoost raw model outputs in log-odds space. They do not establish causal relationships and must not be presented as explanations of the deployed Logistic Regression model.

## Task 16 – Final Cancellation Pipeline

- Selected model: Default Logistic Regression
- First pipeline step: features
- First transformer: OrderFeatureTransformer
- Model artifact: models/cancel_pipeline.joblib
- Threshold artifact: models/cancel_threshold.json
- Decision threshold: 0.13
- Model size: 3660 bytes
- SHA-256: cd4b1ac03e1d548de6afecb1ec7ab6b75cf58d1b36202896082e4d27a424535f

### Reloaded Model Predictions

| Order ID | Actual | Probability | Predicted Class |
|---|---:|---:|---:|
| 100376 | 0 | 0.019622 | 0 |
| 105045 | 0 | 0.202019 | 1 |
| 105272 | 0 | 0.011399 | 0 |
| 104708 | 0 | 0.007208 | 0 |
| 101619 | 1 | 0.526836 | 1 |

Model reload, probability, model size and threshold verification checks passed.

Serialized model files must only be loaded from trusted sources.

## Limitations

- The dataset is synthetic and may not represent real-world cancellation patterns.
- The selected threshold depends on the specified business cost assumptions.
- The tuned threshold increases false alerts.
- Probability calibration has not been established by these results.
- Prediction-time feature availability must be enforced during serving.
- XGBoost explanations are specific to the explanation model.
- Performance and threshold suitability should be monitored after deployment.

## Conclusion

Default Logistic Regression was selected using training cross-validation PR-AUC. Business cost threshold tuning reduced estimated test-set cost by 27.26%.

The final cancellation pipeline and threshold configuration were saved and successfully verified.

Tasks 9–16 passed during local execution.