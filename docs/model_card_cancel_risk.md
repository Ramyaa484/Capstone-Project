# Model Card – Cancellation Risk Prediction

## 1. Model Overview

- Model name: Cancellation Risk Prediction
- Algorithm: Default Logistic Regression
- Task: Binary classification
- Target variable: cancelled
- Random seed: 42
- Model artifact: models/cancel_pipeline.joblib
- Threshold artifact: models/cancel_threshold.json
- Decision threshold: 0.13
- Model size: 3660 bytes

## 2. Intended Use

The model predicts the risk of food delivery order cancellation before the outcome is known.

It is intended to support:

- Proactive order monitoring.
- Identification of potentially high-risk orders.
- Operational intervention planning.
- Reduction of estimated cancellation-related business costs.

The model should support human decision-making rather than automatically cancel orders or penalize customers.

## 3. Training and Evaluation Data

The model was developed using synthetic food delivery order data.

| Dataset | Total Orders | Cancelled | Non-cancelled |
|---|---:|---:|---:|
| Training | 9568 | 626 | 8942 |
| Test | 2392 | 157 | 2235 |

An 80/20 stratified split was used with random seed 42.

The training cancellation rate was approximately 6.54%, indicating substantial class imbalance.

## 4. Model Selection

Five-fold stratified cross-validation was used to compare five classification approaches.

Default Logistic Regression achieved the highest mean cross-validation PR-AUC of 0.264956, with a standard deviation of 0.035175.

The difference between the two leading models was small. Therefore, the selected model should not be considered conclusively superior.

Model selection was based on training cross-validation results rather than test-set performance.

## 5. Feature Engineering and Leakage Prevention

The saved pipeline begins with OrderFeatureTransformer, followed by preprocessing and classification.

Outcome-dependent information, including delivery_time_min, refund_issued and the target variable cancelled, is excluded from the predictive feature set.

Estimated preparation time and current rider workload must be available at prediction time.

Preprocessing must be fitted using training data only.

## 6. Evaluation Metrics

| Metric | Value |
|---|---:|
| Test PR-AUC | 0.333148 |
| Test ROC-AUC | 0.804605 |
| No-skill PR-AUC | 0.065635 |
| Precision at tuned threshold | 0.256329 |
| Recall at tuned threshold | 0.515924 |

### Tuned Threshold Confusion Matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 2000 | 235 |
| Positive | 76 | 81 |

## 7. Business Cost Optimization

Business cost assumptions:

- False negative: INR 120
- False positive: INR 15

The threshold of 0.13 was selected using five-fold training out-of-fold predictions.

| Metric | Default Threshold | Tuned Threshold |
|---|---:|---:|
| Threshold | 0.50 | 0.13 |
| Cost per 1000 orders (INR) | 7267.98 | 5286.37 |
| Missed cancellations | 144 | 76 |
| Detected cancellations | 13 | 81 |

Estimated savings per 1000 orders: INR 1981.61.

Estimated business cost reduction: 27.26%.

The tuned threshold increases false positives but reduces missed cancellations and estimated business costs.

## 8. Explainability

A separate Weighted XGBoost model was used for SHAP analysis.

The five most influential features in that explanation model were:

1. Distance.
2. Order value.
3. Rider workload.
4. Cash-on-delivery indicator.
5. Preparation time.

SHAP additivity was verified for the highest-risk, median-risk and lowest-risk example orders.

These explanations describe the XGBoost model, not the deployed Logistic Regression model.

Feature contributions do not establish causal relationships.

## 9. Ethical Considerations and Fairness

- Risk scores must not be used to discriminate against customers based on location or payment preferences.
- High-risk predictions should trigger appropriate operational review rather than automatic cancellation.
- Performance should be evaluated across relevant customer and geographic groups.
- Customer information must be handled securely.
- Fairness across groups has not yet been established.

## 10. Limitations

- Training and evaluation data are synthetic.
- Real-world generalization has not been established.
- The model misses some cancellations even at the tuned threshold.
- Lowering the threshold increases false alerts.
- Probability calibration has not been established.
- Changes in customer behavior, weather or operational conditions may reduce model performance.
- Business cost assumptions may change over time.

## 11. Monitoring Recommendations

Monitor:

- Cancellation probability distributions.
- Input feature drift.
- Cancellation rates.
- Precision and recall when actual outcomes become available.
- False-positive and false-negative rates.
- Business cost per 1000 orders.
- Performance differences across cities and payment modes.

Threshold changes and retraining should be based on appropriate validation data.

## 12. Reproducibility

Run the following command from the repository root:

    python -m scripts.partB_cancel_risk

The script trains, evaluates, explains and saves the cancellation model and threshold configuration.

## 13. Artifact Integrity and Security

SHA-256:

    cd4b1ac03e1d548de6afecb1ec7ab6b75cf58d1b36202896082e4d27a424535f

Model reload, probability, model size and threshold verification checks passed during local execution.

Joblib model files must only be loaded from trusted sources.

The checksum should be verified before deployment and updated if the model artifact is regenerated.

## 14. Model Status

Training and local verification completed.

The model is a candidate for integration into the capstone serving API. Production readiness requires additional serving, monitoring, fairness and responsible AI checks.