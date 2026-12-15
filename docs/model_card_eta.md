# Model Card – Delivery Time Prediction (ETA)

## 1. Model Details

| Attribute | Description |
|---|---|
| Model name | Delivery Time Prediction |
| Model version | 1.0 |
| Algorithm | Lasso Regression |
| Alpha | 0.01 |
| Framework | Scikit-learn |
| Task | Supervised regression |
| Target | delivery_time_min |
| Artifact | models/eta_pipeline.joblib |
| Artifact size | 0.0076 MB |

## 2. Intended Use

The model predicts food delivery duration in minutes using order characteristics, restaurant metadata, weather conditions, delivery distance and operational information.

The intended users are delivery platform applications, customers and operations teams.

The model is designed to support estimated delivery times and operational planning.

It should not be used to guarantee exact delivery times, evaluate individual delivery workers or make punitive employment decisions.

## 3. Training and Evaluation Data

The model uses synthetic food delivery data generated with random seed 2026.

| Dataset | Orders |
|---|---:|
| Cleaned dataset | 11,960 |
| Training dataset | 9,568 |
| Test dataset | 2,392 |

The dataset covers Bengaluru, Delhi, Hyderabad, Mumbai and Pune.

The original Part A train-test split was preserved. Model selection was performed using training and validation data.

## 4. Model Inputs and Preprocessing

The model uses order information, restaurant metadata and engineered temporal and distance-related features.

Preprocessing includes:

- Median numerical imputation.
- Most-frequent categorical imputation.
- Numerical standardisation.
- One-hot categorical encoding.
- Restaurant frequency encoding.
- Distance-weather interaction.
- Cyclical hour encoding.
- Distance-band encoding.

Outcome variables such as `cancelled`, `refund_issued` and `delivery_time_min` are excluded from model inputs.

Preparation time and rider workload must be available at prediction time to prevent temporal leakage.

## 5. Evaluation Results

| Metric | Result |
|---|---:|
| Baseline test RMSE | 14.7496 minutes |
| Final test RMSE | 4.9162 minutes |
| Test MAE | 3.5292 minutes |
| Test R-squared | 0.8889 |
| RMSE improvement | 66.6693% |
| Residual mean | -0.0432 minutes |
| Residual standard deviation | 4.9170 minutes |

The model exceeds the required 30% improvement over the baseline.

## 6. Segment-Level Performance

### City-Level Evaluation

| City | Test orders | RMSE |
|---|---:|---:|
| Bengaluru | 518 | 4.6166 |
| Delhi | 450 | 4.7424 |
| Hyderabad | 426 | 4.9195 |
| Mumbai | 525 | 4.8184 |
| Pune | 473 | 5.4698 |

### Distance-Level Evaluation

| Distance band | Test orders | RMSE |
|---|---:|---:|
| Short | 950 | 3.5884 |
| Medium | 866 | 4.1516 |
| Long | 485 | 5.2418 |
| Distance missing | 91 | 13.7983 |

Prediction errors are highest for orders with missing distance information.

## 7. Limitations

- Training and evaluation data are synthetic.
- Real-world generalisation has not been established.
- Missing distance information substantially reduces prediction accuracy.
- Longer deliveries exhibit greater prediction uncertainty.
- Unseen categories may reduce prediction reliability.
- Changes in weather, restaurant operations and delivery demand may cause model drift.
- Prediction intervals have not been calibrated.
- Feature availability at serving time must be verified.

## 8. Responsible AI Considerations

The model should communicate estimated delivery times rather than guaranteed delivery commitments.

Performance differences across cities should be monitored to identify potential disparities in service reliability.

Geographic performance differences alone do not establish unfair discrimination.

The model should not be used to penalise delivery workers for delays caused by weather, restaurant preparation or other external factors.

## 9. Monitoring Recommendations

Monitor the following after deployment:

- Prediction volume.
- Input missing-value rates.
- Input distribution drift.
- Unknown categorical values.
- Overall RMSE and MAE when actual outcomes become available.
- City-level prediction errors.
- Distance-band prediction errors.
- Invalid or negative predictions.

Investigate significant performance deterioration before approving model retraining or replacement.

## 10. Reproducibility and Artifact Integrity

Training data SHA-256:

`6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`

Model artifact SHA-256:

`cff4e0ee173c18bbc02932e72714b481d321cc845cf770f6a9594e8cbfc8d937`

Training script: `scripts/partB_eta_model.py`

Diagnostic script: `scripts/partB_eta_diagnostics.py`

Experiment log: `experiments/experiment_log.csv`

Detailed evaluation report: `reports/partB_eta_model.md`

The model artifact passed save and reload verification.

## 11. Deployment Status

Offline model evaluation: PASSED.

Artifact verification: PASSED.

Production readiness: Pending API integration, input validation, monitoring and responsible AI checks in Part E.