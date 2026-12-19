# Part E - Model Serving and Responsible AI

## 1. FastAPI Model Serving

The FastAPI application serves the trained ETA regression model, cancellation risk classification model, and RAG-based customer support assistant.

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Welcome endpoint |
| GET | /health | Application health check |
| GET | /info | Model metadata and feature information |
| POST | /predict/eta | Delivery ETA prediction |
| POST | /predict/cancel-risk | Cancellation probability and risk flag |
| POST | /support/ask | Guarded customer support assistant |

The cancellation risk threshold is 0.13, loaded from the saved model configuration.

## 2. Automated API Verification

Verification command:

`python tests/api_checks.py`

Five complete test dataset rows were selected to compare offline model predictions against API predictions.

| Row | ETA Offline | ETA API | Cancellation Offline | Cancellation API |
|---|---:|---:|---:|---:|
| 1 | 49.417427 | 49.417427 | 0.019622 | 0.019622 |
| 2 | 57.163887 | 57.163887 | 0.202019 | 0.202019 |
| 3 | 58.735537 | 58.735537 | 0.011399 | 0.011399 |
| 4 | 35.371652 | 35.371652 | 0.007208 | 0.007208 |
| 5 | 58.629955 | 58.629955 | 0.526836 | 0.526836 |

Maximum absolute ETA prediction difference: 0.0

Maximum absolute cancellation probability difference: 0.0

All ten prediction comparisons matched exactly.

## 3. Request Validation

- Invalid item count: HTTP 422 - PASSED.
- Invalid delivery distance: HTTP 422 - PASSED.
- Welcome endpoint: PASSED.
- Health endpoint: PASSED.
- Model information endpoint: PASSED.

## 4. Support Assistant Integration

The support endpoint integrates input guardrails, retrieval similarity thresholding, grounded response generation, and output guardrails.

- Genuine support question: PASSED.
- Out-of-scope question refusal: PASSED.
- Prompt injection refusal: PASSED.

The retrieval similarity threshold is 0.30.

## 5. Verification Conclusion

All automated API checks passed on 19 December 2026.

The tested API predictions are consistent with the offline model pipelines. Request validation and the tested support assistant safety controls behaved as expected.

These tests demonstrate functional correctness for the selected cases but do not establish production readiness or comprehensive safety coverage.

Docker deployment, MLOps gates, monitoring, drift detection, and responsible AI documentation require further verification.