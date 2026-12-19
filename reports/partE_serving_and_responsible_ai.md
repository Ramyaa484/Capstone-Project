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


## 6. Docker Packaging and Deployment

Docker Desktop was installed using the WSL2 backend.

- Docker Desktop version: 4.103.0
- Docker Engine version: 29.10.2
- Python base image: python:3.14-slim
- Docker image: capstone-api:latest
- Image disk usage: 3.3 GB
- Application port: 8000

### Verification Results

| Check | Result |
|---|---|
| Docker image build | PASSED |
| Container dependency check | PASSED |
| Container startup | PASSED |
| ETA pipeline loading | PASSED |
| Cancellation pipeline loading | PASSED |
| GET /health | PASSED |
| GET /info | PASSED |

Both saved mdoel pipelines loaded successfully.
The health endpoint returned status ok.
The information endpoint returned model names,
versions, feature lists and cancellation threshold 0.13.

The Docker image excludes the local Chroma store,
virtual environment and runtime logs.

The support endpoint requires a rebuilt Chroma index
and retrieval models for full functionality.
The support endpoint was not tested inside Docker.

Docker packaging and startup verification: PASSED.


## Task 3 - MLOps Release Gates

### Implementation

The release gates are implemented in `mlops/pipeline_gates.py`.

Three independent gates are evaluated before approving a model release:

- Data-quality gate
- Model-quality gate
- Output-quality gate

The saved ETA and cancellation pipelines are evaluated without retraining or modifying the original datasets.

### Data Quality Results

| Check | Actual result | Status |
|---|---|---|
| Training rows | 9568 | Verified |
| Binary cancellation target | 0 and 1 | PASS |
| Minority-class share | 6.5426% | PASS |
| ETA missing values after preprocessing | 0 | PASS |
| Cancellation missing values after preprocessing | 0 | PASS |
| ETA transformed feature count | 32 | PASS |
| Cancellation transformed feature count | 32 | PASS |
| ETA constant features | None | PASS |
| Cancellation constant features | None | PASS |

The minority-share threshold defaults to 5% and is configurable because naturally rare events may require a lower threshold justified by domain knowledge.

### Model Quality Results

| Metric | Result |
|---|---:|
| Test rows | 2392 |
| Baseline ETA RMSE | 14.749624 |
| Selected ETA model RMSE | 4.916152 |
| RMSE improvement | 66.6693% |
| Required RMSE improvement | 30% |
| Test cancellation positive rate | 0.065635 |
| Minimum required PR-AUC | 0.131271 |
| Actual cancellation PR-AUC | 0.333148 |
| Cancellation threshold | 0.13 |
| Invalid cancellation probabilities | None |

The ETA model exceeds the required RMSE improvement, and the cancellation model exceeds twice the test-set positive rate using average precision as the PR-AUC measure.

### Output Quality Results

| Check | Result | Status |
|---|---|---|
| Cancellation labels | 0 and 1 only | PASS |
| Minimum predicted ETA | 19.169747 minutes | PASS |
| All ETA predictions finite and positive | True | PASS |

### Deliberate Failure Verification

The failure simulation replaces the items feature with a constant value of 1 in an in-memory copy of the training dataset.

Both pipelines detect numeric__items as a constant transformed feature.

The original training dataset and saved model artifacts remain unchanged.

| Release gate | Normal run | Deliberate failure |
|---|---|---|
| Data quality | PASSED | FAILED |
| Model quality | PASSED | PASSED |
| Output quality | PASSED | PASSED |
| Overall release status | PASSED | FAILED |
| Process exit code | 0 | 1 |

### Conclusion

The normal release passes all three gates. The deliberately defective training data is rejected with a non-zero process exit code, demonstrating that the release mechanism can prevent deployment when a data-quality requirement is violated.