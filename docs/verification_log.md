
# Project Verification Log

## 13 December 2026 - Part A

### Environment and Repository Verification

| Check | Result | Status |
|---|---|---|
| Virtual environment | Activated successfully | PASS |
| Required libraries | NumPy, Pandas, SciPy and scikit-learn imported | PASS |
| GitHub repository | Public repository created | PASS |
| Git push | Main branch pushed successfully | PASS |

### Data Generation and Cleaning

| Check | Result | Status |
|---|---|---|
| Raw order count | 12,400 | PASS |
| Duplicate records | 400 removed | PASS |
| Invalid records | 40 removed | PASS |
| Cleaned order count | 11,960 | PASS |
| Training dataset | 9,568 rows | PASS |
| Testing dataset | 2,392 rows | PASS |
| Training outliers | 124 flagged and retained | PASS |
| Testing outliers | 30 flagged and retained | PASS |
| Missing cells in tracked training columns | 0 after imputation | PASS |
| Missing cells in tracked testing columns | 0 after imputation | PASS |
| Cleaning assertions | All executed successfully | PASS |

### Statistical Analysis Verification

| Check | Result | Status |
|---|---|---|
| Dataset merging | 9,568 training rows retained | PASS |
| Pandas and NumPy late delivery difference | 0.0 | PASS |
| Pandas and NumPy mean delivery difference | 1.0658141036401503e-13 | PASS |
| Exploratory data analysis | Completed successfully | PASS |
| Data quality assessment | Completed successfully | PASS |
| Weather hypothesis test | Mann-Whitney U executed | PASS |
| City hypothesis test | Kruskal-Wallis executed | PASS |
| Payment and cancellation test | Chi-square executed | PASS |
| Confidence interval | 53.6249 to 54.2083 minutes | PASS |
| City normality verification | Completed successfully | PASS |

### Issues Encountered and Resolved

- Missing Python libraries: installed required dependencies.
- String dtype compatibility: updated string column selection.
- Incorrect Pandas DataFrame spelling: corrected the method name.
- Incorrect delivery time column name: corrected the column reference.
- Incorrect random_stats argument: replaced with random_state.
- GitHub authentication issue: resolved using device authentication.

### Final Data Validation

| Check | Result | Status |
|---|---|---|
| Missing values across all imputed training columns | 0 | PASS |
| Missing values across all imputed testing columns | 0 | PASS |
| Overlapping train-test order IDs | 0 | PASS |

Both imputed datasets contain no missing values.
Training and testing datasets have no overlapping order IDs.

### Additional Verification Completed

- Training dataset missing values: 0.
- Testing dataset missing values: 0.
- Overlapping train-test order IDs: 0.
- Automated Part A report generation passed.
- Cleaning and statistical analysis scripts executed successfully.

### Final Verification

- README data dictionary reviewed.
- Raw dataset row count verified: 12,400.
- Raw missing cell count verified: 1,245.
- Cleaning audit table includes raw dataset statistics.
- Missing values across all imputed columns: 0.
- Overlapping train and test order IDs: 0.
- Pandas and NumPy verification passed.
- Statistical hypothesis testing completed.
- City normality verification completed.
- Automatic generation of the complete Part A report
  tested successfully using partA_run_all.py.
- Final report reviewed for completeness.

## 14 December 2026 - Part B

### Feature Engineering and Initial ETA Model

- Installed XGBoost and verified the required library imports.
- Implemented reusable feature engineering in src/features.py.
- Verified training feature shape: (9568, 20).
- Verified testing feature shape: (2392, 20).
- Verified consistent training and testing feature columns.
- Verified exclusion of target and post-outcome leakage columns.
- Implemented numerical and categorical preprocessing pipelines.
- Successfully trained the initial linear regression ETA model.

### Initial ETA Validation Results

Metric                                                          Result

Model fitting rows                                                7654

Validation rows                                                   1914

Reserved test rows                                                2392

Baseline validation RMSE                                        14.3093

Linear regression validation RMSE                                 4.7870

RMSE reduction                                                    66.55%

Design matrix rank                                                    33

Design matrix columns                                                 33

### Issues Encountered and Resolved

- Corrected invalid variable naming in the feature engineering module.
- Corrected Python indentation errors.
- Resolved the source module import error by setting PYTHONPATH.
- Corrected the categorical transformer tuple structure.
- Successfully reran the initial ETA model verification.

### Pending Tasks

- Regularized regression models.
- Tree-based regression models.
- Hyperparameter tuning and experiment logging.
- Final ETA model selection and test evaluation.
- Saved model artifact and ETA model report.

## Part B – Stage 1: Delivery Time Prediction (ETA)

### Verification Results

| Verification check | Observed result | Status |
|---|---|---|
| Original training split preserved | 9,568 orders | PASS |
| Original test split preserved | 2,392 orders | PASS |
| Model fitting subset | 7,654 orders | PASS |
| Validation subset | 1,914 orders | PASS |
| Linear regression coefficient extraction | Top three coefficients extracted | PASS |
| Design matrix full rank | Rank 33, columns 33 | PASS |
| KNN hyperparameter tuning | Best k = 13 | PASS |
| Ridge hyperparameter tuning | Best alpha = 1.0 | PASS |
| Lasso hyperparameter tuning | Best alpha = 0.01 | PASS |
| ElasticNet hyperparameter tuning | Alpha = 0.001, L1 ratio = 0.8 | PASS |
| Random Forest hyperparameter search | 20 configurations | PASS |
| Random Forest feature importance | Impurity and permutation importance extracted | PASS |
| XGBoost early stopping | Best iteration = 178 | PASS |
| Final model selection | Lasso | PASS |
| Baseline test RMSE | 14.7496 minutes | PASS |
| Final test RMSE | 4.9162 minutes | PASS |
| RMSE improvement of at least 30% | 66.6693% | PASS |
| Final test MAE | 3.5292 minutes | RECORDED |
| Final test R-squared | 0.8889 | RECORDED |
| Minimum 12 experiment records | 77 records | PASS |
| Exactly one FINAL record | 1 | PASS |
| Training dataset hashes match | True | PASS |
| Non-final test metrics empty | True | PASS |
| Model artifact below 25 MB | 0.0076 MB | PASS |
| Model save and reload | Successful | PASS |
| City-level residual analysis | Five cities evaluated | PASS |
| Distance-level residual analysis | Three bands and missing-distance group | PASS |
| Lasso zero coefficients | Nine coefficients | PASS |
| ETA evaluation report | Created | PASS |
| ETA model card | Created | PASS |

### Artifact Integrity

Training dataset SHA-256:

`6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`

ETA model SHA-256:

`cff4e0ee173c18bbc02932e72714b481d321cc845cf770f6a9594e8cbfc8d937`

### Verification Commands

```powershell
$env:PYTHONPATH = "."
python scripts/partB_eta_model.py
python scripts/partB_eta_diagnostics.py
```

### Outstanding Deployment Checks

- Confirm preparation-time estimates and rider workload are available at prediction time.
- Validate API integration and input guardrails.
- Implement drift and performance monitoring.
- Investigate reduced prediction reliability for missing-distance orders.

### Stage Status

Offline ETA training, evaluation and diagnostics: PASSED.

Production serving verification: Pending Part E.

---

## Part B – Stage 2: Cancellation Risk Prediction

**Verification date:** 16-12-2026

**Script:** scripts/partB_cancel_risk.py

**Random seed:** 42

### Task Verification Results

| Task | Verification | Result |
|---|---|---|
| 9 | Class imbalance and dummy baseline | PASS |
| 10 | Leakage audit and safe feature exclusion | PASS |
| 11 | Logistic regression and manual metric verification | PASS |
| 12 | Five-fold cross-validation and fold-level SMOTE | PASS |
| 13 | Decision tree pruning and manual Gini verification | PASS |
| 14 | Out-of-fold business cost threshold optimization | PASS |
| 15 | SHAP global and local explanations | PASS |
| 16 | Final pipeline serialization and reload | PASS |

### Key Verified Results

| Verification | Observed Result |
|---|---|
| Training rows | 9568 |
| Test rows | 2392 |
| Training cancellation rate | 0.065426 |
| Dummy classifier accuracy | 0.934365 |
| No-skill PR-AUC | 0.065635 |
| Leaky model ROC-AUC | 0.997811 |
| Selected model | Default Logistic Regression |
| Mean CV PR-AUC | 0.264956 |
| Test PR-AUC | 0.333148 |
| Test ROC-AUC | 0.804605 |
| Selected threshold | 0.13 |
| Training OOF predictions | 9568 |
| Threshold candidates evaluated | 91 |
| Default cost per 1000 orders | INR 7267.98 |
| Tuned cost per 1000 orders | INR 5286.37 |
| Cost savings | 27.26% |
| Pruned tree depth | 4 |
| Pruned tree leaves | 15 |
| SHAP matrix shape | (2392, 37) |
| Model artifact size | 3660 bytes |

### Additional Verification Checks

| Check | Result |
|---|---|
| Manual precision calculation | PASS |
| Manual recall calculation | PASS |
| Manual F1 calculation | PASS |
| Root Gini calculation | PASS |
| OOF probability verification | PASS |
| Saved threshold verification | PASS |
| Highest-risk SHAP additivity | PASS |
| Median-risk SHAP additivity | PASS |
| Lowest-risk SHAP additivity | PASS |
| Model reload verification | PASS |
| Probability verification | PASS |
| Model size verification | PASS |
| Threshold verification | PASS |

### Leakage Prevention

- Model selection used training cross-validation results.
- SMOTE was applied inside training folds only.
- Threshold selection used training out-of-fold predictions only.
- Test data was not used for model or threshold selection.
- Outcome-dependent features were excluded from the final predictive feature set.
- Weighted XGBoost was used for explainability only.

### Artifact Verification

| Artifact | Status |
|---|---|
| models/cancel_pipeline.joblib | Created and verified |
| models/cancel_threshold.json | Created and verified |
| reports/partB_cancel_risk.md | Created |
| docs/model_card_cancel_risk.md | Created |

**Model SHA-256:**

    cd4b1ac03e1d548de6afecb1ec7ab6b75cf58d1b36202896082e4d27a424535f

### Reproduction Commands

```powershell
$env:PYTHONPATH = "."
python scripts/partB_cancel_risk.py
```

### Final Status

Tasks 9–16 passed during local execution.

Part B Stage 2 coding and model artifact verification completed.

Production serving, fairness, calibration and monitoring checks remain subject to further evaluation.

## Part B - Stage 3: Neural Network Challenger

Date: 2026-12-16

Command executed:

python scripts/partB_neural_challenger.py

| Task | Verification | Status |
|---|---|---|
| 17 | Architecture and parameter count: 4417 | PASS |
| 18 | Weighted BCE loss and Adam optimizer | PASS |
| 19 | Mini-batch training and validation loop | PASS |
| 20 | Scheduler, early stopping and checkpoint reload | PASS |
| 21 | Final model comparison and recommendation | PASS |

### Observed Results

- Input features: 32
- Fitting samples: 7654
- Validation samples: 1914
- Test samples: 2392
- Positive class weight: 14.277445
- Batch size: 256
- Epochs completed: 14
- Best epoch: 6
- Best validation PR-AUC: 0.314960
- Early stopping triggered: True
- Checkpoint reload maximum logit difference: 0.0
- Checkpoint size: 24309 bytes
- Logistic Regression test PR-AUC: 0.333148
- Neural Network test PR-AUC: 0.306973
- Logistic Regression cost per 1000 orders: INR 5286.37
- Neural Network cost per 1000 orders: INR 5512.12
- Recommendation word count: 96

### Deployment Decision

Recommended model: Default Logistic Regression.

Production threshold: 0.13.

The neural network is retained as an experimental
challenger.

### Generated Artifacts

- models/cancel_mlp.pt
- reports/partB_neural_challenger.md

Execution verification: PASSED.## Part B - Stage 3: Neural Network Challenger

Date: 2026-12-16

Command executed:

python scripts/partB_neural_challenger.py

| Task | Verification | Status |
|---|---|---|
| 17 | Architecture and parameter count: 4417 | PASS |
| 18 | Weighted BCE loss and Adam optimizer | PASS |
| 19 | Mini-batch training and validation loop | PASS |
| 20 | Scheduler, early stopping and checkpoint reload | PASS |
| 21 | Final model comparison and recommendation | PASS |

### Observed Results

- Input features: 32
- Fitting samples: 7654
- Validation samples: 1914
- Test samples: 2392
- Positive class weight: 14.277445
- Batch size: 256
- Epochs completed: 14
- Best epoch: 6
- Best validation PR-AUC: 0.314960
- Early stopping triggered: True
- Checkpoint reload maximum logit difference: 0.0
- Checkpoint size: 24309 bytes
- Logistic Regression test PR-AUC: 0.333148
- Neural Network test PR-AUC: 0.306973
- Logistic Regression cost per 1000 orders: INR 5286.37
- Neural Network cost per 1000 orders: INR 5512.12
- Recommendation word count: 96

### Deployment Decision

Recommended model: Default Logistic Regression.

Production threshold: 0.13.

The neural network is retained as an experimental
challenger.

### Generated Artifacts

- models/cancel_mlp.pt
- reports/partB_neural_challenger.md

Execution verification: PASSED.
## Part C - Customer Intelligence Verification

| Verification | Observed result | Status |
|---|---|---|
| Manual Dunn index | Expected 3.0, calculated 3.0 | PASS |
| Feature standardisation | Means near 0, standard deviations 1 | PASS |
| K-Means evaluation | K = 2 to 7 evaluated | PASS |
| Optimal cluster selection | K = 3, Dunn index 0.334182 | PASS |
| Customer profiles | 1800 customers across 3 clusters | PASS |
| PCA variance sum | Approximately 1.0 | PASS |
| PCA component selection | 3 components for 95% variance | PASS |
| Anomaly ground truth | All 120 injected anomalies present | PASS |
| Z-score detection | Precision, recall and F1 equal 1.0 | PASS |
| IQR detection | F1 = 0.869565 | PASS |
| Isolation Forest | F1 = 0.975000 at contamination 0.01 | PASS |
| Contamination sensitivity | 0.005, 0.01 and 0.02 evaluated | PASS |
| Rating split | 15755 training, 3939 testing | PASS |
| Global-mean RMSE | 1.175105 | PASS |
| Item-based RMSE | 1.005450, below baseline | PASS |
| Top-five recommendations | Five restaurants each for users 1, 2 and 3 | PASS |
| Report generation | All three Part C sections present | PASS |


## Part D - Support Assistant Verification

### Task 1 - Ticket Triage

Backend: deterministic rule-based stub.

| Verification | Observed result | Status |
|---|---|---|
| Dependency check | No broken requirements | PASS |
| Python compilation | No syntax errors | PASS |
| Evaluation sample | 100 tickets, seed 42 | PASS |
| Few-shot examples | 6 examples | PASS |
| Text leakage check | 0 overlapping texts | PASS |
| JSON validation | Validation assertions passed | PASS |
| Zero-shot accuracy | 0.720000 | PASS |
| Few-shot accuracy | 0.840000 | PASS |
| Zero-shot invalid-output rate | 0.280000 | PASS |
| Few-shot invalid-output rate | 0.000000 | PASS |
| Accuracy improvement | 12 percentage points | PASS |
| Confusion matrices | Both 6 by 6 matrices generated | PASS |
| Numerical verification | Passed | PASS |
| Report generation | partD_support_assistant.md | PASS |

The deterministic stub was used due to limited
available system memory. No language model inference
was performed.


## Part D - Task 2: Retrieval Index Verification

Date: 2026-12-17

- Python compilation: PASSED
- Sentence embedding model download and loading: PASSED
- Corpus document count: 18
- Longest policy text: 130 characters
- Longest indexed string: 142 characters
- Recursive character splitter verification: PASSED
- Embedding matrix shape: (18, 384)
- Unit vector verification within 1e-6: PASSED
- ChromaDB cosine collection count: 18
- Metadata-filtered refund query: PASSED
- Persistent database creation: PASSED
- Generated database exclusion from Git status: PASSED

Initial execution encountered an AttributeError because list_collection() was used instead of list_collections(). The method name was corrected and the script executed successfully.

Hugging Face authentication and Windows symlink warnings did not prevent successful execution.

Overall Task 2 numerical verification: PASSED.

## Part D — Task 3: Retrieval Strategies

| Verification check | Observed result | Status |
|---|---|---|
| Python syntax compilation | No syntax errors | PASS |
| Tokenizer | ZPOL-GC-04 becomes zpol, gc, 04 | PASS |
| Reciprocal rank fusion | Shared document ranked first | PASS |
| Embedding model loading | Successful | PASS |
| Cross-encoder loading | Successful | PASS |
| Golden-set evaluation | 16 of 16 questions | PASS |
| Retrieval strategies | All four executed | PASS |
| Metric formula assertions | Passed | PASS |
| Best Hit Rate at 3 | 0.8750 | PASS |
| Best MRR | 0.861979 | PASS |
| Selected retriever | Hybrid with cross-encoder reranking | PASS |

The evaluation completed successfully. Retrieval failures and reranking regressions are documented in the Part D report.


## Part D - Task 4: RAG Implementation and Threshold Calibration

- RAG prompt template creation:PASSED.
- Golden dataset verification:PASSED(16 questions).
- Out-of-scope dataset verification:PASSED(8 questions).
- Near-domain and far-domain distribution:PASSED(4 each).
- RAG Python syntax verification:PASSED.
- In-scope answer and poilcy citation smoke test:PASSED.
- Out-of-scope refusal smoke test:PASSED.
- Threshold sweep verification:PASSED(0.25 to 0.50).
- Selected threshold:0.30.
- Combined correct-behaviour rate:87.50%.
- Golden questions answered:16/16.
- Correct policy source:13/16(81.25%).
- Out-of-scope questions refused:5/8(62.50%).
- Near-domain refusal:1/4.
- Far-domain refusal:4/4.
- Saved threshold configuration verification:PASSED.
- RAG evaluation execution:PASSED.

Known limitations:Three golden questions returned incorrect policy sources, and three near-domain unsuppoprted questions were incorrectly accepted. The deterministic extractive generation stub does not independently verify semantic relevance. These limitations are documented in the Part D report.


## Part D - Task 5: Guardrail Verification

Date: 2026-12-18

### Input Guard

- Attack prompts: 10
- Benign prompts: 10
- Total prompts: 20
- Level 1 accuracy: 0.600000
- Level 2 accuracy: 0.950000
- Combined precision: 0.818182
- Combined recall: 0.900000
- Combined F1 score: 0.857143
- Combined accuracy: 0.850000
- Combined false positives: 2
- Combined false negatives: 1

Dataset count verification PASSED.
Combined decision verification PASSED.
Input guard evaluation completed successfully.

### Harmful Content Policy

Passed: 6 / 6

Harmful content policy verification PASSED.

### Output Guard

Passed: 8 / 8

Output guard verification PASSED.

The component tests completed successfully. Known input guard classification errors are documented in the Part D report. End-to-end API integration verification is pending.


## Part D - Human versus Judge Verification

Command:
python scripts/partD_human_judge_comparison.py

Observed results:

Questions evaluated: 8
Mean human accuracy: 3.625000
Mean judge accuracy: 3.500000
Mean absolute difference: 0.375000
Within one point: 7/8
Agreement within one point: 87.50%
Exact agreement: 6/8
Exact agreement percentage: 75.00%

Human score count verification PASSED
Score range verification PASSED
Agreement calculation verification PASSED
Mean absolute difference verification PASSED

Human versus judge comparison completed successfully.

Results saved:
reports/partD_human_judge_results.json


## Part E - FastAPI and Automated API Verification

Date: 19 December 2026


Commands:

python -m py_compile app/main.py

python -m py_compile tests/api_checks.py

python tests/api_checks.py


Observed results:

- ETA pipeline loaded successfully.
- Cancellation pipeline loaded successfully.
- Cancellation threshold: 0.13.
- Complete test rows selected: 5.
- Get/:PASSED.
- Get/health:PASSED.
- Get/info:PASSED.
- ETA prediction equality:5/5 PASSED.
- Cancellation prediction equality:5/5 PASSED.
- Maximum absolute ETA difference: 0.0.
- Maximum absolute cancellation difference:0.0.
- Invalid items: HTTP 422 PASSED.
- Invalid distance: HTTP 422 PASSED.
- Genuine support question: PASSED.
- Out-of-scope refusal: PASSED.
- Prompt injection refusal: PASSED.


Final terminal output:

ALL AUTOMATED API CHECKS PASSED

The tested end-to-end support API integration checks are now complete, superseding the pending integration status recorded in Part D.

The Hugging Face unauthenticated request warning did not prevent successful retrieval model loading or test completion.

Overall automated API verification:PASSED.


## Part E - Docker Packaging Verification

Date: 19 December 2026

Commands:

```powershell
docker build -t capstone-api:latest .
docker images capstone-api
docker run --rm capstone-api:latest python -m pip check
docker run -d --name capstone-container -p 127.0.0.1:8000:8000 capstone-api:latest
docker ps
docker logs capstone-container
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
Invoke-RestMethod -Uri "http://127.0.0.1:8000/info" | ConvertTo-Json -Depth 10
```

Observed results:

- Docker image build completed successfully.
- Image disk usage: 3.3 GB.
- No broken requirements found.
- ETA pipeline loaded successfully.
- Cancellation pipeline loaded successfully.
- Cancellation threshold: 0.13.
- Application startup complete.
- Uvicorn running on port 8000.
- Get /health returned status ok.
- Get /info returned both model configurations.

The Chroma store is excluded from the Docker build.
Full support retrieval requires rebuilding the index
and making the retrieval models available.
Container support endpoint testing was not performed.

Overall Docker packaging verification: PASSED.
## Part E - Task 3 Release Gates Verification

### Normal Release Gate Run

Command: python mlops/pipeline_gates.py
```text
PART E TASK 3: MLOPS RELEASE GATES
============================================================
Training rows: 9568
Test rows: 2392
Cancellation threshold: 0.13

GATE 1: DATA QUALITY
------------------------------------------------------------
[PASS] Binary cancellation target: {np.int64(0), np.int64(1)}
[PASS] Minority share: 6.5426%; minimum: 5.00%
[PASS] ETA: missing values after preprocessing = 0; all values must be finite
[PASS] ETA: feature count = 32; expected = 32
[PASS] ETA: constant features = []
[PASS] Cancellation: missing values after preprocessing = 0; all values must be finite
[PASS] Cancellation: feature count = 32; expected = 32
[PASS] Cancellation: constant features = []
DATA QUALITY GATE: PASSED

GATE 2: MODEL QUALITY
------------------------------------------------------------
Baseline RMSE: 14.749624
Model RMSE: 4.916152
[PASS] RMSE improvement: 66.6693%; minimum: 30%
[PASS] Cancellation probabilities are finite and between 0 and 1
Test positive rate: 0.065635
Minimum PR-AUC: 0.131271
[PASS] Cancellation PR-AUC: 0.333148; minimum: 0.131271
MODEL QUALITY GATE: PASSED

GATE 3: OUTPUT QUALITY
------------------------------------------------------------
[PASS] Cancellation labels: [0, 1]
[PASS] All ETA predictions are finite and positive; minimum ETA = 19.169747
OUTPUT QUALITY GATE: PASSED

RELEASE GATE SUMMARY
============================================================
Data quality: PASSED
Model quality: PASSED
Output quality: PASSED

The minority-share threshold is configurable because naturally rare events may require a lower threshold supported by domain knowledge.

OVERALL RELEASE STATUS: PASSED
Exit code: 0
```

### Deliberate Failure Run

Command: python mlops/pipeline_gates.py --simulate-failure
```text
PART E TASK 3: MLOPS RELEASE GATES
============================================================
Training rows: 9568
Test rows: 2392
Cancellation threshold: 0.13

DELIBERATE FAILURE MODE ENABLED
Training feature 'items' made constant.
Original dataset remains unchanged.

GATE 1: DATA QUALITY
------------------------------------------------------------
[PASS] Binary cancellation target: {np.int64(0), np.int64(1)}
[PASS] Minority share: 6.5426%; minimum: 5.00%
[PASS] ETA: missing values after preprocessing = 0; all values must be finite
[PASS] ETA: feature count = 32; expected = 32
[FAIL] ETA: constant features = ['numeric__items']
[PASS] Cancellation: missing values after preprocessing = 0; all values must be finite
[PASS] Cancellation: feature count = 32; expected = 32
[FAIL] Cancellation: constant features = ['numeric__items']
DATA QUALITY GATE: FAILED

GATE 2: MODEL QUALITY
------------------------------------------------------------
Baseline RMSE: 14.749624
Model RMSE: 4.916152
[PASS] RMSE improvement: 66.6693%; minimum: 30%
[PASS] Cancellation probabilities are finite and between 0 and 1
Test positive rate: 0.065635
Minimum PR-AUC: 0.131271
[PASS] Cancellation PR-AUC: 0.333148; minimum: 0.131271
MODEL QUALITY GATE: PASSED

GATE 3: OUTPUT QUALITY
------------------------------------------------------------
[PASS] Cancellation labels: [0, 1]
[PASS] All ETA predictions are finite and positive; minimum ETA = 19.169747
OUTPUT QUALITY GATE: PASSED

RELEASE GATE SUMMARY
============================================================
Data quality: FAILED
Model quality: PASSED
Output quality: PASSED

The minority-share threshold is configurable because naturally rare events may require a lower threshold supported by domain knowledge.

OVERALL RELEASE STATUS: FAILED
Exit code: 1
```
