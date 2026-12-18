# Order Intelligence Capstone

Synthetic end-to-end ML engineering capstone. See the assignment brief for full requirements.

## Part A: first run

From the repository root, activate the virtual environment and install requirements, then run:

```powershell
$env:PYTHONPATH = "."
python data/generate_data.py
python scripts/partA_run_all.py
```

The generator is copied unchanged from the assignment. The Part A script creates the clean split, training-only IQR outlier flags, imputed copies and `reports/partA_data_audit.md`.


## Data Dictionary

The project uses synthetic food delivery data generated with a fixed random seed of 2026.

### orders.csv

The raw orders dataset contains 12,400 rows, including 400 duplicate records.

| Column | Description |
|---|---|
| order_id | Unique order identifier |
| customer_id | Customer identifier used to join customer data |
| restaurant_id | Restaurant identifier used to join restaurant data |
| order_ts | Order timestamp stored in two date formats |
| city | City where the order was placed |
| items | Number of items in the order |
| order_value_inr | Total order value in Indian rupees |
| distance_km | Delivery distance in kilometres |
| prep_time_min | Food preparation time in minutes |
| rider_load | Number of orders assigned to the delivery rider |
| weather | Weather condition: clear, rain or heavy_rain, with missing values |
| payment_mode | Payment method: card, cod, upi or wallet |
| promo_used | Whether a promotion was used (0 or 1) |
| delivery_time_min | Actual delivery time in minutes; regression target |
| cancelled | Order cancellation status (0 or 1); classification target |
| refund_issued | Whether a refund was issued; post-outcome variable excluded from predictive features |

### Other datasets

| File | Description |
|---|---|
| restaurants.csv | Restaurant details, including cuisine, rating, preparation time and price tier |
| customers.csv | Customer ordering behaviour and spending characteristics |
| interactions.csv | User-restaurant ratings used for recommendation modelling |
| tickets.csv | Customer support ticket text and category labels |
| help_center.json | Knowledge base containing 18 support documents |
| golden_set.json | 16 evaluation questions with expected document identifiers |
| anomaly_truth.csv | Ground-truth identifiers for 120 injected anomalous orders |
| train.csv | Cleaned training dataset containing 9,568 rows before imputation |
| test.csv | Cleaned testing dataset containing 2,392 rows before imputation |
| train_imputed.csv | Training dataset after missing-value imputation |
| test_imputed.csv | Testing dataset imputed using training-set statistics |

The processed datasets also contain is_value_outlier, a flag identifying order values outside the training-set IQR fences.

## Part A: Data Cleaning and Statistical Analysis

- Removed 400 duplicate records and 40 invalid records.
- Standardised city names, timestamps and order values.
- Retained 11,960 valid orders.
- Performed an 80/20 stratified train-test split using random seed 42.
- Calculated outlier thresholds using training data only.
- Flagged and retained 124 training and 30 testing outliers.
- Imputed missing values using training-set statistics.
- Verified Pandas and NumPy calculations.
- Performed exploratory data analysis and data quality assessment.
- Conducted statistical hypothesis testing.

### Key Findings

- Mean delivery time: 53.9166 minutes.
- Distance has the strongest observed correlation with delivery time.
- Delivery time distributions differ significantly between clear and rainy weather.
- No statistically significant delivery time difference was detected across the five cities.
- Payment mode and cancellation status have a statistically significant association.
- The 95% confidence interval for mean delivery time is 53.6249 to 54.2083 minutes.

Detailed results are available in [Part A Data Audit](reports/partA_data_audit.md).


## Part B – Stage 1: Delivery Time Prediction (ETA)

This stage develops and evaluates machine learning regression models for predicting food delivery duration.

### Models Evaluated

- Linear Regression
- K-Nearest Neighbours
- Ridge Regression
- Lasso Regression
- ElasticNet
- Random Forest
- XGBoost

### Final Model Performance

| Metric | Result |
|---|---:|
| Selected model | Lasso |
| Alpha | 0.01 |
| Baseline test RMSE | 14.7496 minutes |
| Final test RMSE | 4.9162 minutes |
| Test MAE | 3.5292 minutes |
| Test R-squared | 0.8889 |
| RMSE improvement | 66.6693% |
| Experiment records | 77 |
| Model artifact size | 0.0076 MB |

The selected model exceeds the required 30% RMSE improvement over the baseline.

### Run ETA Training and Diagnostics

Execute the following commands from the repository root in PowerShell with the virtual environment activated:

```powershell
$env:PYTHONPATH = "."
python scripts/partB_eta_model.py
python scripts/partB_eta_diagnostics.py
```

### Deliverables

| File | Purpose |
|---|---|
| `src/features.py` | Feature engineering |
| `src/preprocessing.py` | Model preprocessing |
| `scripts/partB_eta_model.py` | Model training, tuning and evaluation |
| `scripts/partB_eta_diagnostics.py` | Residual and segment analysis |
| `experiments/experiment_log.csv` | Experiment tracking |
| `models/eta_pipeline.joblib` | Saved ETA prediction pipeline |
| `reports/partB_eta_model.md` | Detailed evaluation report |
| `docs/model_card_eta.md` | Model documentation |
| `docs/verification_log.md` | Verification evidence |

### Status

Offline ETA model development and evaluation are complete. Production serving and monitoring will be implemented in Part E.

---

## Part B – Stage 2: Cancellation Risk Prediction

**Status:** Coding and local verification completed.

This stage develops a binary classification model to predict order cancellation using leakage-safe features, class imbalance handling, cross-validation, business cost optimization and model explainability.

### Implemented Tasks

| Task | Description | Status |
|---|---|---|
| 9 | Class imbalance and dummy baseline | Completed |
| 10 | Leakage audit | Completed |
| 11 | Default and balanced logistic regression | Completed |
| 12 | Resampling inside cross-validation | Completed |
| 13 | Decision tree and pruning | Completed |
| 14 | Business cost threshold tuning | Completed |
| 15 | SHAP explainability | Completed |
| 16 | Final cancellation pipeline serialization | Completed |

### Final Model Results

| Metric | Value |
|---|---:|
| Selected model | Default Logistic Regression |
| Training rows | 9568 |
| Test rows | 2392 |
| Mean CV PR-AUC | 0.264956 |
| Test PR-AUC | 0.333148 |
| Test ROC-AUC | 0.804605 |
| Selected threshold | 0.13 |
| Precision at tuned threshold | 0.256329 |
| Recall at tuned threshold | 0.515924 |
| Model size | 3660 bytes |

### Business Impact

| Metric | Default Threshold | Tuned Threshold |
|---|---:|---:|
| Decision threshold | 0.50 | 0.13 |
| Missed cancellations | 144 | 76 |
| Detected cancellations | 13 | 81 |
| Cost per 1000 orders (INR) | 7267.98 | 5286.37 |

- Estimated cost savings per 1000 orders: INR 1981.61.
- Estimated business cost reduction: 27.26%.
- Threshold selection used training out-of-fold predictions only.
- Test data was not used for model or threshold selection.

### Explainability

Weighted XGBoost was used as a separate SHAP explanation model.

Global feature importance and local explanations were generated for the highest-risk, median-risk and lowest-risk orders.

All three SHAP additivity checks passed.

Default Logistic Regression remains the selected cancellation prediction model.

### Reproduce Cancellation Risk Results

Run from the repository root with the virtual environment activated.

Windows PowerShell:

```powershell
$env:PYTHONPATH = "."
python scripts/partB_cancel_risk.py
```

Linux/macOS:

```bash
PYTHONPATH=. python scripts/partB_cancel_risk.py
```

### Stage 2 Deliverables

| File | Purpose |
|---|---|
| scripts/partB_cancel_risk.py | Cancellation risk training and evaluation |
| models/cancel_pipeline.joblib | Saved cancellation prediction pipeline |
| models/cancel_threshold.json | Optimized decision threshold configuration |
| reports/partB_cancel_risk.md | Detailed cancellation risk analysis |
| docs/model_card_cancel_risk.md | Model documentation and limitations |
| docs/verification_log.md | Local execution verification records |

### Security and Responsible AI

- Outcome-dependent features are excluded from the final predictive feature set.
- SMOTE is applied inside training folds only.
- Serialized models must only be loaded from trusted sources.
- Risk predictions should support operational review rather than automatic order cancellation.
- Production readiness requires additional API, fairness, monitoring and drift checks.

All Tasks 9–16 passed during local execution.

### Stage 3 - Neural Network Challenger

Run:

python scripts/partB_neural_challenger.py

The PyTorch neural network uses two hidden layers,
Batch Normalization, ReLU activation, weighted binary
cross-entropy loss and the Adam optimizer.

Training uses mini-batches, learning rate scheduling
and early stopping.

The best checkpoint is saved to:

- models/cancel_mlp.pt

The training history and model comparison are saved to:

- reports/partB_neural_challenger.md

Default Logistic Regression is recommended for
production deployment at threshold 0.13 because it
achieved better predictive performance and lower
operating cost on the held-out test set.
## Part C - Customer Intelligence

Run these scripts in order from the project root:

    $env:PYTHONPATH = "."
    python scripts/partC_customer_intelligence.py
    python scripts/partC_anomaly_detection.py
    python scripts/partC_restaurant_recommendation.py

### Key Results

- Optimal customer cluster count: 3
- Highest Dunn index: 0.334182
- Customer segment sizes: 338, 842 and 620
- PCA components required for 95% variance: 3
- Z-score anomaly detection F1: 1.000000
- IQR anomaly detection F1: 0.869565
- Isolation Forest F1: 0.975000
- Rating matrix sparsity: 91.78%
- Global-mean RMSE: 1.175105
- Item-based RMSE: 1.005450
- RMSE reduction: approximately 14.44%

Detailed results: [Part C Report](reports/partC_customer_intelligence.md)


## Part D - Support Assistant

### Task 1 - Prompt-Engineered Ticket Triage

Run from the project root:

    $env:PYTHONPATH = "."
    python scripts/partD_ticket_triage.py

### Backend

A deterministic rule-based stub is used instead of
a local language model because of limited available RAM.

The implementation uses keyword matching, example-based
token similarity and strict JSON category validation.
No language model inference is performed.

### Evaluation Results

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Evaluation tickets | 100 | 100 |
| Accuracy | 72% | 84% |
| Invalid-output rate | 28% | 0% |

- Accuracy improvement: 12 percentage points.
- Random seed: 42.
- Few-shot examples: 6, one per category.
- Overlapping evaluation and example texts: 0.

Detailed results: [Part D Report](reports/partD_support_assistant.md)

### Part D - Retrieval Index

The support assistant uses the open-source sentence-transformers/all-MiniLM-L6-v2 model on CPU to generate normalized 384-dimensional embeddings.

All 18 help-centre policies are indexed with their policy identifiers in a persistent ChromaDB collection using cosine distance and category metadata.

Rebuild the retrieval index from the repository root:

```powershell
$env:PYTHONPATH = "."
python scripts/partD_build_index.py
```

The embedding model is downloaded on first use and cached locally. No paid API or Hugging Face access token is required.

The generated chroma_store/ database is excluded from version control and can be recreated using the index-building script.

### Part D — Retrieval Strategy Evaluation

Run from the repository root:

```powershell
$env:PYTHONPATH = "."
python scripts/partD_retrieval_evaluation.py
```

The evaluation compares dense, BM25, hybrid reciprocal rank fusion and cross-encoder reranking on 16 golden questions.

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Cross-encoder: `cross-encoder/ms-marco-MiniLM-L6-v2`
- Reciprocal rank fusion constant: 60
- Selected strategy: Hybrid with cross-encoder reranking
- Hit Rate at 3: 87.50%
- Mean Reciprocal Rank: 0.861979
- Top 10 misses: 0

Both retrieval models run locally without a paid API.

### Part D - Task 4: RAG Implementation

Implemented a grounded customer support assistant using hybrid retrieval with cross-encoder reranking, top-three policy context, deterministic extractive answer generation, policy citations, and a cosine-similarity refusal guardrail.

**Evaluation results**

| Metric | Result |
|---|---:|
| Selected similarity threshold | 0.30 |
| Golden questions answered | 16/16 |
| Correct policy source rate | 81.25% |
| Out-of-scope refusal rate | 62.50% |
| Combined correct-behaviour rate | 87.50% |
| Far-domain refusal rate | 100% |
| Near-domain refusal rate | 25% |

**Implementation files**

- `app/rag.py`
- `prompts/rag_answer.txt`
- `data/oos_questions.json`
- `models/rag_threshold.json`
- `scripts/partD_rag_evaluation.py`

**Reproduce the evaluation**

```bash
python scripts/partD_rag_evaluation.py
```

The implementation uses a deterministic generation stub rather than an external generative LLM. Retrieval and refusal limitations are documented in `reports/partD_support_assistant.md`.


### Part D - Input and Output Guardrails

Implemented a two-level prompt-injection guard, harmful-content response policy and output sanitization for personal data and unauthorized links.

| Evaluation | Result |
|---|---:|
| Keyword guard accuracy | 60% |
| Security classifier stub accuracy | 95% |
| Combined input guard accuracy | 85% |
| Combined input guard recall | 90% |
| Harmful content policy tests | 6/6 |
| Output guard tests | 8/8 |

Reproduce the evaluations from the repository root with PYTHONPATH set to the repository root:

```bash
python scripts/partD_guardrail_evaluation.py
python scripts/partD_harmful_content.py
python scripts/partD_output_guard.py
```

Known limitations include keyword false positives, missed injection attempts and the limited coverage of pattern-based sanitization.


### Assistant Evaluation

```bash
python scripts/partD_judge_evaluation.py
python scripts/partD_human_judge_comparison.py
```

- Golden questions evaluated: 16.
- Judge overall mean score: 4.00/5.
- Human evaluation sample: 8 answers.
- Mean absolute difference: 0.375.
- Exact agreement: 75%
- Agreement within one point: 87.5%.
- Judge implementation: deterministic overlap-based stub.