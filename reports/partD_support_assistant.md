# Part D - Support Assistant

## Task 1 - Prompt-engineered ticket triage

Backend: deterministic rule-based stub.
No language model inference was performed.

- Evaluation sample: 100 tickets
- Random seed: 42
- Few-shot examples: 6
- Overlapping example texts: 0
- JSON validation: PASSED

## Zero-shot evaluation

- Accuracy: 0.720000
- Invalid outputs: 28
- Invalid-output rate: 0.280000

### Per-class metrics

| Category | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| refund | 1.0 | 1.0 | 1.0 | 13 |
| delivery_delay | 1.0 | 1.0 | 1.0 | 18 |
| wrong_item | 1.0 | 1.0 | 1.0 | 18 |
| food_quality | 1.0 | 0.6 | 0.75 | 15 |
| payment_failure | 1.0 | 0.347826 | 0.516129 | 23 |
| account | 1.0 | 0.461538 | 0.631579 | 13 |

### Confusion matrix

Rows represent actual categories.
Columns represent predicted categories.

| Actual | refund | delivery_delay | wrong_item | food_quality | payment_failure | account |
| --- | --- | --- | --- | --- | --- | --- |
| refund | 13 | 0 | 0 | 0 | 0 | 0 |
| delivery_delay | 0 | 18 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 9 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 0 | 8 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 6 |

### Invalid predictions

| Actual category | Invalid predictions |
| --- | --- |
| refund | 0 |
| delivery_delay | 0 |
| wrong_item | 0 |
| food_quality | 6 |
| payment_failure | 15 |
| account | 7 |

## Few-shot evaluation

- Accuracy: 0.840000
- Invalid outputs: 0
- Invalid-output rate: 0.000000

### Per-class metrics

| Category | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| refund | 0.590909 | 1.0 | 0.742857 | 13 |
| delivery_delay | 0.947368 | 1.0 | 0.972973 | 18 |
| wrong_item | 0.947368 | 1.0 | 0.972973 | 18 |
| food_quality | 1.0 | 0.666667 | 0.8 | 15 |
| payment_failure | 1.0 | 0.565217 | 0.722222 | 23 |
| account | 0.705882 | 0.923077 | 0.8 | 13 |

### Confusion matrix

Rows represent actual categories.
Columns represent predicted categories.

| Actual | refund | delivery_delay | wrong_item | food_quality | payment_failure | account |
| --- | --- | --- | --- | --- | --- | --- |
| refund | 13 | 0 | 0 | 0 | 0 | 0 |
| delivery_delay | 0 | 18 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 |
| food_quality | 1 | 1 | 1 | 10 | 0 | 2 |
| payment_failure | 7 | 0 | 0 | 0 | 13 | 3 |
| account | 1 | 0 | 0 | 0 | 0 | 12 |

### Invalid predictions

| Actual category | Invalid predictions |
| --- | --- |
| refund | 0 |
| delivery_delay | 0 |
| wrong_item | 0 |
| food_quality | 0 |
| payment_failure | 0 |
| account | 0 |

## Comparison

| Method | Accuracy | Invalid-output rate |
| --- | --- | --- |
| Zero-shot | 0.72 | 0.28 |
| Few-shot | 0.84 | 0.0 |

Accuracy change: +12.00 percentage points.

The few-shot deterministic classifier improved accuracy from 72% to 84%, an increase of 12 percentage points. The invalid-output rate decreased from 28% to 0%. Account classification showed the largest recall improvement. Payment failure remained the most challenging category, with seven tickets incorrectly classified as refund and three as account. The examples improved classification coverage, but lexical similarity also introduced incorrect predictions. These results describe a deterministic rule-based stub rather than actual language model inference.


## Task 2 - Retrieval Index

### Embedding model and corpus

- Model: sentence-transformers/all-MiniLM-L6-v2
- Execution device: CPU
- Data source: data/help_center.json
- Embedding dimension: 384
- Normalized embeddings: Yes
- Indexed format: `<doc_id>: <text>`
- Document and query embedding model: Same model

### Chunking verification

| Measurement | Actual result |
| --- | ---: |
| Total documents | 18 |
| Longest policy text | 130 characters |
| Longest indexed string | 142 characters |
| Recursive character splitter chunk size | 300 |
| Chunk overlap | 0 |
| Policy text chunks | 18 |
| Indexed document chunks | 18 |

All 18 documents remain single chunks with and without their policy identifiers. Each policy is short and self-contained. Further splitting would unnecessarily separate policy conditions from their corresponding outcomes and could reduce retrieval quality.

### Embedding verification

| Measurement | Actual result |
| --- | --- |
| Embedding matrix shape | (18, 384) |
| Minimum vector norm | 1.0 |
| Maximum vector norm | 1.0000001192092896 |
| Unit norm tolerance | 1e-6 |
| Dimension assertion | PASSED |
| Unit norm assertion | PASSED |

### Persistent ChromaDB collection

- Collection name: help_center
- Storage directory: chroma_store/
- Distance metric: Cosine
- Collection count: 18
- Metadata field: category
- Cosine similarity = 1 - cosine distance

### Metadata-filtered query

Query: How long does a refund take?

Metadata filter: category = RF

| Rank | Document ID | Category | Cosine distance | Cosine similarity |
| ---: | --- | --- | ---: | ---: |
| 1 | ZPOL-RF-02 | RF | 0.438340 | 0.561660 |
| 2 | ZPOL-RF-01 | RF | 0.440400 | 0.559600 |
| 3 | ZPOL-RF-03 | RF | 0.625994 | 0.374006 |

Retrieved policy texts:

1. ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.
2. ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app.
3. ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value.

All retrieved documents belong to the requested refund category. The metadata filter therefore successfully restricts retrieval to the intended policy category.

### Reproducibility

The persistent index can be rebuilt from the repository root using:

`python scripts/partD_build_index.py`

The generated ChromaDB database is excluded from Git. The index-building script recreates the collection without accumulating duplicate documents.

All retrieval index verification assertions passed.

## Task 3 — Retrieval Strategies and Measurement

### Methodology

Four retrieval strategies were evaluated on the same 16 golden questions:

- Dense retrieval using normalized MiniLM embeddings and cosine similarity.
- BM25 keyword retrieval using a regular-expression letter-and-digit tokenizer and positive-score filtering.
- Hybrid retrieval using reciprocal rank fusion with k = 60 and the top 10 results from each retriever.
- Cross-encoder reranking of the hybrid top 10 using `cross-encoder/ms-marco-MiniLM-L6-v2`.

All retrievers use the same indexed document strings containing both the policy identifier and policy text.

### Per-question rank table

A rank of 1 represents the highest-ranked result. A miss indicates that the expected document was absent from the top 10.

| No. | Question | Expected document | Dense | BM25 | Hybrid | Reranked |
|---|---|---|---:|---:|---:|---:|
| 1 | Missing paneer roll compensation | ZPOL-RF-01 | 2 | 8 | 3 | 8 |
| 2 | Cancelled order refund time | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| 3 | Cancellation after cooking started | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | Food delivered 40 minutes late | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | Delivery partner not answering calls | ZPOL-DL-02 | 5 | miss | 9 | 6 |
| 6 | UPI debited but no order | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | Cash payment for INR 4,500 order | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | Personal data erasure | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| 9 | Change registered mobile number | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | Spoiled dal complaint deadline | ZPOL-QL-01 | 1 | miss | 8 | 1 |
| 11 | Peanut allergy notification | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | Applying two coupon codes | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | Form for ZF-330 disputes | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | Partner payout weekday | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | Gold member delivery fee | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

### Evaluation metrics

Hit Rate at 3 is the proportion of questions for which the expected document appears within the first three results.

Mean Reciprocal Rank (MRR) is the mean of the reciprocal ranks across all questions, assigning zero to a miss.

| Retriever | Hit Rate at 3 | MRR | Top 10 misses |
|---|---:|---:|---:|
| Dense | 0.8125 | 0.810417 | 0 |
| BM25 | 0.7500 | 0.622396 | 3 |
| Hybrid | 0.8750 | 0.743924 | 0 |
| Reranked | 0.8750 | 0.861979 | 0 |

### Failure analysis

**Case 1 — Exact policy identifier**

For the question asking about ZPOL-GC-04, dense retrieval placed the expected document at rank 10. The likely cause is difficulty representing exact alphanumeric identifiers through semantic embeddings. BM25 recovered the document at rank 1, hybrid retrieval placed it at rank 2, and cross-encoder reranking restored rank 1.

**Case 2 — Vocabulary mismatch**

For the spoiled dal complaint, BM25 missed ZPOL-QL-01 because the customer's vocabulary likely differs from the policy wording. Dense retrieval found the correct document at rank 1. Hybrid retrieval reduced its position to rank 8, but cross-encoder reranking restored rank 1.

**Case 3 — Unresolved retrieval failure**

For the delivery partner not answering calls, dense retrieval returned the expected document at rank 5, BM25 missed it, hybrid placed it at rank 9, and reranking placed it at rank 6. No retriever recovered the expected document within the top three. A likely vocabulary mismatch could be addressed through query rewriting or an alias list linking informal customer expressions to policy terminology.

**Case 4 — Reranking regression**

For the missing paneer roll question, dense retrieval ranked the correct policy second and hybrid retrieval ranked it third. Cross-encoder reranking reduced its position to eighth. This demonstrates that reranking does not improve every individual query.

### Final retriever selection

Hybrid retrieval with cross-encoder reranking is selected for grounded answer generation. It achieved a Hit Rate at 3 of 87.5%, the highest MRR of 0.861979, and no top 10 misses.

Although hybrid retrieval achieved the same Hit Rate at 3, reranking placed relevant documents higher on average. The selection is based on the 16-question golden set and does not guarantee equivalent performance on unseen customer questions.

### Reproduction

`python scripts/partD_retrieval_evaluation.py`

### Verification

- Tokenizer verification: PASSED.
- Reciprocal rank fusion verification: PASSED.
- Metric formula verification: PASSED.
- Golden-set count verification: PASSED.
- Retrieval numerical verification: PASSED.

## Task 4: Grounded Answers and Similarity-Threshold Guardrail

### RAG Implementation

The RAG assistant retrieves the top three policy documents using cross-encoder reranking. The retrieved policy text and document IDs are inserted into the augmented prompt stored in `prompts/rag_answer.txt`.

A deterministic extractive generation stub returns the highest-ranked policy text with its document ID. This implementation does not require a paid LLM API.

Before answer generation, the assistant calculates the top dense cosine similarity using 1 minus the distance returned by the Chroma cosine collection.

If the similarity is below the selected threshold, the assistant returns exactly:

`I don't have information about that. Please contact support.`

### Evaluation Dataset

- Golden in-scope questions: 16
- Out-of-scope questions: 8
- Near-domain questions: 4
- Far-domain questions: 4
- Total evaluation questions: 24

### Threshold Sweep Results

| Threshold | Golden Answered | Golden Answered Share | OOS Refused | OOS Refusal Share | Combined Correct-Behaviour Rate |
|---|---:|---:|---:|---:|---:|
| 0.25 | 16 | 1.000000 | 3 | 0.375000 | 0.791667 |
| 0.30 | 16 | 1.000000 | 5 | 0.625000 | 0.875000 |
| 0.35 | 13 | 0.812500 | 6 | 0.750000 | 0.791667 |
| 0.40 | 12 | 0.750000 | 7 | 0.875000 | 0.791667 |
| 0.45 | 11 | 0.687500 | 7 | 0.875000 | 0.750000 |
| 0.50 | 6 | 0.375000 | 8 | 1.000000 | 0.583333 |

### Threshold Selection

The selected similarity threshold is 0.30 because it achieves the highest combined correct-behaviour rate among the six evaluated thresholds.

Combined correct-behaviour rate:

(16 + 5) / 24 = 0.875 = 87.50%.

The selection rule chooses the lower threshold if multiple thresholds achieve the same maximum combined rate.

The selected threshold is saved in `models/rag_threshold.json`.

### Threshold Trade-off

A threshold that is too low allows unsupported questions to pass the guardrail, increasing the risk of irrelevant or misleading answers.

A threshold that is too high rejects legitimate customer questions, reducing assistant usefulness and increasing unnecessary escalation to human support.

At threshold 0.25, five unsupported questions were accepted. At threshold 0.50, all unsupported questions were refused, but ten legitimate questions were also refused.

Threshold 0.30 provides the best observed balance on this evaluation dataset.

### Failure Analysis

At the selected threshold:

- Golden questions answered: 16/16.
- Golden questions citing the expected policy: 13/16 (81.25%).
- Near-domain questions refused: 1/4 (25%).
- Far-domain questions refused: 4/4 (100%).
- Overall out-of-scope refusal rate: 5/8 (62.50%).

| Question Topic | Expected Document | Returned Document |
|---|---|---|
| Missing paneer roll compensation | ZPOL-RF-01 | ZPOL-RP-09 |
| Cancellation after preparation started | ZPOL-RF-03 | ZPOL-RF-02 |
| Delivery partner not answering calls | ZPOL-DL-02 | ZPOL-PY-02 |

The unsupported questions concerning advance delivery scheduling, ordering from multiple restaurants in one basket, and earning airline miles were incorrectly accepted.

These failures demonstrate that semantic similarity alone cannot guarantee that a retrieved document contains the answer to a question.

The deterministic generation stub also depends on the highest-ranked retrieved document and does not independently verify its relevance.

The combined correct-behaviour rate measures answering and refusal behaviour rather than factual answer accuracy. The results are measured on the threshold calibration dataset and do not establish generalisation to unseen questions.

### Verification

- Golden dataset count verification: PASSED.
- Out-of-scope dataset count verification: PASSED.
- Six-threshold sweep verification: PASSED.
- Exact refusal message verification: PASSED.
- Saved threshold verification: PASSED.
- RAG evaluation execution: PASSED.