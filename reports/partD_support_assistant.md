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