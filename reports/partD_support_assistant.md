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
