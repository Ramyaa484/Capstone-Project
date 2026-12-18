import json
from pathlib import Path

import pandas as pd

from app.retrieval import PolicyRetriever


GOLDEN_PATH = Path("data/golden_set.json")

METHODS = {
    "Dense": "dense",
    "BM25": "bm25",
    "Hybrid": "hybrid",
    "Reranked": "rerank",
}


def get_rank(results, expected_id):
    if expected_id in results:
        return results.index(expected_id) + 1
    return 0


def hit_rate_at_3(ranks):
    return sum(1 <= rank <= 3 for rank in ranks) / len(ranks)


def mean_reciprocal_rank(ranks):
    return sum(
        1 / rank if rank > 0 else 0
        for rank in ranks
    ) / len(ranks)


def main():
    print("PART D - TASK 3: RETRIEVAL EVALUATION")

    golden = json.loads(
        GOLDEN_PATH.read_text(encoding="utf-8-sig")
    )

    assert len(golden) == 16

    assert get_rank(["A", "B"], "B") == 2
    assert get_rank(["A", "B"], "C") == 0

    assert abs(
        hit_rate_at_3([1, 3, 4, 0]) - 0.5
    ) < 1e-9

    assert abs(
        mean_reciprocal_rank([1, 2, 0]) - 0.5
    ) < 1e-9

    print("Metric formula verification PASSED")
    print("Golden questions:", len(golden))

    retriever = PolicyRetriever()

    rows = []

    for number, item in enumerate(golden, start=1):
        question = item["question"]
        expected_id = item["expected_doc_id"]

        row = {
            "Question_No": number,
            "Question": question,
            "Expected_Doc_ID": expected_id,
        }

        for label, method in METHODS.items():
            results = retriever.retrieve(
                question,
                method,
                top_k=10,
            )

            assert len(results) <= 10
            assert len(results) == len(set(results))

            row[label] = get_rank(
                results,
                expected_id,
            )

        rows.append(row)

        print(f"Evaluated question {number}/16")

    rank_table = pd.DataFrame(rows)

    assert len(rank_table) == 16

    print("\nPER-QUESTION RANK TABLE")

    display_table = rank_table.copy()

    for label in METHODS:
        display_table[label] = (
            display_table[label]
            .astype(object)
            .replace(0, "miss")
        )

    print(display_table.to_string(index=False))

    metrics = []

    for label in METHODS:
        ranks = rank_table[label].tolist()

        metrics.append({
            "Retriever": label,
            "Hit_Rate_at_3": hit_rate_at_3(ranks),
            "MRR": mean_reciprocal_rank(ranks),
            "Misses": ranks.count(0),
        })

    metrics_table = pd.DataFrame(metrics)

    print("\nRETRIEVAL METRICS")
    print(metrics_table.to_string(index=False))

    print("\nFAILURE ANALYSIS CANDIDATES")

    for row in rows:
        failures = [
            label
            for label in METHODS
            if row[label] == 0 or row[label] > 3
        ]

        if failures:
            print("\nQuestion:", row["Question"])
            print("Expected:", row["Expected_Doc_ID"])

            for label in METHODS:
                rank = row[label]
                print(
                    label,
                    ":",
                    rank if rank > 0 else "miss",
                )

    print("\nGolden-set count verification PASSED")
    print("Retrieval numerical verification PASSED")


if __name__ == "__main__":
    main()