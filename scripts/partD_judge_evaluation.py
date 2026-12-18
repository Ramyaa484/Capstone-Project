import json
from pathlib import Path

import pandas as pd

from app.judge import judge_answer, DIMENSIONS

from app.rag import (
    answer,
    load_policies,
    load_threshold,
    get_retriever,
    RETRIEVAL_METHOD,
    CONTEXT_TOP_K,
)


ROOT = Path(__file__).resolve().parents[1]


def main():
    print("PART D - TASK 6: ASSISTANT EVALUATION")

    golden = json.loads(
        (ROOT / "data" / "golden_set.json").read_text(
            encoding="utf-8-sig"
        )
    )

    assert len(golden) == 16

    policies = load_policies()
    threshold = load_threshold()
    retriever = get_retriever()

    rows = []
    detailed_results = []

    print("Golden questions:", len(golden))
    print("Selected threshold:", threshold)
    print("Retrieval method:", RETRIEVAL_METHOD)

    for index, record in enumerate(golden, start=1):

        question = record["question"]
        expected_id = record["expected_doc_id"]

        retrieved_ids = retriever.retrieve(
            question,
            method=RETRIEVAL_METHOD,
            top_k=CONTEXT_TOP_K,
        )

        retrieval_hit = expected_id in retrieved_ids

        result = answer(
            question,
            threshold=threshold,
        )

        reference = policies[expected_id]

        context = "\n\n".join(
            policies[doc_id]
            for doc_id in retrieved_ids
        ) if result["threshold_passed"] else ""

        scores = json.loads(
            judge_answer(
                question=question,
                answer=result["answer"],
                reference=reference,
                context=context,
                refused=result["refused"],
            )
        )

        assert set(scores) == set(DIMENSIONS)

        for dimension in DIMENSIONS:
            assert 1 <= scores[dimension]["score"] <= 5
            assert scores[dimension]["reason"]

        threshold_outcome = (
            "PASS"
            if result["threshold_passed"]
            else "REFUSE"
        )

        row = {
            "Question": index,
            "Expected_Doc": expected_id,
            "Hit_at_3": "Yes" if retrieval_hit else "No",
            "Threshold": threshold_outcome,
            "Refused": result["refused"],
        }

        for dimension in DIMENSIONS:
            row[dimension] = scores[dimension]["score"]

        rows.append(row)

        detailed_results.append({
            "question_id": index,
            "question": question,
            "expected_doc_id": expected_id,
            "reference": reference,
            "retrieved_ids": retrieved_ids,
            "retrieval_hit_at_3": retrieval_hit,
            "threshold_outcome": threshold_outcome,
            "answer": result["answer"],
            "sources": result["sources"],
            "judge": scores,
        })

        print(f"\nQUESTION {index}")
        print("Question:", question)
        print("Expected document:", expected_id)
        print("Retrieved documents:", retrieved_ids)
        print("Retrieval hit at 3:", retrieval_hit)
        print("Threshold outcome:", threshold_outcome)
        print("Reference:", reference)
        print("Assistant answer:", result["answer"])
        print("Judge accuracy:", scores["accuracy"]["score"])

    results = pd.DataFrame(rows)

    print("\nCOMPONENT-WISE FAILURE TABLE")
    print("-" * 70)
    print(results.to_string(index=False))

    print("\nMEAN JUDGE SCORES")
    print("-" * 40)

    for dimension in DIMENSIONS:
        mean_score = results[dimension].mean()
        print(f"{dimension}: {mean_score:.6f}")

    overall_mean = results[list(DIMENSIONS)].to_numpy().mean()

    print(f"Overall mean: {overall_mean:.6f}")

    print("\nFAILURE ANALYSIS")

    for row in rows:
        if row["accuracy"] < 4:
            if row["Threshold"] == "REFUSE":
                reason = "Threshold rejected golden question"
            elif row["Hit_at_3"] == "No":
                reason = "Expected document missing from top 3"
            elif row["Refused"]:
                reason = "Answer generation refused"
            else:
                reason = "Answer selection or judge mismatch"

            print(
                f"Question {row['Question']}: {reason}"
            )

    output_path = ROOT / "reports" / "partD_judge_results.json"

    output_path.write_text(
        json.dumps(
            detailed_results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    assert len(results) == 16
    assert len(detailed_results) == 16

    print("\nGolden dataset verification PASSED")
    print("Judge score range verification PASSED")
    print("Component-wise table verification PASSED")
    print("Detailed results saved:", output_path)
    print("Assistant judge evaluation completed successfully")


if __name__ == "__main__":
    main()