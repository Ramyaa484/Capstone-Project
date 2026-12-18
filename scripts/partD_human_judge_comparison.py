import json
from pathlib import Path
from statistics import mean

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

JUDGE_RESULTS_PATH = (
    ROOT / "reports" /"partD_judge_results.json"
)

OUTPUT_PATH = (
    ROOT / "reports" / "partD_human_judge_results.json"
)

# Manually assigned human accuracy scores
HUMAN_SCORES = {
    1: 1,
    2: 5,
    3: 3,
    4: 4,
    5: 1,
    6: 5,
    7: 5,
    8: 5,
}


def main():
    print("PART D - TASK 6: HUMAN VS JUDGE COMPARISON")

    judge_results = json.loads(
        JUDGE_RESULTS_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    judge_by_id = {
        record["question_id"]: record
        for record in judge_results
    }

    assert len(judge_results) == 16
    assert len(judge_by_id) == 16
    assert len(HUMAN_SCORES) == 8

    rows = []

    for question_id, human_score in HUMAN_SCORES.items():

        record = judge_by_id[question_id]

        judge_score = record["judge"]["accuracy"]["score"]

        assert 1 <= human_score <= 5
        assert 1 <= judge_score <= 5

        difference = abs(human_score - judge_score)

        rows.append({
            "question_id": question_id,
            "question": record["question"],
            "human_accuracy": human_score,
            "judge_accuracy": judge_score,
            "absolute_difference": difference,
            "within_one_point": difference <= 1,
            "exact_agreement": difference == 0,
        })

    total = len(rows)

    mean_human = mean(
        row["human_accuracy"] for row in rows
    )

    mean_judge = mean(
        row["judge_accuracy"] for row in rows
    )

    mean_absolute_difference = mean(
        row["absolute_difference"] for row in rows
    )

    within_one_count = sum(
        row["within_one_point"] for row in rows
    )

    exact_count = sum(
        row["exact_agreement"] for row in rows
    )

    within_one_percent = (
        within_one_count / total * 100
    )

    exact_percent = (
        exact_count / total * 100
    )

    comparison = pd.DataFrame(rows)

    print("\nHUMAN VS JUDGE COMPARISON TABLE")
    print("-" * 70)

    print(
        comparison[
            [
                "question_id",
                "human_accuracy",
                "judge_accuracy",
                "absolute_difference",
                "within_one_point",
            ]
        ].to_string(index=False)
    )

    print("\nSUMMARY METRICES")
    print("-" * 50)

    print("Questions evaluated:", total)

    print(
        f"Mean human accuracy: {mean_human:.6f}"
    )

    print(
        f"Mean judge accuracy: {mean_judge:.6f}"
    )

    print(
        f"Mean absolute difference: "
        f"{mean_absolute_difference:.6f}"
    )

    print(
        f"Within one point: "
        f"{within_one_count}/{total}"
    )

    print(
        f"Agreement within one point: "
        f"{within_one_percent:.2f}%"
    )

    print(
        f"Exact agreement: {exact_count}/{total}"
    )

    print(
        f"Exact agreement percentage: "
        f"{exact_percent:.2f}%"
    )

    print("\nDISAGREEMENT ANALYSIS")

    for row in rows:
        if row["absolute_difference"] > 0:
            print(
                f"Question {row['question_id']}: "
                f"Human={row['human_accuracy']}, "
                f"Judge={row['judge_accuracy']}, "
                f"Difference={row['absolute_difference']}"
            )

    results = {
        "sample_selection": (
            "First eight golden questions, "
            "selected for diagnostic evaluation"
        ),
        "judge_type": "Deterministic heuristic stub",
        "questions_evaluated": total,
        "mean_human_accuracy": mean_human,
        "mean_judge_accuracy": mean_judge,
        "mean_absolute_difference": (
            mean_absolute_difference
        ),
        "within_one_point_count": within_one_count,
        "within_one_point_percent": within_one_percent,
        "exact_agreement_count": exact_count,
        "exact_agreement_percent": exact_percent,
        "comparison": rows,
    }

    # Verify calculations against the observed results.
    assert total == 8
    assert mean_human == 3.625
    assert mean_judge == 3.5
    assert mean_absolute_difference == 0.375
    assert within_one_count == 7
    assert exact_count == 6

    OUTPUT_PATH.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nHuman score count verification PASSED")
    print("Score range verification PASSED")
    print("Agreement calculation verification PASSED")
    print("Mean absolute difference verification PASSED")

    print("\nResults saved:", OUTPUT_PATH)

    print(
        "Human versus judge comparison "
        "completed successfully"
    )


if __name__ == "__main__":
    main()