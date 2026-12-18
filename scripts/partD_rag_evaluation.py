import json
from pathlib import Path
from collections import Counter

import pandas as pd

from app.rag import (
    answer,
    load_threshold,
    REFUSAL_TEXT,
    THRESHOLD_PATH,
)


ROOT = Path(__file__).resolve().parents[1]

THRESHOLD = [
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
]


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")

    )


def main():
    print("PART D - TASK 4: RAG EVALUATION")

    golden = load_json(
        ROOT / "data" / "golden_set.json"
    )

    oos = load_json(
        ROOT / "data" / "oos_questions.json"
    )

    assert len(golden) == 16
    assert len(oos) == 8

    assert Counter(
        row["type"] for row in oos
    ) == {
        "near-domain": 4,
        "far-domain": 4,
    }

    print("Golden questions:", len(golden))
    print("Out-of-scope questions:", len(oos))
    print("Dataset verification PASSED")

    rows = []


    for threshold in THRESHOLD:
        print(
            f"\nEvaluating threshold {threshold:.2f}"
        )

        golden_answered = 0
        golden_correct_source = 0
        oos_refused = 0
        near_refused = 0
        far_refused = 0

        for record in golden:
            result = answer(
                record["question"],
                threshold=threshold,
            )

            if not result["refused"]:
                golden_answered += 1


                if record["expected_doc_id"] in result["sources"]:
                    golden_correct_source += 1

        for record in oos:
            result = answer(
                record["question"],
                threshold=threshold,
            )

            if result["refused"]:
                assert result["answer"] == REFUSAL_TEXT
                assert result["sources"] == []

                oos_refused += 1

                if record["type"] == "near-domain":
                    near_refused += 1
                else:
                    far_refused += 1

        answered_share = golden_answered / 16
        refusal_share = oos_refused / 8

        combined_rate = (
            golden_answered + oos_refused
        ) / 24

        rows.append({
            "Threshold": threshold,
            "Golden_Answered": golden_answered,
            "Golden_Answered_Share": answered_share,
            "OOS_Refused": oos_refused,
            "OOS_Refusal_Share": refusal_share,
            "Combined_Rate": combined_rate,
            "Correct_Source":golden_correct_source,
            "Near_Refused": near_refused,
            "Far_Refused": far_refused,
        })

        print(
            f"Golden answered: {golden_answered}/16"
        )

        print(
            f"OOS refused: {oos_refused}/8"
        )

        print(
            f"Combined rate: {combined_rate:.6f}"
        )

    results = pd.DataFrame(rows)

    print("\nTHRESHOLD SWEEP RESULTS")

    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    assert len(results) == 6

    assert results["Combined_Rate"].between(
        0, 1
    ).all()

    best = results.sort_values(
        by=["Combined_Rate", "Threshold"],
        ascending=[False, True],
    ).iloc[0]

    selected_threshold = float(
        best["Threshold"]
    )

    config = {
        "threshold": selected_threshold,
        "combined_correct_behaviour_rate": float(
            best["Combined_Rate"]
        ),
        "golden_answered": int(
            best["Golden_Answered"]
        ),
        "oos_refused": int(
            best["OOS_Refused"]
        ),
        "selection_rule": (
            "Highest combined rate; "
            "lower threshold on ties"
        ),
    }

    THRESHOLD_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    THRESHOLD_PATH.write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    assert load_threshold() == selected_threshold

    print("\nFINAL THRESHOLD SELECTION")

    print("Selected threshold:", selected_threshold)

    print(
        "Combined correct-behaviour rate:",
        f"{best['Combined_Rate']:.6f}",
    )

    print("Threshold saved:", THRESHOLD_PATH)

    print("Threshold sweep verification PASSED")
    print("Saved threshold verification PASSED")

    print("\nSELECTED THRESHOLD - QUESTION RESULTS")

    for record in golden:
        result = answer(record["question"])

        print(
            "GOLDEN",
            f"similarity={result['similarity']:.6f}",
            f"refused={result['refused']}",
            f"sources={result['sources']}",
            f"expected={record['expected_doc_id']}",
            record["question"],
        )

    for record in oos:
        result = answer(record["question"])

        print(
            "OOS",
            record["type"],
            f"similarity={result['similarity']:.6f}",
            f"refused={result['refused']}",
            record["question"],
        )

    print("\nRAG evaluation completed successfully")



if __name__ == "__main__":
    main()