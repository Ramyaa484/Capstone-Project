import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    root_mean_squared_error,
)



ROOT = Path(__file__).resolve().parents[1]

EXPECTED_FEATURE_COUNT = 32
MINORITY_THRESHOLD = 0.05
MINIMUM_RMSE_IMPROVEMENT = 0.30
MINIMUM_PR_AUC_MULTIPLIER = 2.0



def check(condition, reason):
    passed = bool(condition)
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {reason}")
    return passed



def data_quality_gate(train, pipelines, minority_threshold):
    print("\nGATE 1: DATA QUALITY")
    print("-" * 60)

    results = []

    target = train["cancelled"]
    classes = set(target.dropna().unique())

    results.append(
        check(
            classes == {0, 1} and not target.isna().any(),
            f"Binary cancellation target: {classes}",
        )
    )

    minority_share = target.value_counts(
        normalize=True
    ).min()

    results.append(
        check(
            minority_share >= minority_threshold,
            f"Minority share: {minority_share:.4%}; "
            f"minimum: {minority_threshold:.2%}",
        )
    )

    for name, pipeline in pipelines.items():

        transformed = np.asarray(
            pipeline[:-1].transform(train),
            dtype=float,
        )

        missing_count = int(np.isnan(transformed).sum())

        results.append(
            check(
                np.isfinite(transformed).all(),
                f"{name}: missing values after "
                f"preprocessing = {missing_count}; "
                "all values must be finite",
            )
        )

        feature_count = transformed.shape[1]

        results.append(
            check(
                feature_count == EXPECTED_FEATURE_COUNT,
                f"{name}: feature count = {feature_count}; "
                f"expected = {EXPECTED_FEATURE_COUNT}",
            )
        )

        feature_names = pipeline.named_steps[
            "preprocessing"
        ].get_feature_names_out()

        constant_mask = np.all(
            transformed == transformed[0],
            axis=0,
        )

        constant_features = feature_names[
            constant_mask
        ].tolist()

        results.append(
            check(
                len(constant_features) == 0,
                f"{name}: constant features = "
                f"{constant_features}",
            )
        )

    passed = all(results)

    print(
        "DATA QUALITY GATE:",
        "PASSED" if passed else "FAILED",
    )

    return passed



def model_quality_gate(
    train,
    test,
    eta_predictions,
    cancel_probabilities,
):
    print("\nGATE 2: MODEL QUALITY")
    print("-" * 60)

    results = []

    actual_eta = test["delivery_time_min"]
    actual_cancel = test["cancelled"]

    baseline_predictions = np.full(
        len(test),
        train["delivery_time_min"].mean(),
    )

    baseline_rmse = root_mean_squared_error(
        actual_eta,
        baseline_predictions,
    )

    print(f"Baseline RMSE: {baseline_rmse:.6f}")

    eta_valid = np.isfinite(eta_predictions).all()

    if eta_valid and baseline_rmse > 0:

        model_rmse = root_mean_squared_error(
            actual_eta,
            eta_predictions,
        )

        improvement = 1 - model_rmse / baseline_rmse

        print(f"Model RMSE: {model_rmse:.6f}")

        results.append(
            check(
                improvement >= MINIMUM_RMSE_IMPROVEMENT,
                f"RMSE improvement: {improvement:.4%}; "
                "minimum: 30%",
            )
        )

    else:
        results.append(
            check(False, "Invalid ETA predictions or baseline")
        )

    positive_rate = actual_cancel.mean()

    minimum_pr_auc = (
        MINIMUM_PR_AUC_MULTIPLIER * positive_rate
    )

    probabilities_valid = (
        np.isfinite(cancel_probabilities).all()
        and np.all(cancel_probabilities >= 0)
        and np.all(cancel_probabilities <= 1)
    )

    results.append(
        check(
            probabilities_valid,
            "Cancellation probabilities are finite "
            "and between 0 and 1",
        )
    )

    print(f"Test positive rate: {positive_rate:.6f}")
    print(f"Minimum PR-AUC: {minimum_pr_auc:.6f}")

    if probabilities_valid:

        pr_auc = average_precision_score(
            actual_cancel,
            cancel_probabilities,
        )

        results.append(
            check(
                pr_auc >= minimum_pr_auc,
                f"Cancellation PR-AUC: {pr_auc:.6f}; "
                f"minimum: {minimum_pr_auc:.6f}",
            )
        )

    else:
        results.append(
            check(False, "Cannot calculate valid PR-AUC")
        )

    passed = all(results)

    print(
        "MODEL QUALITY GATE:",
        "PASSED" if passed else "FAILED",
    )

    return passed



def output_quality_gate(
    eta_predictions,
    cancel_labels,
):
    print("\nGATE 3: OUTPUT QUALITY")
    print("-" * 60)

    results = []

    unique_labels = np.unique(cancel_labels)

    results.append(
        check(
            np.isin(cancel_labels, [0, 1]).all(),
            f"Cancellation labels: {unique_labels.tolist()}",
        )
    )

    results.append(
        check(
            np.isfinite(eta_predictions).all()
            and np.all(eta_predictions > 0),
            "All ETA predictions are finite and positive; "
            f"minimum ETA = {eta_predictions.min():.6f}",
        )
    )

    passed = all(results)

    print(
        "OUTPUT QUALITY GATE:",
        "PASSED" if passed else "FAILED",
    )

    return passed



def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--simulate-failure",
        action="store_true",
        help="Make a training feature constant in memory",
    )

    parser.add_argument(
        "--minority-threshold",
        type=float,
        default=MINORITY_THRESHOLD,
    )

    args = parser.parse_args()

    if not 0 <= args.minority_threshold <= 0.5:
        parser.error(
            "Minority threshold must be between 0 and 0.5"
        )

    print("PART E TASK 3: MLOPS RELEASE GATES")
    print("=" * 60)

    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")

    eta_pipeline = joblib.load(
        ROOT / "models/eta_pipeline.joblib"
    )

    cancel_pipeline = joblib.load(
        ROOT / "models/cancel_pipeline.joblib"
    )

    with open(
        ROOT / "models/cancel_threshold.json",
        encoding="utf-8",
    ) as file:
        threshold = float(json.load(file)["threshold"])

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid cancellation threshold")

    print(f"Training rows: {len(train)}")
    print(f"Test rows: {len(test)}")
    print(f"Cancellation threshold: {threshold}")

    gate_train = train.copy()

    if args.simulate_failure:
        print("\nDELIBERATE FAILURE MODE ENABLED")
        gate_train["items"] = 1
        print("Training feature 'items' made constant.")
        print("Original dataset remains unchanged.")

    pipelines = {
        "ETA": eta_pipeline,
        "Cancellation": cancel_pipeline,
    }

    data_passed = data_quality_gate(
        gate_train,
        pipelines,
        args.minority_threshold,
    )

    eta_predictions = eta_pipeline.predict(test)

    positive_index = list(
        cancel_pipeline.classes_
    ).index(1)

    cancel_probabilities = cancel_pipeline.predict_proba(
        test
    )[:, positive_index]

    cancel_labels = (
        cancel_probabilities >= threshold
    ).astype(int)

    model_passed = model_quality_gate(
        train,
        test,
        eta_predictions,
        cancel_probabilities,
    )

    output_passed = output_quality_gate(
        eta_predictions,
        cancel_labels,
    )

    print("\nRELEASE GATE SUMMARY")
    print("=" * 60)

    gates = {
        "Data quality": data_passed,
        "Model quality": model_passed,
        "Output quality": output_passed,
    }

    for name, passed in gates.items():
        print(
            f"{name}: "
            f"{'PASSED' if passed else 'FAILED'}"
        )

    print(
        "\nThe minority-share threshold is configurable "
        "because naturally rare events may require a lower "
        "threshold supported by domain knowledge."
    )

    if all(gates.values()):
        print("\nOVERALL RELEASE STATUS: PASSED")
        return 0

    print("\nOVERALL RELEASE STATUS: FAILED")
    return 1



if __name__ == "__main__":
    sys.exit(main())