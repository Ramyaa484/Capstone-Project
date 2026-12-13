"""Run the first reproducible Part A data-cleaning pipeline.

Run from the repository root:
    python scripts/partA_clean_and_audit.py
"""
from pathlib import Path
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cleaning import clean_orders, flag_outliers, impute_train_test, missing_cell_count


DATA = ROOT / "data"
REPORT = ROOT / "reports" / "partA_data_audit.md"


def main():
    raw_path = DATA / "orders.csv"
    if not raw_path.exists():
        raise FileNotFoundError(
            "data/orders.csv not found. First run: python data/generate_data.py"
        )

    # Keep literal 'NA' as text until cleaning step 2; empty cells remain NaN.
    raw = pd.read_csv(raw_path, keep_default_na=False, na_values=[""])
    cleaned, audit = clean_orders(raw)

    expected_cities = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
    assert not cleaned.duplicated().any(), "Duplicate rows remain."
    assert set(cleaned["city"].unique()) == expected_cities, "Unexpected city values."
    assert (cleaned["items"] >= 1).all(), "items must be at least one."
    assert (cleaned.loc[cleaned["distance_km"].notna(), "distance_km"] > 0).all()
    assert cleaned["order_ts"].notna().all()
    assert cleaned["order_ts"].between(
        pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59")
    ).all()
    assert pd.api.types.is_numeric_dtype(cleaned["order_value_inr"])

    # Split before outlier fences, imputation, or exploratory statistics.
    train, test = train_test_split(
        cleaned, test_size=0.20, random_state=42, stratify=cleaned["cancelled"]
    )
    train, test, train_outliers, test_outliers, fences = flag_outliers(train, test)
    train_imputed, test_imputed, medians, weather_mode = impute_train_test(train, test)

    train.to_csv(DATA / "train.csv", index=False)
    test.to_csv(DATA / "test.csv", index=False)
    train_imputed.to_csv(DATA / "train_imputed.csv", index=False)
    test_imputed.to_csv(DATA / "test_imputed.csv", index=False)

    audit.extend([
        {"step": "After training-set IQR outlier flagging (train)", "rows": len(train), "missing_cells": missing_cell_count(train)},
        {"step": "After training-set IQR outlier flagging (test)", "rows": len(test), "missing_cells": missing_cell_count(test)},
        {"step": "After train-only imputation (train)", "rows": len(train_imputed), "missing_cells": missing_cell_count(train_imputed)},
        {"step": "After train-only imputation (test)", "rows": len(test_imputed), "missing_cells": missing_cell_count(test_imputed)},
    ])

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Part A — Data cleaning and audit",
        "",
        "## Cleaning and missing-value log",
        "",
        "| Stage | Rows | Missing cells across distance_km, prep_time_min, rider_load, weather |",
        "|---|---:|---:|",
    ]
    lines += [f"| {x['step']} | {x['rows']} | {x['missing_cells']} |" for x in audit]
    lines += [
        "",
        "## Train-only statistics",
        "",
        f"- IQR fences for `order_value_inr`: lower = {fences[0]:.3f}, upper = {fences[1]:.3f}.",
        f"- Outliers flagged: train = {train_outliers}; test = {test_outliers}. Rows were retained.",
        f"- Numeric medians learned from training only: `{medians}`.",
        f"- Weather mode learned from training only: `{weather_mode}`.",
        "- Imputation was applied to train and test using training-set statistics only.",
        "",
        "## Assertions",
        "",
        f"- Cleaned rows: **{len(cleaned):,}**.",
        f"- Training rows: **{len(train):,}**; test rows: **{len(test):,}**.",
        "- Duplicate, city, item-count, distance, timestamp-window and numeric-value assertions passed.",
        "- No exploratory statistics or imputation values were computed from the test set.",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")

    print(f"Raw rows: {len(raw):,}")
    print(f"Cleaned rows: {len(cleaned):,}")
    print(f"Train/test rows: {len(train):,}/{len(test):,}")
    print(f"Outliers flagged (train/test): {train_outliers}/{test_outliers}")
    print(f"Imputation missing cells (train/test): {missing_cell_count(train_imputed)}/{missing_cell_count(test_imputed)}")
    print(f"Report written: {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
