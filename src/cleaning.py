"""Cleaning and train-only statistics for Part A."""
import numpy as np
import pandas as pd


MISSING_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def missing_cell_count(df):
    """Count missing cells across the four columns specified in the brief."""
    return int(df[MISSING_COLUMNS].isna().sum().sum())


def clean_orders(df):
    """Apply the four required cleaning steps, in the required order."""
    audit = []

    def record(step, frame):
        audit.append({
            "step": step,
            "rows": int(len(frame)),
            "missing_cells": missing_cell_count(frame),
        })
    record("Raw dataset before cleaning", df)
    # Step 1: exact duplicate rows, retaining the first.
    df = df.drop_duplicates(keep="first").copy()
    record("After cleaning step 1: exact duplicates", df)

    # Step 2: standardise strings and convert literal NA in weather to missing.
    for col in df.select_dtypes(include=["object","string"]).columns:
        df[col] = df[col].map(lambda value: value.strip() if isinstance(value, str) else value)
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace("NA", np.nan)
    record("After cleaning step 2: standardised strings", df)

    # Step 3: correct types. Parse the two timestamp formats independently.
    value_text = df["order_value_inr"].astype(str)
    df["order_value_inr"] = pd.to_numeric(
        value_text.str.replace(r"^INR\s*", "", regex=True).str.replace(",", "", regex=False),
        errors="raise",
    )
    raw_ts = df["order_ts"].astype(str)
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    year_first = raw_ts.str.match(r"^\d{4}-\d{2}-\d{2} ")
    day_first = raw_ts.str.match(r"^\d{2}/\d{2}/\d{4} ")
    parsed.loc[year_first] = pd.to_datetime(
        raw_ts.loc[year_first], format="%Y-%m-%d %H:%M", errors="raise"
    )
    parsed.loc[day_first] = pd.to_datetime(
        raw_ts.loc[day_first], format="%d/%m/%Y %H:%M", errors="raise"
    )
    if parsed.isna().any():
        raise ValueError("Some order_ts values do not match either documented format.")
    df["order_ts"] = parsed
    record("After cleaning step 3: corrected data types", df)

    # Step 4: remove impossible values; preserve all other extremes.
    df = df.loc[(df["items"] != 0) & (df["distance_km"].isna() | (df["distance_km"] >= 0))].copy()
    record("After cleaning step 4: removed impossible values", df)
    return df, audit


def flag_outliers(train, test):
    """Flag, but do not remove, values outside training-set IQR fences."""
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr

    train = train.copy()
    test = test.copy()
    train["is_value_outlier"] = (
        (train["order_value_inr"] < lower) | (train["order_value_inr"] > upper)
    ).astype(int)
    test["is_value_outlier"] = (
        (test["order_value_inr"] < lower) | (test["order_value_inr"] > upper)
    ).astype(int)
    return train, test, int(train["is_value_outlier"].sum()), int(test["is_value_outlier"].sum()), (float(lower), float(upper))


def impute_train_test(train, test):
    """Fit medians/mode on train only, then apply those values to both sets."""
    train = train.copy()
    test = test.copy()
    numeric = ["distance_km", "prep_time_min", "rider_load"]
    medians = train[numeric].median()
    weather_mode = train["weather"].mode(dropna=True).iloc[0]

    train[numeric] = train[numeric].fillna(medians)
    test[numeric] = test[numeric].fillna(medians)
    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)

    if train[MISSING_COLUMNS].isna().any().any() or test[MISSING_COLUMNS].isna().any().any():
        raise AssertionError("Imputation failed: missing values remain.")
    return train, test, medians.to_dict(), str(weather_mode)
