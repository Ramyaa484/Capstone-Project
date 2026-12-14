
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def build_features(df, freq_counts):
    """Create features for ETA and cancellation prediction."""

    df = df.copy()

    # 1. Join restaurant information
    restaurants = pd.read_csv(
        ROOT / "data" / "restaurants.csv"
    )

    df = df.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one"
    )

    # 2. Extract order hour
    timestamps = pd.to_datetime(
        df["order_ts"],
        format="ISO8601"
    )

    df["hour"] = timestamps.dt.hour

    # 3. Identify peak hours
    df["is_peak_hour"] = (
        df["hour"].between(19, 21)
    ).astype(int)

    # 4. Cyclical hour encoding
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # 5. Restaurant frequency encoding
    df["restaurant_frequency"] = (
        df["restaurant_id"]
        .map(freq_counts)
        .fillna(0)
    )

    # 6. Interaction feature
    rain_indicator = (
        df["weather"].isin(["rain", "heavy_rain"])
    ).astype(int)

    df["distance_rain_interaction"] = (
        df["distance_km"] * rain_indicator
    )

    # 7. Distance bins
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[0, 3, 6, 10, np.inf],
        labels=["short", "medium", "long", "very_long"],
        include_lowest=True
    ).astype(object)

    # 8. Remove identifiers and leakage columns
    excluded_columns = [
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "is_value_outlier"
    ]

    df = df.drop(
        columns=excluded_columns,
        errors="ignore"
    )

    return df
