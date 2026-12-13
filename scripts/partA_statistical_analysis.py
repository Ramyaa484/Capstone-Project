import numpy as np
import pandas as pd
from pathlib import Path

# Load imputed training data only
train = pd.read_csv("data/train_imputed.csv")
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")

# Task 5: Merge datasets
merged = train.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    indicator="_merge_restaurant"
)

merged = merged.merge(
    customers.drop(columns=["city"]),
    on="customer_id",
    how="left",
    indicator="_merge_customer"
)

assert not merged["_merge_restaurant"].eq("left_only").any()
assert not merged["_merge_customer"].eq("left_only").any()
assert len(merged) == len(train)

print("Dataset merging successful")
print("Merged rows:", len(merged))

# Pandas aggregation
summary = merged.groupby(["city", "weather"]).agg(
    mean_delivery_time=("delivery_time_min", "mean"),
    order_count=("order_id", "count"),
    cancellation_rate=("cancelled", "mean")
)

late_orders = (
    merged["delivery_time_min"].gt(60)
    .groupby(merged["city"]).mean() * 100
)

print("\nCity and weather summary:")
print(summary)

print("\nPercentage of deliveries above 60 minutes:")
print(late_orders)

# Task 6: NumPy calculations
delivery =  merged["delivery_time_min"].to_numpy()
city = merged["city"].to_numpy()
weather = merged["weather"].to_numpy()

cities = np.sort(np.unique(city))
weathers = np.sort(np.unique(weather))

city_mask = city[:, None] == cities[None, :]
weather_mask = weather[:, None] == weathers[None, :]

late_numpy = (
    (city_mask & (delivery[:, None] > 60)).sum(axis=0)
    / city_mask.sum(axis=0)
) * 100

group_mask = (
    city_mask[:, :, None]
    & weather_mask[:, None, :]
)

mean_numpy = (
    (group_mask * delivery[:, None, None]).sum(axis=0)
    / group_mask.sum(axis=0)
)

pandas_matrix = (
    summary["mean_delivery_time"]
    .unstack()
    .reindex(index=cities, columns=weathers)
    .to_numpy()
)

assert mean_numpy.shape == (5, 3)

late_diff = np.max(np.abs(
    late_numpy - late_orders.reindex(cities).to_numpy()
))

mean_diff = np.max(np.abs(
    mean_numpy - pandas_matrix
))

assert late_diff <= 1e-6
assert mean_diff <= 1e-6

print("\nNumPy mean delivery matrix:")
print(mean_numpy)

print("\nMaximum absolute differences:")
print("Late delivery percentage:", late_diff)
print("Mean delivery time:", mean_diff)
print("Pandas and NumPy verification PASSED")


# Task 7: Exploratory data analysis

print("\n--- Exploratory Data Analysis ---")

skewness_results = []

for column in ["delivery_time_min", "order_value_inr"]:
    before = train[column].skew()
    after = np.log1p(train[column]).skew()

    skewness_results.append({
        "Feature": column,
        "Original skewness": before,
        "Log transformed skewness": after
    })

skewness_table = pd.DataFrame(skewness_results)

print("\nSkewness comparison:")
print(skewness_table.to_string(index=False))

# Correlation analysis
numeric_data = train.select_dtypes(include=np.number)

correlations = (
    numeric_data.corr()["delivery_time_min"]
    .drop("delivery_time_min")
    .dropna()
)

top_features = (
    correlations.abs()
    .sort_values(ascending=False)
    .head(3)
    .index
)

top_correlations = correlations.loc[top_features]

print("\nTop three correlated features:")
print(top_correlations)

print("\nExploratory analysis completed successfully")

# Task 7: Data quality assessment

print("\n--- Data Quality Assessment ---")

raw = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

# Accuracy
invalid_rows = (
    (raw["items"] == 0) |
    (raw["distance_km"] < 0)
).sum()

# Completeness
missing_columns = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather"
]

missing_rows = (
    raw[missing_columns].isna().any(axis=1) |
    raw["weather"].eq("NA")
).sum()

# Consistency
city_issues = (
    raw["city"] != raw["city"].str.strip().str.title()
) | raw["city"].str.strip().str.title().eq("Bangalore")

data_issues = raw["order_ts"].str.contains(
    "/", na=False
)

value_issues = raw["order_value_inr"].astype(str).str.contains(
    "INR", na=False
)

inconsistent_rows = (
    city_issues | data_issues | value_issues
).sum()

# Timeliness
timestamps = pd.to_datetime(
    raw["order_ts"],
    format="%Y-%m-%d %H:%M",
    errors="coerce"
)

alternative = pd.to_datetime(
    raw["order_ts"],
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)

timestamps = timestamps.fillna(alternative)

invalid_dates = (
    timestamps.isna() |
    (timestamps < pd.Timestamp("2026-01-01")) |
    (timestamps >= pd.Timestamp("2026-05-01"))
).sum()

quality_table = pd.DataFrame({
    "Dimension": [
        "Accuracy",
        "Completeness",
        "Consistency",
        "Timeliness"
    ],
    "Defect": [
        "Impossible items or distance",
        "Missing values or literal NA",
        "Inconsistent city, date or price format",
        "Invalid or out-of-range timestamps"
    ],
    "Affected rows": [
        invalid_rows,
        missing_rows,
        inconsistent_rows,
        invalid_dates
    ],
    "Cleaning step": [
        "Step 4: Remove impossible values",
        "Step 2 and train-only imputation",
        "Steps 2 and 3: Standardise formats",
        "Step 3 and timestamp validation"
    ]
})

print("\nData quality table (raw dataset):")
print(quality_table.to_string(index=False))

print("\nData quality assessment completed successfully")

# Task 8: Hypothesis Testing

from scipy import stats

print("\n--- Hypothesis Testing ---")

alpha = 0.05

# Test 1: Clear versus rainy weather

print("\nTest 1: Weather and delivery time")

clear = train.loc[
    train["weather"] == "clear",
    "delivery_time_min"
]

rain = train.loc[
    train["weather"] == "rain",
    "delivery_time_min"
]

clear_sample = clear.sample(
    n=500, random_state=42
)

rain_sample = rain.sample(
    n=500, random_state=42
)

clear_w, clear_p = stats.shapiro(clear_sample)
rain_w, rain_p = stats.shapiro(rain_sample)

print("Shapiro-Wilk normality tests")
print(f"Clear: W={clear_w:.6f} p={clear_p:.6g}")
print(f"Rain: W={rain_w:.6f}, p={rain_p:.6g}")

if clear_p > alpha and rain_p > alpha:
    print("Selected test: Welch's t-test")
    print("H0: Mean delivery times are equal")
    print("H1: Mean delivery times differ")

    statistic, p_value = stats.ttest_ind(
        clear, rain, equal_var=False
    )
else:
    print("Selected test: Mann-Whitney U")
    print("H0: Delivery time distributions are equal")
    print("H1: Delivery time distributions differ")

    statistic, p_value = stats.mannwhitneyu(
        clear, rain, alternative="two-sided"
    )

print(f"Test statistic: {statistic:.6f}")
print(f"P-value: {p_value:.6g}")
print(f"Significance level: {alpha}")
print(f"Clear mean: {clear.mean():.2f} minutes")
print(f"Rain mean: {rain.mean():.2f} minutes")

if p_value < alpha:
    print("Decision: Reject H0")
    print("Business: Investigate weather-specific ETA adjustments.")
else:
    print("Decision: Fail to reject H0")
    print("Business: Collect more evidence before changing ETAs.")

print("Type I error: Conclude a weather difference exists when it does not.")
print("Type II error: Miss a real weather difference.")

# Test 2: Delivery time across cities

print("\nTest 2: Delivery time across cities")

city_groups = [
    group["delivery_time_min"].to_numpy()
    for city, group in train.groupby("city")
]

# Use Kruskal-Wallis for potentially non-normal data
print("Selected test: Kruskal-Wallis")
print("H0: City delivery time distributions are equal")
print("H1: At least one city distribution differs")

statistic, p_value = stats.kruskal(*city_groups)

print(f"Test statistic: {statistic:.6f}")
print(f"P-value: {p_value:.6g}")
print(f"Significance level: {alpha}")

if p_value < alpha:
    print("Decision: Reject H0")
    print("Business: Investigate city-specific delivery patterns.")
else:
    print("Decision: Fail to reject H0")
    print("Business: No sufficient evidence of city differences.")


# Test 3: Payment mode and cancellation

print("\nTest 3: Payment mode and cancellation")

print("H0: Payment mode and cancellation are independent")
print("H1: Payment mode and cancellation are associated")

observed = pd.crosstab(
    train["payment_mode"],
    train["cancelled"]
)

chi2, p_value, dof, expected = (
    stats.chi2_contingency(observed)
)

expected_table = pd.DataFrame(
    expected,
    index=observed.index,
    columns=observed.columns
)

print("\nObserved frequencies:")
print(observed)

print("\nExpected frequencies:")
print(expected_table.round(2))

print(f"Chi-square statistic: {chi2:.6f}")
print(f"Degrees of freedom: {dof}")
print(f"P-value: {p_value:.6g}")
print(f"Significance level: {alpha}")
print(f"Minimum expected count: {expected.min():.2f}")

if p_value < alpha:
    print("Decision: Reject H0")
    print("Business: Investigate payment-related cancellation patterns.")
else:
    print("Decision: Fail to reject H0")
    print("Business: No sufficient evidence of an association.")

print("Association does not imply causation.")


# Test 4: 95% confidence interval

print("\nTest 4: 95% confidence interval")

delivery = train["delivery_time_min"]

n = len(delivery)
mean = delivery.mean()
std = delivery.std(ddof=1)

standard_error = std / np.sqrt(n)

margin = 1.96 * standard_error

lower = mean - margin
upper = mean + margin

print(f"Sample size: {n}")
print(f"Mean delivery time: {mean:.4f}")
print(f"Standard deviation: {std:.4f}")
print(f"Standard error: {standard_error:.4f}")
print(f"95% confidence interval: ({lower:.4f}, {upper:.4f}) minutes")

print("Interpretation: In repeated sampling, approximately 95%")
print("of intervals constructed this way would contain the true mean,")
print("assuming the sampling conditions are satisfied.")

print("\nHypothesis testing completed successfully")

# City-level normality verification

print("\n--- City Normality Verification ---")

city_normality_results = []

for city, group in train.groupby("city"):
    sample = group["delivery_time_min"].sample(
        n=500, random_state=42
    )

    w_stat, p_val = stats.shapiro(sample)

    city_normality_results.append({
        "City": city,
        "Shapiro W": w_stat,
        "P-value": p_val,
        "Decision": (
            "Reject normality"
            if p_val < 0.05
            else "Fail to reject normality"
        )
    })

city_normality_table = pd.DataFrame(
    city_normality_results
)

print(city_normality_table.to_string(index=False))

print("\nCity normality verification completed successfully")