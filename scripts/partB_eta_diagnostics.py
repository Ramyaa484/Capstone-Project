from pathlib import Path
import hashlib

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_squared_error

# Load the existing data and final trained model
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

model_path = Path("models/eta_pipeline.joblib")
pipeline = joblib.load(model_path)

target = "delivery_time_min"

# Final model predictions
actual = test[target].to_numpy()
predicted = pipeline.predict(test)

# Baseline test performance
baseline_predictions = np.full(
    len(test), train[target].mean()
)

baseline_rmse = np.sqrt(
    mean_squared_error(actual, baseline_predictions)
)

final_rmse = np.sqrt(
    mean_squared_error(actual, predicted)
)

improvement = (
    (baseline_rmse - final_rmse)
    / baseline_rmse * 100
)

print("\nBaseline test RMSE:", round(baseline_rmse, 4))
print("Final test RMSE:", round(final_rmse, 4))
print("RMSE improvement (%):", round(improvement, 4))

assert improvement >= 30

# Overall residual analysis
analysis = test.copy()
analysis["residual"] = actual - predicted
analysis["squared_error"] = analysis["residual"] ** 2

print("\nResidual mean:",
      round(analysis["residual"].mean(), 4))

print("Residual standard deviation:",
      round(analysis["residual"].std(), 4))

# Performance by city
city_results = analysis.groupby("city").agg(
    orders=("residual", "size"),
    rmse=("squared_error", lambda x: np.sqrt(x.mean())),
    residual_std=("residual", "std")
)

print("\nPerformance by city:")
print(city_results.round(4).to_string())

# Performance by distance
analysis["distance_band"] = pd.cut(
    analysis["distance_km"],
    bins=[0, 3, 6, np.inf],
    labels=["Short", "Medium", "Long"],
    include_lowest=True
)

analysis["distance_band"] = (
    analysis["distance_band"]
    .astype("object")
    .fillna("Distance missing")
)

distance_results = analysis.groupby(
    "distance_band"
).agg(
    orders=("residual", "size"),
    rmse=("squared_error", lambda x: np.sqrt(x.mean())),
    residual_std=("residual", "std")
)

print("\nPerformance by distance band:")
print(distance_results.round(4).to_string())

# Lasso zero coefficients
feature_names = (
    pipeline.named_steps["preprocessing"]
    .get_feature_names_out()
)

coefficients = pipeline.named_steps["model"].coef_

zero_features = feature_names[coefficients == 0]

print("\nLasso zero coefficient count:", len(zero_features))

print("Zero coefficient features:")
for feature in zero_features:
    print(feature)

# Model artifact verification
print("\nModel SHA-256:")
print(hashlib.sha256(model_path.read_bytes()).hexdigest())

print("\nETA diagnostics PASSED")