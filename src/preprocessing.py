from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import(
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler
)

from src.features import build_features

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "distance_rain_interaction"
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band"
]

def make_preprocessor(linear=True):
    """Create numeric and categorical preprocessing."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="first" if linear else None,
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

def make_pipeline(freq_counts, model, linear=True):
    """Combine feature engineering, preprocessing and model."""

    return Pipeline([
        ("features", FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
            validate=False
        )),
        ("preprocessing", make_preprocessor(linear)),
        ("model", model)
    ])