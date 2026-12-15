from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import(
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler
)

from src.features import build_features

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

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

    
class OrderFeatureTransformer(BaseEstimator, TransformerMixin):
    """Learn restaurant frequencies from training data only."""

    def fit(self, X, y=None):
        self.freq_counts_ = (
            X["restaurant_id"].value_counts().to_dict()
        )
        return self

    def transform(self, X):
        check_is_fitted(self, "freq_counts_")

        return build_features(
            X,
            freq_counts=self.freq_counts_
        )


def make_pipeline(freq_counts, model, linear=True):
    """Combine feature engineering, preprocessing and model."""

    return Pipeline([
        ("features", OrderFeatureTransformer()),
        ("preprocessing", make_preprocessor(linear)),
        ("model", model)
    ])
