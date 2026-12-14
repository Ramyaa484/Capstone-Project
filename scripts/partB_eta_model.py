import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression

from src.preprocessing import make_pipeline

RANDOM_STATE = 42


def main():
    # Load the original Part A splits
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    target = "delivery_time_min"

    # Restaurant frequency counts from training only
    freq_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    # Create the fixed ETA validation split
    fit_data, val_data = train_test_split(
        train,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    y_fit = fit_data[target]
    y_val = val_data[target]

    print("ETA training setup")
    print("Full training rows:", len(train))
    print("Model fitting rows:", len(fit_data))
    print("Validation rows:", len(val_data))
    print("Reserved test rows:", len(test))

    # Baseline: predict the fitting-set mean
    baseline_mean = y_fit.mean()

    baseline_predictions = np.full(
        len(val_data),
        baseline_mean
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(
            y_val,
            baseline_predictions
        )
    )

    print("\nBaseline validation RMSE:",
          round(baseline_rmse, 4))


    # Linear regression pipeline
    pipeline = make_pipeline(
        freq_counts,
        LinearRegression(),
        linear=True
    )

    pipeline.fit(fit_data, y_fit)

    predictions = pipeline.predict(val_data)

    linear_rmse = np.sqrt(
        mean_squared_error(y_val, predictions)
    )

    print("Linear regression validation RMSE:",
          round(linear_rmse, 4))


    # Check the design matrix rank
    X = pipeline[:-1].transform(fit_data)

    if hasattr(X, "toarray"):
        X = X.toarray()

    design_matrix = np.column_stack(
        [np.ones(len(X)), X]
    )

    rank = np.linalg.matrix_rank(design_matrix)

    print ("\nDesign matrix rank:", rank)
    print("Design matrix columns:",
          design_matrix.shape[1])

    assert rank == design_matrix.shape[1], (
        "Design matrix is rank deficient"
    )

    print("\nInitial ETA model verification PASSED")

if __name__ == "__main__":
    main()