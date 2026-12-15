import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)

from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold, GridSearchCV

from src.preprocessing import make_pipeline

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import r2_score
from sklearn.inspection import permutation_importance

from xgboost import XGBRegressor

from sklearn.metrics import mean_absolute_error

RANDOM_STATE = 42

EXPERIMENT_COLUMNS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes"
]

def get_data_version():
    """Calculate the SHA-256 hash of the training dataset."""
    return hashlib.sha256(
        Path("data/train.csv").read_bytes()
    ).hexdigest()

def record_experiment(
        records,
        run_id,
        model,
        params,
        cv_rmse_mean=None,
        cv_rmse_std=None,
        val_rmse=None,
        test_rmse=None,
        test_mae=None,
        test_r2=None,
        notes=""
):
    records.append({
        "run_id": run_id,
        "model": model,
        "data_version": get_data_version(),
        "params_json": json.dumps(params, default=str),
        "cv_rmse_mean": cv_rmse_mean,
        "cv_rmse_std": cv_rmse_std,
        "val_rmse": val_rmse,
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "test_r2": test_r2,
        "notes": notes
    })

def main():
    experiment_records = []
    # Load the original Part A splits
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    target = "delivery_time_min"

    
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

    # Restaurant frequency counts from fitting data only
    freq_counts = (
        fit_data["restaurant_id"]
        .value_counts()
        .to_dict()
    )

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

    # Extract linear regression coefficients
    linear_feature_names = (
        pipeline.named_steps["preprocessing"]
        .get_feature_names_out()
    )

    linear_coefficient = (
        pipeline.named_steps["model"].coef_
    )

    coefficient_df = pd.DataFrame({
        "feature": linear_feature_names,
        "coefficient": linear_coefficient
    })

    coefficient_df["absolute_coefficient"] = (
        coefficient_df["coefficient"].abs()
    )

    coefficient_df = coefficient_df.sort_values(
        "absolute_coefficient",
        ascending=False
    )

    print("\nTop 3 linear regression coefficients:")
    print(
        coefficient_df.head(3)
        .round(4)
        .to_string(index=False)
    )

    print("\nLinear regression coefficient extraction PASSED")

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

    # Five-fold cross-validation
    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Hyperparameter grids
    alpha_grid = np.logspace(-4, 3, 8)

    model_configs = [
        (
            "KNN",
            KNeighborsRegressor(),
            {"model__n_neighbors": list(range(3, 32, 2))}
        ),
        (
            "Ridge",
            Ridge(),
            {"model__alpha": alpha_grid}
        ),
        (
            "Lasso",
            Lasso(max_iter=20000),
            {"model__alpha": alpha_grid}
        ),
        (
            "ElasticNet",
            ElasticNet(max_iter=20000),
            {
                "model__alpha": alpha_grid,
                "model__l1_ratio": [0.2, 0.5, 0.8]
            }
        )
    ]

    print("\nStarting model tuning...")

    tuning_results = []

    for model_name, model, param_grid in model_configs:

        print(f"\nTraining {model_name}...")

        candidate_results = []

        from sklearn.model_selection import ParameterGrid
        from sklearn.base import clone

        for params in ParameterGrid(param_grid):

            fold_train_scores = []
            fold_val_scores = []

            for train_idx, val_idx in cv.split(fit_data):

                fold_train = fit_data.iloc[train_idx]
                fold_val = fit_data.iloc[val_idx]

                fold_freq = (
                    fold_train["restaurant_id"]
                    .value_counts()
                    .to_dict()
                )

                candidate = make_pipeline(
                    fold_freq,
                    clone(model),
                    linear=(model_name != "KNN")
                )

                candidate.set_params(**params)

                candidate.fit(
                    fold_train,
                    fold_train[target]
                )

                train_pred = candidate.predict(fold_train)
                val_pred = candidate.predict(fold_val)

                fold_train_scores.append(
                    np.sqrt(mean_squared_error(
                        fold_train[target], train_pred
                    ))
                )

                fold_val_scores.append(
                    np.sqrt(mean_squared_error(
                        fold_val[target], val_pred
                    ))
                )

            candidate_results.append({
                "params": params,
                "cv_train_rmse": np.mean(fold_train_scores),
                "cv_rmse": np.mean(fold_val_scores),
                "cv_rmse_std": np.std(fold_val_scores)
            })

            record_experiment(
                experiment_records,
                f"ETA_{len(experiment_records) + 1:03d}",
                model_name,
                params,
                cv_rmse_mean=float(np.mean(fold_val_scores)),
                cv_rmse_std=float(np.std(fold_val_scores))
            )

        best = min(
            candidate_results,
            key=lambda result: result["cv_rmse"]
        )

        best_pipeline = make_pipeline(
            freq_counts,
            clone(model),
            linear=(model_name != "KNN")
        )

        best_pipeline.set_params(**best["params"])
        best_pipeline.fit(fit_data, y_fit)

        train_predictions = best_pipeline.predict(fit_data)
        val_predictions = best_pipeline.predict(val_data)

        train_rmse = np.sqrt(
            mean_squared_error(y_fit, train_predictions)
        )

        val_rmse = np.sqrt(
            mean_squared_error(y_val, val_predictions)
        )

        # Update the best configuration with validation RMSE
        for record in experiment_records:
            if(
                record["model"] == model_name
                and json.loads(record["params_json"]) == best["params"]
            ):
                record["val_rmse"] = float(val_rmse)
                break

        tuning_results.append({
            "model": model_name,
            "best_params": str(best["params"]),
            "csv_rmse": best["cv_rmse"],
            "train_rmse": train_rmse,
            "validation_rmse": val_rmse
        })

        print("Best paramaters:", best["params"])
        print("CV RMSE:", round(best["cv_rmse"], 4))
        print("Training RMSE:", round(train_rmse, 4))
        print("Validation RMSE:", round(val_rmse, 4))

    results_df = pd.DataFrame(tuning_results)

    results_df = results_df.sort_values(
        "validation_rmse"
    )

    assert len(results_df) == len(model_configs)
    assert results_df["model"].is_unique

    print("\nModel comparison:")
    print(results_df.to_string(index=False))

    print("\nRegression model tuning PASSED")
    print("Experiments recorded:",
          len(experiment_records))

    # Random Forest regression
    print("\nTraining Random Forest...")

    rf_pipeline = make_pipeline(
        fit_data["restaurant_id"].value_counts().to_dict(),
        RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=5,
            bootstrap=True,
            oob_score=True,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        linear=False
    )

    rf_pipeline.fit(fit_data, y_fit)

    rf_train_predictions = rf_pipeline.predict(fit_data)
    rf_val_predictions = rf_pipeline.predict(val_data)

    rf_train_rmse = np.sqrt(
        mean_squared_error(y_fit, rf_train_predictions)
    )

    rf_val_rmse = np.sqrt(
        mean_squared_error(y_val, rf_val_predictions)
    )

    rf_oob_r2 = rf_pipeline.named_steps["model"].oob_score_

    rf_val_r2 = r2_score(
        y_val, rf_val_predictions
    )

    print("Random Forest training RMSE:",
          round(rf_train_rmse, 4))

    print("Random Forest validation RMSE:",
          round(rf_val_rmse, 4))

    print("Random Forest OOB R2:",
          round(rf_oob_r2, 4))

    print("Random Forest validation R2:",
          round(rf_val_r2, 4))

    print("\nRandom Forest initial training PASSED")

    # Random Forest hyperparameter tuning
    print("\nStarting Random Forest hyperparameter tuning...")

    rf_param_grid = {
        "model__n_estimators": [100, 150, 200],
        "model__max_depth": [8, 12, 16, 20],
        "model__min_samples_leaf": [2, 5, 10],
        "model__min_samples_split": [5, 10, 20],
        "model__max_features": [0.5, 0.8, 1.0]
    }

    rf_pipeline.set_params(model__n_jobs=1)

    rf_search = RandomizedSearchCV(
        estimator=rf_pipeline,
        param_distributions=rf_param_grid,
        n_iter=20,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        refit=True,
        error_score="raise"
    )

    rf_search.fit(fit_data, y_fit)

    # Record Random Forest experiments
    for i, params in enumerate(rf_search.cv_results_["params"]):

        record_experiment(
            experiment_records,
            f"ETA_{len(experiment_records) + 1:03d}",
            "Random Forest",
            params,
            cv_rmse_mean=float(
                -rf_search.cv_results_["mean_test_score"][i]
            ),
            cv_rmse_std=float(
                rf_search.cv_results_["std_test_score"][i]
            )
        )
    print("Total experiments recorded:",
          len(experiment_records))

    best_rf_pipeline = rf_search.best_estimator_

    tuned_rf_train_predictions = best_rf_pipeline.predict(
        fit_data
    )

    tuned_rf_val_predictions = best_rf_pipeline.predict(
        val_data
    )

    tuned_rf_train_rmse = np.sqrt(
        mean_squared_error(
            y_fit, tuned_rf_train_predictions
        )
    )

    tuned_rf_val_rmse = np.sqrt(
        mean_squared_error(
            y_val, tuned_rf_val_predictions
        )
    )

    # Update the best Random Forest configuration
    # with holdout validation RMSE
    for record in experiment_records:
        if (
            record["model"] == "Random Forest"
            and json.loads(record["params_json"])
            == rf_search.best_params_
        ):
            record["val_rmse"] = float(tuned_rf_val_rmse)
            break

    tuned_rf_cv_rmse = -rf_search.best_score_

    tuned_rf_oob_r2 = (
        best_rf_pipeline.named_steps["model"].oob_score_
    )

    tuned_rf_val_r2 = r2_score(
        y_val, tuned_rf_val_predictions
    )

    print("\nBest Random Forest parameters:")
    print(rf_search.best_params_)

    print("Random Forest CV RMSE:",
          round(tuned_rf_cv_rmse, 4))

    print("Tuned Random Forest training RMSE:",
          round(tuned_rf_train_rmse, 4))

    print("Tuned Random Forest validation RMSE:",
              round(tuned_rf_val_rmse, 4))

    print("Tuned Random Forest OOB R2:",
              round(tuned_rf_oob_r2, 4))

    print("Tuned Random Forest validation R2:",
              round(tuned_rf_val_r2, 4))

    print("Number of configurations tested:",
          len(rf_search.cv_results_["params"]))

    print("\nRandom Forest hyperparameter tuning PASSED")

    # Random Forest feature importance
    best_rf = rf_search.best_estimator_

    feature_names = (
        best_rf.named_steps["preprocessing"]
        .get_feature_names_out()
    )

    rf_model = best_rf.named_steps["model"]

    # Impurity-based feature importance
    impurity_df = pd.DataFrame({
        "feature": feature_names,
        "importance": rf_model.feature_importances_
    }).sort_values(
        "importance",
        ascending=False
    )

    print("\nTop 5 impurity-based features:")
    print(impurity_df.head(5).to_string(index=False))

    # Transform validation data
    X_val_rf = best_rf[:-1].transform(val_data)

    if hasattr(X_val_rf, "toarray"):
        X_val_rf = X_val_rf.toarray()

    # Permutation feature importance
    permutation_result = permutation_importance(
        rf_model,
        X_val_rf,
        y_val,
        scoring="neg_root_mean_squared_error",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    permutation_df = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": permutation_result.importances_mean,
        "importance_std": permutation_result.importances_std
    }).sort_values(
        "importance_mean",
        ascending=False
    )

    print("\nTop 5 permutation-based features:")
    print(permutation_df.head(5).to_string(index=False))

    print("\nRandom Forest feature importance PASSED")

    # XGBoost regression with early stopping
    print("\nTraining XGBoost with early stopping...")

    xgb_pipeline = make_pipeline(
        fit_data["restaurant_id"].value_counts().to_dict(),
        XGBRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            eval_metric="rmse",
            early_stopping_rounds=30,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        linear=False
    )

    # Fit preprocessing using model fitting data only
    xgb_preprocessing = xgb_pipeline[:-1]

    X_xgb_fit = xgb_preprocessing.fit_transform(
        fit_data, y_fit
    )

    X_xgb_val = xgb_preprocessing.transform(
        val_data
    )

    # Train using the existing ETA validation split
    xgb_model = xgb_pipeline.named_steps["model"]

    xgb_model.fit(
        X_xgb_fit,
        y_fit,
        eval_set=[(X_xgb_val, y_val)],
        verbose=False
    )

    # Generate predictions
    xgb_train_predictions = xgb_pipeline.predict(
        fit_data
    )

    xgb_val_predictions = xgb_pipeline.predict(
        val_data
    )

    # Calculate evaluation metrics
    xgb_train_rmse = np.sqrt(
        mean_squared_error(y_fit, xgb_train_predictions)
    )

    xgb_val_rmse = np.sqrt(
        mean_squared_error(y_val, xgb_val_predictions)
    )

    xgb_val_r2 = r2_score(
        y_val, xgb_val_predictions
    )

    print("XGBoost best iteration:",
          xgb_model.best_iteration)

    print("XGBoost best number of trees:",
          xgb_model.best_iteration + 1)

    print("XGBoost training RMSE:",
          round(xgb_train_rmse, 4))

    print("XGBoost validation RMSE:",
          round(xgb_val_rmse, 4))

    print("XGBoost validation R2:",
          round(xgb_val_r2, 4))

    print("\nXGBoost early stopping PASSED")

    # Record XGBoost experiment
    record_experiment(
        experiment_records,
        f"ETA_{len(experiment_records) + 1:03d}",
        "XGBoost",
        xgb_model.get_params(),
        val_rmse=float(xgb_val_rmse),
        notes=f"Best iteration: {xgb_model.best_iteration}"
    )

    print("Total experiments recorded:",
          len(experiment_records))

    # Export experiment records
    experiment_path = Path("experiments/experiment_log.csv")

    experiment_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Final ETA model selection
    final_model_name = "Lasso"

    final_pipeline = make_pipeline(
        train["restaurant_id"].value_counts().to_dict(),
        Lasso(
            alpha=0.01,
            max_iter=20000
        ),
        linear=True
    )

    # Refit on the complete training dataset
    final_pipeline.fit(train, train[target])

    print("\nSelected final ETA model:", final_model_name)
    print("Final model alpha:", 0.01)
    print("Final training rows:", len(train))
    print("Final ETA model training PASSED")

    # Evaluate final model on reserved test data
    y_test = test[target]

    final_test_predictions = final_pipeline.predict(test)

    final_test_rmse = np.sqrt(
        mean_squared_error(y_test, final_test_predictions)
    )

    final_test_mae = mean_absolute_error(
        y_test, final_test_predictions
    )

    final_test_r2 = r2_score(
        y_test, final_test_predictions
    )

    print("\nFinal ETA test evaluation:")
    print("Test rows:", len(test))
    print("Test RMSE:", round(final_test_rmse, 4))
    print("Test MAE:", round(final_test_mae, 4))
    print("Test R2:", round(final_test_r2, 4))

    print("\nFinal ETA test evaluation PASSED")

    # Retrieve selected model validation results
    final_validation = results_df.loc[
        results_df["model"] == final_model_name
    ].iloc[0]

    # Retrieve selected Lasso cross-validation record
    final_cv_record = min(
        [
            record for record in experiment_records
            if record["model"] == final_model_name
        ],
        key=lambda record: record["cv_rmse_mean"]
    )

    # Record final ETA model performance
    record_experiment(
        experiment_records,
        "FINAL",
        final_model_name,
        {
            "alpha": 0.01,
            "max-iter": 20000
        },
        cv_rmse_mean=float(
            final_cv_record["cv_rmse_mean"]
        ),
        cv_rmse_std=float(
            final_cv_record["cv_rmse_std"]
        ),
        val_rmse=float(
            final_validation["validation_rmse"]
        ),
        test_rmse=float(final_test_rmse),
        test_mae=float(final_test_mae),
        test_r2=float(final_test_r2),
        notes="Selected using validation RMSE and refitted on full training data"
    )

    print("FINAL experiment record added")

    # Save the trained ETA pipeline
    model_path = Path("models/eta_pipeline.joblib")

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(final_pipeline, model_path)

    model_size_mb = (
        model_path.stat().st_size / 1_000_000
    )

    print("\nETA pipeline saved:", model_path)
    print("Model size (MB):", round(model_size_mb, 4))

    assert model_size_mb < 25

    # Verify saved pipeline predictions
    loaded_pipeline = joblib.load(model_path)

    loaded_predictions = loaded_pipeline.predict(
        test.head(5)
    )

    np.testing.assert_allclose(
        loaded_predictions,
        final_test_predictions[:5]
    )

    print("ETA pipeline save and reload PASSED")

    experiment_df = pd.DataFrame(experiment_records)

    experiment_df.to_csv(
        experiment_path,
        index=False
    )

    print("\nExperiment log saved:", experiment_path)
    print("Experiment log rows:", len(experiment_df))

if __name__ == "__main__":
    main()