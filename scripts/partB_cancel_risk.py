import numpy as np
import pandas as pd
import json
import shap
import joblib
import hashlib

from sklearn.base import clone


from sklearn.metrics import(
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from src.preprocessing import make_pipeline

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from src.preprocessing import (
    make_preprocessor,
    OrderFeatureTransformer
)

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from xgboost import XGBClassifier

from sklearn.tree import (
    DecisionTreeClassifier,
    export_text
)

from pathlib import Path
from sklearn.model_selection import cross_val_predict
from sklearn.model_selection import StratifiedKFold

RANDOM_STATE = 42

def main():

    # Load the original Part A split
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    y_train = train["cancelled"].astype(int)
    y_test = test["cancelled"].astype(int)

    X_train = train.drop(columns=["cancelled"])
    X_test = test.drop(columns=["cancelled"])

    assert len(train) == 9568
    assert len(test) == 2392

    # Task 9: Class imbalance diagnostics
    print("\nTASK 9: CLASS IMBALANCE")

    print("\nTraining class counts:")
    print(y_train.value_counts().sort_index())

    print("\nTest class counts:")
    print(y_test.value_counts().sort_index())

    print("\nTraining cancellation rate:",
          round(y_train.mean(), 6))

    print("Test cancellation rate:",
          round(y_test.mean(), 6))

    imbalance_ratio = (
        (y_train == 0).sum() /
        (y_train == 1).sum()
    )

    print("Class imbalance ration:",
          round(imbalance_ratio, 4))

    # Never-cancelled dummy classifier
    dummy = DummyClassifier(
        strategy="constant",
        constant=0
    )

    dummy.fit(
        np.zeros((len(train), 1)),
        y_train
    )

    dummy_X_test = np.zeros((len(test), 1))

    dummy_predictions = dummy.predict(dummy_X_test)

    dummy_accuracy = accuracy_score(
        y_test,
        dummy_predictions
    )

    dummy_probabilities = dummy.predict_proba(
        dummy_X_test
    )[:, 1]

    no_skill_pr_auc = average_precision_score(
        y_test,
        dummy_probabilities
    )

    assert np.isclose(
        no_skill_pr_auc,
        y_test.mean()
    )

    print("\nDummy test accuracy:",
          round(dummy_accuracy, 6))

    print("No-skill PR-AUC:",
          round(no_skill_pr_auc, 6))

    print("Task 9 PASSED")

    # Task 10: Deliberate leakage demonstration
    print("\nTASK 10: LEAKAGE AUDIT")

    feature_transformer = OrderFeatureTransformer()

    train_features = feature_transformer.fit_transform(
        X_train
    )

    test_features = feature_transformer.transform(
        X_test
    )

    leakage_columns = [
        "refund_issued",
        "delivery_time_min"
    ]

    # Deliberately restore unavailable outcome features
    leaky_train = train_features.copy()
    leaky_test = test_features.copy()

    for column in leakage_columns:

        leaky_train[column] = (
            X_train[column].to_numpy()
        )

        leaky_test[column] = (
            X_test[column].to_numpy()
        )

    leaky_preprocessor = ColumnTransformer([
        (
            "safe_features",
            make_preprocessor(linear=True),
            list(train_features.columns)
        ),
        (
            "leakage_features",
            Pipeline([
                ("imputer",
                 SimpleImputer(strategy="median")),
                 ("scaler", StandardScaler())
            ]),
            leakage_columns
        )
      
    ])

    leaky_pipeline = Pipeline([
        ("preprocessing", leaky_preprocessor),
        ("model", LogisticRegression())
    ])

    leaky_pipeline.fit(leaky_train, y_train)

    leaky_probabilities = leaky_pipeline.predict_proba(
        leaky_test
    )[:, 1]

    leaky_auc = roc_auc_score(
        y_test,
        leaky_probabilities
    )

    print("Leaky logistic regression test ROC-AUC:",
          round(leaky_auc, 6))

    # Remove leakage from subsequent modelling
    forbidden_columns = [
        "cancelled",
        "refund_issued",
        "delivery_time_min"
    ]

    assert not any(
        column in train_features.columns
        for column in forbidden_columns
    )

    assert not any(
        column in test_features.columns
        for column in forbidden_columns
    )

    print("Leakage columns excluded from safe features")
    print("Leaky model is for demonstration only")
    print("Task 10 PASSED")

    # Task 11: Logistic regression comparison
    print("\nTASK 11: LOGISTIC REGRESSION")

    # Explicity remove outcome-related features
    X_train_safe = X_train.drop(
        columns=leakage_columns
    )

    X_test_safe = X_test.drop(
        columns=leakage_columns
    )

    models = {
        "Default Logistic Regression":
            LogisticRegression(),

        "Balanced Logistic Regression":
            LogisticRegression(
                class_weight="balanced"
            )
    }

    logistic_results = []

    for model_name, classifier in models.items():

        print("\nTraining:", model_name)

        pipeline = make_pipeline(
            None,
            classifier,
            linear=True
        )

        pipeline.fit(X_train_safe, y_train)

        predictions = pipeline.predict(
            X_test_safe
        )

        probabilities = pipeline.predict_proba(
            X_test_safe
        )[:, 1]

        # Verify default classification threshold
        threshold_predictions = (
            probabilities >= 0.5
        ).astype(int)

        assert np.array_equal(
            predictions,
            threshold_predictions
        )

        # Confusion matrix
        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        tn, fp, fn, tp = matrix.ravel()

        print("\nConfusion matrix:")
        print(matrix)

        print("TN:", tn)
        print("FP:", fp)
        print("FN:", fn)
        print("TP:", tp)

        # Library metrics
        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )

        # Manual metric calculations
        manual_precision = (
            tp / (tp + fp)
            if (tp + fp) > 0 else 0.0
        )

        manual_recall = (
            tp / (tp + fn)
            if (tp + fn) > 0 else 0.0
        )

        manual_f1 = (
            2 * manual_precision * manual_recall /
            (manual_precision + manual_recall)
            if (manual_precision + manual_recall) > 0
            else 0.0
        )

        assert np.isclose(
            precision, manual_precision
        )

        assert np.isclose(
            recall, manual_recall
        )

        assert np.isclose(
            f1, manual_f1
        )

        print("\nPrecision:", round(precision, 6))
        print("Recall:", round(recall, 6))
        print("F1:", round(f1, 6))

        print("\nManual precision:",
              round(manual_precision, 6))

        print("Manual recall:",
              round(manual_recall, 6))

        print("Manual F1:",
              round(manual_f1, 6))

        print("Manual metric verification PASSED")

        # Additional probability-based metrics
        pr_auc = average_precision_score(
            y_test,
            probabilities
        )

        roc_auc = roc_auc_score(
            y_test,
            probabilities
        )

        # Five sample test predictions
        sample_predictions = pd.DataFrame({
            "order_id":
                test["order_id"].iloc[:5].to_numpy(),
            "actual":
                y_test.iloc[:5].to_numpy(),
            "predicted_class":
                predictions[:5],
            "cancel_probability":
                probabilities[:5]
        })

        print("\nFive test order predictions:")
        print(
            sample_predictions.to_string(
                index=False
            )
        )

        logistic_results.append({
            "model": model_name,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "pr_auc": pr_auc,
            "roc_auc": roc_auc
        })

    logistic_comparison = pd.DataFrame(
        logistic_results
    )

    print("\nLogistic regression comparison:")
    print(
        logistic_comparison.to_string(
            index=False
        )
    )

    print("\nTask 11 PASSED")

    # Task 12: Cross-validation and resampling
    print('\nTASK 12: RESAMPLING INSIDE VALIDATION')

    X_cv = X_train.drop(
        columns=[
            "refund_issued",
            "delivery_time_min"
        ],
        errors="ignore"
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    folds = list(cv.split(X_cv, y_train))

    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc"
    }

    pos_weight = (
        (y_train == 0).sum() /
        (y_train == 1).sum()
    )

    approaches = {
        "Default Logistic Regression": Pipeline([
            ("features", OrderFeatureTransformer()),
            ("preprocessing", make_preprocessor(linear=True)),
            ("model", LogisticRegression())
        ]),

        "Balanced Logistic regression": Pipeline([
            ("features", OrderFeatureTransformer()),
            ("preprocessing", make_preprocessor(linear=True)),
            ("model", LogisticRegression(
                class_weight="balanced"
            ))
        ]),

        "SMOTE Logistic Regression": ImbPipeline([
            ("features", OrderFeatureTransformer()),
            ("preprocessing", make_preprocessor(linear=True)),
            ("smote", SMOTE(
                random_state=RANDOM_STATE
            )),
            ("model", LogisticRegression())
        ]),

        "Balanced Random Forest": Pipeline([
            ("features", OrderFeatureTransformer()),
            ("preprocessing", make_preprocessor(linear=False)),
            ("model", RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]),

        "Weighted XGBoost": Pipeline([
            ("features", OrderFeatureTransformer()),
            ("preprocessing", make_preprocessor(linear=False)),
            ("model", XGBClassifier(
                n_estimators=100,
                scale_pos_weight=pos_weight,
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=-1
            ))
        ])
    }

    cv_results = []

    for name, pipeline in approaches.items():

        print("\nEvaluating:", name)

        scores = cross_validate(
            pipeline,
            X_cv,
            y_train,
            cv=folds,
            scoring=scoring,
            n_jobs=1,
            error_score="raise"
        )

        cv_results.append({
            "model": name,
            "precision": scores["test_precision"].mean(),
            "recall": scores["test_recall"].mean(),
            "f1": scores["test_f1"].mean(),
            "pr_auc": scores["test_pr_auc"].mean(),
            "pr_auc_std": scores["test_pr_auc"].std(),
            "roc_auc": scores["test_roc_auc"].mean()
        })

        print(
            "Mean PR-AUC:",
            round(scores["test_pr_auc"].mean(), 6)
        )

    cv_comparison = pd.DataFrame(cv_results)

    cv_comparison = cv_comparison.sort_values(
        "pr_auc",
        ascending=False
    ).reset_index(drop=True)

    print("\nFive-fold CV comparison:")
    print(cv_comparison.round(6).to_string(index=False))

    best_model_name = cv_comparison.loc[0, "model"]

    best_pipeline = approaches[best_model_name]

    difference = (
        cv_comparison.loc[0, "pr_auc"] -
        cv_comparison.loc[1, "pr_auc"]
    )

    best_std = cv_comparison.loc[0, "pr_auc_std"]

    print("\nSelected model:", best_model_name)
    print("PR-AUC difference:", round(difference, 6))
    print("Best model fold standard deviation:",
          round(best_std, 6))

    if difference < best_std:
        print("Near-tie detected between top two models.")
        print("Winner selected by highest mean CV PR-AUC.")
    else:
        print("No near-tie under the stated criterion.")

    assert len(cv_comparison) == 5
    assert len(folds) == 5
    assert np.isfinite(
        cv_comparison.select_dtypes(include="number")
    ).all().all()

    print("\nSMOTE applied inside training folds only.")
    print("Test set not used for model selection.")

    print("\nTask 12 PASSED")

        # Task 13: Decision tree and pruning
    print("\nTASK 13: DECISION TREE AND PRUNING")

    X_tree_train = X_cv.copy()

    X_tree_test = X_test.drop(
        columns=[
            "refund_issued",
            "delivery_time_min"
        ],
        errors="ignore"
    )

    tree_models = {
        "Unpruned Decision Tree": DecisionTreeClassifier(
            criterion="gini",
            random_state=RANDOM_STATE
        ),

        "Pruned Decision Tree": DecisionTreeClassifier(
            criterion="gini",
            max_depth=4,
            min_samples_leaf=20,
            random_state=RANDOM_STATE
        )
    }

    tree_results = []
    fitted_trees = {}

    for name, tree in tree_models.items():

        print("\nTraining:", name)

        tree_pipeline = Pipeline([
            ("features", OrderFeatureTransformer()),
            ("preprocessing", make_preprocessor(linear=False)),
            ("model", tree)
        ])

        tree_pipeline.fit(
            X_tree_train,
            y_train
        )

        train_probabilities = tree_pipeline.predict_proba(
            X_tree_train
        )[:, 1]

        test_probabilities = tree_pipeline.predict_proba(
            X_tree_test
        )[:, 1]

        train_pr_auc = average_precision_score(
            y_train,
            train_probabilities
        )

        test_pr_auc = average_precision_score(
            y_test,
            test_probabilities
        )

        gap = train_pr_auc - test_pr_auc

        tree_results.append({
            "model": name,
            "train_pr_auc": train_pr_auc,
            "test_pr_auc": test_pr_auc,
            "train_test_gap": gap,
            "depth": tree.get_depth(),
            "leaves": tree.get_n_leaves()
        })

        fitted_trees[name] = tree_pipeline

        print("Training PR-AUC:", round(train_pr_auc, 6))
        print("Test PR-AUC:", round(test_pr_auc, 6))
        print("Train-test gap:", round(gap, 6))
        print("Tree depth:", tree.get_depth())
        print("Number of leaves:", tree.get_n_leaves())

    tree_comparison = pd.DataFrame(tree_results)

    print("\nDecision tree comparison:")
    print(tree_comparison.round(6).to_string(index=False))

    gap_reduction = (
        tree_comparison.loc[0, "train_test_gap"] -
        tree_comparison.loc[1, "train_test_gap"]
    )

    print("\nTrain-test gap reduction:",
          round(gap_reduction, 6))

    # Manual Gini impurity verification

    class_proportions = (
        y_train.value_counts(normalize=True)
    )

    manual_gini = (
        1 - np.sum(class_proportions ** 2)
    )

    pruned_pipeline = fitted_trees[
        "Pruned Decision Tree"
    ]

    pruned_tree = pruned_pipeline.named_steps["model"]

    library_gini = pruned_tree.tree_.impurity[0]

    print("\nManual root Gini:", manual_gini)
    print("Library root Gini:", library_gini)

    assert abs(
        manual_gini - library_gini
    ) <= 1e-9

    print("Root Gini verification PASSED")

    # Extract interpretable decision rules

    feature_names = (
        pruned_pipeline
        .named_steps["preprocessing"]
        .get_feature_names_out()
    )

    tree_rules = export_text(
        pruned_tree,
        feature_names=list(feature_names),
        max_depth=4
    )

    print("\nPruned decision tree rules:")
    print(tree_rules)

    assert pruned_tree.get_depth() <= 4

    print("\nTask 13 PASSED")

        # Task 14: Threshold tuning by business cost
    print("\nTASK 14: BUSINESS COST THRESHOLD TUNING")

    FN_COST = 120
    FP_COST = 15

    # Recreate the selected Task 12 model
    final_cancel_pipeline = Pipeline([
        ("features", OrderFeatureTransformer()),
        ("preprocessing", make_preprocessor(linear=True)),
        ("model", LogisticRegression())
    ])

    X_cancel_train = X_cv.copy()
    X_cancel_test = X_tree_test.copy()

    # Same stratified folds as Task 12
    threshold_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Out-of-fold training probabilities
    oof_probabilities = cross_val_predict(
        final_cancel_pipeline,
        X_cancel_train,
        y_train,
        cv=threshold_cv,
        method="predict_proba"
    )[:, 1]

    assert len(oof_probabilities) == len(y_train)

    assert np.isfinite(oof_probabilities).all()

    assert (
        (oof_probabilities >= 0) &
        (oof_probabilities <= 1)
    ).all()

    print("\nOOF predictions:", len(oof_probabilities))
    print("OOF probability verification PASSED")

    # Calculate metrics at a given threshold
    def evaluate_threshold(y_true, probabilities, threshold):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        ).ravel()

        cost = (
            (FN_COST * fn + FP_COST * fp)
            / len(y_true)
        ) * 1000

        return {
            "threshold": float(threshold),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "precision": precision_score(
                y_true,
                predictions,
                zero_division=0
            ),
            "recall": recall_score(
                y_true,
                predictions,
                zero_division=0
            ),
            "cost_per_1000": float(cost)
        }

    # Sweep exactly 91 thresholds
    thresholds = np.arange(5, 96) / 100

    assert len(thresholds) == 91

    threshold_results = []

    for threshold in thresholds:

        result = evaluate_threshold(
            y_train,
            oof_probabilities,
            threshold
        )

        threshold_results.append(result)

    threshold_table = pd.DataFrame(
        threshold_results
    )

    # Choose the lowest cost using training OOF only
    best_threshold_row = threshold_table.sort_values(
        ["cost_per_1000", "threshold"]
    ).iloc[0]

    best_threshold = float(
        best_threshold_row["threshold"]
    )

    print("\nThresholds evaluated:", len(threshold_table))

    print("\nTop 10 thresholds by OOF cost:")

    print(
        threshold_table
        .sort_values(["cost_per_1000", "threshold"])
        .head(10)
        .round(6)
        .to_string(index=False)
    )

    print("\nSelected threshold:", best_threshold)

    print(
        "Minimum OOF cost per 1000 orders:",
        round(best_threshold_row["cost_per_1000"], 2)
    )

    # Fit the selected model on all training orders
    final_cancel_pipeline.fit(
        X_cancel_train,
        y_train
    )

    # Evaluate fixed thresholds on held-out test data
    final_test_probabilities = (
        final_cancel_pipeline.predict_proba(
            X_cancel_test
        )[:, 1]
    )

    default_result = evaluate_threshold(
        y_test,
        final_test_probabilities,
        0.50
    )

    tuned_result = evaluate_threshold(
        y_test,
        final_test_probabilities,
        best_threshold
    )

    threshold_comparison = pd.DataFrame([
        default_result,
        tuned_result
    ])

    print("\nTest threshold comparison:")

    print(
        threshold_comparison
        .round(6)
        .to_string(index=False)
    )

    print("\nDefault threshold confusion matrix:")

    print(np.array([
        [default_result["tn"], default_result["fp"]],
        [default_result["fn"], default_result["tp"]]
    ]))

    print("\nTuned threshold confusion matrix:")

    print(np.array([
        [tuned_result["tn"], tuned_result["fp"]],
        [tuned_result["fn"], tuned_result["tp"]]
    ]))

    cost_savings = (
        default_result["cost_per_1000"] -
        tuned_result["cost_per_1000"]
    )

    savings_percentage = (
        cost_savings /
        default_result["cost_per_1000"]
    ) * 100

    print(
        "\nCost savings per 1000 orders:",
        round(cost_savings, 2)
    )

    print(
        "Cost savings percentage:",
        round(savings_percentage, 2)
    )

    # Save the selected threshold
    Path("models").mkdir(exist_ok=True)

    threshold_config = {
        "model": "Default Logistic Regression",
        "threshold": best_threshold,
        "false_negative_cost_inr": FN_COST,
        "false_positive_cost_inr": FP_COST,
        "selection_method": "5-fold training OOF minimum cost",
        "random_state": RANDOM_STATE
    }

    with open(
        "models/cancel_threshold.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            threshold_config,
            file,
            indent=4
        )

    # Verify saved threshold
    with open(
        "models/cancel_threshold.json",
        encoding="utf-8"
    ) as file:

        saved_threshold = json.load(file)

    assert saved_threshold["threshold"] == best_threshold

    print("\nThreshold saved: models/cancel_threshold.json")
    print("Saved threshold verification PASSED")

    print("Threshold selected using training OOF only.")
    print("Test set not used for threshold selection.")

    print("\nTask 14 PASSED")

    # Task 15: SHAP explainability
    print("\nTASK 15: EXPLANATION WITH SHAP")

    # Reuse the XGBoost configuration from Task 12
    shap_pipeline = clone(
        approaches["Weighted XGBoost"]
    )

    # Fit using training data only
    shap_pipeline.fit(X_train, y_train)

    # Extract the fitted pipeline components
    shap_feature_transformer = (
        shap_pipeline.named_steps["features"]
    )

    shap_preprocessor = (
        shap_pipeline.named_steps["preprocessing"]
    )

    shap_model = (
        shap_pipeline.named_steps["model"]
    )

    # Transform test data
    shap_test_features = (
        shap_feature_transformer.transform(X_test)
    )

    shap_X_test = shap_preprocessor.transform(
        shap_test_features
    )

    shap_feature_names = (
        shap_preprocessor.get_feature_names_out()
    )

    # Calculate SHAP values
    explainer = shap.TreeExplainer(
        shap_model,
        model_output="raw"
    )

    shap_values = np.asarray(
        explainer.shap_values(shap_X_test)
    )

    base_value = float(
        np.asarray(
            explainer.expected_value
        ).reshape(-1)[0]
    )

    assert shap_values.shape == shap_X_test.shape

    print("\nSHAP values shape:", shap_values.shape)
    print("SHAP base value:", base_value)

    # Global feature importance
    global_importance = pd.DataFrame({
        "feature": shap_feature_names,
        "mean_absolute_shap": np.abs(
            shap_values
        ).mean(axis=0)
    })

    global_importance = (
        global_importance.sort_values(
            "mean_absolute_shap",
            ascending=False
        ).reset_index(drop=True)
    )

    print("\nTop five global SHAP features:")

    print(
        global_importance.head(5).to_string(
            index=False
        )
    )

    # Predicted cancellation probabilities
    shap_probabilities = (
        shap_model.predict_proba(shap_X_test)[:, 1]
    )

    # Select highest, median and lowest risk orders
    sorted_indices = np.argsort(
        shap_probabilities
    )

    selected_orders = {
        "Highest risk": sorted_indices[-1],
        "Median risk": sorted_indices[
            len(sorted_indices) // 2
        ],
        "Lowest risk": sorted_indices[0]
    }

    # Raw XGBoost outputs (log-odds margins)
    raw_outputs = shap_model.predict(
        shap_X_test,
        output_margin=True
    )

    for risk_label, idx in selected_orders.items():

        print("\nOrder risk group:", risk_label)

        print(
            "Order ID:",
            test.iloc[idx]["order_id"]
        )

        print(
            "Actual cancellation:",
            int(y_test.iloc[idx])
        )

        print(
            "Predicted cancellation probability:",
            round(float(shap_probabilities[idx]), 6)
        )

        print("Base value:", round(base_value, 6))

        contributions = shap_values[idx]

        local_importance = pd.DataFrame({
            "feature": shap_feature_names,
            "shap_contribution": contributions
        })

        local_importance["absolute_shap"] = (
            local_importance[
                "shap_contribution"
            ].abs()
        )

        local_importance = (
            local_importance.sort_values(
                "absolute_shap",
                ascending=False
            )
        )

        top_three = local_importance.head(3)

        print("\nTop three feature contributions:")

        print(
            top_three[
                ["feature", "shap_contribution"]
            ].to_string(index=False)
        )

        # Verify SHAP additivity
        reconstructed_margin = (
            base_value + contributions.sum()
        )

        actual_margin = float(raw_outputs[idx])

        absolute_error = abs(
            reconstructed_margin - actual_margin
        )

        print(
            "Base value + sum of SHAP values:",
            reconstructed_margin
        )

        print("Raw model output:", actual_margin)

        print("Absolute error:", absolute_error)

        assert absolute_error <=1e-4

        print("SHAP additivity verification PASSED")

        # Generate a plain-language explanation
        explanation_parts = []

        for _, row in top_three.iterrows():

            feature = row["feature"]

            feature = feature.replace(
                "numeric__", ""
            ).replace(
                "categorical__", ""
            ).replace("_", " ")

            direction = (
                "increased"
                if row["shap_contribution"] > 0
                else "decreased"
                if row["shap_contribution"] < 0
                else "did not change"
            )

            explanation_parts.append(
                f"{feature} {direction} the predicted risk"
            )

        print(
            "Operations explanation:"
            + "; ".join(explanation_parts)
            + "."
        )

    print("\nXGBoost used for explainability only.")

    print(
        "Selected cancellation model and "
        "threshold remain unchanged."
    )

    print("\nTask 15 PASSED")

    # Task 16: Save final cancellation pipeline
    print("\nTASK 16: SAVE FINAL CANCELLATION PIPELINE")

    # Refit the selected model on the full training set
    final_cancel_pipeline = clone(best_pipeline)

    final_cancel_pipeline.fit(
        X_train,
        y_train
    )

    print("Final model:", best_model_name)

    # Verify the feature engineering step
    first_step_name, first_transformer = (
        final_cancel_pipeline.steps[0]
    )

    print("First pipeline step:", first_step_name)
    print(
        "First transformer:",
        type(first_transformer).__name__
    )

    # Create models directory
    Path("models").mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = Path(
        "models/cancel_pipeline.joblib"
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the complete fitted pipeline
    joblib.dump(
        final_cancel_pipeline,
        model_path,
        compress=3
    )

    # Verify artifact exists and is under 25 MB
    assert model_path.exists()

    file_size_bytes = model_path.stat().st_size
    file_size_mb = file_size_bytes / 1_000_000

    assert file_size_bytes < 25_000_000

    print("\nPipeline saved:", model_path)
    print("File size (bytes):", file_size_bytes)
    print("File size (MB):", round(file_size_mb, 6))

    # Calculate SHA-256 hash
    model_hash = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()

    print("SHA-256:", model_hash)

    # Reload our locally generated model
    loaded_pipeline = joblib.load(model_path)

    # Load the previously selected threshold
    threshold_path = Path(
        "models/cancel_threshold.json"
    )

    assert threshold_path.exists()

    with threshold_path.open(
        "r",
        encoding="utf-8"
    ) as file:
        threshold_config = json.load(file)

    saved_threshold = float(
        threshold_config["threshold"]
    )

    assert threshold_config["model"] == best_model_name
    assert 0.05 <= saved_threshold <= 0.95

    print("\nSaved threshold:", saved_threshold)

    # Verify predictions on five test orders
    sample_orders = X_test.head(5).copy()

    original_probabilities = (
        final_cancel_pipeline.predict_proba(
            sample_orders
        )[:, 1]
    )

    loaded_probabilities = (
        loaded_pipeline.predict_proba(
            sample_orders
        )[:, 1]
    )

    np.testing.assert_allclose(
        original_probabilities,
        loaded_probabilities,
        rtol=0,
        atol=1e-10
    )

    assert np.isfinite(loaded_probabilities).all()

    assert(
        (loaded_probabilities >= 0) &
        (loaded_probabilities <= 1)
    ).all()

    tuned_predictions = (
        loaded_probabilities >= saved_threshold
    ).astype(int)

    verification_table = pd.DataFrame({
        "order_id": sample_orders["order_id"].to_numpy(),
        "actual": y_test.head(5).to_numpy(),
        "cancel_probability": loaded_probabilities,
        "predicted_class": tuned_predictions
    })

    print("\nReloaded pipeline predictions:")

    print(
        verification_table.round(6).to_string(
            index=False
        )
    )

    print("\nModel reload verification PASSED")
    print("Probability verification PASSED")
    print("Model size verification PASSED")
    print("Threshold verification PASSED")

    print(
        "\nSecurity warning: Never load a model "
        "file from an untrusted source."
    )

    print("\nTask 16 PASSED")
    print("\nPART B STAGE 2 CODING COMPLETED")

if __name__ == "__main__":
    main()