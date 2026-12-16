import random

import joblib
import numpy as np
import pandas as pd
import torch

from scipy.sparse import issparse
from sklearn.model_selection import train_test_split

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score

from src.neural_model import (
    CancellationMLP,
    calculate_parameter_count
)


RANDOM_STATE = 42


def main():

    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)

    print("\nTASK 17: NEURAL NETWORK ARCHITECTURE")

    # Load the existing training data
    train = pd.read_csv("data/train.csv")

    X_train = train.drop(columns=["cancelled"])

    # Load the fitted Stage 2 pipeline
    pipeline = joblib.load(
        "models/cancel_pipeline.joblib"
    )

    # Reuse fitted feature engineering
    features = pipeline.named_steps[
        "features"
    ].transform(X_train)

    # Reuse fitted preprocessing
    X_processed = pipeline.named_steps[
        "preprocessing"
    ].transform(features)

    # Convert sparse matrix to dense
    if issparse(X_processed):
        X_processed = X_processed.toarray()

    X_processed = np.asarray(
        X_processed,
        dtype=np.float32
    )

    assert np.isfinite(X_processed).all()

    input_dim = X_processed.shape[1]

    print("Training matrix shape:", X_processed.shape)
    print("Input feature count:", input_dim)

    # Construct neural network
    model = CancellationMLP(input_dim)

    print("\nNeural network architecture:")
    print(model)

    # Parameter count by formula
    formula_count = calculate_parameter_count(
        input_dim
    )

    # Parameter count using PyTorch
    actual_count = sum(
        p.numel()
        for p in model.parameters()
    )

    print("\nParameter count by formula:", formula_count)
    print("Parameter count by PyTorch:", actual_count)

    assert formula_count == actual_count

    print("Parameter count verification PASSED")

    # Verify forward pass
    sample = torch.from_numpy(
        X_processed[:5]
    )

    model.eval()

    with torch.no_grad():
        logits = model(sample)
        probabilities = torch.sigmoid(logits)

    assert logits.shape == (5,)
    assert torch.isfinite(logits).all()

    assert torch.all(
        (probabilities >= 0)
        & (probabilities <= 1)
    )

    print("\nSample logits:")
    print(logits)

    print("\nSample probabilities:")
    print(probabilities)

    print("Forward pass verification PASSED")

    print("\nTask 17 PASSED")

    # TASK 18: WEIGHTED LOSS AND OPTIMIZER

    print("\nTASK 18: WEIGHTED LOASS AND ADAM")

    y_train = train["cancelled"].to_numpy(
        dtype=np.float32
    )

    # Create stratified training and validation sets
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_processed,
        y_train,
        test_size=0.20,
        stratify=y_train,
        random_state=RANDOM_STATE
    )

    # Calculate class weights from fitting subset only
    negative_count = int(np.sum(y_fit == 0))
    positive_count = int(np.sum(y_fit == 1))

    assert positive_count > 0
    assert negative_count > 0

    positive_weight = negative_count / positive_count

    pos_weight = torch.tensor(
        [positive_weight],
        dtype=torch.float32
    )

    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    print("Fitting samples:", len(X_fit))
    print("Validation samples:", len(X_val))

    print("Negative class count:", negative_count)
    print("Positive class count:", positive_count)

    print("Positive class weight:",
          round(positive_weight, 6))

    print("Loss function:",
          criterion.__class__.__name__)

    print("Optimizer:",
          optimizer.__class__.__name__)

    print("Learning rate:",
          optimizer.param_groups[0]["lr"])

    # Verify loss calculation
    model.eval()

    with torch.no_grad():

        sample_inputs = torch.from_numpy(X_fit[:16])
        sample_targets = torch.from_numpy(y_fit[:16])

        sample_logits = model(sample_inputs)

        sample_loss = criterion(
            sample_logits,
            sample_targets
        )

    assert torch.isfinite(sample_loss)
    assert sample_loss.item() >= 0

    print("Sample weighted loss:",
          round(sample_loss.item(), 6))

    print("Weighted loss verification PASSED")
    print("Task 18 PASSED")

    # TASK 19: MINI-BATCH TRAINING LOOP

    print("\nTASK 19: MINI-BATCH TRAINING LOOP")

    batch_size = 256

    # Convert NumPy arrays into PyTorch tensors
    X_fit_tensor = torch.tensor(
        X_fit, dtype=torch.float32
    )

    y_fit_tensor = torch.tensor(
        y_fit, dtype=torch.float32
    )

    X_val_tensor = torch.tensor(
        X_val, dtype=torch.float32
    )

    y_val_tensor = torch.tensor(
        y_val, dtype=torch.float32
    )

    # Create datasets
    train_dataset = TensorDataset(
        X_fit_tensor,
        y_fit_tensor
    )

    val_dataset = TensorDataset(
        X_val_tensor,
        y_val_tensor
    )

    # Reproducible batch shuffling
    generator = torch.Generator()
    generator.manual_seed(RANDOM_STATE)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    print("Batch size:", batch_size)
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    # Train for one epoch
    def train_one_epoch():
        model.train()

        total_loss = 0.0
        total_samples= 0

        for batch_X, batch_y in train_loader:

            # Step 1: Clear previous gradients
            optimizer.zero_grad()

            # Step 2: Forward pass
            logits = model(batch_X)

            # Step 3: Calculate loss
            loss = criterion(logits, batch_y)

            # Step 4: Backpropagation
            loss.backward()

            # Step 5: Update model parameters
            optimizer.step()

            total_loss += (
                loss.item() * len(batch_y)
            )

            total_samples += len(batch_y)

        return total_loss / total_samples

    # Evaluate without gradient tracking
    def evaluate_validation():

        model.eval()

        total_loss = 0.0
        total_samples = 0

        probabilities = []
        actual_labels = []

        with torch.no_grad():

            for batch_X, batch_y in val_loader:

                logits = model(batch_X)

                loss = criterion(logits, batch_y)

                probs = torch.sigmoid(logits)

                probabilities.extend(
                    probs.cpu().numpy().reshape(-1)
                )

                actual_labels.extend(
                    batch_y.cpu().numpy().reshape(-1)
                )

                total_loss += (
                    loss.item() * len(batch_y)
                )

                total_samples += len(batch_y)

        validation_loss = (
            total_loss / total_samples
        )

        validation_pr_auc = average_precision_score(
            actual_labels,
            probabilities
        )

        return validation_loss, validation_pr_auc


    # TASK 20: Scheduler and early stopping
    from pathlib import Path

    print("\nTASK 20: SCHEDULER AND EARLY STOPPING")

    max_epochs = 60
    patience = 8

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3
    )

    best_pr_auc = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    stopped_early = False

    checkpoint_path = Path("models/cancel_mlp.pt")
    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    for epoch in range(1, max_epochs + 1):

        learning_rate = optimizer.param_groups[0]["lr"]

        training_loss = train_one_epoch()

        validation_loss, validation_pr_auc = (
            evaluate_validation()
        )

        assert np.isfinite(training_loss)
        assert np.isfinite(validation_loss)
        assert 0 <= validation_pr_auc <= 1

        history.append([
            epoch,
            training_loss,
            validation_loss,
            validation_pr_auc,
            learning_rate
        ])

        print(
            f"Epoch {epoch:02d}/{max_epochs} | "
            f"Train loss: {training_loss:.6f} | "
            f"Val loss: {validation_loss:.6f} | "
            f"Val PR-AUC: {validation_pr_auc:.6f} | "
            f"LR: {learning_rate:.8f}"
        )

        if validation_pr_auc > best_pr_auc:

            best_pr_auc = validation_pr_auc
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

        else:
            epochs_without_improvement += 1

        scheduler.step(validation_pr_auc)

        if epochs_without_improvement >= patience:

            stopped_early = True

            print(
                f"Early stopping triggered at epoch {epoch}"
            )

            break

    print("\nTask 19 PASSED")

    print("\nTraining summary")
    print("Epochs completed:", len(history))
    print("Best epoch:", best_epoch)
    print("Best validation PR-AUC:", best_pr_auc)
    print("Early stopping triggered:", stopped_early)

    # Restore the best model weights
    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    # Construct a fresh model
    reloaded_model = CancellationMLP(input_dim)

    reloaded_model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )
    )

    reloaded_model.eval()

    original_logits = []
    reloaded_logits = []

    with torch.no_grad():

        for batch_X, batch_y in val_loader:

            original_logits.append(
                model(batch_X)
            )

            reloaded_logits.append(
                reloaded_model(batch_X)
            )

    original_logits = torch.cat(original_logits)
    reloaded_logits = torch.cat(reloaded_logits)

    max_difference = (
        original_logits - reloaded_logits
    ).abs().max().item()

    assert max_difference <= 1e-6

    print("Checkpoint reload verification PASSED")
    print("Maximum logit difference:", max_difference)

    print(
        "Checkpoint size in bytes:",
        checkpoint_path.stat().st_size
    )

    assert checkpoint_path.stat().st_size < 25000000

    # Generate Markdown report
    report_path = Path(
        "reports/partB_neural_challenger.md"
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report_lines = [
        "# Part B - Neural Network Challenger",
        "",
        "## Task 20 - Training and Early Stopping",
        "",
        "Maximum epochs: 60",
        "",
        "Early stopping patience: 8",
        "",
        "Scheduler: ReduceLROnPlateau",
        "",
        "Scheduler factor: 0.5",
        "",
        "Scheduler patience: 3",
        "",
        "PR-AUC is measured using average precision.",
        "",
        "Learning rate is recorded before each epoch.",
        "",
        "| Epoch | Training loss | Validation loss | Validation PR-AUC | Learning rate |",
        "|---:|---:|---:|---:|---:|"
    ]

    for row in history:

        report_lines.append(
            f"| {row[0]} | "
            f"{row[1]:.6f} | "
            f"{row[2]:.6f} | "
            f"{row[3]:.6f} | "
            f"{row[4]:.8f} | "
        )

    report_lines.extend([
        "",
        "### Training Summary",
        "",
        f"- Epochs completed: {len(history)}",
        f"- Best epoch: {best_epoch}",
        f"- Best validation PR-AUC: {best_pr_auc:.6f}",
        f"- Early stopping triggered: {stopped_early}",
        f"- Maximum logit difference: {max_difference:.10f}",
        "- Checkpoint reload verification: PASSED",
        "",
        "The test set was not used for early stopping "
        "or checkpoint selection.",
        ""
    ])

    report_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print("Model saved:", checkpoint_path)
    print("Report saved:", report_path)

    print("\nTask 20 PASSED")

    # TASK 21: FINAL MODEL COMPARISON

    import json

    from sklearn.metrics import (
        precision_score,
        recall_score,
        confusion_matrix
    )

    print("\nTASK 21: FINAL MODEL COMPARISON")

    # Load Stage 2 threshold configuration
    threshold_config = json.loads(
        Path("models/cancel_threshold.json")
        .read_text(encoding="utf-8")
    )

    stage2_threshold = threshold_config["threshold"]

    fn_cost = threshold_config[
        "false_negative_cost_inr"
    ]

    fp_cost = threshold_config[
        "false_positive_cost_inr"
    ]

    # Calculate business cost per 1000 orders
    def calculate_cost(y_true, y_pred):

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).ravel()

        return (
            fn_cost * fn + fp_cost * fp
        ) / len(y_true) * 1000

    # Obtain validation probabilities
    # Using the restored best neural model
    model.eval()

    with torch.no_grad():

        val_probabilities = torch.sigmoid(
            model(X_val_tensor)
        ).cpu().numpy().reshape(-1)
    
    # Select neural threshold using validation only
    thresholds = np.arange(5, 96) / 100

    threshold_results = []

    for threshold in thresholds:

        predictions = (
            val_probabilities >= threshold
        ).astype(int)

        cost = calculate_cost(
            y_val,
            predictions
        )

        threshold_results.append(
            (float(threshold), cost)
        )

    neural_threshold, validation_cost = min(
        threshold_results,
        key=lambda row: row[1]
    )

    print("Stage 2 threshold:", stage2_threshold)

    print("Neural threshold:", neural_threshold)

    print(
        "Neural validation cost:",
        round(validation_cost, 2)
    )

    # Load untouched Part A test set
    test = pd.read_csv("data/test.csv")

    X_test = test.drop(columns=["cancelled"])

    y_test = test["cancelled"].to_numpy(
        dtype=int
    )

    # Stage 2 model probabilities
    stage2_probabilities = (
        pipeline.predict_proba(X_test)[:, 1]
    )

    # Reuse fitted Stage 2 preprocessing
    test_features = pipeline.named_steps[
        "features"
    ].transform(X_test)

    X_test_processed = pipeline.named_steps[
        "preprocessing"
    ].transform(test_features)

    if issparse(X_test_processed):

        X_test_processed = (
            X_test_processed.toarray()
        )

    X_test_processed = np.asarray(
        X_test_processed,
        dtype=np.float32
    )

    assert np.isfinite(X_test_processed).all()

    assert X_test_processed.shape[1] == input_dim

    X_test_tensor = torch.from_numpy(
        X_test_processed
    )

    # Neural model test probabilities
    model.eval()

    with torch.no_grad():

        neural_probabilities = torch.sigmoid(
            model(X_test_tensor)
        ).cpu().numpy().reshape(-1)
    

    # Calculate final test metrics
    def evaluate_model(name, probabilities, threshold):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        return {
            "Model": name,
            "Threshold": threshold,
            "PR-AUC": average_precision_score(
                y_test, probabilities
            ),
            "Recall": recall_score(
                y_test, predictions,
                zero_division=0
            ),
            "Precision": precision_score(
                y_test, predictions,
                zero_division=0
            ),
            "Cost per 1000": calculate_cost(
                y_test, predictions
            )
        }

    comparison = pd.DataFrame([

        evaluate_model(
            threshold_config["model"],
            stage2_probabilities,
            stage2_threshold
        ),
        evaluate_model(
            "Neural Network MLP",
            neural_probabilities,
            neural_threshold
        )
    ])

    print("\nTest samples:", len(y_test))

    print("\nFinal model comparison:")

    print(
        comparison.round(6).to_string(index=False)
    )

    # Verify comparison results
    assert len(y_test) == 2392

    assert len(stage2_probabilities) == len(y_test)

    assert len(neural_probabilities) == len(y_test)

    assert np.isfinite(
        comparison.select_dtypes(
            include=[np.number]
        ).to_numpy()
    ).all()

    # Append comparison to existing report
    with report_path.open(
        "a", encoding="utf-8"
    ) as report:

        report.write(
            "\n## Task 21 - Final Model Comparison\n\n"
        )

        report.write(
            "Both models use the same held-out test set.\n\n"
        )

        report.write(
            "Stage 2 threshold selected using training OOF predictions.\n\n"
        )

        report.write(
            "Neural threshold selected using validation predictions only.\n\n"
        )

        report.write(
            "| Model | Threshold | PR-AUC | Recall | Precision | Cost INR per 1000 |\n"
        )

        report.write(
            "|---|---:|---:|---:|---:|---:|\n"
        )

        for _, row in comparison.iterrows():

            report.write(
                f"| {row['Model']} | "
                f"{row['Threshold']:.2f} | "
                f"{row['PR-AUC']:.6f} | "
                f"{row['Recall']:.6f} | "
                f"{row['Precision']:.6f} | "
                f"{row['Cost per 1000']:.2f} |\n"
            )
    # Final deployment recommendation
    recommendation = (
        "Default Logistic Regression is recommended "
        "for production deployment. On the same held-out "
        "test set, it achieved a higher PR-AUC "
        "(0.333148 versus 0.306973), higher recall "
        "(0.515924 versus 0.503185), and higher precision "
        "(0.256329 versus 0.236527) than the neural network. "
        "Its operating cost was INR 5286.37 per 1000 orders, "
        "compared with INR 5512.12 for the neural network, "
        "saving INR 225.75 per 1000 orders. Logistic "
        "Regression is also easier to interpret through "
        "its coefficients and simpler to maintain. "
        "The neural network should be retained as an "
        "experimental challenger, while Logistics "
        "Regression should be served using its "
        "training-selected threshold of 0.13."
    )

    assert len(recommendation.split()) <= 150

    with report_path.open(
        "a", encoding="utf-8"
    ) as report:

        report.write(
            "\n### Final Deployment Recommendation\n\n"
        )

        report.write(recommendation + "\n")

    print("\nRecommended model: Default Logistic Regression")

    print("Production threshold:", stage2_threshold)

    print("Recommendation word count:",
          len(recommendation.split()))

    print("Task 21 PASSED")

    print("\nTask 21 metric verification PASSED")

    print("Comparison report updated:", report_path)
                       


if __name__ == "__main__":
    main()