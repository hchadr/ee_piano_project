import numpy as np
import matplotlib.pyplot as plt
import json

from pathlib import Path
from data_model import processed_data
from model import load_dataset, calculate_statistics, standardize_features, train_model, save_results, save_config, calculate_step_size

# retrains the model on all 8 non-test recordings using the hyperparameters selected through cross-validation.
def train_final_model(feature_type, method = "lr"):
    run = f"{method}_{feature_type}"
    
    cv_path = Path("results") / f"cv_{run}" / "cv_results.json"

    with open(cv_path, "r") as file:
        cv_results = json.load(file)

    best_model = cv_results["best_model"]

    regularization = best_model["regularization"]
    threshold = best_model["threshold"]
    number_iterations = cv_results["number_iterations"]

    train_files = sorted(processed_data.glob("train_*.npz"))
    validation_files = sorted(processed_data.glob("val_*.npz"))

    files = train_files + validation_files

    if len(files) != 8:
        raise ValueError("Expected 8 non-test recordings")

    features, labels = load_dataset("train", feature_type, files = files)

    mean, std = calculate_statistics(features)
    features = standardize_features(features, mean, std)

    alpha = calculate_step_size(features, regularization, method)
    
    print(f"\nTraining final model: {run}")
    print(f"Training features: {features.shape}")
    print(f"Training labels: {labels.shape}")
    print(f"Regularization: {regularization}")
    print(f"Threshold: {threshold:.2f}")
    print(f"Step size: {alpha:.6f}")

    weights, bias, cost_history = train_model(
        features,
        labels,
        alpha = alpha,
        number_iterations = number_iterations,
        regularization = regularization,
        method = method
    )

    run = f"final_{run}"

    results_path = Path("results") / run
    results_path.mkdir(parents = True, exist_ok = True)

    np.savez_compressed(
        results_path / "model.npz",
        weights = weights,
        bias = bias,
        mean = mean,
        std = std,
        regularization = regularization,
        threshold = threshold,
        step = alpha,
        number_iterations = number_iterations,
        feature_type = feature_type,
        method = method,
        cost_history = cost_history
    )

    save_results(
        run, "train", feature_type,
        weights, bias, mean, std
    )

    save_results(
        run, "val", feature_type,
        weights, bias, mean, std
    )

    save_config(
        run,
        feature_type,
        regularization,
        threshold,
        alpha,
        number_iterations,
        method = method
    )

    plt.figure(figsize = (8, 5))
    plt.plot(cost_history)
    plt.xlabel("Iteration")
    plt.ylabel("Cost")
    plt.title(f"Final Training Cost ({method.upper()}, {feature_type})")
    plt.grid()
    plt.tight_layout()
    plt.savefig(results_path / "convergence.png")
    plt.close()

    print(f"Final model saved to {results_path}")
    
if __name__ == "__main__":
    train_final_model("hsum", method = "svm")