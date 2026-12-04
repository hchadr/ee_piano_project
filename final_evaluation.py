import numpy as np
import json

from pathlib import Path
from model import load_dataset, standardize_features
from model import predict_probabilities, save_results
from evaluate import evaluate

results_path = Path("results")

# evaluates a saved final model on the test recordings
def evaluate_final_model(run):

    model_path = results_path / run

    with np.load(model_path / "model.npz") as model:
        weights = model["weights"]
        bias = model["bias"]
        mean = model["mean"]
        std = model["std"]
        threshold = model["threshold"].item()
        regularization = model["regularization"].item()
        feature_type = model["feature_type"].item()

    test_features, test_labels = load_dataset("test", feature_type)

    test_features = standardize_features(test_features, mean, std)

    probabilities = predict_probabilities(test_features, weights, bias)

    metrics = evaluate(probabilities, test_labels,threshold = threshold)

    print(f"\nModel: {run}")
    print(f"Regularization: {regularization}")
    print(f"Threshold: {threshold:.2f}")
    print(f"Test precision: {metrics['precision']:.4f}")
    print(f"Test recall: {metrics['recall']:.4f}")
    print(f"Test F1: {metrics['f1']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")

    save_results(
        run, "test", feature_type,
        weights, bias, mean, std
    )

    for key, value in metrics.items():
        if isinstance(value, np.ndarray):
            metrics[key] = value.tolist()
        elif isinstance(value, np.generic):
            metrics[key] = value.item()

    with open(model_path / "test_metrics.json", "w") as file:
        json.dump(metrics, file, indent = 4)

    return metrics


if __name__ == "__main__":
    runs = [
        "final_lr_raw",
        "final_lr_hsum",
        "final_svm_hsum"
    ]

    results = {}

    for run in runs:
        results[run] = evaluate_final_model(run)

    with open(results_path / "final_test_results.json", "w") as file:
        json.dump(results, file, indent = 4)

    print("\nFinal test evaluation complete.")