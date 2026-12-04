import numpy as np
import matplotlib.pyplot as plt
import json

from pathlib import Path

results_path = Path("results")

# loads saved cross-validation results
def load_cv_results(feature_type, method = "lr"):
    path = results_path / f"cv_{method}_{feature_type}" / "cv_results.json"

    with open(path, "r") as file:
        results = json.load(file)

    return results

# compares the effect of regularization across models
def plot_regularization(raw_results, hsum_results, svm_results):
    raw = raw_results["results"]
    hsum = hsum_results["results"]
    svm = svm_results["results"]

    regularization_values = [str(result["regularization"]) for result in raw]

    raw_f1 = [result["mean_f1"] for result in raw]
    hsum_f1 = [result["mean_f1"] for result in hsum]
    svm_f1 = [result["mean_f1"] for result in svm]

    raw_std = [result["std_f1"] for result in raw]
    hsum_std = [result["std_f1"] for result in hsum]
    svm_std = [result["std_f1"] for result in svm]

    plt.figure(figsize = (8, 5))

    plt.errorbar(
        regularization_values, raw_f1,
        yerr = raw_std, marker = "o",
        capsize = 4, label = "LR - Raw CQT"
    )

    plt.errorbar(
        regularization_values, hsum_f1,
        yerr = hsum_std, marker = "o",
        capsize = 4, label = "LR - Harmonic Sums"
    )

    plt.errorbar(
        regularization_values, svm_f1,
        yerr = svm_std, marker = "o",
        capsize = 4, label = "SVM - Harmonic Sums"
    )

    plt.xlabel("Regularization Strength")
    plt.ylabel("Mean Validation F1")
    plt.title("Effect of L2 Regularization")
    plt.legend()
    plt.grid(alpha = 0.3)
    plt.tight_layout()

    plt.savefig(results_path / "cv_regularization.png", dpi = 200)
    plt.close()
    
# compares classification thresholds at the selected regularization strengths
def plot_thresholds(raw_results, hsum_results, svm_results):
    raw = raw_results["best_model"]
    hsum = hsum_results["best_model"]
    svm = svm_results["best_model"]

    plt.figure(figsize = (8, 5))

    plt.plot(
        raw["thresholds"], raw["mean_scores"],
        marker = "o", label = "LR - Raw CQT"
    )

    plt.plot(
        hsum["thresholds"], hsum["mean_scores"],
        marker = "o", label = "LR - Harmonic Sums"
    )

    plt.plot(
        svm["thresholds"], svm["mean_scores"],
        marker = "o", label = "SVM - Harmonic Sums"
    )

    plt.axvline(
        raw["threshold"], color = "C0",
        linestyle = "--", alpha = 0.5,
        label = f"Raw LR optimal: {raw['threshold']:.2f}"
    )

    plt.axvline(
        hsum["threshold"], color = "C1",
        linestyle = "--", alpha = 0.5,
        label = f"Hsum LR optimal: {hsum['threshold']:.2f}"
    )

    plt.axvline(
        svm["threshold"], color = "C2",
        linestyle = "--", alpha = 0.5,
        label = f"SVM optimal: {svm['threshold']:.2f}"
    )

    plt.xlabel("Classification Threshold")
    plt.ylabel("Mean Validation F1")
    plt.title("Effect of Classification Threshold")
    plt.legend()
    plt.grid(alpha = 0.3)
    plt.tight_layout()

    plt.savefig(results_path / "cv_thresholds.png", dpi = 200)
    plt.close()
    
# compares validation performance across individual folds
def plot_fold_performance(raw_results, hsum_results, svm_results):
    raw = raw_results["best_model"]
    hsum = hsum_results["best_model"]
    svm = svm_results["best_model"]

    folds = np.arange(1, 5)
    width = 0.25

    plt.figure(figsize = (8, 5))

    plt.bar(
        folds - width, raw["fold_f1"],
        width = width, label = "LR - Raw CQT"
    )

    plt.bar(
        folds, hsum["fold_f1"],
        width = width, label = "LR - Harmonic Sums"
    )

    plt.bar(
        folds + width, svm["fold_f1"],
        width = width, label = "SVM - Harmonic Sums"
    )

    plt.xticks(folds)
    plt.xlabel("Fold")
    plt.ylabel("Validation F1")
    plt.title("Performance Across Cross-Validation Folds")
    plt.legend()
    plt.ylim(0, 1)
    plt.grid(axis = "y", alpha = 0.3)
    plt.tight_layout()

    plt.savefig(results_path / "cv_fold_performance.png", dpi = 200)
    plt.close()
    
# compares convergence of the two final logistic regression models
def plot_convergence():
    with np.load(results_path / "final_lr_raw" / "model.npz") as model:
        raw_cost = model["cost_history"]

    with np.load(results_path / "final_lr_hsum" / "model.npz") as model:
        hsum_cost = model["cost_history"]

    plt.figure(figsize = (8, 5))

    plt.plot(np.arange(1, len(raw_cost) + 1), raw_cost, label = "Raw CQT")

    plt.plot(np.arange(1, len(hsum_cost) + 1), hsum_cost, label = "Harmonic Sums")

    plt.xlabel("Gradient Descent Iteration")
    plt.ylabel("Training Cost")
    plt.title("Logistic Regression Training Convergence")
    plt.legend()
    plt.grid(alpha = 0.3)
    plt.tight_layout()

    plt.savefig(results_path / "final_convergence.png", dpi = 200)
    plt.close()
    
# plots convergence of the final SVM model
def plot_svm_convergence():
    with np.load(results_path / "final_svm_hsum" / "model.npz") as model:
        cost_history = model["cost_history"]

    plt.figure(figsize = (8, 5))

    plt.plot(
        np.arange(1, len(cost_history) + 1),
        cost_history,
        label = "SVM - Harmonic Sums"
    )

    plt.xlabel("Gradient Descent Iteration")
    plt.ylabel("Regularized Squared-Margin Cost")
    plt.title("SVM Training Convergence")
    plt.legend()
    plt.grid(alpha = 0.3)
    plt.tight_layout()

    plt.savefig(results_path / "svm_convergence.png", dpi = 200)
    plt.close()
    
if __name__ == "__main__":
    raw_results = load_cv_results("raw")
    hsum_results = load_cv_results("hsum")
    svm_results = load_cv_results("hsum", method = "svm")

    plot_regularization(raw_results, hsum_results, svm_results)
    plot_thresholds(raw_results, hsum_results, svm_results)
    plot_fold_performance(raw_results, hsum_results, svm_results)

    plot_convergence()
    plot_svm_convergence()

    print("All visualizations saved.")