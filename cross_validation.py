import numpy as np
import json
from pathlib import Path

from data_model import processed_data
from model import load_dataset, calculate_statistics, standardize_features, train_model, predict_probabilities, calculate_step_size
from evaluate import sweep_thresholds

# a fold is a subset of the dataset which is used in cross-validation.

# creates 4 folds of 2 recordings each
def create_folds():
    train_files = sorted(processed_data.glob("train_*.npz"))
    validation_files = sorted(processed_data.glob("val_*.npz"))

    files = train_files + validation_files

    if len(files) != 8:
        raise ValueError("Expected 8 non-test recordings")

    rng = np.random.default_rng(0)
    files = rng.permutation(files)

    folds = np.array_split(files, 4)

    return folds

# performs cross-validation for one feature type
def cross_validate(feature_type, folds, number_iterations = 500, method = "lr"):
    regularization_values = [0, 0.00001, 0.0001, 0.001, 0.01, 0.1]
    thresholds = np.arange(0.05, 1, 0.05)

    results = []

    results_path = Path("results") / f"cv_{method}_{feature_type}"
    results_path.mkdir(parents = True, exist_ok = True)

    for regularization in regularization_values:
        print(f"\nFeature type: {feature_type}")
        print(f"Regularization: {regularization}")

        fold_scores = []

        for i in range(len(folds)):
            print(f"\nFold {i + 1}")

            validation_files = list(folds[i])
            train_files = []

            for j in range(len(folds)):
                if j != i:
                    train_files.extend(folds[j])

            train_features, train_labels = load_dataset(
                "train", feature_type, files = train_files
            )

            validation_features, validation_labels = load_dataset(
                "val", feature_type, files = validation_files
            )

            # calculate statistics using only the training recordings.
            mean, std = calculate_statistics(train_features)

            train_features = standardize_features(train_features, mean, std)
            validation_features = standardize_features(
                validation_features, mean, std
            )

            alpha = calculate_step_size(train_features, regularization, method)

            weights, bias, cost_history = train_model(
                train_features,
                train_labels,
                alpha = alpha,
                number_iterations = number_iterations,
                regularization = regularization,
                method = method
            )

            probabilities = predict_probabilities(
                validation_features, weights, bias
            )

            save_path = results_path / f"lambda_{regularization}_fold_{i + 1}.npz"

            np.savez_compressed(
                save_path,
                P = probabilities,
                R = validation_labels,
                files = [file.name for file in validation_files],
                cost_history = cost_history,
                step = alpha
            )

            scores = sweep_thresholds(
                probabilities,
                validation_labels,
                thresholds = thresholds
            )

            fold_scores.append(scores["f1"])

            print(f"Fold best F1: {scores['best_f1']:.4f}")

        fold_scores = np.array(fold_scores)

        mean_scores = np.mean(fold_scores, axis = 0)
        std_scores = np.std(fold_scores, axis = 0)

        best_index = np.argmax(mean_scores)

        results.append({
            "regularization": regularization,
            "threshold": float(thresholds[best_index]),
            "mean_f1": float(mean_scores[best_index]),
            "std_f1": float(std_scores[best_index]),
            "fold_f1": fold_scores[:, best_index].tolist(),
            "thresholds": thresholds.tolist(),
            "mean_scores": mean_scores.tolist(),
            "std_scores": std_scores.tolist()
        })

        print(f"Best threshold: {thresholds[best_index]:.2f}")
        print(f"Mean F1: {mean_scores[best_index]:.4f}")
        print(f"Std F1: {std_scores[best_index]:.4f}")

    return results

# selects and saves the best cross-validation configuration.
def save_cv_results(feature_type, results, folds, number_iterations, method = "lr"):
    best_model = max(results, key = lambda result: result["mean_f1"])
    results_path = Path("results") / f"cv_{method}_{feature_type}"

    config = {
        "features": feature_type,
        "method": method,
        "number_iterations": number_iterations,
        "folds": [
            [file.name for file in fold] for fold in folds
        ],
        "best_model": best_model,
        "results": results
    }

    with open(results_path / "cv_results.json", "w") as file:
        json.dump(config, file, indent = 4)

    print(f"\nBest configuration ({feature_type})")
    print(f"Regularization: {best_model['regularization']}")
    print(f"Threshold: {best_model['threshold']:.2f}")
    print(f"Mean F1: {best_model['mean_f1']:.4f}")
    print(f"Std F1: {best_model['std_f1']:.4f}")
    print(f"Individual fold F1: {best_model['fold_f1']}")

    return best_model

if __name__ == "__main__":
    folds = create_folds()

    for i, fold in enumerate(folds):
        print(f"Fold {i + 1}: {[file.name for file in fold]}")

    feature_type = "hsum"
    method = "svm"
    number_iterations = 500

    results = cross_validate(
        feature_type,
        folds,
        number_iterations,
        method = method
    )

    best_model = save_cv_results(
        feature_type,
        results,
        folds,
        number_iterations,
        method = method
    )