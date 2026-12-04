import numpy as np
import matplotlib.pyplot as plt

from data_model import processed_data
from data_model import fmin, bins_per_octave, lowest_pitch

import json
from pathlib import Path

from features import harmonic_sums
from single_key import lipschitz_constant, svm_lipschitz_constant
from evaluate import evaluate

# loads features and labels for an individual recording.
def load_recording(file, feature_type = "raw"):
    with np.load(file) as recording:
        features = recording["logC"]
        labels = recording["R"]

    if feature_type == "hsum":
        features = harmonic_sums(features)
    elif feature_type != "raw":
        raise ValueError("Invalid feature type")

    return features, labels


# creates features and labels from multiple recordings.
def load_dataset(split, feature_type = "raw", files = None):
    if files is None:
        files = sorted(processed_data.glob(f"{split}_*.npz"))

    if not files:
        raise FileNotFoundError(f"No files found for {split}")

    features = []
    labels = []

    for file in files:
        x, y = load_recording(file, feature_type)

        features.append(x)
        labels.append(y)

    features = np.concatenate(features, axis = 1)
    labels = np.concatenate(labels, axis = 1)

    return features, labels

# calculates mean and std dev for each frequency bin
def calculate_statistics(features):
    mean = np.mean(features, axis = 1, keepdims = True)
    std = np.std(features, axis = 1, keepdims = True)
    
    std = np.maximum(std, 1e-8)
    
    return mean, std

# standardizes each frequency bin
def standardize_features(features, mean, std):
    return (features - mean) / std

# sigmoid function
def sigmoid(z):
    # in case too big
    z = np.clip(z, -80, 80)
    return 1 / (1 + np.exp(-z))

# calculates predicted probability for each piano key at each frame
def predict_probabilities(features, weights, bias):
    z = weights @ features + bias
    return sigmoid(z)

# calculates step size based on classification method
def calculate_step_size(features, regularization, method = "lr"):
    if method == "lr":
        return 1 / lipschitz_constant(features, lam = regularization)

    elif method == "svm":
        return 1 / svm_lipschitz_constant(features, lam = regularization)

    else:
        raise ValueError("Invalid classification method")

# calculates classification cost with L2 regularization.
def calculate_cost(features, labels, weights, bias, regularization = 0, method = "lr"):

    number_frames = features.shape[1]
    z = weights @ features + bias

    if method == "lr":
        data_cost = np.sum(np.logaddexp(0, z) - labels * z) / number_frames

    elif method == "svm":
        signed_labels = 2.0 * labels - 1.0
        margin = np.maximum(0, 1 - signed_labels * z)
        data_cost = np.sum(margin ** 2) / number_frames

    else:
        raise ValueError("Invalid classification method")

    regularization_cost = (regularization / 2) * np.sum(weights ** 2)

    return data_cost + regularization_cost

# trains classifiers using gradient descent.
def train_model(features, labels, alpha = None, number_iterations = 500, regularization = 0, method = "lr"):

    number_features, number_frames = features.shape
    number_outputs = labels.shape[0]

    if method not in ["lr", "svm"]:
        raise ValueError("Invalid classification method")

    if alpha is None:
        alpha = calculate_step_size(features, regularization, method)

    print(f"Step size: {alpha:.6f}")

    weights = np.zeros((number_outputs, number_features))
    bias = np.zeros((number_outputs, 1))

    cost_history = []

    if method == "svm":
        signed_labels = 2.0 * labels - 1.0

    for iteration in range(number_iterations):

        z = weights @ features + bias

        if method == "lr":
            probabilities = sigmoid(z)
            error = probabilities - labels

        elif method == "svm":
            margin = np.maximum(0, 1 - signed_labels * z)
            error = -2 * signed_labels * margin

        weight_gradient = (error @ features.T) / number_frames
        weight_gradient += regularization * weights

        bias_gradient = np.mean(error, axis = 1, keepdims = True)

        weights = weights - alpha * weight_gradient
        bias = bias - alpha * bias_gradient

        cost = calculate_cost(features, labels, weights, bias, regularization, method)

        cost_history.append(cost)

        if (iteration + 1) % 50 == 0:
            print(f"Iteration {iteration + 1}: Cost = {cost:.6f}")

    return weights, bias, cost_history

# converts predicted probabilities into binary piano roll
def predict_labels(probabilities, threshold = 0.5):
    return (probabilities >= threshold).astype(np.uint8)

# evaluates model using precision, recall, and f1
def evaluate_model(predictions, labels):
    tp = np.sum((predictions == 1) & (labels == 1))
    fp = np.sum((predictions == 1) & (labels == 0))
    fn = np.sum((predictions == 0) & (labels == 1))
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    
    return precision, recall, f1

# finds best threshold
def select_threshold(probabilities, labels):
    thresholds = np.arange(0.05, 1, 0.05)
    
    best_threshold = 0
    best_f1 = -1
    precision_history = []
    recall_history = []
    f1_history = []
    
    for threshold in thresholds:
        predictions = predict_labels(probabilities, threshold)
        precision, recall, f1 = evaluate_model(predictions, labels)
        
        precision_history.append(precision)
        recall_history.append(recall)
        f1_history.append(f1)
        
        print(f"Threshold: {threshold:.2f}, Precision: {precision:.4f}, Recall: {recall:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_threshold, thresholds, precision_history, recall_history, f1_history
           
# trying to find what the best regularization is 
def regularization_experiment(train_features, train_labels, validation_features, validation_labels):
    regularization_values = [0, 0.00001, 0.0001, 0.001, 0.01, 0.1]
    
    results = []
    
    for regularization in regularization_values:
        print(f"\nRegularization: {regularization}")
        
        weights, bias, cost_history = train_model(train_features, train_labels, alpha = 0.1, number_iterations = 500, regularization = regularization)
        probabilities = predict_probabilities(validation_features, weights, bias)
        best_threshold, _, _, _, _ = select_threshold(probabilities, validation_labels)
        predictions = predict_labels(probabilities, best_threshold)
        precision, recall, f1 = evaluate_model(predictions, validation_labels)
        
        results.append({
            "regularization": regularization,
            "threshold": best_threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "weights": weights,
            "bias": bias,
            "cost_history": cost_history
            })
        
    return results

def visualize_weights(weights):
    frequencies = fmin * 2 ** (np.arange(weights.shape[1]) / bins_per_octave)
    pitches = [45, 57, 69]
    note_names = ["A2", "A3", "A4"]
    fig, axes = plt.subplots(3, 1, figsize = (10, 9))
    
    for index, pitch in enumerate(pitches):
        key = pitch - lowest_pitch
        fundamental = 440 * 2 ** ((pitch - 69) / 12)
        
        axes[index].plot(frequencies, weights[key], label = "Learned weights")
        
        for harmonic in range(1, 6):
            frequency = fundamental * harmonic
            
            if frequency <= frequencies[-1]:
                axes[index].axvline(frequency, color = "red", linestyle = "--", alpha = 0.5, label = "Fundamental and harmonics" if harmonic == 1 else None)
        
        axes[index].axhline(0, color = "gray", alpha = 0.5)
        axes[index].set_xscale("log")
        axes[index].set_title(note_names[index])
        axes[index].set_xlabel("Frequency (Hz)")
        axes[index].set_ylabel("Weight")
        axes[index].grid()
        axes[index].legend()
        
    plt.tight_layout()
    plt.savefig("learned_weights.png")
    plt.show()
    
# saves predictions and labels for each recording.
def save_results(run, split, feature_type, weights, bias, mean, std):
    results_path = Path("results") / run
    results_path.mkdir(parents = True, exist_ok = True)

    files = sorted(processed_data.glob(f"{split}_*.npz"))

    for file in files:
        features, labels = load_recording(file, feature_type)
        features = standardize_features(features, mean, std)

        probabilities = predict_probabilities(features, weights, bias)

        save_path = results_path / file.name

        np.savez_compressed(save_path, P = probabilities, R = labels)

        print(f"Saved {save_path}")
        
# saves model configuration.
def save_config(run, feature_type, regularization, threshold, alpha, number_iterations, method = "lr"):

    results_path = Path("results") / run
    results_path.mkdir(parents = True, exist_ok = True)

    config = {
        "features": feature_type,
        "method": method,
        "regularization": float(regularization),
        "threshold": float(threshold),
        "step": float(alpha),
        "number_iterations": number_iterations
    }

    with open(results_path / "config.json", "w") as file:
        json.dump(config, file, indent = 4)
        
if __name__ == "__main__":
    feature_types = ["raw", "hsum"]
    regularization = 0.01
    number_iterations = 500

    for feature_type in feature_types:
        print(f"\nFeature type: {feature_type}")

        run = f"lr_{feature_type}"

        train_features, train_labels = load_dataset("train", feature_type)
        validation_features, validation_labels = load_dataset("val", feature_type)

        mean, std = calculate_statistics(train_features)

        train_features = standardize_features(train_features, mean, std)
        validation_features = standardize_features(validation_features, mean, std)

        print(f"Training features: {train_features.shape}")
        print(f"Training labels: {train_labels.shape}")

        alpha = 1 / lipschitz_constant(train_features, lam = regularization)

        weights, bias, cost_history = train_model(
            train_features,
            train_labels,
            alpha = alpha,
            number_iterations = number_iterations,
            regularization = regularization
        )

        probabilities = predict_probabilities(validation_features, weights, bias)

        threshold, _, _, _, _ = select_threshold(probabilities, validation_labels)

        metrics = evaluate(probabilities, validation_labels, threshold = threshold)

        print(f"Best threshold: {threshold:.2f}")
        print(f"Validation precision: {metrics['precision']:.4f}")
        print(f"Validation recall: {metrics['recall']:.4f}")
        print(f"Validation F1: {metrics['f1']:.4f}")

        save_results(run, "train", feature_type, weights, bias, mean, std)
        save_results(run, "val", feature_type, weights, bias, mean, std)

        save_config(run, feature_type, regularization, threshold, alpha, number_iterations)

        plt.figure(figsize = (8, 5))
        plt.plot(cost_history)
        plt.xlabel("Iteration")
        plt.ylabel("Cost")
        plt.title(f"Logistic Regression Training Cost ({feature_type})")
        plt.grid()
        plt.tight_layout()
        plt.savefig(f"results/{run}/convergence.png")
        plt.close()