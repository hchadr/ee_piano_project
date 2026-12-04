import numpy as np

from model import train_model, calculate_cost
from single_key import svm_cost_and_grad, svm_lipschitz_constant

rng = np.random.default_rng(0)

features = rng.normal(size = (10, 100))
labels = (rng.random((3, 100)) < 0.2).astype(np.uint8)

regularization = 0.01

weights = rng.normal(size = (3, 10))
bias = rng.normal(size = (3, 1))

vectorized_cost = calculate_cost(
    features, labels, weights, bias,
    regularization = regularization,
    method = "svm"
)

single_key_cost = 0

for key in range(3):
    cost, _, _ = svm_cost_and_grad(
        features,
        labels[key],
        bias[key, 0],
        weights[key],
        lam = regularization
    )

    single_key_cost += cost

print("Vectorized cost:", vectorized_cost)
print("Single-key cost:", single_key_cost)

assert np.isclose(vectorized_cost, single_key_cost)

alpha = 1 / svm_lipschitz_constant(
    features, lam = regularization
)

weights, bias, _ = train_model(
    features, labels,
    alpha = alpha,
    number_iterations = 1,
    regularization = regularization,
    method = "svm"
)

for key in range(3):
    _, bias_gradient, weight_gradient = svm_cost_and_grad(
        features,
        labels[key],
        0.0,
        np.zeros(10),
        lam = regularization
    )

    assert np.allclose(weights[key], -alpha * weight_gradient)
    assert np.isclose(bias[key, 0], -alpha * bias_gradient)

weights, bias, cost_history = train_model(
    features, labels,
    number_iterations = 100,
    regularization = regularization,
    method = "svm"
)

assert np.all(np.diff(cost_history) <= 1e-10)

print("Initial recorded cost:", cost_history[0])
print("Final cost:", cost_history[-1])
print("All SVM checks passed.")