"""Single-key L2-regularized logistic regression trainer for EE 475
frame-level piano transcription.

Designed to match the team's vectorized 88-key model.py on any individual key:
- Input features X have shape (D, T) (264 for raw CQT, 88 for harmonic sums).
- Binary target y has shape (T,) with labels in {0, 1}.
- Standardization statistics (mean, std) are computed on training frames only.
- L2 penalty (lam / 2) * ||w||_2^2 is applied to feature weights w only (not bias b).
- Fixed step size defaults to alpha = 1 / L, where L is a global
  smoothness (Lipschitz) upper bound on the Hessian, guaranteeing monotonic
  cost decrease on every gradient descent step.
- Two costs share the same trainer: the two-class softmax / logistic cost
  (cost="logistic") and the squared-margin SVM cost (cost="squared_hinge",
  MLR Section 6.5 / Table 12.1), so the two methods are compared under
  identical features, standardization, regularization and step-size rules.
"""

from pathlib import Path
import numpy as np


def sigmoid(z):
    """Numerically stable logistic sigmoid 1 / (1 + exp(-z))."""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def fit_standardizer(X_train):
    """Compute per-feature mean and std from training frames only.

    Parameters
    ----------
    X_train : np.ndarray, shape (D, T)

    Returns
    -------
    mean : np.ndarray, shape (D, 1)
    std : np.ndarray, shape (D, 1)
        Zero-variance features get std = 1.0 to avoid division by zero.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    mean = X_train.mean(axis=1, keepdims=True)
    std = X_train.std(axis=1, keepdims=True)
    std = np.where(std > 0.0, std, 1.0)
    return mean, std


def apply_standardizer(X, mean, std):
    """Apply previously fitted training standardization statistics."""
    return (np.asarray(X, dtype=np.float64) - mean) / std


def cost_and_grad(X, y, b, w, lam=1e-2, half_l2=True):
    """Compute L2-regularized binary cross-entropy cost and gradients.

    Parameters
    ----------
    X : np.ndarray, shape (D, T)
        Standardized feature matrix.
    y : np.ndarray, shape (T,)
        Binary labels in {0, 1}.
    b : float
        Bias (intercept) term w_0 (not regularized).
    w : np.ndarray, shape (D,)
        Feature-touching weights (regularized).
    lam : float, default=1e-2
        L2 regularization strength (>= 0).
    half_l2 : bool, default=True
        If True, penalty is (lam / 2) * ||w||_2^2 (grad adds lam * w).
        If False, penalty is lam * ||w||_2^2 (grad adds 2 * lam * w),
        matching Machine Learning Refined Eq. (9.19) directly.

    Returns
    -------
    cost : float
    grad_b : float
    grad_w : np.ndarray, shape (D,)
    """
    T = X.shape[1]
    z = b + w @ X                             # shape (T,)
    p = sigmoid(z)                            # shape (T,)

    # Stable binary cross-entropy: mean(log(1 + exp(z)) - y * z)
    data_loss = np.mean(np.logaddexp(0.0, z) - y * z)
    l2_factor = 0.5 if half_l2 else 1.0
    reg_loss = l2_factor * lam * float(np.dot(w, w))
    cost = float(data_loss + reg_loss)

    err = (p - y) / T                         # shape (T,)
    grad_b = float(np.sum(err))
    grad_w = X @ err + (2.0 * l2_factor * lam) * w
    return cost, grad_b, grad_w


def lipschitz_constant(X, lam=1e-2, half_l2=True):
    """Global upper bound L on the largest Hessian eigenvalue.

    Since p*(1 - p) <= 1/4 everywhere, for X_aug = [1^T; X]:
        L = lambda_max(X_aug @ X_aug^T) / (4 * T) + (lam if half_l2 else 2 * lam)
    """
    D, T = X.shape
    X_aug = np.vstack([np.ones((1, T), dtype=np.float64), X])
    gram = X_aug @ X_aug.T                    # shape (D + 1, D + 1)
    max_eig = float(np.linalg.eigvalsh(gram)[-1])
    reg_curv = lam if half_l2 else 2.0 * lam
    return max_eig / (4.0 * T) + reg_curv


def svm_cost_and_grad(X, y, b, w, lam=1e-2, half_l2=True):
    """Compute L2-regularized squared-margin SVM cost and gradients.

    With labels s_t = 2 y_t - 1 in {-1, +1} and scores z_t = b + w^T x_t,

        g(b, w) = (1/T) * sum_t max(0, 1 - s_t z_t)^2 + penalty(w).

    The squared margin is differentiable everywhere (unlike the plain hinge),
    with d/dz max(0, 1 - s z)^2 = -2 s max(0, 1 - s z).

    Vectorized 88-key form (for model.py): with S = 2R - 1 (88, T),
    Z = W @ X + b and M = max(0, 1 - S * Z), the gradients are
        grad_W = (-2 / T) * (S * M) @ X.T + lam * W
        grad_b = (-2 / T) * sum(S * M, axis=1, keepdims=True)

    Parameters and returns match `cost_and_grad`; y is still given in {0, 1}.
    """
    T = X.shape[1]
    s = 2.0 * y - 1.0                         # labels in {-1, +1}
    z = b + w @ X                             # shape (T,)
    margin = np.maximum(0.0, 1.0 - s * z)     # shape (T,), zero when correct by >= 1

    data_loss = np.mean(margin ** 2)
    l2_factor = 0.5 if half_l2 else 1.0
    reg_loss = l2_factor * lam * float(np.dot(w, w))
    cost = float(data_loss + reg_loss)

    dz = (-2.0 / T) * s * margin              # derivative of data loss w.r.t. each z_t
    grad_b = float(np.sum(dz))
    grad_w = X @ dz + (2.0 * l2_factor * lam) * w
    return cost, grad_b, grad_w


def svm_lipschitz_constant(X, lam=1e-2, half_l2=True):
    """Global upper bound L on the gradient's Lipschitz constant for the SVM cost.

    The derivative -2 s max(0, 1 - s z) changes by at most 2 |dz| (s^2 = 1),
    so the data term's curvature is at most 2 instead of logistic's 1/4:
        L = 2 * lambda_max(X_aug @ X_aug^T) / T + (lam if half_l2 else 2 * lam)
    """
    D, T = X.shape
    X_aug = np.vstack([np.ones((1, T), dtype=np.float64), X])
    max_eig = float(np.linalg.eigvalsh(X_aug @ X_aug.T)[-1])
    reg_curv = lam if half_l2 else 2.0 * lam
    return 2.0 * max_eig / T + reg_curv


COSTS = {
    "logistic": (cost_and_grad, lipschitz_constant),
    "squared_hinge": (svm_cost_and_grad, svm_lipschitz_constant),
}


def train_single_key(
    X_train,
    y_train,
    lam=1e-2,
    lr=None,
    max_steps=500,
    tol=1e-7,
    half_l2=True,
    standardize=True,
    cost="logistic",
):
    """Train an L2-regularized linear classifier for one piano key via gradient descent.

    Parameters
    ----------
    X_train : np.ndarray, shape (D, T)
    y_train : np.ndarray, shape (T,)
        Binary labels in {0, 1}.
    lam : float, default=1e-2
        L2 penalty strength.
    lr : float, optional
        Fixed step size. If None, uses the theoretical safe step 1 / L.
    max_steps : int, default=500
    tol : float, default=1e-7
        Stop early when the gradient Euclidean norm falls below tol.
    half_l2 : bool, default=True
        L2 convention toggle (True: (lam/2)||w||^2, False: lam||w||^2).
    standardize : bool, default=True
        If True, standardize X_train internally and return (mean, std).
    cost : {"logistic", "squared_hinge"}, default="logistic"
        Logistic regression (cross-entropy) or squared-margin SVM.

    Returns
    -------
    dict
        Learned bias `b`, weights `w`, standardization `(mean, std)`,
        `step_size`, `cost_history`, and `grad_norm_history`.
    """
    if cost not in COSTS:
        raise ValueError(f"cost must be one of {list(COSTS)}; got {cost!r}.")
    cost_fn, lipschitz_fn = COSTS[cost]

    X_raw = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    if X_raw.ndim != 2 or y.ndim != 1 or X_raw.shape[1] != y.shape[0]:
        raise ValueError(f"Expected X (D, T) and y (T,); got {X_raw.shape} and {y.shape}.")

    if standardize:
        mean, std = fit_standardizer(X_raw)
        X = apply_standardizer(X_raw, mean, std)
    else:
        mean = np.zeros((X_raw.shape[0], 1), dtype=np.float64)
        std = np.ones((X_raw.shape[0], 1), dtype=np.float64)
        X = X_raw

    step_size = (1.0 / lipschitz_fn(X, lam=lam, half_l2=half_l2)) if lr is None else float(lr)

    b = 0.0
    w = np.zeros(X.shape[0], dtype=np.float64)
    cost_history = []
    grad_norm_history = []

    for _ in range(max_steps):
        value, grad_b, grad_w = cost_fn(X, y, b, w, lam=lam, half_l2=half_l2)
        grad_norm = float(np.hypot(grad_b, np.linalg.norm(grad_w)))
        cost_history.append(value)
        grad_norm_history.append(grad_norm)

        if grad_norm < tol:
            break

        b -= step_size * grad_b
        w -= step_size * grad_w

    # Record final cost after last update
    final_cost, grad_b, grad_w = cost_fn(X, y, b, w, lam=lam, half_l2=half_l2)
    cost_history.append(final_cost)
    grad_norm_history.append(float(np.hypot(grad_b, np.linalg.norm(grad_w))))

    return {
        "b": float(b),
        "w": w,
        "mean": mean,
        "std": std,
        "lam": float(lam),
        "half_l2": bool(half_l2),
        "cost": cost,
        "step_size": float(step_size),
        "cost_history": np.array(cost_history, dtype=np.float64),
        "grad_norm_history": np.array(grad_norm_history, dtype=np.float64),
    }


def decision_function(X, model):
    """Raw linear score z = b + w^T x on standardized features, shape (T,)."""
    X_std = apply_standardizer(X, model["mean"], model["std"])
    return model["b"] + model["w"] @ X_std


def predict_proba(X, model):
    """Scores in [0, 1] for feature matrix X (D, T).

    For logistic regression this is the predicted key-on probability. For the
    squared-margin SVM it is sigmoid(score): monotone in the score, with the
    SVM boundary z = 0 mapped to 0.5, but NOT a calibrated probability. Tune
    the threshold on validation data for either model.
    """
    return sigmoid(decision_function(X, model))


def check_gradient(X, y, lam=1e-2, half_l2=True, eps=1e-6, seed=0, cost="logistic"):
    """Verify analytical gradient against centered finite differences."""
    cost_and_grad = COSTS[cost][0]
    rng = np.random.default_rng(seed)
    b = float(rng.normal())
    w = rng.normal(scale=0.1, size=X.shape[0])

    _, grad_b, grad_w = cost_and_grad(X, y, b, w, lam=lam, half_l2=half_l2)

    c_plus, _, _ = cost_and_grad(X, y, b + eps, w, lam=lam, half_l2=half_l2)
    c_minus, _, _ = cost_and_grad(X, y, b - eps, w, lam=lam, half_l2=half_l2)
    num_grad_b = (c_plus - c_minus) / (2.0 * eps)

    num_grad_w = np.zeros_like(w)
    for i in range(len(w)):
        w_plus = w.copy(); w_plus[i] += eps
        w_minus = w.copy(); w_minus[i] -= eps
        cp, _, _ = cost_and_grad(X, y, b, w_plus, lam=lam, half_l2=half_l2)
        cm, _, _ = cost_and_grad(X, y, b, w_minus, lam=lam, half_l2=half_l2)
        num_grad_w[i] = (cp - cm) / (2.0 * eps)

    err_b = abs(grad_b - num_grad_b)
    err_w = float(np.max(np.abs(grad_w - num_grad_w)))
    return max(err_b, err_w)


if __name__ == "__main__":
    # 1. Numerical gradient check (both L2 conventions)
    rng = np.random.default_rng(7)
    X_small = rng.normal(size=(12, 80))
    y_small = (rng.random(80) < 0.2).astype(np.float64)
    for half_l2 in (True, False):
        max_err = check_gradient(X_small, y_small, lam=0.05, half_l2=half_l2)
        assert max_err < 1e-8, f"Gradient check failed: {max_err}"
        print(f"Gradient check (half_l2={half_l2}): max abs error = {max_err:.2e}  [OK]")
    for half_l2 in (True, False):
        max_err = check_gradient(X_small, y_small, lam=0.05, half_l2=half_l2, cost="squared_hinge")
        assert max_err < 1e-7, f"SVM gradient check failed: {max_err}"
        print(f"SVM gradient check (half_l2={half_l2}): max abs error = {max_err:.2e}  [OK]")

    # 2. Train on cached Bach piece if available (first 70% train, last 30% quick check)
    bach_path = Path("data/features/train_0.npz")
    if bach_path.exists():
        d = np.load(bach_path)
        logC, R = d["logC"], d["R"]
        key = int(np.argmax(R.sum(axis=1)))  # most active key in the Bach piece
        split = int(0.7 * logC.shape[1])

        X_tr, X_va = logC[:, :split], logC[:, split:]
        y_tr, y_va = R[key, :split], R[key, split:]

        model = train_single_key(X_tr, y_tr, lam=1e-2, max_steps=400)
        diffs = np.diff(model["cost_history"])
        assert np.all(diffs <= 1e-12), "Cost increased during gradient descent!"

        prob_va = predict_proba(X_va, model)
        pred_va = prob_va >= 0.5
        tp = int(np.sum(pred_va & (y_va == 1)))
        fp = int(np.sum(pred_va & (y_va == 0)))
        fn = int(np.sum((~pred_va) & (y_va == 1)))
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

        print(f"\nBach single-key test (key {key}, {int(R[key].sum())} active frames):")
        print(f"  step size 1/L = {model['step_size']:.4f} | steps = {len(model['cost_history']) - 1}")
        print(f"  cost: {model['cost_history'][0]:.4f} -> {model['cost_history'][-1]:.4f} (monotonically decreasing)")
        print(f"  ||w||_2 = {np.linalg.norm(model['w']):.3f} | bias b = {model['b']:.3f}")
        print(f"  quick holdout F1 @ th=0.50: {f1:.3f} (TP={tp}, FP={fp}, FN={fn})")

        # Show whether raw-CQT training rediscovered key's fundamental & partials
        top5_bins = np.argsort(model["w"])[::-1][:5]
        print(f"  top 5 positive CQT weight bins (fundamental = {3 * key}): {top5_bins.tolist()}")

        svm = train_single_key(X_tr, y_tr, lam=1e-2, max_steps=400, cost="squared_hinge")
        assert np.all(np.diff(svm["cost_history"]) <= 1e-12), "SVM cost increased during gradient descent!"
        pred_svm = decision_function(X_va, svm) >= 0.0
        tp = int(np.sum(pred_svm & (y_va == 1)))
        fp = int(np.sum(pred_svm & (y_va == 0)))
        fn = int(np.sum((~pred_svm) & (y_va == 1)))
        f1_svm = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        print(f"\nSame key, squared-margin SVM:")
        print(f"  step size 1/L = {svm['step_size']:.4f} | cost: {svm['cost_history'][0]:.4f} -> {svm['cost_history'][-1]:.4f}")
        print(f"  quick holdout F1 @ score 0: {f1_svm:.3f} (TP={tp}, FP={fp}, FN={fn})")
    else:
        # Fallback synthetic training check
        X_syn = rng.normal(size=(264, 1000))
        y_syn = (X_syn[30] + 0.5 * X_syn[66] > 2.0).astype(np.float64)
        model = train_single_key(X_syn, y_syn, lam=1e-2, max_steps=300)
        assert np.all(np.diff(model["cost_history"]) <= 1e-12)
        print(
            f"\nSynthetic training check: cost {model['cost_history'][0]:.4f} -> "
            f"{model['cost_history'][-1]:.4f} (step size 1/L = {model['step_size']:.4f})  [OK]"
        )

    print("\nAll single_key.py checks PASSED.")