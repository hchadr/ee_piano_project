import numpy as np
import matplotlib.pyplot as plt
from features import harmonic_sums, partial_offsets
from single_key import train_single_key, predict_proba

d = np.load("data/features/train_0.npz")
logC, R = d["logC"], d["R"]
key = int(np.argmax(R.sum(axis=1)))
split = int(0.7 * logC.shape[1])

m_raw = train_single_key(logC[:, :split], R[key, :split], lam=1e-2, max_steps=500)
H_lin = harmonic_sums(logC, log_before_sum=False)
m_hsum = train_single_key(H_lin[:, :split], R[key, :split], lam=1e-2, max_steps=500)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

# Left: convergence curves
ax1.plot(m_raw["cost_history"], label="Raw CQT (264 bins)")
ax1.plot(m_hsum["cost_history"], label="Harmonic sums (88 keys)")
ax1.set_xlabel("Gradient descent step"); ax1.set_ylabel("Regularized cross-entropy")
ax1.set_title(f"Training cost on Bach key {key}"); ax1.legend(); ax1.grid(alpha=0.3)

# Right: learned raw-CQT weight vector with partial lines
ax2.plot(np.arange(264), m_raw["w"], lw=1.2)
for k, delta in enumerate(partial_offsets(K=6), start=1):
    b = 3 * key + delta
    if b < 264:
        ax2.axvline(b, color="red" if k == 1 else "orange", ls="--", alpha=0.7,
                    label="Fundamental" if k == 1 else ("Partials k=2..6" if k == 2 else None))
ax2.set_xlabel("CQT bin"); ax2.set_ylabel("Learned weight")
ax2.set_title(f"Learned raw-CQT weights for key {key} (fundamental bin {3 * key})")
ax2.legend(); ax2.grid(alpha=0.3)

plt.tight_layout(); plt.show()