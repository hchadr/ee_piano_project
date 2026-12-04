"""Model-free diagnosis of why harmonic-sum features underperform raw CQT.

Runs on the saved feature files only (no trained model needed) and uses the
8 non-test recordings (train_* and val_*), so the test split stays untouched.

Hypothesis A - octave leakage.
    Key k's 2nd partial sits 36 bins (one octave) above its fundamental, which
    is exactly key (k+12)'s fundamental bin; and key (k-12)'s 2nd, 4th and 6th
    partials land on key k's 1st, 2nd and 3rd partials. So when key k sounds,
    the harmonic sums of keys k-12 and k+12 rise even though those keys are
    silent. We measure that "cross response" relative to each feature's
    response to its own key, for harmonic sums and for the raw fundamental bin.

Hypothesis B - tuning offset.
    The harmonic matrix reads one CQT bin per partial (bin 3k for key k's
    fundamental). If a recording is tuned slightly flat or sharp, the energy
    sits in bin 3k-1 or 3k+1 instead. We average the 3-bin profile around the
    fundamental of every active, isolated key and estimate the offset in cents
    (1 bin = 100/3 cents) per recording.

Usage (from the repository root):
    python analysis_features.py
Outputs:
    results/analysis/feature_diagnosis.json
    figures/octave_leakage.png, figures/tuning_profile.png
"""

import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from features import harmonic_sums

FEATURE_DIR = Path("data/features")
OUT_DIR = Path("results/analysis")
FIG_DIR = Path("figures")
BINS_PER_KEY = 3
CENTS_PER_BIN = 100.0 / BINS_PER_KEY
OFFSETS = (-12, -7, -5, +5, +7, +12)     # feature key minus sounding key, in semitones
MIN_FRAMES = 20                          # minimum frames for a key pair to be counted


def load_recordings(splits=("train", "val")):
    """Return a list of (name, logC, R) for the requested splits, in file order."""
    recs = []
    for split in splits:
        for path in sorted(FEATURE_DIR.glob(f"{split}_*.npz")):
            with np.load(path) as d:
                recs.append((path.stem, d["logC"].astype(np.float64), d["R"].astype(bool)))
    if not recs:
        raise FileNotFoundError(f"No feature files found in {FEATURE_DIR}")
    return recs


def standardize_rows(F):
    """z-score every row (feature) over all frames."""
    mean = F.mean(axis=1, keepdims=True)
    std = F.std(axis=1, keepdims=True)
    return (F - mean) / np.where(std > 0, std, 1.0)


def self_and_cross_response(Z, R, offsets=OFFSETS):
    """Average feature response to its own key and to other keys' notes.

    Z : (88, T) standardized features, one row per key.
    R : (88, T) boolean piano roll.

    self[j]       = mean Z[j] when key j is on  - mean Z[j] when key j is off.
    cross[d][j]   = mean Z[j] when key j-d is on and j is off
                    - mean Z[j] when both are off.
    Returns the frame-weighted averages over keys and the ratio cross / self.
    """
    n_keys = R.shape[0]
    self_resp, self_w = [], []
    for j in range(n_keys):
        on, off = R[j], ~R[j]
        if on.sum() >= MIN_FRAMES and off.sum() >= MIN_FRAMES:
            self_resp.append(Z[j, on].mean() - Z[j, off].mean())
            self_w.append(on.sum())
    self_avg = float(np.average(self_resp, weights=self_w))

    cross = {}
    for d in offsets:
        vals, weights = [], []
        for j in range(n_keys):
            k = j - d                    # the sounding key
            if not 0 <= k < n_keys:
                continue
            src_on = R[k] & ~R[j]
            both_off = ~R[k] & ~R[j]
            if src_on.sum() >= MIN_FRAMES and both_off.sum() >= MIN_FRAMES:
                vals.append(Z[j, src_on].mean() - Z[j, both_off].mean())
                weights.append(src_on.sum())
        avg = float(np.average(vals, weights=weights)) if vals else float("nan")
        cross[d] = {"response": avg, "ratio_to_self": avg / self_avg, "n_key_pairs": len(vals)}
    return self_avg, cross


def octave_leakage(recs):
    """Hypothesis A for harmonic sums, pooled harmonic sums and raw fundamental bins."""
    feats = {"harmonic_sum": [], "harmonic_sum_pool1": [], "raw_fundamental_bin": []}
    rolls = []
    for _, logC, R in recs:
        feats["harmonic_sum"].append(harmonic_sums(logC))
        feats["harmonic_sum_pool1"].append(harmonic_sums(logC, pool_bins=1))
        feats["raw_fundamental_bin"].append(logC[BINS_PER_KEY * np.arange(88)])
        rolls.append(R)
    R_all = np.concatenate(rolls, axis=1)

    out = {}
    for name, parts in feats.items():
        Z = standardize_rows(np.concatenate(parts, axis=1))
        self_avg, cross = self_and_cross_response(Z, R_all)
        out[name] = {"self_response": self_avg, "cross": {str(d): v for d, v in cross.items()}}
    return out


def tuning_profile(logC, R):
    """Mean log-magnitude at bins 3k-1, 3k, 3k+1 over frames where key k is on
    and both neighbouring keys are off, centred on each key's own average.

    Returns the 3-value profile and the parabolic-peak offset in bins
    (negative = flat, positive = sharp).
    """
    rows, weights = [], []
    for k in range(1, 87):
        mask = R[k] & ~R[k - 1] & ~R[k + 1]
        if mask.sum() < MIN_FRAMES:
            continue
        b = BINS_PER_KEY * k
        prof = logC[b - 1:b + 2, mask].mean(axis=1)
        rows.append(prof - prof.mean())
        weights.append(mask.sum())
    if not rows:
        return None, float("nan")
    p = np.average(np.array(rows), axis=0, weights=weights)
    left, mid, right = p
    denom = left - 2 * mid + right
    offset = 0.5 * (left - right) / denom if denom < 0 else float(np.argmax(p) - 1)
    return p, float(offset)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    recs = load_recordings()
    print(f"Loaded {len(recs)} non-test recordings: {[r[0] for r in recs]}")

    # Hypothesis A
    leak = octave_leakage(recs)
    print("\nHypothesis A: response of a SILENT key's feature to another key's note,")
    print("as a fraction of that feature's response to its own key (d = feature key - sounding key)")
    header = "feature".ljust(22) + "".join(f"d={d:+d}".rjust(9) for d in OFFSETS)
    print(header)
    for name, res in leak.items():
        row = name.ljust(22) + "".join(f"{res['cross'][str(d)]['ratio_to_self']:9.2f}" for d in OFFSETS)
        print(row)

    # Hypothesis B
    tuning = {}
    profiles = {}
    print("\nHypothesis B: energy profile around each key's fundamental bin (bins 3k-1, 3k, 3k+1)")
    for name, logC, R in recs:
        prof, off = tuning_profile(logC, R)
        if prof is None:
            continue
        profiles[name] = prof
        tuning[name] = {"profile_minus1_0_plus1": prof.tolist(),
                        "peak_offset_bins": off, "peak_offset_cents": off * CENTS_PER_BIN}
        print(f"  {name:8s} profile = [{prof[0]:+.3f} {prof[1]:+.3f} {prof[2]:+.3f}]  "
              f"peak offset = {off:+.2f} bins ({off * CENTS_PER_BIN:+.0f} cents)")

    with open(OUT_DIR / "feature_diagnosis.json", "w") as f:
        json.dump({"octave_leakage": leak, "tuning": tuning}, f, indent=2)

    # Figures
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.27
    x = np.arange(len(OFFSETS))
    for i, (name, res) in enumerate(leak.items()):
        ax.bar(x + (i - 1) * width, [res["cross"][str(d)]["ratio_to_self"] for d in OFFSETS], width, label=name)
    ax.set_xticks(x, [f"{d:+d}" for d in OFFSETS])
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("feature key minus sounding key (semitones)")
    ax.set_ylabel("cross response / self response")
    ax.set_title("Silent keys' features responding to other notes (non-test recordings)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "octave_leakage.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, prof in profiles.items():
        ax.plot([-1, 0, 1], prof, marker="o", label=name)
    ax.set_xticks([-1, 0, 1], ["3k-1", "3k (nominal)", "3k+1"])
    ax.set_ylabel("mean log|CQT| relative to 3-bin mean")
    ax.set_title("Where each key's fundamental energy actually falls")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "tuning_profile.png", dpi=150)

    print(f"\nSaved {OUT_DIR / 'feature_diagnosis.json'}, "
          f"{FIG_DIR / 'octave_leakage.png'}, {FIG_DIR / 'tuning_profile.png'}")


if __name__ == "__main__":
    main()
