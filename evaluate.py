"""Evaluation, threshold tuning, and harmonic error analysis for EE 475
frame-level piano transcription.

All functions accept either a single (88, T) NumPy array or a sequence of
(88, T) arrays (concatenated along axis=1 internally) so the same code works
on one piece or on multi-piece validation/test splits.
"""

from pathlib import Path
import numpy as np


def _as_2d_pair(prob, R):
    """Validate and concatenate single arrays or lists of (n_keys, T) arrays."""
    if isinstance(prob, (list, tuple)):
        if not isinstance(R, (list, tuple)) or len(prob) != len(R):
            raise ValueError("prob and R must be matching sequences of arrays.")
        prob_arr = np.concatenate([np.asarray(p, dtype=np.float64) for p in prob], axis=1)
        R_arr = np.concatenate([np.asarray(r, dtype=np.uint8) for r in R], axis=1)
    else:
        prob_arr = np.asarray(prob, dtype=np.float64)
        R_arr = np.asarray(R, dtype=np.uint8)

    if prob_arr.ndim != 2 or R_arr.ndim != 2:
        raise ValueError(f"Expected 2D arrays (n_keys, T); got {prob_arr.shape} and {R_arr.shape}.")
    if prob_arr.shape != R_arr.shape:
        raise ValueError(f"Shape mismatch: prob {prob_arr.shape} vs R {R_arr.shape}.")

    return prob_arr, (R_arr > 0)


def _prf_from_counts(tp, fp, fn):
    """Compute precision, recall, and F1 safely (0.0 on zero denominator)."""
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=np.float64), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=np.float64), where=(tp + fn) > 0)
    denom = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom, out=np.zeros_like(denom, dtype=np.float64), where=denom > 0)
    return precision, recall, f1


def evaluate(prob, R, threshold=0.5, min_frames=50):
    """Compute overall and per-key precision, recall, and F1.

    Parameters
    ----------
    prob : np.ndarray or list of np.ndarray, shape (88, T)
        Predicted key probabilities in [0, 1].
    R : np.ndarray or list of np.ndarray, shape (88, T)
        Binary ground-truth piano roll (1 = key on, 0 = key off).
    threshold : float, default=0.5
        Probability cutoff above which a key is predicted on.
    min_frames : int, default=50
        Minimum number of positive ground-truth frames required for a key to be
        included in valid per-key reporting and macro averages.

    Returns
    -------
    dict
        Overall micro metrics, macro metrics across valid keys, and per-key arrays.
    """
    prob_arr, truth = _as_2d_pair(prob, R)
    pred = prob_arr >= threshold

    # Per-key counts: shape (n_keys,)
    tp_k = np.sum(pred & truth, axis=1, dtype=np.int64)
    fp_k = np.sum(pred & ~truth, axis=1, dtype=np.int64)
    fn_k = np.sum(~pred & truth, axis=1, dtype=np.int64)
    support_k = tp_k + fn_k

    prec_k, rec_k, f1_k = _prf_from_counts(tp_k, fp_k, fn_k)
    valid_keys = support_k >= min_frames

    # Overall (micro) metrics across all (key, frame) cells
    tp = int(tp_k.sum())
    fp = int(fp_k.sum())
    fn = int(fn_k.sum())
    prec_all, rec_all, f1_all = _prf_from_counts(
        np.array(tp, dtype=np.float64),
        np.array(fp, dtype=np.float64),
        np.array(fn, dtype=np.float64),
    )

    if np.any(valid_keys):
        macro_prec = float(prec_k[valid_keys].mean())
        macro_rec = float(rec_k[valid_keys].mean())
        macro_f1 = float(f1_k[valid_keys].mean())
    else:
        macro_prec = macro_rec = macro_f1 = 0.0

    return {
        "threshold": float(threshold),
        "precision": float(prec_all),
        "recall": float(rec_all),
        "f1": float(f1_all),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "per_key_precision": prec_k,
        "per_key_recall": rec_k,
        "per_key_f1": f1_k,
        "per_key_support": support_k,
        "valid_keys": valid_keys,
        "n_valid_keys": int(valid_keys.sum()),
    }


def sweep_thresholds(prob, R, thresholds=None, min_frames=50):
    """Sweep classification thresholds on validation data to maximize overall F1.

    Parameters
    ----------
    prob : np.ndarray or list of np.ndarray, shape (88, T)
    R : np.ndarray or list of np.ndarray, shape (88, T)
    thresholds : array-like, optional
        Candidate thresholds. Defaults to 19 evenly spaced values from 0.05 to 0.95.
    min_frames : int, default=50

    Returns
    -------
    dict
        Arrays of thresholds, precision, recall, f1, plus best_threshold and best_f1.
    """
    prob_arr, truth = _as_2d_pair(prob, R)
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)
    thresholds = np.asarray(thresholds, dtype=np.float64)

    precs = np.zeros_like(thresholds)
    recs = np.zeros_like(thresholds)
    f1s = np.zeros_like(thresholds)

    for i, th in enumerate(thresholds):
        res = evaluate(prob_arr, truth, threshold=float(th), min_frames=min_frames)
        precs[i] = res["precision"]
        recs[i] = res["recall"]
        f1s[i] = res["f1"]

    best_idx = int(np.argmax(f1s))
    return {
        "thresholds": thresholds,
        "precision": precs,
        "recall": recs,
        "f1": f1s,
        "best_threshold": float(thresholds[best_idx]),
        "best_f1": float(f1s[best_idx]),
        "best_precision": float(precs[best_idx]),
        "best_recall": float(recs[best_idx]),
    }


def octave_fp_distances(prob, R, threshold=0.5):
    """For each false positive, find signed semitone distance to the nearest true note.

    Sign convention: distance = fp_key - nearest_true_key
      +12 => false positive is one octave ABOVE a true sounding note
      -12 => false positive is one octave BELOW a true sounding note
       +7 => false positive is a fifth ABOVE a true sounding note

    Returns
    -------
    dict
        'distances': 1D int array of signed semitone distances (for non-silent frames),
        'n_fp_total': total false positives,
        'n_fp_silent_frames': false positives on frames with no true notes,
        'octave_fp_fraction': fraction of non-silent FPs at +/-12 semitones,
        'fifth_fp_fraction': fraction of non-silent FPs at +/-7 semitones.
    """
    prob_arr, truth = _as_2d_pair(prob, R)
    pred = prob_arr >= threshold
    fp_mask = pred & ~truth

    fp_keys, fp_frames = np.where(fp_mask)
    n_fp_total = int(len(fp_keys))
    if n_fp_total == 0:
        return {
            "distances": np.array([], dtype=np.int64),
            "n_fp_total": 0,
            "n_fp_silent_frames": 0,
            "octave_fp_fraction": 0.0,
            "fifth_fp_fraction": 0.0,
        }

    # Group FPs by frame so we only look up active true keys once per frame
    order = np.argsort(fp_frames)
    fp_keys = fp_keys[order]
    fp_frames = fp_frames[order]
    unique_frames, split_idx = np.unique(fp_frames, return_index=True)

    distances = []
    n_silent = 0
    for idx, frame in enumerate(unique_frames):
        start = split_idx[idx]
        end = split_idx[idx + 1] if idx + 1 < len(split_idx) else len(fp_frames)
        keys_in_frame = fp_keys[start:end]

        true_keys = np.where(truth[:, frame])[0]
        if len(true_keys) == 0:
            n_silent += len(keys_in_frame)
            continue

        # Signed diffs: shape (n_fp_in_frame, n_true_in_frame)
        diffs = keys_in_frame[:, None] - true_keys[None, :]
        nearest_idx = np.argmin(np.abs(diffs), axis=1)
        nearest_signed = diffs[np.arange(len(keys_in_frame)), nearest_idx]
        distances.append(nearest_signed)

    if distances:
        dist_arr = np.concatenate(distances).astype(np.int64)
        octave_frac = float(np.mean(np.abs(dist_arr) == 12))
        fifth_frac = float(np.mean(np.abs(dist_arr) == 7))
    else:
        dist_arr = np.array([], dtype=np.int64)
        octave_frac = 0.0
        fifth_frac = 0.0

    return {
        "distances": dist_arr,
        "n_fp_total": n_fp_total,
        "n_fp_silent_frames": int(n_silent),
        "octave_fp_fraction": octave_frac,
        "fifth_fp_fraction": fifth_frac,
    }


def overlapping_harmonic_metrics(prob, R, threshold=0.5, intervals=(12, 7)):
    """Report precision, recall, and F1 on overlapping-harmonic subsets.

    Computes two complementary views:
    1. 'neighbor_cells': (key, frame) cells where another truly sounding note
       sits +/-d semitones away (for d in intervals, default octave=12, fifth=7).
    2. 'overlap_frames': all (key, frame) cells in frames where at least one
       pair of truly sounding notes forms an interval in `intervals`.
    """
    prob_arr, truth = _as_2d_pair(prob, R)
    pred = prob_arr >= threshold
    n_keys = truth.shape[0]

    # Mask of cells (k, t) that have a truly active harmonic neighbor at k +/- d
    neighbor_mask = np.zeros_like(truth, dtype=bool)
    for d in intervals:
        if 0 < d < n_keys:
            neighbor_mask[d:, :] |= truth[:-d, :]   # true note d semitones below k
            neighbor_mask[:-d, :] |= truth[d:, :]   # true note d semitones above k

    # Frames where at least one true note has a sounding harmonic neighbor
    overlap_frame_mask = np.any(truth & neighbor_mask, axis=0)

    def _masked_metrics(cell_mask):
        tp = int(np.sum(pred & truth & cell_mask))
        fp = int(np.sum(pred & ~truth & cell_mask))
        fn = int(np.sum(~pred & truth & cell_mask))
        p, r, f = _prf_from_counts(
            np.array(tp, dtype=np.float64),
            np.array(fp, dtype=np.float64),
            np.array(fn, dtype=np.float64),
        )
        return {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "n_cells": int(cell_mask.sum()),
        }

    frame_cell_mask = np.broadcast_to(overlap_frame_mask[None, :], truth.shape)
    return {
        "intervals": tuple(intervals),
        "n_overlap_frames": int(overlap_frame_mask.sum()),
        "n_total_frames": int(truth.shape[1]),
        "neighbor_cells": _masked_metrics(neighbor_mask),
        "overlap_frames": _masked_metrics(frame_cell_mask),
    }


def plot_threshold_curve(sweep_result, ax=None, title="Threshold vs. Precision / Recall / F1"):
    """Plot precision, recall, and F1 against classification threshold."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    th = sweep_result["thresholds"]
    ax.plot(th, sweep_result["f1"], label="F1", lw=2)
    ax.plot(th, sweep_result["precision"], label="Precision", ls="--")
    ax.plot(th, sweep_result["recall"], label="Recall", ls=":")
    ax.axvline(
        sweep_result["best_threshold"],
        color="gray",
        ls="-.",
        label=f"Best th = {sweep_result['best_threshold']:.2f} (F1 = {sweep_result['best_f1']:.3f})",
    )
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    return ax


def plot_octave_fp_histogram(fp_result, max_dist=24, ax=None, title="False-Positive Distance to Nearest True Note"):
    """Plot histogram of signed semitone distances from false positives to nearest true note."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))

    dists = fp_result["distances"]
    in_range = dists[(dists >= -max_dist) & (dists <= max_dist)]
    bins = np.arange(-max_dist, max_dist + 2) - 0.5

    ax.hist(in_range, bins=bins, edgecolor="black", alpha=0.75)
    for d, color, label in [
        (-12, "orange", "-12 (octave below)"),
        (12, "red", "+12 (octave above)"),
        (-7, "purple", "-7 (fifth below)"),
        (7, "green", "+7 (fifth above)"),
    ]:
        if abs(d) <= max_dist:
            ax.axvline(d, color=color, ls="--", lw=1.2, label=label)

    ax.set_xlabel("Signed semitone distance (FP key - nearest true key)")
    ax.set_ylabel("False-positive count")
    ax.set_title(
        f"{title} (octave FP frac: {fp_result['octave_fp_fraction']:.1%})"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return ax


if __name__ == "__main__":
    # Test on cached Bach piano roll if available; otherwise create a synthetic roll
    bach_path = Path("data/features/train_0.npz")
    rng = np.random.default_rng(42)

    if bach_path.exists():
        R_test = np.load(bach_path)["R"]
        print(f"Loaded Bach piano roll from {bach_path}: shape {R_test.shape}")
    else:
        R_test = (rng.random((88, 5626)) < 0.016).astype(np.uint8)
        print(f"Created synthetic piano roll (~1.6% on): shape {R_test.shape}")

    # 1. Sanity check: all-off predictor must get 0.0 recall and 0.0 F1
    zero_res = evaluate(np.zeros_like(R_test, dtype=np.float64), R_test, threshold=0.5)
    assert zero_res["recall"] == 0.0 and zero_res["f1"] == 0.0
    print(f"All-off sanity check: precision={zero_res['precision']:.3f}, recall={zero_res['recall']:.3f}, F1={zero_res['f1']:.3f}")

    # 2. Fake noisy predictions with realistic octave (+12, -12) bleed
    octave_up = np.zeros_like(R_test, dtype=np.float64)
    octave_up[12:, :] = R_test[:-12, :]
    octave_dn = np.zeros_like(R_test, dtype=np.float64)
    octave_dn[:-12, :] = R_test[12:, :]

    fake_prob = (
        0.75 * R_test
        + 0.35 * octave_up
        + 0.25 * octave_dn
        + rng.uniform(0.0, 0.30, size=R_test.shape)
    )
    fake_prob = np.clip(fake_prob, 0.0, 1.0)

    # 3. Run evaluate() at threshold=0.5
    res = evaluate(fake_prob, R_test, threshold=0.5, min_frames=50)
    print(
        f"Fake preds @ th=0.50 | micro P={res['precision']:.3f}, R={res['recall']:.3f}, "
        f"F1={res['f1']:.3f} | macro F1 ({res['n_valid_keys']} valid keys)={res['macro_f1']:.3f}"
    )

    # 4. Run threshold sweep
    sweep = sweep_thresholds(fake_prob, R_test)
    print(
        f"Threshold sweep      | best th={sweep['best_threshold']:.2f}, "
        f"best F1={sweep['best_f1']:.3f} (P={sweep['best_precision']:.3f}, R={sweep['best_recall']:.3f})"
    )

    # 5. Run octave false-positive distance analysis
    fp_info = octave_fp_distances(fake_prob, R_test, threshold=0.5)
    print(
        f"Octave FP analysis   | total FPs={fp_info['n_fp_total']}, "
        f"octave (+/-12) share={fp_info['octave_fp_fraction']:.1%}, "
        f"fifth (+/-7) share={fp_info['fifth_fp_fraction']:.1%}"
    )

    # 6. Run overlapping-harmonic subset metrics
    ov = overlapping_harmonic_metrics(fake_prob, R_test, threshold=0.5)
    print(
        f"Overlap-harmonic     | neighbor cells F1={ov['neighbor_cells']['f1']:.3f} "
        f"(P={ov['neighbor_cells']['precision']:.3f}, R={ov['neighbor_cells']['recall']:.3f}) | "
        f"overlap frames ({ov['n_overlap_frames']}/{ov['n_total_frames']}) F1={ov['overlap_frames']['f1']:.3f}"
    )
    print("\nAll evaluate.py checks PASSED.")