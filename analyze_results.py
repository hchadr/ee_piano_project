"""Evaluate saved predictions and diagnose their errors.

Reads result folders in the team's saved-results format: one .npz per
recording with arrays P (88, T) scores in [0, 1] and R (88, T) piano roll,
plus an optional config.json with a "threshold" entry.

For every run it reports:
  1. precision / recall / F1 per recording and overall (evaluate.py);
  2. octave and fifth false positives, both as the nearest-true-note distance
     (evaluate.octave_fp_distances) and as "a true note sits exactly d
     semitones away" (robust to chords);
  3. false positives on frames with no true note, split by how long after the
     last note-off they occur (decay / sustain pedal vs. silence or noise).
With two or more runs whose file names match (e.g. the same CV folds), it also
prints the paired per-recording F1 differences against the first run.

Usage (from the repository root):
    # make a results folder from the current raw-CQT baseline (validation split)
    python analyze_results.py --baseline best_model.npz --splits val --out results/baseline_lr_raw

    # analyze one or more result folders
    python analyze_results.py results/cv_lr_raw results/cv_lr_hsum
    python analyze_results.py results/lr_raw results/lr_hsum --files "val_*.npz"
    python analyze_results.py results/lr_raw --threshold 0.25      # override threshold
Outputs: results/analysis/<run>_summary.json and figures/neighbor_fp_fractions.png
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate import evaluate, octave_fp_distances

FEATURE_DIR = Path("data/features")
OUT_DIR = Path("results/analysis")
FIG_DIR = Path("figures")
FRAME_SEC = 512 / 16000                      # hop / sampling rate = 32 ms
NEIGHBOR_OFFSETS = (-12, -7, +7, +12)        # true note at (FP key + d); d=+12: FP is an octave BELOW a true note
DECAY_BINS_SEC = (0.5, 2.0)                  # silent-frame FP buckets: <=0.5 s, <=2 s, >2 s after last note-off


# ---------------------------------------------------------------- loading
def load_run(run_dir, threshold=None, pattern="*.npz"):
    """Return (name, threshold, {file_stem: (P, R)}) for a result folder.

    pattern selects files, e.g. "val_*.npz" to skip in-sample training files.
    Files without both P and R (such as a saved model.npz) are skipped.
    """
    run_dir = Path(run_dir)
    files = sorted(p for p in run_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No .npz result files in {run_dir}")
    data = {}
    for path in files:
        with np.load(path) as d:
            if "P" not in d or "R" not in d:
                continue
            data[path.stem] = (d["P"].astype(np.float64), d["R"].astype(bool))
    if not data:
        raise FileNotFoundError(f"No files with P and R matching {pattern} in {run_dir}")
    if threshold is None:
        cfg = run_dir / "config.json"
        if cfg.exists():
            threshold = json.loads(cfg.read_text()).get("threshold")
    if threshold is None:
        raise ValueError(f"No threshold for {run_dir}: add config.json with 'threshold' or pass --threshold.")
    return run_dir.name, float(threshold), data


def make_baseline_run(model_path, splits, out_dir):
    """Write P/R files for a saved model.py model (raw CQT input) in the results format."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(model_path) as m:
        W, b, mean, std = m["weights"], m["bias"], m["mean"], m["std"]
        threshold = float(m["threshold"])
        lam = float(m["regularization"])
    for split in splits:
        for path in sorted(FEATURE_DIR.glob(f"{split}_*.npz")):
            with np.load(path) as d:
                Z = W @ ((d["logC"] - mean) / std) + b
                P = 1.0 / (1.0 + np.exp(-np.clip(Z, -80, 80)))
                np.savez_compressed(out_dir / path.name, P=P.astype(np.float32), R=d["R"].astype(np.uint8))
    (out_dir / "config.json").write_text(json.dumps(
        {"features": "raw_cqt", "model": "logistic", "source": str(model_path),
         "lambda": lam, "threshold": threshold}, indent=2))
    print(f"Wrote baseline predictions for {list(splits)} to {out_dir}")


# ---------------------------------------------------------------- analyses
def neighbor_fp_fractions(P, R, threshold, offsets=NEIGHBOR_OFFSETS):
    """Fraction of false positives (on frames with >= 1 true note) that have a
    true note exactly d semitones away, for each d. Several d can hold at once."""
    pred = P >= threshold
    fp = pred & ~R
    sounding = R.any(axis=0)
    fp_k, fp_t = np.where(fp & sounding[None, :])
    n = len(fp_k)
    out = {"n_fp_on_sounding_frames": int(n)}
    for d in offsets:
        k2 = fp_k + d
        ok = (k2 >= 0) & (k2 < R.shape[0])
        hit = np.zeros(n, dtype=bool)
        hit[ok] = R[k2[ok], fp_t[ok]]
        out[f"{d:+d}"] = float(hit.mean()) if n else 0.0
    return out


def overlap_split(P, R, threshold, intervals=(12, 7)):
    """Recall on true notes WITH vs WITHOUT another true note an octave or fifth
    away, plus precision among cells next to a true note.

    Recall only looks at true notes, so it compares the two groups fairly.
    F1 on "overlap" vs "non-overlap" cells does not: cells next to sounding
    notes have a much higher share of true notes, which inflates precision.
    """
    pred = P >= threshold
    near = np.zeros_like(R)
    for d in intervals:
        near[d:] |= R[:-d]
        near[:-d] |= R[d:]
    def recall(mask):
        n = int((R & mask).sum())
        return (float((pred & R & mask).sum() / n) if n else float("nan")), n
    r_with, n_with = recall(near)
    r_without, n_without = recall(~near)
    n_pred_near = int((pred & near).sum())
    prec_near = float((pred & R & near).sum() / n_pred_near) if n_pred_near else float("nan")
    return {"recall_with_partner": r_with, "n_with_partner": n_with,
            "recall_without_partner": r_without, "n_without_partner": n_without,
            "precision_next_to_true_note": prec_near}


def silent_frame_fps(P, R, threshold):
    """Classify false positives on frames with no true note by time since the
    most recent note-off (np.inf if no note has sounded yet)."""
    pred = P >= threshold
    sounding = R.any(axis=0)
    T = R.shape[1]
    last_on = np.full(T, -np.inf)
    seen = -np.inf
    for t in range(T):
        if sounding[t]:
            seen = t
        last_on[t] = seen
    since = (np.arange(T) - last_on) * FRAME_SEC          # seconds since last sounding frame
    fp_per_frame = (pred & ~R).sum(axis=0)
    silent = ~sounding
    total = int(fp_per_frame[silent].sum())
    lo, hi = DECAY_BINS_SEC
    buckets = {
        f"<= {lo} s after a note": int(fp_per_frame[silent & (since <= lo)].sum()),
        f"{lo}-{hi} s after a note": int(fp_per_frame[silent & (since > lo) & (since <= hi)].sum()),
        f"> {hi} s after a note": int(fp_per_frame[silent & (since > hi) & np.isfinite(since)].sum()),
        "before the first note": int(fp_per_frame[silent & ~np.isfinite(since)].sum()),
    }
    # longest silent stretch with false positives, as a pointer for listening
    worst = None
    if total:
        idx = np.where(silent & (fp_per_frame > 0))[0]
        runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        r = max(runs, key=lambda x: fp_per_frame[x].sum())
        worst = {"start_sec": round(r[0] * FRAME_SEC, 2), "end_sec": round((r[-1] + 1) * FRAME_SEC, 2),
                 "false_positives": int(fp_per_frame[r].sum())}
    return {"n_fp_total": int((pred & ~R).sum()), "n_fp_silent_frames": total,
            "silent_frames": int(silent.sum()), "buckets": buckets, "worst_stretch": worst}


def analyze_run(name, threshold, data):
    per_file = {}
    for stem, (P, R) in data.items():
        ev = evaluate(P, R, threshold=threshold)
        per_file[stem] = {
            "precision": float(ev["precision"]), "recall": float(ev["recall"]), "f1": float(ev["f1"]),
            "neighbor_fp": neighbor_fp_fractions(P, R, threshold),
            "silent_fp": silent_frame_fps(P, R, threshold),
        }
    Ps = [p for p, _ in data.values()]
    Rs = [r for _, r in data.values()]
    overall = evaluate(Ps, Rs, threshold=threshold)
    oct_ = octave_fp_distances(Ps, Rs, threshold=threshold)
    P_all, R_all = np.concatenate(Ps, axis=1), np.concatenate(Rs, axis=1)
    summary = {
        "run": name, "threshold": threshold,
        "overall": {"precision": float(overall["precision"]), "recall": float(overall["recall"]),
                    "f1": float(overall["f1"]), "macro_f1": float(overall["macro_f1"])},
        "nearest_note_octave_fraction": oct_["octave_fp_fraction"],
        "nearest_note_fifth_fraction": oct_["fifth_fp_fraction"],
        "neighbor_fp": neighbor_fp_fractions(P_all, R_all, threshold),
        "overlap_split": overlap_split(P_all, R_all, threshold),
        "per_file": per_file,
    }
    return summary


def print_summary(s):
    o = s["overall"]
    print(f"\n=== {s['run']}  (threshold {s['threshold']:.2f}) ===")
    print(f"overall  P {o['precision']:.3f}  R {o['recall']:.3f}  F1 {o['f1']:.3f}  macro-F1 {o['macro_f1']:.3f}")
    nb = s["neighbor_fp"]
    print(f"false positives with a true note exactly d semitones away (d=+12: FP an octave BELOW a true note):")
    print("  " + "  ".join(f"d={d}: {nb[d]:.3f}" for d in ("-12", "-7", "+7", "+12")))
    ov = s["overlap_split"]
    print(f"recall on notes with an octave/fifth partner {ov['recall_with_partner']:.3f} (n={ov['n_with_partner']}), "
          f"without {ov['recall_without_partner']:.3f} (n={ov['n_without_partner']}); "
          f"precision next to a true note {ov['precision_next_to_true_note']:.3f}")
    print(f"nearest-note octave fraction {s['nearest_note_octave_fraction']:.3f}, fifth {s['nearest_note_fifth_fraction']:.3f}")
    print("per recording:")
    for stem, r in s["per_file"].items():
        sf = r["silent_fp"]
        print(f"  {stem:10s} F1 {r['f1']:.3f} (P {r['precision']:.3f} R {r['recall']:.3f})  "
              f"silent-frame FP {sf['n_fp_silent_frames']}/{sf['n_fp_total']}")
        if sf["n_fp_silent_frames"]:
            print("             " + ", ".join(f"{k}: {v}" for k, v in sf["buckets"].items()))
            w = sf["worst_stretch"]
            print(f"             worst silent stretch {w['start_sec']}-{w['end_sec']} s ({w['false_positives']} FP)")


def paired_comparison(summaries):
    base = summaries[0]
    for other in summaries[1:]:
        common = sorted(set(base["per_file"]) & set(other["per_file"]))
        if not common:
            print(f"\nNo matching file names between {base['run']} and {other['run']}; skipping paired comparison.")
            continue
        diffs = np.array([base["per_file"][f]["f1"] - other["per_file"][f]["f1"] for f in common])
        print(f"\nPaired F1 difference, {base['run']} minus {other['run']} ({len(common)} recordings):")
        print("  " + "  ".join(f"{f}: {d:+.3f}" for f, d in zip(common, diffs)))
        print(f"  mean {diffs.mean():+.3f}, std {diffs.std(ddof=1) if len(diffs) > 1 else 0:.3f}, "
              f"{base['run']} better on {(diffs > 0).sum()}/{len(diffs)}")


def plot_neighbor_fractions(summaries):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    labels = ["-12", "-7", "+7", "+12"]
    x = np.arange(len(labels))
    width = 0.8 / len(summaries)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, s in enumerate(summaries):
        ax.bar(x + (i - (len(summaries) - 1) / 2) * width, [s["neighbor_fp"][l] for l in labels], width, label=s["run"])
    ax.set_xticks(x, ["true note\noctave below", "true note\nfifth below", "true note\nfifth above", "true note\noctave above"])
    ax.set_ylabel("fraction of false positives")
    ax.set_title("Where false positives sit relative to true notes")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "neighbor_fp_fractions.png", dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="*", help="result folders to analyze")
    ap.add_argument("--files", default="*.npz", help='file pattern inside each folder, e.g. "val_*.npz"')
    ap.add_argument("--threshold", type=float, default=None, help="override the threshold for every run")
    ap.add_argument("--baseline", help="model.py .npz to turn into a results folder first")
    ap.add_argument("--splits", nargs="+", default=["val"], help="splits for --baseline (default: val)")
    ap.add_argument("--out", default="results/baseline_lr_raw", help="output folder for --baseline")
    args = ap.parse_args()

    runs = list(args.runs)
    if args.baseline:
        make_baseline_run(args.baseline, args.splits, args.out)
        if args.out not in runs:
            runs.insert(0, args.out)
    if not runs:
        ap.error("give at least one result folder, or --baseline")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    for run in runs:
        name, th, data = load_run(run, args.threshold, args.files)
        s = analyze_run(name, th, data)
        print_summary(s)
        (OUT_DIR / f"{name}_summary.json").write_text(json.dumps(s, indent=2))
        summaries.append(s)
    if len(summaries) > 1:
        paired_comparison(summaries)
    plot_neighbor_fractions(summaries)
    print(f"\nSaved summaries to {OUT_DIR}/ and figures/neighbor_fp_fractions.png")


if __name__ == "__main__":
    main()
