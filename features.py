"""Domain feature engineering for EE 475 frame-level piano transcription.

Converts log-magnitude CQT arrays of shape (n_bins, T) into harmonic-sum
features of shape (n_keys, T).
"""

import numpy as np


def partial_offsets(K=6, bins_per_oct=36):     # Give partials of a bin
    """Return integer CQT bin offsets for partials k = 1..K."""
    ks = np.arange(1, K + 1)     # The first K=6 partials
    return np.round(bins_per_oct * np.log2(ks)).astype(int)     #[0, 36, 57, 72, 84, 93]; overtones (partials) of a note is k * f_0; for C4, 6 partials are C4, C5, G5, C6, E6, G6


def build_harmonic_matrix(n_keys=88, n_bins=264, bins_per_oct=36, K=6, pool_bins=0):
    """Build an (n_keys, n_bins) binary matrix picking each key's first K partials.

    pool_bins : int, default=0
        Also include the `pool_bins` CQT bins on each side of every partial
        (pool_bins=1 sums 3 bins = one semitone per partial). This tolerates a
        tuning offset or piano inharmonicity that moves a partial off its
        nominal bin. pool_bins=0 reproduces the original single-bin features.
    """
    if bins_per_oct % 12 != 0:
        raise ValueError("bins_per_oct must be a multiple of 12.")

    bins_per_key = bins_per_oct // 12     # 3
    offsets = partial_offsets(K=K, bins_per_oct=bins_per_oct)     #[0, 36, 57, 72, 84, 93]

    H = np.zeros((n_keys, n_bins), dtype=np.float64)     # Create (88, 264) matrix of zeros
    for key in range(n_keys):     # Loop through A0 to C8
        fund_bin = bins_per_key * key     # Bin of every key 0, 3, ..., 261
        for d in offsets:
            for b in range(fund_bin + d - pool_bins, fund_bin + d + pool_bins + 1):     # Partial bin, plus neighbours if pooling
                if 0 <= b < n_bins:     # Remove bins outside the CQT range
                    H[key, b] = 1.0     # For every key, the bins that contain the key's K partials are labeled 1.
    return H


def harmonic_sums(
    logC,     # The bin-time matrix
    K=6,
    bins_per_oct=36,
    n_keys=88,
    eps=1e-6,
    log_before_sum=False,
    pool_bins=0,
):
    """Convert log-magnitude CQT (264, T) into harmonic-sum features (88, T).

    Parameters
    ----------
    logC : np.ndarray, shape (n_bins, T)
        Log-magnitude CQT computed as np.log(|C| + eps).
    K : int, default=6
        Number of harmonic partials to sum per key.
    bins_per_oct : int, default=36
        CQT frequency resolution (36 = 3 bins per semitone).
    n_keys : int, default=88
        Number of piano keys (A0 to C8).
    eps : float, default=1e-6
        Log floor used when computing logC.
    log_before_sum : bool, default=False
        If False (default), recover linear magnitudes, sum partials, then log.
        If True, sum directly in log space (for linear-span comparison).
    pool_bins : int, default=0
        Number of neighbouring bins on each side summed with every partial
        (see build_harmonic_matrix). 0 = original features.

    Returns
    -------
    np.ndarray, shape (n_keys, T)
    """
    logC = np.asarray(logC, dtype=np.float64)     # Convert to standard array
    H = build_harmonic_matrix(
        n_keys=n_keys,
        n_bins=logC.shape[0],
        bins_per_oct=bins_per_oct,
        K=K,
        pool_bins=pool_bins,
    )
    if log_before_sum:
        return H @ logC

    mag = np.maximum(np.exp(logC) - eps, 0.0)      # undo logC and returns the true loudness of every bin at every 32ms frame, shape (264, 5626)
    return np.log(H @ mag + eps)     # Matrix Multiplication of H (88, 264) and mag (264, 5626), produce (88, 5626); .log compress loudness again


if __name__ == "__main__":
    # Synthetic isolated-note sanity check: C4 (key 39) with 6 decaying partials
    offsets = partial_offsets(K=6, bins_per_oct=36)
    print("Partial bin offsets (K=6):", offsets)

    key_c4 = 39
    mag_synth = np.zeros((264, 1), dtype=np.float64)
    for k, d in enumerate(offsets, start=1):
        mag_synth[3 * key_c4 + d, 0] = 1.0 / k

    logC_synth = np.log(mag_synth + 1e-6)
    feat = harmonic_sums(logC_synth)[:, 0]

    top5 = np.argsort(feat)[::-1][:5]
    print("\nTop 5 keys for synthetic isolated C4 (key 39):")
    for k in top5:
        print(f"  key {k:2d} (offset {k - key_c4:+3d} semitones): {feat[k]:.3f}")

    assert top5[0] == key_c4, "Highest peak should be the true key (39)."
    assert (key_c4 - 12) in top5, "Expected secondary peak one octave below (key 27)."
    print("\nSynthetic isolated-note test PASSED.")