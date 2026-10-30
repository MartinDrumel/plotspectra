#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baseline correction of PlotSpectra (no GUI).

Ported from Submm/SubmmDataTreatment/corrBaseline_gpt.py (compute_baseline)
and main.py (straight-line baseline, first/last-point anchors, discarded
points) so that PlotSpectra stays an independent program.

Baseline = iterative Savitzky-Golay filter with outlier removal: the outlier
threshold is `outlier_factor x MAD` of the residuals of the first fit (then
frozen); flagged points are replaced by a linear interpolation of the retained
neighbours and the detection is repeated (at most MAX_OUTLIER_PASSES passes).
The baseline is the final SavGol filter of the interpolated spectrum.
"""

import numpy as np

try:
    from scipy import signal
except ImportError:          # reported when the correction is used
    signal = None

MAX_OUTLIER_PASSES = 3
DEFAULT_WINDOW = 201
DEFAULT_POLY = 2
DEFAULT_OUTLIER = 3.0


def ensure_odd(n):
    n = int(n)
    if n < 3:
        return 3
    return n if n % 2 == 1 else n - 1


def _interp_outlier_blocks(x, y, mask):
    """Replace each block of flagged points by a straight line between the
    retained points around it (edge blocks take the nearest retained value)."""
    out = y.copy()
    n = len(y)
    idx = np.where(mask)[0]
    for block in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
        if len(block) == 0:
            continue
        left, right = block[0] - 1, block[-1] + 1
        if left >= 0 and right < n:
            if x[right] != x[left]:
                frac = (x[block] - x[left]) / (x[right] - x[left])
            else:
                frac = (block - left) / (right - left)
            out[block] = y[left] + frac * (y[right] - y[left])
        elif left >= 0:
            out[block] = y[left]
        elif right < n:
            out[block] = y[right]
    return out


def compute_baseline(x, y, window=DEFAULT_WINDOW, poly=DEFAULT_POLY, outlier=DEFAULT_OUTLIER):
    """Returns (baseline, y_clean, info): y_clean is the spectrum with the
    outliers interpolated, info = {"window", "poly", "outliers"}."""
    if signal is None:
        raise ValueError("The baseline correction needs scipy (pip install scipy).")
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 3:
        return y.copy(), y.copy(), {"window": 0, "poly": 0, "outliers": 0}
    finite = np.isfinite(y)
    if not np.any(finite):
        raise ValueError("no valid (finite) data point")
    if not np.all(finite):
        i = np.arange(n)
        y = y.copy()
        y[~finite] = np.interp(i[~finite], i[finite], y[finite])
    win = ensure_odd(min(window, n))
    poly = min(poly, win - 1)
    work = y.copy()
    threshold, flagged = None, np.zeros(n, dtype=bool)
    for _ in range(MAX_OUTLIER_PASSES):
        base = signal.savgol_filter(work, win, poly)
        corr = work - base
        med = np.median(corr)
        if threshold is None:
            threshold = outlier * (np.median(np.abs(corr - med)) or 1e-12)
        mask = np.abs(corr - med) > threshold
        if not np.any(mask):
            break
        flagged |= mask
        work = _interp_outlier_blocks(x, work, mask)
    return signal.savgol_filter(work, win, poly), work, \
        {"window": win, "poly": poly, "outliers": int(flagged.sum())}


def straight_baseline(x, y):
    """Straight line through the first and last point."""
    if len(x) < 2:
        return np.asarray(y, dtype=float).copy()
    if x[0] <= x[-1]:
        return np.interp(x, (x[0], x[-1]), (y[0], y[-1]))
    return np.interp(x, (x[-1], x[0]), (y[-1], y[0]))


def cosine_taper(length):
    """Half cosine from 1 (i = 0) to 0 (i = length - 1)."""
    if length < 2:
        return np.ones(length)
    i = np.arange(length, dtype=float)
    return 0.5 * (1.0 + np.cos(np.pi * i / (length - 1)))


def anchor_baseline(y, baseline, first, last, window):
    """Pull the baseline through the first and/or last point; the correction
    fades out (half cosine) over one SavGol window so the far field keeps the
    free fit."""
    if not (first or last) or len(baseline) < 2:
        return baseline
    n = len(baseline)
    taper = min(max(2, window), n)
    offset = np.zeros(n)
    if first:
        offset[:taper] += (y[0] - baseline[0]) * cosine_taper(taper)
    if last:
        offset[-taper:] += (y[-1] - baseline[-1]) * cosine_taper(taper)[::-1]
    return baseline + offset


def keep_mask(x, n_first=0, n_last=0, windows=()):
    """Points kept after discarding the n_first first, n_last last points and
    the points inside the (lo, hi) windows. All True if nothing would remain."""
    n = len(x)
    mask = np.ones(n, dtype=bool)
    nf = min(max(0, n_first), n)
    nl = min(max(0, n_last), n - nf)
    mask[:nf] = False
    if nl:
        mask[n - nl:] = False
    for lo, hi in windows:
        mask &= ~((x >= lo) & (x <= hi))
    return mask if mask.any() else np.ones(n, dtype=bool)


def correct(x, ch, plot, window=DEFAULT_WINDOW, poly=DEFAULT_POLY, outlier=DEFAULT_OUTLIER,
            n_first=0, n_last=0, windows=(), straight=False, anchor_first=False,
            anchor_last=False):
    """Baseline-correct every channel of a spectrum (same settings).

    Discarded points are removed from the result. As in main.py: when first or
    last points are discarded, the baseline is fitted on the kept points only;
    otherwise it is fitted on the full trace and discarded windows are only
    removed from the result.
    Returns (x_kept, corrected channels, preview) where preview is a dict for
    the channel `plot`: x, raw, clean, baseline (all on the kept points) and
    "outliers".
    """
    mask = keep_mask(x, n_first, n_last, windows)
    edges = mask if (n_first or n_last) else np.ones(len(x), dtype=bool)   # fitted points
    xf = x[edges]
    out, preview = {}, None
    for name, y in ch.items():
        yf = np.asarray(y, dtype=float)[edges]
        if straight:
            base, clean, info = straight_baseline(xf, yf), yf.copy(), {"outliers": 0}
        else:
            base, clean, info = compute_baseline(xf, yf, window, poly, outlier)
            base = anchor_baseline(yf, base, anchor_first, anchor_last, window)
        keep = mask[edges]                         # discarded windows: removed
        out[name] = (yf - base)[keep]
        if name == plot:
            preview = {"x": xf[keep], "raw": yf[keep], "clean": clean[keep],
                       "baseline": base[keep], "outliers": info["outliers"]}
    return x[mask], out, preview
