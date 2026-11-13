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

For large spectra (FT-IR: millions of points, dense lines) the "slices"
method works on a grid in the unit of the spectrum (e.g. 0.5 cm-1): one robust
value per slice (first a low percentile, then the median of the points kept),
a cubic spline through these nodes, and an iterative rejection of the points
farther than k x the local noise (MAD per slice) on the side of the lines, as
the outlier removal of the SavGol method. Optionally the lines found by a
rough peak finder are ignored over +/- n FWHM. Two profiles can be combined:
#1 (fine, follows the fringes) and #2 (coarse, slow baseline and contour of
unresolved bands); result original - #1, original - #1 + 1 or
original - #1 + #2.
"""

import numpy as np

try:
    from scipy import signal
except ImportError:          # reported when the correction is used
    signal = None

MAX_OUTLIER_PASSES = 30         # until no new outlier (strong lines need several passes)
SLICE_PASSES = 4
DEFAULT_WIDTH_CM = 0.05         # profile #1 of FT-IR spectra (cm-1)
COARSE_FACTOR = 10              # first guess on slices this many times wider
MIN_SLICE_POINTS = 5            # fewer points kept: the slice is bridged by a straight line
GAP_FACTOR = 1.6                # nodes farther apart than this x the slice width: a gap
MIN_SLICE_FRACTION = 0.25       # a slice keeping less than this of its points: part of a gap
SMOOTH_NOISE_SLICES = 51        # noise smoothed over this many slices
SECOND_FACTOR = 50              # default width of profile #2 = 50 x width #1
DEFAULT_PERCENTILE = 20.0
DEFAULT_K = 3.0
DEFAULT_FWHM_N = 2.0
DEFAULT_WIDEN = 1.0             # removed regions widened by this x their width on each side
DEFAULT_ENV_SHIFT = 2.0         # local minima / maxima profile shifted by this x the noise
PROFILE2_SOURCES = {"slices": "smoothed slices", "min": "local minima",
                    "max": "local maxima"}
NOISE_LAG = 16
RESULT_MODES = {"minus1": "original \u2212 #1", "minus1plus1": "original \u2212 #1 + 1",
                "minus1plus2": "original \u2212 #1 + #2",
                "ratio1": "original / #1 (transmittance I/I0)", "custom": "custom\u2026"}
TRANSMITTANCE_MODES = ("ratio1",)        # the result is a transmittance I / I0


def ratio(y, base):
    """y / base (transmittance I / I0, the baseline taken as I0); NaN where the
    baseline is zero (or not finite)."""
    y, base = np.asarray(y, dtype=float), np.asarray(base, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = y / base
    out[~np.isfinite(out)] = np.nan
    return out
DEFAULT_CUSTOM = "original - #1 + #2"


def result_expression(expr, original, b1, b2=None):
    """Corrected spectrum from a formula of original, #1, #2 and numbers,
    e.g. "original - #1 + 2*#2 - 1" (+ - * / ^ and parentheses)."""
    from calibration import eval_function
    text = str(expr).replace("#1", " p1 ").replace("#2", " p2 ")
    if "p2" in text and b2 is None:
        raise ValueError("the formula uses #2: add the second profile")
    variables = {"original": original, "p1": b1, "p2": b2 if b2 is not None else b1}
    try:
        return eval_function(text, original, variables)
    except ValueError as e:
        raise ValueError(str(e).replace("p1", "#1").replace("p2", "#2")) from None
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
        if not np.any(mask & ~flagged):
            break
        # all the points flagged so far are bridged from the original data:
        # each pass removes more of the strong lines (their edges)
        flagged |= mask
        work = _interp_outlier_blocks(x, y, flagged)
    idx = np.where(flagged)[0]
    widest = max((b.size for b in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)),
                 default=0) if idx.size else 0
    return signal.savgol_filter(work, win, poly), work, \
        {"window": win, "poly": poly, "outliers": int(flagged.sum()), "widest": int(widest)}


def _spline(nx, ny, x, max_gap=None):
    """Curve through the nodes, constant beyond the first and last node.
    Without max_gap: one cubic spline (linear with fewer than 4 nodes). With
    max_gap: the nodes are split where two neighbours are farther apart than
    max_gap (slices left without baseline points, e.g. around strong lines);
    each run gets its own shape-preserving cubic (PCHIP: no overshoot between
    noisy nodes) and the gaps are bridged by straight lines, so that a curve
    never swings over a gap nor carries its swing to the neighbouring regions."""
    nx, ny = np.asarray(nx, dtype=float), np.asarray(ny, dtype=float)
    if len(nx) == 0:
        raise ValueError("no slice with enough points: use a larger width")
    out = np.interp(x, nx, ny)                  # straight lines (gaps included)
    if len(nx) < 4:
        return out
    from scipy.interpolate import CubicSpline, PchipInterpolator
    if max_gap is None:
        return CubicSpline(nx, ny, bc_type="natural")(np.clip(x, nx[0], nx[-1]))
    cuts = np.where(np.diff(nx) > max_gap)[0] + 1
    for a, b in zip(np.concatenate(([0], cuts)), np.concatenate((cuts, [len(nx)]))):
        if b - a < 4:                           # too short for a cubic: straight lines
            continue
        lo, hi = np.searchsorted(x, nx[a], side="left"), np.searchsorted(x, nx[b - 1],
                                                                         side="right")
        if hi > lo:
            out[lo:hi] = PchipInterpolator(nx[a:b], ny[a:b])(x[lo:hi])
    return out


def line_mask(y, lines="up", fwhm_n=DEFAULT_FWHM_N, snr=5.0):
    """Points within +/- fwhm_n x FWHM of the lines found by a rough peak finder
    (peaks of `snr` x the noise). The noise comes from differences between
    points NOISE_LAG apart: zero-filled FT-IR spectra have correlated neighbours,
    whose differences underestimate the noise."""
    if signal is None:
        raise ValueError("The baseline correction needs scipy (pip install scipy).")
    v = np.asarray(y, dtype=float) * (1 if lines == "up" else -1)
    f = v[np.isfinite(v)]
    lag = min(NOISE_LAG, max(1, f.size // 10))
    d = f[lag:] - f[:-lag]
    noise = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2) if d.size else 0
    peaks, _ = signal.find_peaks(np.nan_to_num(v, nan=np.nanmin(v)),
                                 prominence=snr * noise if noise > 0 else None)
    mask = np.zeros(v.size, dtype=bool)
    if peaks.size == 0:
        return mask
    widths = signal.peak_widths(np.nan_to_num(v, nan=np.nanmin(v)), peaks, rel_height=0.5)[0]
    half = np.ceil(fwhm_n * np.maximum(widths, 1)).astype(np.int64)
    lo = np.clip(peaks - half, 0, v.size)
    hi = np.clip(peaks + half + 1, 0, v.size)
    cover = np.zeros(v.size + 1, dtype=np.int64)        # union of the intervals
    np.add.at(cover, lo, 1)
    np.add.at(cover, hi, -1)
    return np.cumsum(cover[:-1]) > 0


def _slice_noise(ys, bounds):
    """Noise of each slice from the differences between points NOISE_LAG apart
    (robust: MAD), then a running median over SMOOTH_NOISE_SLICES slices so that
    slices filled by a line do not look quiet."""
    sig = np.full(len(bounds) - 1, np.nan)
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        v = ys[a:b]
        v = v[np.isfinite(v)]
        lag = min(NOISE_LAG, max(1, v.size // 4))
        if v.size > lag + 4:
            d = v[lag:] - v[:-lag]
            sig[i] = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    good = np.isfinite(sig) & (sig > 0)
    if not good.any():
        return np.full(sig.size, 1e-300)
    sig[~good] = np.median(sig[good])
    from scipy.ndimage import median_filter
    return median_filter(sig, size=min(SMOOTH_NOISE_SLICES, sig.size) | 1, mode="nearest")


def _slice_nodes(xs, ys, keep, bounds, stat):
    """(node x, node y) of the slices keeping at least MIN_SLICE_POINTS points
    and MIN_SLICE_FRACTION of their points (slices mostly removed around lines
    give biased values: they are bridged by a straight line instead)."""
    nx, ny = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        sel = keep[a:b]
        n = sel.sum()
        if n < MIN_SLICE_POINTS or n < MIN_SLICE_FRACTION * (b - a):
            continue                                # bridged by a straight line
        vals = ys[a:b][sel]
        nx.append(xs[a:b][sel].mean())
        ny.append(stat(vals))
    return np.array(nx), np.array(ny)


def widen_runs(mask, factor, strength=None, min_strength=0.0):
    """Each run of True widened by factor x its length on both sides (strong,
    broad lines lose their wings; weak, narrow lines only a few points). With
    `strength`, only the runs whose maximum reaches min_strength are widened
    (real lines, not single noise points just above the threshold, which
    would otherwise feed a runaway)."""
    if factor <= 0 or not mask.any():
        return mask
    m = mask.astype(np.int8)
    d = np.diff(np.concatenate(([0], m, [0])))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]      # [start, end)
    if strength is not None:
        peak = np.maximum.reduceat(np.nan_to_num(strength, nan=0.0), starts)
        big = peak >= min_strength
        starts, ends = starts[big], ends[big]
        if starts.size == 0:
            return mask
    pad = np.ceil(factor * (ends - starts)).astype(np.int64)
    lo = np.clip(starts - pad, 0, mask.size)
    hi = np.clip(ends + pad, 0, mask.size)
    cover = np.zeros(mask.size + 1, dtype=np.int64)
    np.add.at(cover, lo, 1)
    np.add.at(cover, hi, -1)
    return mask | (np.cumsum(cover[:-1]) > 0)


def slice_baseline(x, y, width, lines="up", percentile=DEFAULT_PERCENTILE, k=DEFAULT_K,
                   ignore=None, passes=SLICE_PASSES, widen=DEFAULT_WIDEN, coarse=COARSE_FACTOR):
    """Baseline from slices of `width` (unit of x). Returns (baseline, info
    {"nodes", "excluded", "kept"}), "kept" = mask of the points used.

    1. First guess on slices COARSE_FACTOR x wider (a low percentile on the side
       away from the lines): lines broader than a slice cannot capture it.
    2. Points farther than k x noise from the current baseline on the side of
       the lines (or 2k on the other side: spikes) are left out, each run of
       line points widened by `widen` x its width on both sides (the wings of
       the strong lines); the noise of each slice comes from point
       differences, smoothed over the neighbouring slices.
    3. Each slice: median of the points kept; slices without enough points are
       bridged by the cubic spline. Steps 2-3 are repeated."""
    if signal is None:
        raise ValueError("The baseline correction needs scipy (pip install scipy).")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if width <= 0:
        raise ValueError("the slice width must be positive")
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    ok = np.isfinite(ys) & np.isfinite(xs)
    if ignore is not None:
        ok &= ~np.asarray(ignore, dtype=bool)[order]
    if ok.sum() < 3:
        raise ValueError("not enough points")

    def bounds_for(w):
        n = int(np.ceil((xs[-1] - xs[0]) / w)) or 1
        if n > 400000:
            raise ValueError(f"{n} slices: use a larger width")
        b = np.searchsorted(xs, xs[0] + w * np.arange(n + 1), side="left")
        b[-1] = xs.size
        return b
    bounds = bounds_for(width)
    sign = 1.0 if lines == "up" else -1.0     # lines above (absorbance) or below the baseline
    q = percentile if sign > 0 else 100 - percentile
    # 1. coarse first guess
    coarse = max(1.0, float(coarse))
    nx, ny = _slice_nodes(xs, ys, ok, bounds_for(width * coarse),
                          lambda v: np.percentile(v, q))
    base = _spline(nx, ny, xs, GAP_FACTOR * width * coarse)
    noise = _slice_noise(ys, bounds)
    centers = 0.5 * (xs[bounds[:-1]] + xs[np.maximum(bounds[1:] - 1, bounds[:-1])])
    sig = np.interp(xs, centers, noise)
    keep = ok
    wings = None
    for _ in range(passes):
        resid = (ys - base) * sign
        line = ok & (resid >= k * sig)
        if wings is None:   # wings: once, around the lines found against the first guess
            wings = widen_runs(line, widen, resid / sig, 2 * k)  # (no runaway between passes)
        new = ok & ~line & ~wings & (resid > -2 * k * sig)       # lines, wings, spikes out
        nx, ny = _slice_nodes(xs, ys, new, bounds, np.median)
        if len(nx) == 0:
            raise ValueError("no slice keeps enough points: use a larger width or a larger "
                             "rejection factor")
        base = _spline(nx, ny, xs, GAP_FACTOR * width)
        if np.array_equal(new, keep):
            break
        keep = new
    out = np.empty_like(base)
    out[order] = base
    kept = np.empty_like(keep)
    kept[order] = keep
    return out, {"nodes": len(nx), "excluded": int(ok.sum() - keep.sum()), "kept": kept}


def envelope_profile(x, y, width, extreme="min", shift=DEFAULT_ENV_SHIFT, ignore=None):
    """Profile through the local minima (absorbance: the floor under the lines
    and the unresolved bands) or maxima (transmittance) of slices of `width`,
    joined by a cubic spline and moved towards the data by `shift` x the noise
    (the extreme of noisy data lies a few noise sigma beyond the true level).
    The extremes are taken on the spectrum median-filtered over 5 points, so
    that single spikes are not followed. Returns (profile, info {"nodes"})."""
    from scipy.ndimage import median_filter
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if width <= 0:
        raise ValueError("the slice width must be positive")
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    ok = np.isfinite(ys) & np.isfinite(xs)
    if ignore is not None:
        ok &= ~np.asarray(ignore, dtype=bool)[order]
    sm = median_filter(np.where(np.isfinite(ys), ys, np.nanmedian(ys)), size=5, mode="nearest")
    n = int(np.ceil((xs[-1] - xs[0]) / width)) or 1
    if n > 400000:
        raise ValueError(f"{n} slices: use a larger width")
    bounds = np.searchsorted(xs, xs[0] + width * np.arange(n + 1), side="left")
    bounds[-1] = xs.size
    nx, ny = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = np.where(ok[a:b])[0]
        if idx.size < MIN_SLICE_POINTS:
            continue
        v = sm[a:b][idx]
        j = idx[np.argmin(v) if extreme == "min" else np.argmax(v)]
        nx.append(xs[a + j])
        ny.append(sm[a + j])
    if not nx:
        raise ValueError("no slice with enough points: use a larger width")
    noise = _slice_noise(ys, bounds)
    centers = 0.5 * (xs[bounds[:-1]] + xs[np.maximum(bounds[1:] - 1, bounds[:-1])])
    sig = np.interp(xs, centers, noise)
    prof = _spline(np.array(nx), np.array(ny), xs, (GAP_FACTOR + 1) * width) \
        + (1 if extreme == "min" else -1) * shift * sig
    out = np.empty_like(prof)
    out[order] = prof
    return out, {"nodes": len(nx)}


def smooth_kept(x, y, kept, width):
    """Profile #2 "smoothed slices": the points used by profile #1 (lines
    already left out) smoothed over slices of `width`: median of each slice,
    joined by a smooth curve (straight across slices without points). It
    follows the slow baseline and the contour of the unresolved bands, not
    the structure finer than `width` (fringes): #2 - #1 is that structure."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if width <= 0:
        raise ValueError("the slice width must be positive")
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    ks = np.asarray(kept, dtype=bool)[order] & np.isfinite(ys)
    n = int(np.ceil((xs[-1] - xs[0]) / width)) or 1
    if n > 400000:
        raise ValueError(f"{n} slices: use a larger width")
    bounds = np.searchsorted(xs, xs[0] + width * np.arange(n + 1), side="left")
    bounds[-1] = xs.size
    nx, ny = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        sel = ks[a:b]
        if sel.sum() >= MIN_SLICE_POINTS:
            nx.append(xs[a:b][sel].mean())
            ny.append(np.median(ys[a:b][sel]))
    if not nx:
        raise ValueError("no slice with points used by profile #1: use a larger width")
    prof = _spline(np.array(nx), np.array(ny), xs, GAP_FACTOR * width)
    out = np.empty_like(prof)
    out[order] = prof
    return out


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


JUMP_WINDOW = 200      # points of the levels compared on each side (longer than the lines)
JUMP_K = 8.0           # a jump is larger than this x the point-to-point noise...
JUMP_MIN_REL = 0.05    # ... and than this fraction of the signal level
JUMP_FLAT = 15         # points just before / after the step: flat (not a line edge)
JUMP_FLATNESS = 0.2    # their spread (MAD) below this x the step


def _mad(v):
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def find_jumps(x, y, window=JUMP_WINDOW, k=JUMP_K, min_rel=JUMP_MIN_REL, flat=JUMP_FLAT,
               flatness=JUMP_FLATNESS):
    """Sudden steps of the signal level (x increasing): positions (between two
    points, in the unit of x) and heights [(position, step)]. A jump:
    - the medians of the `window` points before and after differ by more than
      k x the noise and min_rel x the level (long windows: lines and saturated
      bands, after which the signal comes back, hardly move them);
    - the step happens over two points, and the `flat` points just before and
      just after it are flat (spread < flatness x the step): unlike the edge of
      a line, or slow fringes."""
    from numpy.lib.stride_tricks import sliding_window_view
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = y.size
    w = int(max(5, min(window, n // 4)))
    if n < 2 * w + 2 * flat + 4:
        return []
    noise = float(np.median(np.abs(np.diff(y)))) / 0.954 or 1e-300
    step = max(1, w // 10)
    idx = np.arange(w, n - w + 1, step)
    ws = sliding_window_view(y, w)
    left, right = np.empty(idx.size), np.empty(idx.size)
    for a in range(0, idx.size, 20000):            # (bounded memory for long spectra)
        b = idx[a:a + 20000]
        left[a:a + b.size] = np.median(ws[b - w], axis=1)
        right[a:a + b.size] = np.median(ws[b], axis=1)
    d = right - left
    level = np.maximum(np.abs(left), np.abs(right))
    cand = (np.abs(d) > k * noise) & (np.abs(d) > min_rel * level)
    out = []
    if not cand.any():
        return out
    pos = np.nonzero(cand)[0]
    for g in np.split(pos, np.nonzero(np.diff(pos) > 1)[0] + 1):
        c = g[np.argmax(np.abs(d[g]))]
        i, dd = idx[c], d[c]
        lo, hi = max(flat - 1, i - w // 2), min(n - flat - 3, i + w // 2)
        if hi <= lo:
            continue
        js = np.arange(lo, hi)
        drop = (y[js + 2] - y[js]) * np.sign(dd)        # step over two points
        for j in js[np.argsort(-drop)][:5]:              # the steepest places
            left_pts, right_pts = y[j - flat + 1:j + 1], y[j + 2:j + 2 + flat]
            jump = float(np.median(right_pts) - np.median(left_pts))
            big = abs(jump) > max(k * noise, min_rel * max(abs(np.median(left_pts)),
                                                           abs(np.median(right_pts))))
            if np.sign(jump) == np.sign(dd) and big and \
                    _mad(left_pts) < flatness * abs(jump) and \
                    _mad(right_pts) < flatness * abs(jump):
                # split between the two points of the largest single step, so that
                # every point stays with the level it belongs to
                p = _step_position(x, y, j + 1, 2, np.sign(dd))
                if not out or p - out[-1][0] > (x[-1] - x[0]) * w / n:
                    out.append((p, jump))
                break
    return out


def _step_position(x, y, i, search, sign=0.0):
    """Middle of the largest single-point step y[k+1] - y[k] (in the direction
    `sign`, or either) for k within +/- search of index i."""
    n = len(y)
    lo, hi = max(0, i - search), min(n - 2, i + search)
    k = np.arange(lo, hi + 1)
    steps = y[k + 1] - y[k]
    steps = steps * sign if sign else np.abs(steps)
    m = int(k[np.argmax(steps)])
    return float(0.5 * (x[m] + x[m + 1]))


def snap_jump(x, y, pos, search=10):
    """A jump marked by hand at `pos`: moved to the largest single-point step
    within +/- search points (x increasing)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size < 3:
        return float(pos)
    i = int(np.clip(np.searchsorted(x, pos), 1, x.size - 2))
    return _step_position(x, y, i, search)


def _concat_previews(previews):
    """One preview from the previews of the segments between jumps."""
    previews = [p for p in previews if p is not None]
    if not previews:
        return None
    out = {}
    keys = []
    for p in previews:                      # (a straight-line fallback lacks some keys)
        keys += [k for k in p if k not in keys]
    for key in keys:
        vals = [p.get(key) for p in previews]
        if any(isinstance(v, np.ndarray) for v in vals):
            out[key] = np.concatenate([
                v if isinstance(v, np.ndarray) else np.full(len(p["x"]), np.nan)
                for v, p in zip(vals, previews)])
        elif key in ("outliers", "nodes", "masked"):
            out[key] = sum(int(v or 0) for v in vals)
        elif key == "widest":
            out[key] = max(int(v or 0) for v in vals)
        else:
            out[key] = next((v for v in vals if v is not None), None)
    return out


def correct(x, ch, plot, window=DEFAULT_WINDOW, poly=DEFAULT_POLY, outlier=DEFAULT_OUTLIER,
            n_first=0, n_last=0, windows=(), straight=False, anchor_first=False,
            anchor_last=False, method="savgol", xs=None, width1=DEFAULT_WIDTH_CM,
            width2=None, lines="up", percentile=DEFAULT_PERCENTILE, k=DEFAULT_K,
            mask_lines=False, fwhm_n=DEFAULT_FWHM_N, mode="minus1", widen=DEFAULT_WIDEN,
            profile2="slices", env_shift=DEFAULT_ENV_SHIFT, custom=DEFAULT_CUSTOM, jumps=(),
            coarse=COARSE_FACTOR):
    """Baseline-correct every channel of a spectrum (same settings).

    jumps: positions (unit of x) of sudden steps of the signal: the segments
    between them are corrected separately (each its own baseline), then put
    back together.

    Discarded points are removed from the result. As in main.py: when first or
    last points are discarded, the baseline is fitted on the kept points only;
    otherwise it is fitted on the full trace and discarded windows are only
    removed from the result.
    Returns (x_kept, corrected channels, preview) where preview is a dict for
    the channel `plot`: x, raw, clean, baseline (all on the kept points) and
    "outliers".
    """
    if jumps:
        settings = dict(window=window, poly=poly, outlier=outlier, windows=windows,
                        straight=straight, anchor_first=anchor_first,
                        anchor_last=anchor_last, method=method, width1=width1,
                        width2=width2, lines=lines, percentile=percentile, k=k,
                        mask_lines=mask_lines, fwhm_n=fwhm_n, mode=mode, widen=widen,
                        profile2=profile2, env_shift=env_shift, custom=custom, coarse=coarse)
        x = np.asarray(x, dtype=float)
        cuts = sorted(float(j) for j in jumps if x[0] < j < x[-1])
        if cuts:
            segs = [s for s in np.split(np.arange(len(x)), np.searchsorted(x, cuts)) if s.size]
            xs_all = None if xs is None else np.asarray(xs, dtype=float)
            xo, chans, previews, failed = [], {name: [] for name in ch}, [], []
            for i, seg in enumerate(segs):
                sub = {name: np.asarray(v, dtype=float)[seg] for name, v in ch.items()}
                kw = dict(settings, n_first=n_first if i == 0 else 0,
                          n_last=n_last if i == len(segs) - 1 else 0,
                          xs=None if xs_all is None else xs_all[seg])
                try:
                    r = correct(x[seg], sub, plot, **kw)
                except ValueError as e:  # no baseline possible: a straight line (reported)
                    failed.append(str(e))
                    r = correct(x[seg], sub, plot,
                                **dict(kw, method="savgol", straight=True))
                xo.append(r[0])
                for name in chans:
                    chans[name].append(r[1][name])
                previews.append(r[2])
            pv = _concat_previews(previews)
            if pv is not None:
                pv["segments"], pv["failed"] = len(segs), failed
            return (np.concatenate(xo), {n: np.concatenate(v) for n, v in chans.items()}, pv)
    mask = keep_mask(x, n_first, n_last, windows)
    edges = mask if (n_first or n_last) else np.ones(len(x), dtype=bool)   # fitted points
    xf = x[edges]
    out, preview = {}, None
    if method == "slices":
        xsf = (x if xs is None else np.asarray(xs, dtype=float))[edges]
        if mode == "minus1plus2" and not width2:
            mode = "minus1"
        if mode == "custom":                    # check the formula before the long part
            result_expression(custom, np.zeros(1), np.zeros(1),
                              np.zeros(1) if width2 else None)
        for name, y in ch.items():
            yf = np.asarray(y, dtype=float)[edges]
            ignore = line_mask(yf, lines, fwhm_n) if mask_lines else None
            b1, info = slice_baseline(xsf, yf, width1, lines, percentile, k, ignore, widen=widen,
                                      coarse=coarse)
            if not width2:
                b2 = None
            elif profile2 in ("min", "max"):        # local extremes, shifted by the noise
                b2 = envelope_profile(xsf, yf, width2, profile2, env_shift)[0]
            else:     # the points used by profile #1, smoothed over width2
                b2 = smooth_kept(xsf, yf, info["kept"], width2)
            if mode == "custom":
                res = result_expression(custom, yf, b1, b2)
            else:
                res = ratio(yf, b1) if mode == "ratio1" else \
                    yf - b1 + (1.0 if mode == "minus1plus1" else
                               b2 if mode == "minus1plus2" else 0.0)
            keep = mask[edges]
            out[name] = res[keep]
            if name == plot:
                used = np.where(info["kept"], yf, np.nan)     # points the baseline is made of
                preview = {"x": xf[keep], "raw": yf[keep], "clean": None, "used": used[keep],
                           "baseline": b1[keep],
                           "baseline2": None if b2 is None else b2[keep],
                           "corrected": res[keep], "outliers": info["excluded"],
                           "nodes": info["nodes"],
                           "masked": int(ignore.sum()) if ignore is not None else 0}
        return x[mask], out, preview
    for name, y in ch.items():
        yf = np.asarray(y, dtype=float)[edges]
        if straight:
            base, clean, info = straight_baseline(xf, yf), yf.copy(), {"outliers": 0}
        else:
            base, clean, info = compute_baseline(xf, yf, window, poly, outlier)
            base = anchor_baseline(yf, base, anchor_first, anchor_last, window)
        keep = mask[edges]                         # discarded windows: removed
        res = ratio(yf, base) if mode == "ratio1" else yf - base
        out[name] = res[keep]
        if name == plot:
            preview = {"x": xf[keep], "raw": yf[keep], "clean": clean[keep], "used": None,
                       "baseline": base[keep], "baseline2": None,
                       "corrected": res[keep], "outliers": info["outliers"],
                       "widest": info.get("widest", 0), "window": info.get("window", 0)}
    return x[mask], out, preview
