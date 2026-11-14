#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automatic line search for the line profile fit of PlotSpectra (no GUI).

find_lines() returns the lines of a trace as clicks of the Fit tab
(position, height): the extrema on the side where the lines point whose
prominence (how far they stand out from the troughs around them) exceeds
SNR x the point-to-point noise. Unlike a rolling baseline, the prominence
does not depend on the baseline: raw scans with a large drift work as well.
For first derivative traces each line gives a maximum and a minimum, paired,
the line being between them. groups() gathers the lines close enough to be fitted
together (blends, doublets).
"""

import numpy as np

from scipy.signal import find_peaks as _sp_find_peaks

import lineshapes as LS


def _noise(y):
    """Noise of the trace from differences of points 1, 2, 4 and 8 apart
    (robust MAD; the largest: a lock-in time constant correlates the noise
    of neighbouring points, which the plain point-to-point difference
    underestimates)."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    out = 0.0
    for lag in (1, 2, 4, 8):
        if y.size > lag + 10:
            d = y[lag:] - y[:-lag]
            out = max(out, 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2))
    return out


def line_side(y, derivative=0):
    """"high" when the lines point up, "low" when they point down (from the data:
    the side where the trace goes further from its median)."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if y.size < 3:
        return "high"
    med = float(np.median(y))
    return "high" if np.percentile(y, 99.5) - med >= med - np.percentile(y, 0.5) else "low"


def saturated(x, y, i, side, noise, width_pts=3):
    """The bottom (top) of the line at index i is flat: more than `width_pts`
    points on each side within 3 x noise of its extreme (a saturated line)."""
    n = len(y)
    lo, hi = max(0, i - 4 * width_pts), min(n, i + 4 * width_pts + 1)
    seg = y[lo:hi]
    ext = seg.min() if side == "low" else seg.max()
    flat = np.abs(seg - ext) <= 3 * noise
    return int(flat.sum()) > 2 * width_pts + 1


def _extrema(x, y, side, snr, noise, wlen):
    """Positions (parabolic refinement) and heights of the extrema on `side`
    with a prominence >= snr x noise."""
    ys = y if side == "high" else -y
    i, props = _sp_find_peaks(ys, prominence=snr * noise, wlen=wlen)
    i = i[(i > 0) & (i < len(y) - 1)]
    if not i.size:
        return np.array([]), np.array([])
    y0, y1, y2 = ys[i - 1], ys[i], ys[i + 1]
    den = y0 - 2 * y1 + y2
    d = np.clip(np.where(den != 0, 0.5 * (y0 - y2) / np.where(den != 0, den, 1), 0.0),
                -0.5, 0.5)
    dx = np.where(d >= 0, x[i + 1] - x[i], x[i] - x[i - 1])
    return x[i] + d * dx, y[i]


def find_lines(x, y, derivative=0, snr=10.0, side="auto", window=None,
               skip_saturated=False, max_lines=1000):
    """Lines of the trace (x increasing): [(position, height)] as clicks, and
    the number of saturated lines left out. side: "auto", "high" (lines up)
    or "low" (down); first derivatives: "high" = up then down along x.
    window: points around each extremum where its prominence is measured
    (default: a quarter of the trace, 51 to 1001 points). The strongest lines
    first when there are more than max_lines."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 7:
        return [], 0
    if side == "auto":
        side = line_side(y, derivative) if derivative != 1 else "high"
    noise = _noise(y) or 1e-300
    wlen = int(window or max(51, min(1001, x.size // 4))) | 1
    if derivative == 1:
        # the two lobes of each line: a maximum and a minimum, close together,
        # in the order of the trace (up then down: positive amplitude)
        hx, hy = _extrema(x, y, "high", snr, noise, wlen)
        lx, ly = _extrema(x, y, "low", snr, noise, wlen)
        first, second = (hx, lx) if side == "high" else (lx, hx)
        step = float(np.median(np.diff(x)))
        out, used = [], set()
        for a in first:
            j = int(np.searchsorted(second, a))
            if j >= len(second) or j in used:
                continue
            b = second[j]
            k = int(np.searchsorted(first, a, side="right"))
            if k < len(first) and first[k] < b:          # another lobe first: not a pair
                continue
            if b - a > 200 * step:
                continue
            used.add(j)
            c = 0.5 * (a + b)
            out.append((float(c), float(np.interp(c, x, y)), abs(float(np.interp(a, x, y)
                                                                    - np.interp(b, x, y)))))
        out.sort(key=lambda t: -t[2])
        return sorted([(c, h) for c, h, _s in out[:max_lines]]), 0
    px, py = _extrema(x, y, side, snr, noise, wlen)
    out, n_sat = [], 0
    for p, h in zip(px, py):
        if skip_saturated:
            i = int(np.clip(np.searchsorted(x, p), 0, len(x) - 1))
            if saturated(x, y, i, side, noise):
                n_sat += 1
                continue
        out.append((float(p), float(h)))
    if len(out) > max_lines:                 # the most intense ones
        med = float(np.median(y))
        out = sorted(out, key=lambda t: -abs(t[1] - med))[:max_lines]
    return sorted(out), n_sat


def groups(lines, width, extra=0.0):
    """Lines (sorted positions) closer than 3 x width (+ extra, e.g. the FM
    deviation) are fitted together: [[indices], ...]."""
    if not lines:
        return []
    pos = [p for p, _h in lines]
    order = np.argsort(pos)
    out, cur = [], [int(order[0])]
    for a, b in zip(order[:-1], order[1:]):
        if pos[b] - pos[a] < 3 * width + 2 * extra:
            cur.append(int(b))
        else:
            out.append(cur)
            cur = [int(b)]
    out.append(cur)
    return out


def start_width(x, y, lines, width=None):
    """Starting FWHM of the lines: `width`, else the median estimate of the
    30 strongest lines (weak ones give noise widths), else 5 points."""
    step = float(np.median(np.diff(x))) if len(x) > 1 else 1.0
    if width or not lines:
        return width or 5 * step
    med = float(np.median(y))
    strong = sorted(lines, key=lambda t: -abs(t[1] - med))[:30]
    return float(np.median([LS.estimate_width(x, y, p) for p, _h in strong])) or 5 * step


SIGNAL_RATIO = 2.0       # fitted depth vs measured depth: beyond this factor, not a line
MIN_FIT_SNR = 3.0        # fitted depth / noise of a line kept
MAX_WIDTH_RATIO = 4.0    # FWHM / median FWHM of the lines kept


def _fwhm(widths):
    """FWHM of a profile from its widths (Voigt: Olivero's approximation)."""
    w = [abs(float(v)) for v in widths]
    if len(w) == 2:
        g, lo = w
        return 0.5346 * lo + np.sqrt(0.2166 * lo ** 2 + g ** 2)
    return w[0] if w else 0.0


def check_lines(x, y, r, noise, min_snr=MIN_FIT_SNR, ref_width=None, depth=True):
    """Model indices of the fitted lines that are not real lines, with the
    reason: {i: reason}. A line is rejected when
    - its fitted depth at the center (fit - baseline) and the depth measured
      in the data around it (+/- half a FWHM, at least 1.5 points) differ by
      more than SIGNAL_RATIO or have opposite signs (a narrow line put between
      two points, a line where the data are flat);
    - its depth is below min_snr x noise;
    - it is narrower than one point, or broader than MAX_WIDTH_RATIO x
      ref_width (when given);
    - its center or amplitude is not determined (uncertainty above the FWHM,
      above half the amplitude).
    First derivatives (zero at the center), or depth=False (a fit whose single
    baseline does not follow the data, e.g. a whole raw scan): only the width
    and errors tests."""
    model, p, err = r["model"], r["params"], r["errors"]
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    step = float(np.median(np.diff(x))) if x.size > 1 else 1.0
    out = {}
    for i in range(model.n):
        x0, amp, widths, _d, _ratio = model.peak_params(p, i)
        w = _fwhm(widths)
        ec = err[model.names.index((i, "Center"))]
        ea = err[model.names.index((i, "Amplitude"))]
        if not np.isfinite(w) or w < step:
            out[i] = "narrower than one point"
        elif ref_width and w > MAX_WIDTH_RATIO * ref_width:
            out[i] = "too broad"
        elif not (np.isfinite(ec) and ec < w):
            out[i] = "center not determined"
        elif not (np.isfinite(ea) and ea < 0.5 * abs(amp)):
            out[i] = "amplitude not determined"
        elif depth and model.derivative != 1:
            base = float(model.baseline_curve(np.array([x0]), p, r["xref"])[0])
            fit = float(LS.curve(r, np.array([x0]))[0]) - base
            m = np.abs(x - x0) <= max(0.5 * w, 1.5 * step)
            if not np.any(m):
                out[i] = "no data at the line"
                continue
            seg = y[m] - base
            meas = float(seg.max() if fit >= 0 else seg.min())
            if abs(fit) < min_snr * noise:
                out[i] = "weaker than the noise"
            elif meas * fit <= 0 or not (1 / SIGNAL_RATIO <= fit / meas <= SIGNAL_RATIO):
                out[i] = "fitted depth unlike the data"
    return out


def _fit_one(x, y, cl, args, reach):
    a, b = cl[0][0] - reach, cl[-1][0] + reach
    m = (x >= a) & (x <= b)
    return LS.fit(x[m], y[m], [c[0] for c in cl], **dict(args, levels=[c[1] for c in cl])), m


def fit_groups(x, y, lines, args, width, fm=0.0, min_snr=MIN_FIT_SNR):
    """Fit the lines [(position, height)] group by group (groups()), each over
    the points around it (+/- 6 FWHM). args: LS.fit keyword arguments (levels
    from the heights). Lines that are not real (check_lines) are left out and
    their group fitted again without them. Returns ({line: {parameter:
    value}}, {shared parameter: median value}, number of lines not fitted,
    {line: (center, error)}, rms of the residuals over all the fitted points,
    {line: reason} of the lines rejected)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    step = float(np.median(np.diff(x))) if x.size > 1 else 1.0
    reach = 6 * width + 2 * fm + 10 * step
    noise = _noise(y)
    fitted, shared, centers, rejected, failed = {}, {}, {}, {}, 0
    sq, npts = 0.0, 0
    for g in groups(lines, width, fm):
        cl = sorted((lines[i] for i in g), key=lambda t: t[0])
        r = None
        while cl:                          # again without the lines rejected
            try:
                r, m = _fit_one(x, y, cl, args, reach)
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                failed += len(cl)
                r = None
                break
            bad = check_lines(x[m], y[m], r, noise, min_snr, ref_width=width)
            if not bad:
                break
            for i in sorted(bad):
                rejected[cl[i]] = bad[i]
            cl = [c for i, c in enumerate(cl) if i not in bad]
            r = None
        if r is None:
            continue
        model = r["model"]
        for (who, name), v in r["values"].items():
            if isinstance(who, int) and who < len(cl):
                fitted.setdefault(cl[who], {})[name] = v
            else:
                shared.setdefault((who, name), []).append(v)
        for i, c in enumerate(cl):
            j = model.names.index((i, "Center"))
            centers[c] = (float(r["params"][j]), float(r["errors"][j]))
        res = y[m] - LS.curve(r, x[m])
        sq += float(np.sum(res ** 2))
        npts += int(m.sum())
    rms = float(np.sqrt(sq / npts)) if npts else float("nan")
    return (fitted, {k: float(np.median(v)) for k, v in shared.items()}, failed, centers,
            rms, rejected)
