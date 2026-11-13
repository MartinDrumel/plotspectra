#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Frequency calibration of PlotSpectra (no GUI).

- Function calibration: X' = f(X), f a constant shift or an expression of x.
- Reference calibration, ported from FT-IR/Calibration (calibration.py,
  functions_calibration.py) and FT-IR/PeakFinder/peakfind_FTIR_gpt.py:
  peaks of the spectrum (rolling median baseline, one-sided noise, SNR
  threshold; centres refined by a 3-point parabola), matched to reference
  lines within a relative tolerance, then (Exp - Ref) = slope * Exp + intercept
  is fitted (optionally through 0), the matches with |residual| > k sigma are
  removed and the fit is redone. Calibrated frequency:
      f_cal = f (1 - slope) - intercept.
Wavenumbers in cm-1 for the references.
"""

import os
import re

import numpy as np


# ---------------------------------------------------------------- function
def _tokens(expr, names=None):
    expr = (expr.replace("−", "-").replace("×", "*").replace("÷", "/")
            .replace("^", "**"))
    pat = re.compile(r"\s*(?:(\*\*)|((?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)|([a-zA-Z_]\w*)|([-+*/()]))")
    out, pos = [], 0
    while pos < len(expr):
        if not expr[pos:].strip():
            break
        m = pat.match(expr, pos)
        if not m:
            raise ValueError(f"Unexpected “{expr[pos:].strip()[0]}”.")
        power, num, name, op = m.groups()
        if name is not None and names is not None:      # named variables
            key = name.lower()
            if key not in names:
                raise ValueError(f"Unknown name “{name}” (use {', '.join(sorted(names))}).")
            out.append(("var", key))
            pos = m.end()
            continue
        if name is not None and name.lower() not in ("x", "f", "nu"):
            raise ValueError(f"Unknown name “{name}” (use x for the frequency).")
        out.append("**" if power else float(num) if num else "x" if name else op)
        pos = m.end()
    return out


def eval_function(expr, x, variables=None):
    """Evaluate an expression of the frequency x (x, f or nu), with numbers,
    + - * / ** (or ^) and parentheses, e.g. "x*(1-2.3e-7) - 0.0001".
    With `variables` ({name: array}), the names are those variables instead
    (case-insensitive) and x gives the shape of the result."""
    names = {k.lower(): np.asarray(v, dtype=float) for k, v in variables.items()} \
        if variables is not None else None
    toks = _tokens(expr, names)
    if not toks:
        raise ValueError("Empty expression.")
    pos = [0]
    x = np.asarray(x, dtype=float)

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        t = peek()
        pos[0] += 1
        return t

    def atom():
        t = take()
        if t in ("+", "-"):
            v = power()
            return -v if t == "-" else v
        if isinstance(t, float):
            return t
        if t == "x":
            return x
        if isinstance(t, tuple):
            return names[t[1]]
        if t == "(":
            v = expr_()
            if take() != ")":
                raise ValueError("Missing “)”.")
            return v
        raise ValueError("Incomplete expression." if t is None else f"Unexpected “{t}”.")

    def power():
        v = atom()
        if peek() == "**":
            take()
            v = v ** power()
        return v

    def term():
        v = power()
        while peek() in ("*", "/"):
            v = v * power() if take() == "*" else v / power()
        return v

    def expr_():
        v = term()
        while peek() in ("+", "-"):
            v = v + term() if take() == "+" else v - term()
        return v

    v = expr_()
    if peek() is not None:
        raise ValueError(f"Unexpected “{peek()}”.")
    return np.broadcast_to(np.asarray(v, dtype=float), x.shape).copy()


# ---------------------------------------------------------------- references
ISOTOPES = re.compile(r"^\d+[A-Z][a-z]?$")            # 13C, 15N, 18O ...
RANGE = re.compile(r"^(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?(wn)?$", re.IGNORECASE)
KNOWN = {"FIR": (10.0, 700.0), "MIR": (400.0, 4000.0)}


def parse_reference_name(path):
    """Molecule, range and source from a reference file name, e.g.
    CO2_13C_HITRAN_500-800wn.par -> molecule "CO2 (13C)", range 500-800,
    source "HITRAN"; h2o_Horneman_FIR.txt -> "H2O", FIR, "Horneman"."""
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("_")
    molecule, iso, source, lo, hi, rng_text = parts[0].upper(), [], [], None, None, ""
    for p in parts[1:]:
        m = RANGE.match(p)
        if ISOTOPES.match(p):
            iso.append(p)
        elif m and (m.group(2) or m.group(3) or len(p) >= 2) and not source_like(p):
            a = float(m.group(1))
            b = float(m.group(2)) if m.group(2) else a
            lo, hi, rng_text = a, b, p.lower().replace("wn", "") + " cm-1"
        elif p.upper() in KNOWN:
            lo, hi = KNOWN[p.upper()]
            rng_text = p.upper()
        else:
            source.append(p)
    if lo is not None and lo == hi:     # a single number: around that wavenumber
        lo, hi = lo * 0.9, hi * 1.1
        rng_text = "~" + rng_text
    name = molecule + (f" ({', '.join(iso)})" if iso else "")
    return {"path": path, "file": os.path.basename(path), "molecule": name,
            "source": " ".join(source) or "-", "range": rng_text or "?",
            "lo": lo, "hi": hi, "hitran": path.lower().endswith(".par")}


def source_like(token):
    """Tokens like 020-000 or 100-000 (vibrational bands, upper level first)
    are part of the source; 620-700 is a range."""
    m = re.match(r"^(\d{3})-(\d{3})$", token)
    return bool(m) and int(m.group(1)) >= int(m.group(2))


def list_references(folder):
    refs = []
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            if os.path.isfile(path) and name.lower().endswith((".txt", ".par")) \
                    and "readme" not in name.lower():
                refs.append(parse_reference_name(path))
    return refs


FIRST_MOLECULES = ("H2O", "CO2")     # always proposed first, in this order
# HITRAN lines kept: above this percentage of the strongest line of the
# reference within the spectrum range. Water lines are strong: the useful ones
# (not saturated in the spectra) are much weaker than the strongest.
DEFAULT_CUTOFF_PERCENT = 1.0
CUTOFF_PERCENT = {"H2O": 0.01}


def default_cutoff(molecule):
    return CUTOFF_PERCENT.get(molecule, DEFAULT_CUTOFF_PERCENT)


def molecule_order(molecule, covers=True):
    """Sort key: H2O, CO2, then the molecules covering the spectrum, by name."""
    if molecule in FIRST_MOLECULES:
        return (FIRST_MOLECULES.index(molecule), False, molecule)
    return (len(FIRST_MOLECULES), not covers, molecule)


def source_key(source):
    """Source without band labels and tags: "Toth1993 020-000" -> "Toth1993",
    "HITRAN allIso" -> "HITRAN"."""
    words = [w for w in source.split() if not source_like(w) and w.lower() != "alliso"]
    return " ".join(words) or "-"


def merge_intervals(intervals):
    out = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [tuple(i) for i in out]


def _fmt(v):
    return f"{v:g}"


def group_references(refs):
    """Files of the same molecule and source merged into one reference:
    [{"molecule", "source", "files": [ref dicts], "intervals": [(lo, hi)],
      "unknown": True if a file has no range, "range": text}, ...]."""
    groups = {}
    for r in refs:
        groups.setdefault((r["molecule"], source_key(r["source"])), []).append(r)
    out = []
    for (mol, src), files in groups.items():
        known = [(r["lo"], r["hi"]) for r in files if r["lo"] is not None]
        intervals = merge_intervals(known)
        unknown = len(known) < len(files)
        r = files[0]
        if len(files) == 1 and r["lo"] is not None and not r["range"][:1].isdigit():
            # FIR, MIR, ~1500 cm-1: the name and the range it stands for
            text = f"{r['range'].replace(' cm-1', '')} ({_fmt(r['lo'])}\u2013{_fmt(r['hi'])} cm-1)"
        else:
            text = ", ".join(f"{_fmt(a)}\u2013{_fmt(b)}" for a, b in intervals)
            text = (text + " cm-1" if text else "") + (", ?" if unknown else "")
        out.append({"molecule": mol, "source": src, "files": files, "intervals": intervals,
                    "unknown": unknown, "range": text or "?"})
    return out


def read_reference(path, cutoff=1e-22, lo=None, hi=None):
    """Reference wavenumbers (and intensities). HITRAN .par: fixed width
    (wavenumber 3:15, intensity 15:25), lines with intensity > cutoff;
    text files: first number of each line, intensity 1."""
    with open(path, "rb") as fh:
        lines = [ln for ln in fh.read().splitlines() if ln.strip()]
    if path.lower().endswith(".par"):
        try:
            freq = np.array([ln[3:15] for ln in lines], dtype=float)
            inten = np.array([ln[15:25] for ln in lines], dtype=float)
        except ValueError:
            fields = [ln.split() for ln in lines]
            freq = np.array([f[1] for f in fields], dtype=float)
            inten = np.array([f[2] for f in fields], dtype=float)
        keep = inten > cutoff
        freq, inten = freq[keep], inten[keep]
    else:
        vals = []
        for ln in lines:
            try:
                vals.append(float(re.split(rb"[\s,;]+", ln.strip())[0]))
            except (ValueError, IndexError):
                continue
        freq = np.array(vals)
        inten = np.ones_like(freq)
    if lo is not None and hi is not None:
        keep = (freq >= lo) & (freq <= hi)
        freq, inten = freq[keep], inten[keep]
    order = np.argsort(freq)
    return freq[order], inten[order]


# ---------------------------------------------------------------- peak finder
def find_peaks(x, y, snr=3.0, xmin=None, xmax=None, side="auto", window=1001,
               target_points=200_000, refine=True, prominence=True):
    """Peaks of a spectrum (from peakfind_FTIR_gpt.find_peaks): local maxima
    whose significance (y - baseline) / sigma >= snr, baseline = rolling
    median, sigma from a one-sided percentile (computed on a down-sampled
    copy for speed). prominence: a peak must also stand out from its own
    surroundings (scipy prominence, within the window) by snr x the
    point-to-point noise: the noise wiggles of a broad dip or of the shoulder
    of a line, below the rolling baseline, are not peaks. refine: parabolic
    interpolation of the centre and height through the maximum and its two
    neighbours (sub-sample accuracy). Returns (px, py, z, side)."""
    from scipy import ndimage as ndi
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = y.size
    if n < 7:
        return np.array([]), np.array([]), np.array([]), side
    if side not in ("high", "low"):
        med, q95, q05 = np.median(y), np.percentile(y, 95), np.percentile(y, 5)
        side = "high" if (q95 - med) >= (med - q05) else "low"
    stride = int(np.ceil(n / target_points)) if n > target_points else 1
    idx_ds = np.arange(0, n, stride)
    y_ds = y[idx_ds]
    w = max(11, int(window) | 1)
    w_ds = max(3, w // stride) | 1
    base_ds = ndi.percentile_filter(y_ds, 50, size=w_ds, mode="nearest")
    inv = 0.8416212335729143
    if side == "high":
        sig_ds = (base_ds - ndi.percentile_filter(y_ds, 20, size=w_ds, mode="nearest")) / inv
    else:
        sig_ds = (ndi.percentile_filter(y_ds, 80, size=w_ds, mode="nearest") - base_ds) / inv
    good = sig_ds > 0
    fill = np.median(sig_ds[good]) if np.any(good) else 1e-12
    sig_ds = np.where(good, sig_ds, fill)
    i_full = np.arange(n, dtype=float)
    baseline = np.interp(i_full, idx_ds, base_ds)
    sigma = np.interp(i_full, idx_ds, sig_ds)
    sign = 1.0 if side == "high" else -1.0
    z = sign * (y - baseline) / sigma
    ys = sign * y
    is_max = np.zeros(n, dtype=bool)
    is_max[1:-1] = (ys[1:-1] >= ys[:-2]) & (ys[1:-1] >= ys[2:])
    keep = is_max & (z >= snr)
    if xmin is not None:
        keep &= x > xmin
    if xmax is not None:
        keep &= x < xmax
    i = np.flatnonzero(keep)
    if prominence and i.size:
        from scipy.signal import peak_prominences
        dy = np.diff(y[np.isfinite(y)])
        noise = 1.4826 * float(np.median(np.abs(dy))) / np.sqrt(2) if dy.size else 0.0
        if noise > 0:
            i = i[(i > 0) & (i < n - 1)]
            prom = peak_prominences(np.nan_to_num(ys, nan=np.nanmin(ys)), i, wlen=w)[0]
            i = i[prom >= snr * noise]
    px, py = x[i].copy(), y[i].copy()
    if refine and i.size:
        y0, y1, y2 = ys[i - 1], ys[i], ys[i + 1]
        den = y0 - 2 * y1 + y2
        d = np.where(den != 0, 0.5 * (y0 - y2) / np.where(den != 0, den, 1), 0.0)
        d = np.clip(d, -0.5, 0.5)                     # offset in points
        dx = np.where(d >= 0, x[np.minimum(i + 1, n - 1)] - x[i], x[i] - x[i - 1])
        px = x[i] + d * dx
        py = sign * (y1 - 0.25 * (y0 - y2) * d)
    return px, py, z[i], side


# ---------------------------------------------------------------- fit
def select_peaks(px, py, low, high, xmin=None, xmax=None):
    """Peaks used for the calibration: low < intensity < high (and in range)."""
    keep = (py > low) & (py < high)
    if xmin is not None:
        keep &= px > xmin
    if xmax is not None:
        keep &= px < xmax
    return px[keep], py[keep]


def find_matches(ref, peaks, tolerance):
    """(peak, ref) pairs with 0 < |peak - ref| < tolerance * peak (all pairs,
    as in functions_calibration.find_matches, but vectorised)."""
    ref = np.sort(np.asarray(ref, dtype=float))
    mp, mr = [], []
    for p in np.asarray(peaks, dtype=float):
        w = tolerance * p
        a, b = np.searchsorted(ref, [p - w, p + w])
        for r in ref[a:b]:
            if 0 < abs(p - r) < w:
                mp.append(p)
                mr.append(r)
    return np.array(mp), np.array(mr)


# corrections: (Exp - Ref) = slope * Exp + intercept, f_cal = f (1 - slope) - intercept
CORRECTIONS = {"linear": "linear: offset and scale",
               "scale": "scale only (intercept = 0)",
               "offset": "constant offset (slope = 0)"}


def fit_line(mp, mr, intercept_zero, model=None):
    """(Exp - Ref) = slope * Exp + intercept (calibration.fit_line). model:
    "linear", "scale" (intercept 0, multiplicative correction) or "offset"
    (slope 0: every frequency shifted by the same amount, the mean difference);
    None: "scale" if intercept_zero, else "linear"."""
    model = model or ("scale" if intercept_zero else "linear")
    mp = np.asarray(mp, dtype=float)
    mr = np.asarray(mr, dtype=float)
    diff = mp - mr
    if model == "offset":
        slope, intercept = 0.0, float(np.mean(diff))
    elif model == "scale":
        slope = float(np.linalg.lstsq(mp[:, None], diff, rcond=None)[0][0])
        intercept = 0.0
    else:
        slope, intercept = (float(v) for v in np.polyfit(mp, diff, 1))
    fcal = calib_freq(mp, slope, intercept)
    return {"slope": slope, "intercept": intercept, "mp": mp, "mr": mr, "diff": diff,
            "line": slope * mp + intercept, "resid": fcal - mr}


def _sigma(r):
    return float(np.std(r, ddof=1)) if r.size > 1 else float(np.std(r))


def _one_per_peak(mp, score, keep):
    """Among the kept pairs, one per experimental peak: the smallest score."""
    out = keep.copy()
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return out
    order = idx[np.lexsort((score[idx], mp[idx]))]       # by peak, then by score
    first = np.ones(order.size, dtype=bool)
    first[1:] = mp[order][1:] != mp[order][:-1]
    out[order[~first]] = False
    return out


def calibrate(mp, mr, intercept_zero=False, outlier_k=1.5, model=None, max_iter=30):
    """Fit with a robust rejection of the wrong matches. Every pair within the
    tolerance is used at first (the calibration may be far off); then, until
    the kept pairs no longer change:
      - residuals r = calibrated exp - ref of all the pairs with the current fit;
      - centre = median and spread = 1.4826 x MAD of the residuals of the kept
        pairs (hardly moved by the wrong matches, unlike the standard deviation);
      - pairs with |r - centre| > k x spread are rejected; a peak matched to
        several lines keeps the pair closest to the centre;
      - fit again with the kept pairs.
    A pair rejected early can come back when the fit improves. model: see fit_line."""
    model = model or ("scale" if intercept_zero else "linear")
    need = 2 if model == "linear" else 1
    mp, mr = np.asarray(mp, dtype=float), np.asarray(mr, dtype=float)
    if len(mp) < need:
        raise ValueError("Not enough matches between the peaks and the references.")
    p1 = fit_line(mp, mr, intercept_zero, model)          # all the pairs
    s1 = _sigma(p1["resid"])
    keep = np.ones(mp.size, dtype=bool)
    cur = p1
    for _ in range(max_iter):
        r = calib_freq(mp, cur["slope"], cur["intercept"]) - mr
        centre = float(np.median(r[keep]))
        spread = 1.4826 * float(np.median(np.abs(r[keep] - centre)))
        if spread <= 0:
            spread = _sigma(r[keep]) or 1e-300
        new = np.abs(r - centre) <= outlier_k * spread
        new = _one_per_peak(mp, np.abs(r - centre), new)
        if new.sum() < need:
            break
        if np.array_equal(new, keep):
            break
        keep = new
        cur = fit_line(mp[keep], mr[keep], intercept_zero, model)
    p2 = fit_line(mp[keep], mr[keep], intercept_zero, model)
    every = {"mp": mp, "mr": mr, "diff": mp - mr,      # all the pairs, with the final fit
             "resid": calib_freq(mp, p2["slope"], p2["intercept"]) - mr}
    return {"pass1": every, "first": p1, "sigma1": s1, "final": p2,
            "sigma": _sigma(p2["resid"]), "slope": p2["slope"],
            "intercept": p2["intercept"], "kept": keep, "rejected": int((~keep).sum()),
            "model": model}


def calib_freq(freq, slope, intercept):
    return np.asarray(freq, dtype=float) * (1 - slope) - intercept
