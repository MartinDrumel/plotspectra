#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spectrum manipulations used by PlotSpectra: average, concatenate, cut and
straight-line replacement, plus the naming and header rules of the result files.

Pure numpy (no Qt). All frequencies are in MHz; every trace may carry several
intensity channels (e.g. X1, Y1, X2, Y2 of an AM/FM scan, or "I" for a simple
spectrum).
"""

import os
import re
from datetime import datetime

import numpy as np

# prefix of the header lines written by PlotSpectra (kept when a result is processed again)
HISTORY = "## [PlotSpectra]"

OVERLAP_MODES = {
    "average": "Average the overlap",
    "first": "Keep the lower-frequency portion",
    "second": "Keep the higher-frequency portion",
    "crossfade": "Smooth transition (cross-fade)",
}


class Trace:
    """Frequencies (MHz, sorted) and intensity channels of one file."""

    def __init__(self, name, x, channels, path=None):
        x = np.asarray(x, dtype=float)
        good = np.isfinite(x)
        order = np.argsort(x[good], kind="stable")
        self.name = name
        self.path = path
        self.x = x[good][order]
        self.ch = {k: np.asarray(v, dtype=float)[good][order] for k, v in channels.items()}

    @property
    def lo(self):
        return float(self.x[0])

    @property
    def hi(self):
        return float(self.x[-1])

    @property
    def step(self):
        d = np.diff(self.x)
        d = d[d > 0]
        return float(np.median(d)) if d.size else 0.0


def common_channels(traces):
    names = [n for n in traces[0].ch if all(n in t.ch for t in traces)]
    if not names:
        raise ValueError("These files have no intensity in common (different file types).")
    return names


# ---------------------------------------------------------------- average
def finest(traces):
    """Index of the trace with the smallest point spacing (the most points per
    unit of frequency): the others are interpolated onto its grid."""
    steps = [t.step if t.x.size > 1 and t.step > 0 else np.inf for t in traces]
    return int(np.argmin(steps))


def grid_problems(traces, tol=0.01):
    """Indices of the traces that are not on the frequency grid of the finest
    one (different spacing, irregular spacing, or points shifted by a fraction
    of a step)."""
    ref = traces[finest(traces)]
    step = ref.step
    if step <= 0:
        raise ValueError(f"{ref.name}: not enough points.")
    bad = []
    for i, t in enumerate(traces):
        if t.x.size < 2:
            bad.append(i)
            continue
        k = (t.x - ref.x[0]) / step
        if np.max(np.abs(k - np.rint(k))) > tol or abs(t.step - step) > tol * step:
            bad.append(i)
    return bad


def average(traces, weights, interpolate=False):
    """Weighted average of traces on the grid of the finest one (smallest step).

    At each frequency, only the traces covering it contribute, so traces may
    cover different ranges. Traces off the grid are interpolated onto it (within
    their own range) when `interpolate` is True, otherwise ValueError is raised.
    Returns (x, channels, names of the interpolated traces).
    """
    if len(traces) < 2:
        raise ValueError("Select at least two files.")
    w = np.asarray(weights, dtype=float)
    if np.any(w < 0) or not np.any(w > 0):
        raise ValueError("Weights must be positive.")
    names = common_channels(traces)
    ref = traces[finest(traces)]
    step, x0 = ref.step, ref.x[0]
    bad = set(grid_problems(traces))
    if bad and not interpolate:
        raise ValueError("Different frequency spacing: "
                         + ", ".join(traces[i].name for i in sorted(bad)))
    positions, values = [], []
    for i, t in enumerate(traces):
        if i in bad:
            k = np.arange(np.ceil((t.lo - x0) / step - 1e-6), np.floor((t.hi - x0) / step + 1e-6) + 1)
            xg = x0 + k * step
            vals = {n: np.interp(xg, t.x, t.ch[n]) for n in names}
        else:
            k = np.rint((t.x - x0) / step)
            vals = {n: t.ch[n] for n in names}
        positions.append(k.astype(int))
        values.append(vals)
    kmin = min(k.min() for k in positions)
    n = max(k.max() for k in positions) - kmin + 1
    wsum = np.zeros(n)
    acc = {name: np.zeros(n) for name in names}
    for k, vals, wi in zip(positions, values, w):
        j = k - kmin
        np.add.at(wsum, j, wi)
        for name in names:
            np.add.at(acc[name], j, wi * vals[name])
    keep = wsum > 0
    x = x0 + (kmin + np.arange(n))[keep] * step
    return x, {name: acc[name][keep] / wsum[keep] for name in names}, \
        [traces[i].name for i in sorted(bad)]


# ---------------------------------------------------------------- concatenate
def concatenate(traces, mode="average"):
    """Join spectral portions (sorted by start frequency).

    Overlaps: "average" (mean of both), "first" (keep the lower-frequency
    portion), "second" (keep the higher-frequency one) or "crossfade" (weight
    going linearly from one portion to the other). In the overlap the result
    uses the points of the lower portion, the other one is interpolated.
    Returns (x, channels, notes) where notes describe overlaps and gaps.
    """
    if len(traces) < 2:
        raise ValueError("Select at least two files.")
    if mode not in OVERLAP_MODES:
        raise ValueError(f"unknown overlap mode {mode}")
    names = common_channels(traces)
    ts = sorted(traces, key=lambda t: t.lo)
    x = ts[0].x.copy()
    ch = {n: ts[0].ch[n].copy() for n in names}
    notes = []
    for t in ts[1:]:
        lo, hi = max(x[0], t.lo), min(x[-1], t.hi)
        if lo > hi:                       # no overlap: append
            step = max(Trace("", x, {}).step, t.step)
            if t.lo - x[-1] > 1.5 * step:
                notes.append(f"gap {x[-1]:.6f} - {t.lo:.6f} MHz before {t.name}")
            else:
                notes.append(f"joined at {t.lo:.6f} MHz with {t.name}")
            x = np.concatenate([x, t.x])
            ch = {n: np.concatenate([ch[n], t.ch[n]]) for n in names}
            continue
        notes.append(f"overlap {lo:.6f} - {hi:.6f} MHz with {t.name}")
        in_cur = (x >= lo) & (x <= hi)
        in_new = (t.x >= lo) & (t.x <= hi)
        if mode == "first":
            xs = [x, t.x[~in_new]]
            ys = {n: [ch[n], t.ch[n][~in_new]] for n in names}
        elif mode == "second":
            xs = [x[~in_cur], t.x]
            ys = {n: [ch[n][~in_cur], t.ch[n]] for n in names}
        else:
            xo = x[in_cur]
            if mode == "average" or hi == lo:
                wn = np.full(xo.size, 0.5)
            else:                         # 0 at the start of the overlap, 1 at its end
                wn = (xo - lo) / (hi - lo)
            merged = {n: ch[n][in_cur] * (1 - wn) + np.interp(xo, t.x, t.ch[n]) * wn
                      for n in names}
            xs = [x[~in_cur], xo, t.x[~in_new]]
            ys = {n: [ch[n][~in_cur], merged[n], t.ch[n][~in_new]] for n in names}
        x = np.concatenate(xs)
        order = np.argsort(x, kind="stable")
        x = x[order]
        ch = {n: np.concatenate(ys[n])[order] for n in names}
    return x, ch, notes


# ---------------------------------------------------------------- single trace
def cut(trace, lo, hi, keep_inside=True):
    """Keep (or remove) the points between lo and hi (MHz)."""
    lo, hi = min(lo, hi), max(lo, hi)
    inside = (trace.x >= lo) & (trace.x <= hi)
    keep = inside if keep_inside else ~inside
    if not np.any(keep):
        raise ValueError(f"{trace.name}: no point left.")
    return trace.x[keep], {n: v[keep] for n, v in trace.ch.items()}


SMOOTH_METHODS = {"mean": "moving average",
                  "savgol": "Savitzky-Golay (2nd order: keeps the line heights better)"}


def smooth(trace, points, method="mean"):
    """Smooth every channel over `points` consecutive points (odd; the
    trace is in increasing frequency order). Moving average, or
    Savitzky-Golay of order 2 (needs scipy). The ends use the points
    available."""
    n = int(points)
    if n < 1:
        raise ValueError("The number of points must be at least 1.")
    n += 1 - n % 2                         # odd: centered on each point
    out = {}
    for name, y in trace.ch.items():
        y = np.asarray(y, dtype=float)
        if n == 1 or y.size < 3:
            out[name] = y.copy()
            continue
        m = min(n, y.size if y.size % 2 else y.size - 1)
        if method == "savgol" and m > 3:
            try:
                from scipy.signal import savgol_filter
            except ImportError:
                raise ValueError("Savitzky-Golay smoothing needs scipy "
                                 "(pip install scipy).") from None
            out[name] = savgol_filter(y, m, 2, mode="interp")
        else:
            k = np.ones(m)
            ok = np.isfinite(y)
            num = np.convolve(np.where(ok, y, 0.0), k, mode="same")
            den = np.convolve(ok.astype(float), k, mode="same")
            with np.errstate(invalid="ignore", divide="ignore"):
                out[name] = np.where(den > 0, num / den, np.nan)
    return trace.x.copy(), out


def resample(trace, points):
    """Fewer points: each group of `points` consecutive points (in increasing
    frequency order) becomes one point at the average of their frequencies and
    of their intensities (NaN ignored); the last group may be smaller."""
    n = int(points)
    if n < 1:
        raise ValueError("The number of points must be at least 1.")
    if n == 1:
        return trace.x.copy(), {k: v.copy() for k, v in trace.ch.items()}
    starts = np.arange(0, trace.x.size, n)
    counts = np.diff(np.append(starts, trace.x.size))
    x = np.add.reduceat(trace.x, starts) / counts
    out = {}
    for name, y in trace.ch.items():
        y = np.asarray(y, dtype=float)
        ok = np.isfinite(y)
        num = np.add.reduceat(np.where(ok, y, 0.0), starts)
        den = np.add.reduceat(ok.astype(float), starts)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = np.where(den > 0, num / den, np.nan)
    return x, out


def straight_line(trace, lo, hi):
    """Replace the points strictly between lo and hi (MHz) by a straight line
    joining the last point at or before lo and the first point at or after hi."""
    lo, hi = min(lo, hi), max(lo, hi)
    x = trace.x
    inside = (x > lo) & (x < hi)
    if not np.any(inside):
        raise ValueError(f"{trace.name}: no point in this window.")
    left = np.nonzero(x <= lo)[0]
    right = np.nonzero(x >= hi)[0]
    i0 = left[-1] if left.size else np.nonzero(inside)[0][0]
    i1 = right[0] if right.size else np.nonzero(inside)[0][-1]
    out = {}
    for n, y in trace.ch.items():
        y = y.copy()
        y[inside] = np.interp(x[inside], [x[i0], x[i1]], [y[i0], y[i1]])
        out[n] = y
    return x.copy(), out


# ---------------------------------------------------------------- names
def expand_numbers(text):
    """ "1,2-6" -> {1, 2, 3, 4, 5, 6}"""
    nums = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            nums.update(range(int(a), int(b) + 1))
        else:
            nums.add(int(part))
    return nums


def compress_numbers(nums):
    """{1, 2, 3, 5, 7, 8} -> "1-3,5,7-8" """
    nums = sorted(nums)
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        parts.append(str(nums[i]) if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ",".join(parts)


def file_numbers(path):
    """Scan numbers in a file name: "..._S_140280[40].txt" -> {40},
    "Average_180220[1,2-6].txt" -> {1, ..., 6}; empty set if none."""
    found = re.findall(r"\[([0-9,\-\s]+)\]", os.path.basename(path))
    return expand_numbers(found[-1]) if found else set()


def common_stem(paths):
    """What the file names have in common: (beginning, ending).

    The beginning is cut after the last "_" it contains ("..._S_141107[33]" and
    "..._S_141110[34]" -> "..._S"); the ending is kept from its first "_" when
    it has one ("..[1]_uV" and "..[47]_uV" -> "_uV"). One file: (its name, "").
    """
    stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    if len(stems) == 1:
        return stems[0], ""
    pre = os.path.commonprefix(stems)
    pre = pre[:pre.rfind("_")] if "_" in pre else ""
    suf = os.path.commonprefix([st[::-1] for st in stems])[::-1]
    suf = suf[suf.find("_"):] if "_" in suf else ""
    if len(pre) + len(suf) > min(len(st) for st in stems):
        suf = ""
    return pre.rstrip("_-"), suf


def result_name(action, lo, hi, paths, ext=".txt"):
    """<common beginning>_<range>[scan numbers]<common ending>_<action><ext>, e.g.
    20260205_NH2Cl-35-c_S_141107-141116[33-35]_average.txt. The range (in the
    unit of the result) is one number when it lies within one unit."""
    if len(paths) == 1:          # one file: <file name>_<action>, like _corr
        return f"{os.path.splitext(os.path.basename(paths[0]))[0]}_{action}{ext}"
    a, b = int(np.floor(min(lo, hi))), int(np.floor(max(lo, hi)))
    rng = str(a) if a == b else f"{a}-{b}"
    nums = set()
    for p in paths:
        nums |= file_numbers(p)
    middle = rng + (f"[{compress_numbers(nums)}]" if nums else "")
    pre, suf = common_stem(paths)
    return (f"{pre}_{middle}" if pre else middle) + f"{suf}_{action}{ext}"


# ---------------------------------------------------------------- headers / files
HEADER_SCAN_LINES = 2000     # stop looking for comments after this many data lines in a row


def header_lines(path):
    """Comment lines (# or !) of a file, split into (instrument header, PlotSpectra history).
    Comments are read until HEADER_SCAN_LINES data lines in a row: large files
    are not read entirely (their header is at the top)."""
    comments, run = [], 0
    with open(path, "r", encoding="iso8859-15") as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            if line.lstrip().startswith(("#", "!")):
                comments.append(line)
                run = 0
            elif line.strip():
                run += 1
                if run >= HEADER_SCAN_LINES:
                    break
    history = [ln for ln in comments if ln.startswith(HISTORY)]
    return [ln for ln in comments if not ln.startswith(HISTORY)], history


def history_block(paths):
    """History lines of the input files, indented, to append to a new header."""
    out = []
    for p in paths:
        _, hist = header_lines(p)
        if hist:
            out.append(f"{HISTORY}   history of {os.path.basename(p)}:")
            out += [f"{HISTORY}     {ln[len(HISTORY):].strip()}" for ln in hist]
    return out


def stamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _write_arrow(path, header, table):
    """Fast writer for large tables (pyarrow, multithreaded): same text as the
    other writers (shortest exact representation of each value)."""
    import pyarrow as pa
    import pyarrow.csv as pacsv
    data = pa.table({f"c{i}": table[:, i] for i in range(table.shape[1])})
    with open(path, "wb") as fh:
        if header:
            fh.write(("\n".join(header) + "\n").encode("iso8859-15", "replace"))
        pacsv.write_csv(data, fh, write_options=pacsv.WriteOptions(
            include_header=False, delimiter="\t", quoting_style="none"))


def write_table(path, header, x, channels, names):
    """Header lines then tab-separated columns: x, then the channels in `names` order.
    Large tables: pyarrow (about 1 s for 5 million rows) when installed, else
    pandas (about 8 s), else plain Python."""
    cols = [np.asarray(x, dtype=float)] + [np.asarray(channels[n], dtype=float) for n in names]
    table = np.column_stack(cols)
    if len(table) > 100_000:          # large files: fast writers when available
        try:
            _write_arrow(path, header, table)
            return
        except ImportError:
            pass
    with open(path, "w", encoding="iso8859-15", errors="replace") as fh:
        if header:
            fh.write("\n".join(header) + "\n")
        if len(table) > 100_000:
            try:
                import pandas as pd
                # shortest exact representation of each value (reads back identical)
                pd.DataFrame(table).to_csv(fh, sep="\t", header=False, index=False,
                                           lineterminator="\n")
                return
            except ImportError:
                pass
        fh.write("\n".join("\t".join(f"{v:.12g}" for v in row) for row in table) + "\n")


# ---------------------------------------------------------------- calculator
ZERO_MODES = {
    "ignore": "Ignore these points (remove them)",
    "one": "Divide by 1 at these points",
    "shift": "Shift the divisor so that all its values are > 0",
}
ARB = "arb. u."


class GridMismatch(ValueError):
    """The files of an expression do not have the same X points."""


def _shift_positive(y):
    """Shift so that every value is > 0 (minimum -> 1 % of the range, or 1)."""
    lo, hi = np.nanmin(y), np.nanmax(y)
    if lo > 0:
        return y, 0.0
    delta = 1e-2 * (hi - lo) if hi > lo else 1.0
    return y - lo + delta, delta - lo


def tokenize(expr):
    """ "F1 + 3 - F2/2" -> ['F1', '+', 3.0, '-', 'F2', '/', 2.0]"""
    expr = expr.replace("\u00d7", "*").replace("\u00f7", "/").replace("\u2212", "-")
    tokens, pos = [], 0
    pattern = re.compile(r"\s*(?:(F\d+)|((?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)|([-+*/()]))")
    while pos < len(expr):
        if expr[pos:].strip() == "":
            break
        m = pattern.match(expr, pos)
        if not m:
            raise ValueError(f"Unexpected \u201c{expr[pos:].strip()[0]}\u201d in the expression.")
        file, number, op = m.groups()
        tokens.append(file if file else float(number) if number else op)
        pos = m.end()
    return tokens


def expression_files(expr):
    """File keys used in an expression, in order of first use."""
    return list(dict.fromkeys(t for t in tokenize(expr) if isinstance(t, str) and t[0] == "F"))


def common_grid(series, interpolate=False, tol=1e-6):
    """X points for an expression. `series` = {key: (x, y)} (x sorted, MHz).
    Same X points everywhere -> those; otherwise GridMismatch, or (interpolate)
    the points of the file with the most points inside the range common to all
    the files (the files with fewer points are interpolated onto them).
    Returns (x, {key: y on x}, interpolated keys)."""
    keys = list(series)
    x0 = series[keys[0]][0]
    same = all(series[k][0].size == x0.size and np.allclose(series[k][0], x0, rtol=0, atol=tol)
               for k in keys[1:])
    if same:
        return x0, {k: series[k][1] for k in keys}, [], keys[0]
    if not interpolate:
        raise GridMismatch("The files do not have the same X points.")
    lo = max(series[k][0][0] for k in keys)
    hi = min(series[k][0][-1] for k in keys)
    if lo > hi:
        raise ValueError("These files have no X range in common.")
    inside = {k: series[k][0][(series[k][0] >= lo) & (series[k][0] <= hi)] for k in keys}
    ref = max(keys, key=lambda k: inside[k].size)            # the most points
    x = inside[ref]
    return x, {k: series[k][1][(series[k][0] >= lo) & (series[k][0] <= hi)] if k == ref
               else np.interp(x, *series[k]) for k in keys}, [k for k in keys if k != ref], ref


def evaluate(expr, series, units, zero="ignore", interpolate=False):
    """Evaluate an expression of files (F1, F2...) and numbers on the Y values.

    `series` = {key: (x, y)}, `units` = {key: y unit}. Returns (x, y, unit, notes).
    Division by an array containing zeros follows `zero` (see ZERO_MODES);
    points set aside by "ignore" are removed from the result.
    """
    tokens = tokenize(expr)
    keys = expression_files(expr)
    if not keys:
        raise ValueError("Use at least one file (F1, F2...) in the expression.")
    missing = [k for k in keys if k not in series]
    if missing:
        raise ValueError(f"Unknown file {missing[0]}.")
    x, ys, interpolated, ref = common_grid({k: series[k] for k in keys}, interpolate)
    notes = [f"interpolated onto the X points of {ref} (the most points): "
             f"{', '.join(interpolated)}"] if interpolated else []
    pos = [0]

    def peek():
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def take():
        t = peek()
        pos[0] += 1
        return t

    def combine(a, op, b):
        (va, ua), (vb, ub) = a, b
        arr_a, arr_b = np.ndim(va) > 0, np.ndim(vb) > 0
        if op in "+-":
            unit = ua if not arr_b else ub if not arr_a else (ua if ua == ub else ARB)
            return (va + vb if op == "+" else va - vb), unit
        unit = ARB if arr_a and arr_b else (ua if arr_a else ub)
        if op == "*":
            return va * vb, unit
        if not arr_b:
            if vb == 0:
                raise ValueError("Division by zero.")
            return va / vb, unit
        zeros = vb == 0
        if np.any(vb > 0) and np.any(vb < 0):
            notes.append("the divisor changes sign: the result has spikes near its zeros")
        if np.any(zeros):
            notes.append(f"division by zero at {np.count_nonzero(zeros)} points: "
                         f"{ZERO_MODES[zero].lower()}")
            if zero == "one":
                vb = np.where(zeros, 1.0, vb)
            elif zero == "shift":
                vb, d = _shift_positive(vb)
                notes.append(f"divisor shifted by {d:.6g}")
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.divide(va, vb)
        if zero == "ignore" and np.any(zeros):
            out = np.where(zeros, np.nan, out)
        return out, unit

    def factor():
        t = take()
        if t in ("+", "-"):
            v, u = factor()
            return (-v if t == "-" else v), u
        if isinstance(t, float):
            return t, None
        if isinstance(t, str) and t[0] == "F":
            return ys[t], units.get(t)
        if t == "(":
            v = expr_()
            if take() != ")":
                raise ValueError("Missing \u201c)\u201d.")
            return v
        raise ValueError("Incomplete expression." if t is None else f"Unexpected \u201c{t}\u201d.")

    def term():
        v = factor()
        while peek() in ("*", "/"):
            op = take()
            v = combine(v, op, factor())
        return v

    def expr_():
        v = term()
        while peek() in ("+", "-"):
            op = take()
            v = combine(v, op, term())
        return v

    y, unit = expr_()
    if peek() is not None:
        raise ValueError(f"Unexpected \u201c{peek()}\u201d.")
    y = np.broadcast_to(np.asarray(y, dtype=float), x.shape)
    keep = np.isfinite(y)
    if not np.any(keep):
        raise ValueError("No valid point in the result.")
    return x[keep], y[keep].copy(), unit, notes
