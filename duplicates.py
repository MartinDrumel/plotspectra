#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Logic of the "Clean duplicates" tool of PlotSpectra (no GUI).

Ported from SelectBestScans/cleanDuplicatesGUI.py so that PlotSpectra stays an
independent program. Spectra are identified by a key and stored as
data[key] = (x, channels): x in MHz (sorted), channels = {name: intensity}.

- Regions: spectra whose frequency ranges overlap (union of overlaps).
- One spectrum ticked: kept whole. Two or more: averaged on the frequency
  points they all share (exact points, atol 1e-7 MHz).
- Extra points: for any spectrum of the region, the points OUTSIDE the
  interval of the selection (min-max of the single ticked file, or of the
  shared points) can be kept. Overlapping extras are resolved band by band
  (a band = maximal range covered by >= 2 files) through a callback.
- Anything more complex than keeping one untouched file gives one combined
  trace (coinciding points of different pieces averaged).
"""

import numpy as np

ATOL = 1e-7     # MHz, tolerance for "the same frequency point"


def freq_range(x):
    return float(np.min(x)), float(np.max(x))


def overlaps(a, b):
    return max(a[0], b[0]) <= min(a[1], b[1])


def find_groups(keys, ranges):
    """Groups of keys whose ranges overlap (directly or through others), each
    group sorted in the order of `keys`."""
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if overlaps(ranges[a], ranges[b]):
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra
    groups = {}
    for k in keys:
        groups.setdefault(find(k), []).append(k)
    return list(groups.values())


def common_points(xs):
    """Frequency points present in every array of `xs` (ascending)."""
    if len(xs) == 1:
        return xs[0]
    base = min(xs, key=len)
    others = [x for x in xs if x is not base]
    keep = []
    for v in base:
        ok = True
        for arr in others:
            i = np.searchsorted(arr, v)
            if not ((i < len(arr) and abs(arr[i] - v) <= ATOL)
                    or (i > 0 and abs(arr[i - 1] - v) <= ATOL)):
                ok = False
                break
        if ok:
            keep.append(v)
    return np.array(keep)


def values_at(x, y, points):
    """y at the given points of x (points known to be in x, within ATOL)."""
    i = np.clip(np.searchsorted(x, points - ATOL), 0, len(x) - 1)
    return y[i]


def trim(x, ch, n_first, n_last):
    """Remove n_first first and n_last last points; ValueError if nothing left."""
    n = len(x)
    nf, nl = max(0, n_first), max(0, n_last)
    nf = min(nf, n)
    nl = min(nl, n - nf)
    if n - nf - nl <= 0:
        raise ValueError("Cannot remove all the points of the file.")
    return x[nf:n - nl], {k: v[nf:n - nl] for k, v in ch.items()}


def split_runs(x, ch):
    """Split points into contiguous runs (a gap > 1.5 median steps breaks a run)."""
    if len(x) == 0:
        return []
    if len(x) == 1:
        return [(x, ch)]
    steps = np.diff(x)
    breaks = np.where(steps > np.median(steps) * 1.5)[0] + 1
    xs = np.split(x, breaks)
    chs = {k: np.split(v, breaks) for k, v in ch.items()}
    return [(xs[i], {k: chs[k][i] for k in ch}) for i in range(len(xs))]


def overlap_bands(segments):
    """Maximal bands covered by >= 2 files: [(lo, hi, frozenset(files))]."""
    pts = sorted({s["lo"] for s in segments} | {s["hi"] for s in segments})
    bands, cur = [], None
    for lo, hi in zip(pts, pts[1:]):
        mid = (lo + hi) / 2.0
        files = frozenset(s["file"] for s in segments if s["lo"] <= mid <= s["hi"])
        if len(files) >= 2:
            if cur is not None and cur[2] == files:
                cur = (cur[0], hi, files)
            else:
                if cur is not None:
                    bands.append(cur)
                cur = (lo, hi, files)
        elif cur is not None:
            bands.append(cur)
            cur = None
    if cur is not None:
        bands.append(cur)
    return bands


def resolve_extra_overlaps(extra_pieces, choose):
    """Resolve overlapping extra points, one band at a time (ascending).

    extra_pieces: [(file, x, ch)] already restricted to the outside interval.
    choose(files, lo, hi, allow_average) -> a file, "AVERAGE" or None (cancel).
    "AVERAGE" is only allowed when the files have exactly the same points in
    the band. Returns ([(x, ch)], notes) or None if cancelled.
    """
    if len(extra_pieces) <= 1:
        return [(p[1], p[2]) for p in extra_pieces], []
    segments = []
    for f, x, ch in extra_pieces:
        for rx, rch in split_runs(x, ch):
            segments.append({"file": f, "lo": rx[0], "hi": rx[-1], "x": rx, "ch": rch})
    pieces, notes = [], []
    while True:
        bands = overlap_bands(segments)
        if not bands:
            break
        lo, hi, files = bands[0]
        involved = []
        for s in segments:
            if s["file"] in files and s["lo"] <= lo and s["hi"] >= hi:
                m = (s["x"] >= lo) & (s["x"] <= hi)
                if m.any():
                    involved.append((s["file"], s["x"][m], {k: v[m] for k, v in s["ch"].items()}))
        if len(involved) < 2:
            break
        base = involved[0][1]
        identical = all(len(a[1]) == len(base) and np.allclose(a[1], base, rtol=0, atol=ATOL)
                        for a in involved)
        choice = choose([a[0] for a in involved], lo, hi, identical)
        if choice is None:
            return None
        if choice == "AVERAGE":
            pieces.append((base, {k: np.mean([a[2][k] for a in involved], axis=0)
                                  for k in involved[0][2]}))
            notes.append(f"extra points {lo:.6f} - {hi:.6f} MHz: averaged")
        else:
            owner = next(a for a in involved if a[0] == choice)
            pieces.append((owner[1], owner[2]))
            notes.append(f"extra points {lo:.6f} - {hi:.6f} MHz: kept from {choice}")
        new = []
        for s in segments:
            if s["file"] in files and s["lo"] <= lo and s["hi"] >= hi:
                keep = (s["x"] < lo) | (s["x"] > hi)
                for rx, rch in split_runs(s["x"][keep], {k: v[keep] for k, v in s["ch"].items()}):
                    new.append({"file": s["file"], "lo": rx[0], "hi": rx[-1], "x": rx, "ch": rch})
            else:
                new.append(s)
        segments = new
    pieces += [(s["x"], s["ch"]) for s in segments]
    return pieces, notes


def combine(pieces):
    """Concatenate pieces [(x, ch)], sort, average coinciding points."""
    names = list(pieces[0][1])
    x = np.concatenate([p[0] for p in pieces])
    ch = {k: np.concatenate([p[1][k] for p in pieces]) for k in names}
    order = np.argsort(x, kind="stable")
    x = x[order]
    ch = {k: v[order] for k, v in ch.items()}
    uniq, inv = np.unique(x, return_inverse=True)
    if len(uniq) != len(x):
        counts = np.zeros(len(uniq))
        np.add.at(counts, inv, 1.0)
        out = {}
        for k, v in ch.items():
            sums = np.zeros(len(uniq))
            np.add.at(sums, inv, v)
            out[k] = sums / counts
        x, ch = uniq, out
    return x, ch


def region_outcome(group, data, selected, extras, choose, name=lambda k: k):
    """Outcome of one region.

    group: keys of the region; selected: ticked keys (>= 1); extras: keys whose
    outside points are kept. Returns a dict
      {"keep": key or None, "combined": (x, ch) or None, "notes": [...]}
    ("keep" = one untouched file kept as it is), or None if cancelled.
    Raises ValueError when the selection cannot be applied.
    """
    if not selected:
        raise ValueError("Tick at least one spectrum.")
    notes = []
    if len(selected) == 1:
        x0, ch0 = data[selected[0]]
        lo, hi = freq_range(x0)
        pieces = [(x0, ch0)]
        notes.append(f"kept {name(selected[0])}")
    else:
        common = common_points([data[k][0] for k in selected])
        if len(common) == 0:
            raise ValueError("The ticked spectra share no common frequency point.")
        lo, hi = freq_range(common)
        names = [n for n in data[selected[0]][1] if all(n in data[k][1] for k in selected)]
        avg = {n: np.mean([values_at(data[k][0], data[k][1][n], common) for k in selected],
                          axis=0) for n in names}
        pieces = [(common, avg)]
        notes.append(f"averaged {len(common)} common points of "
                     + ", ".join(name(k) for k in selected))
    extra_pieces = []
    for k in extras:
        x, ch = data[k]
        m = (x < lo) | (x > hi)
        if m.any():
            extra_pieces.append((k, x[m], {n: v[m] for n, v in ch.items()}))
            notes.append(f"extra points of {name(k)}: {int(m.sum())}")
    resolved = resolve_extra_overlaps(extra_pieces,
                                      lambda fs, a, b, avg: choose(fs, a, b, avg))
    if resolved is None:
        return None
    extra, extra_notes = resolved
    notes += extra_notes
    if len(selected) == 1 and not extra:
        return {"keep": selected[0], "combined": None, "notes": notes}
    names = list(pieces[0][1])
    pieces += [(x, {n: ch[n] for n in names if n in ch}) for x, ch in extra
               if all(n in ch for n in names)]
    return {"keep": None, "combined": combine(pieces), "notes": notes}
