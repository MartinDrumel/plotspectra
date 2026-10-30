#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simulation of a spectrum from a line catalog (no GUI), ported from
Pickett/Cat2spectrum.py (gaussian_spectrum_chunked_gp,
doppler_gaussian_spectrum_chunked, add_gaussians) so that PlotSpectra stays an
independent program.

Each line becomes an area-normalised Gaussian (the area equals the catalog
intensity), evaluated on a regular grid over +/- 5 FWHM:
- "fixed": one FWHM for all lines; duplicate frequencies are merged, lines
  are grouped in bins of FWHM/10 (intensity-weighted frequency, summed
  intensity) and lines below cutoff x max intensity are dropped;
- "doppler": FWHM = f sqrt(8 k T ln2 / (m c^2)) per line (m from the molar
  mass), duplicates merged, same relative cutoff.
Frequencies in MHz. Traces: absorbance, 1st derivative, or 2nd derivative
with reversed sign (-d2/df2), as in Cat2spectrum.
"""

import numpy as np

K_B = 1.380649e-23          # J/K
C_LIGHT = 299792458.0       # m/s
AMU = 1.66053906660e-27     # kg

PRESETS = {
    "cp_hdr_4us": {"label": "CP HDR 4 µs", "f_min": 75000.0, "f_max": 110000.0,
                   "step": 0.05, "fwhm": 0.4, "cutoff": 0.01},
}
TRACES = {"absorbance": "Absorbance", "first": "1st derivative", "second": "2nd derivative"}
TRACE_SUFFIX = {"absorbance": "Absorbance", "first": "1stDerivative", "second": "2ndDerivative"}
MAX_POINTS = 20_000_000


def merge_duplicate_lines(freqs, intens):
    """Sum the intensities of identical frequencies; sorted arrays."""
    freqs = np.asarray(freqs, dtype=float)
    intens = np.asarray(intens, dtype=float)
    unique, inverse = np.unique(freqs, return_inverse=True)
    return unique, np.bincount(inverse, weights=intens, minlength=unique.size)


def add_gaussians(spectrum, grid, centers, areas, fwhms, n_fwhm=5.0, max_block_points=4_000_000):
    """Add one area-normalised Gaussian per line to `spectrum` (in place),
    evaluated on the grid points within +/- n_fwhm FWHM of its centre."""
    centers = np.asarray(centers, dtype=float)
    areas = np.asarray(areas, dtype=float)
    fwhms = np.broadcast_to(np.asarray(fwhms, dtype=float), centers.shape)
    n_grid = grid.size
    if centers.size == 0 or n_grid == 0:
        return spectrum
    step = (grid[-1] - grid[0]) / (n_grid - 1) if n_grid > 1 else 1.0
    sigmas = fwhms / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    half = np.ceil(n_fwhm * fwhms / step).astype(np.int64)
    order = np.argsort(half, kind="stable")     # similar widths in one block
    centers, areas, sigmas, half = centers[order], areas[order], sigmas[order], half[order]
    center_idx = np.rint((centers - grid[0]) / step).astype(np.int64)
    start = 0
    while start < centers.size:
        stop = min(centers.size, start + max(1, max_block_points // (2 * int(half[start]) + 1)))
        stop = start + max(1, min(stop - start,
                                  max_block_points // (2 * int(half[stop - 1]) + 1)))
        h = int(half[stop - 1])
        offsets = np.arange(-h, h + 1)
        idx = center_idx[start:stop, None] + offsets[None, :]
        valid = ((np.abs(offsets)[None, :] <= half[start:stop, None])
                 & (idx >= 0) & (idx < n_grid))
        idx_c = np.clip(idx, 0, n_grid - 1)
        x = (grid[idx_c] - centers[start:stop, None]) / sigmas[start:stop, None]
        profile = np.where(valid, np.exp(-0.5 * x * x), 0.0)
        norm = profile.sum(axis=1) * step
        scale = np.divide(areas[start:stop], norm, out=np.zeros_like(norm), where=norm > 0)
        profile *= scale[:, None]
        if valid.any():
            lo, hi = int(idx_c[valid].min()), int(idx_c[valid].max()) + 1
            spectrum[lo:hi] += np.bincount(idx_c[valid] - lo, weights=profile[valid],
                                           minlength=hi - lo)
        start = stop
    return spectrum


def doppler_fwhm(freqs, temperature, molar_mass):
    """Doppler FWHM (same unit as freqs)."""
    m = molar_mass * AMU
    return np.asarray(freqs, dtype=float) * np.sqrt(8.0 * K_B * temperature * np.log(2.0)
                                                    / (m * C_LIGHT ** 2))


def _grid(lo, hi, step):
    decimals = max(0, -int(np.floor(np.log10(step))))
    step = round(step, decimals)
    g0 = np.floor(lo / step) * step
    g1 = np.ceil(hi / step) * step
    n = int(round((g1 - g0) / step)) + 1
    if n > MAX_POINTS:
        raise ValueError(f"{n:,} points: reduce the frequency range or increase the step.")
    return g0 + step * np.arange(n), step


def simulate(freqs, intens, mode="fixed", f_min=None, f_max=None, step=0.1, fwhm=0.34,
             cutoff=0.01, temperature=300.0, molar_mass=1.0, grouping_fraction=0.1):
    """Simulated absorbance of the catalog lines with f_min < f < f_max.
    Returns (grid, absorbance, n_lines used)."""
    freqs = np.asarray(freqs, dtype=float)
    intens = np.asarray(intens, dtype=float)
    if step <= 0:
        raise ValueError("The step must be positive.")
    if f_min is not None and f_max is not None:
        if f_min >= f_max:
            raise ValueError("The minimum frequency must be below the maximum.")
        keep = (freqs > f_min) & (freqs < f_max)
        freqs, intens = freqs[keep], intens[keep]
    if freqs.size == 0:
        raise ValueError("No catalog line in this frequency range.")
    f, a = merge_duplicate_lines(freqs, intens)
    if mode == "doppler":
        if temperature <= 0 or molar_mass <= 0:
            raise ValueError("Temperature and molar mass must be positive.")
        keep = a >= cutoff * a.max()
        f, a = f[keep], a[keep]
        widths = doppler_fwhm(f, temperature, molar_mass)
        margin = 5.0 * widths.max()
    else:
        if fwhm <= 0:
            raise ValueError("The FWHM must be positive.")
        bins = np.floor(f / (fwhm * grouping_fraction)).astype(np.int64)
        _, inv = np.unique(bins, return_inverse=True)
        a_g = np.bincount(inv, weights=a)
        f = np.bincount(inv, weights=f * a) / a_g
        a = a_g
        keep = a >= cutoff * a.max()
        f, a = f[keep], a[keep]
        widths = np.full(f.size, float(fwhm))
        margin = 5.0 * fwhm
    grid, step = _grid(f.min() - margin, f.max() + margin, step)
    spectrum = np.zeros_like(grid)
    add_gaussians(spectrum, grid, f, a, widths)
    if f_min is not None and f_max is not None:   # the requested window only
        inside = (grid >= f_min) & (grid <= f_max)
        grid, spectrum = grid[inside], spectrum[inside]
    return grid, spectrum, int(f.size)


def trace(grid, absorbance, which="absorbance"):
    """Absorbance, 1st derivative or 2nd derivative (sign reversed)."""
    step = (grid[-1] - grid[0]) / (len(grid) - 1) if len(grid) > 1 else 1.0
    if which == "first":
        return np.gradient(absorbance, step)
    if which == "second":
        return -np.gradient(np.gradient(absorbance, step), step)
    return absorbance


def zero_run_edges(values):
    """Keep mask: non-zero points plus the first and last point of each run of
    zeros (smaller files, same trace)."""
    zero = np.asarray(values) == 0.0
    if zero.size == 0:
        return np.zeros(0, dtype=bool)
    first, last = np.zeros_like(zero), np.zeros_like(zero)
    first[0], last[-1] = zero[0], zero[-1]
    if zero.size > 1:
        first[1:] = zero[1:] & ~zero[:-1]
        last[:-1] = zero[:-1] & ~zero[1:]
    return ~zero | first | last


def options_tag(mode, f_min, f_max, step, fwhm, cutoff, temperature, molar_mass, which):
    """Name part describing the simulation, e.g.
    172150-172175_R0.34_step0.1_cut0.01_2ndDerivative."""
    rng = f"{int(np.floor(f_min))}-{int(np.floor(f_max))}"
    if mode == "doppler":
        width = f"Doppler_T{temperature:g}_M{molar_mass:g}"
    elif mode in PRESETS:
        width = f"{mode.replace('_', '')}_R{fwhm:g}"
    else:
        width = f"R{fwhm:g}"
    return f"{rng}_{width}_step{step:g}_cut{cutoff:g}_{TRACE_SUFFIX[which]}"
