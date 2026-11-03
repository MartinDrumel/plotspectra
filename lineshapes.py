#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Line profiles and multi-peak fits of PlotSpectra (no GUI).

Profiles (amplitude = height of the peak, widths = FWHM, in the unit of x):
- Gaussian, Lorentzian, Voigt (Gaussian and Lorentzian FWHM);
- Blackman-Harris: magnitude of the Fourier transform of a 4-term
  Blackman-Harris window, line shape of FT microwave spectra (the decay of
  the FID during the window neglected);
- Doppler doublets of Gaussian, Lorentzian or Blackman-Harris components at
  x0 -/+ delta, with delta = delta_ppm x 1e-6 x x0 (the splitting is
  proportional to the frequency) and optionally a free amplitude ratio
  high / low frequency component.
Ported from LLWP snippets (Blackman-Harris, scaled Doppler doublets).

Each profile can be used as is, as its first or its second derivative
(numerical, normalized so that the amplitude is the largest value of the
derivative of a unit line).

fit() fits one or more peaks (and optionally a constant or linear baseline)
with scipy.optimize.least_squares; the uncertainties come from the
covariance matrix scaled by the residual variance.
"""

import numpy as np

try:
    from scipy import optimize, special
except ImportError:          # reported when a fit is made
    optimize = special = None

# ---------------------------------------------------------------- profiles
BH_COEFFICIENTS = (0.35875, 0.48829, 0.14128, 0.01168)


def _bh_spectrum(u):
    """Normalized Fourier transform of the 4-term Blackman-Harris window
    (u in units of 1 / window length), 1 at u = 0."""
    ys = BH_COEFFICIENTS[0] * np.sinc(u)
    for k, a in enumerate(BH_COEFFICIENTS[1:], start=1):
        ys = ys + a / 2 * (np.sinc(u - k) + np.sinc(u + k))
    return ys / BH_COEFFICIENTS[0]


def _bh_fwhm():
    lo, hi = 0.1, 3.0          # bisection: no scipy needed for this constant
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _bh_spectrum(mid) > 0.5:
            lo = mid
        else:
            hi = mid
    return 2 * 0.5 * (lo + hi)


BH_FWHM = _bh_fwhm()          # FWHM in units of 1 / window length (about 2.67)
LN2 = np.log(2.0)


def gaussian(x, x0, fwhm):
    return np.exp(-4 * LN2 * ((x - x0) / fwhm) ** 2)


def lorentzian(x, x0, fwhm):
    return 1.0 / (1.0 + 4 * ((x - x0) / fwhm) ** 2)


def voigt(x, x0, fwhm_g, fwhm_l):
    if special is None:
        raise ValueError("The Voigt profile needs scipy (pip install scipy).")
    sigma = max(fwhm_g, 1e-300) / (2 * np.sqrt(2 * LN2))
    gamma = max(fwhm_l, 0.0) / 2
    return special.voigt_profile(x - x0, sigma, gamma) / special.voigt_profile(0.0, sigma, gamma)


def blackman_harris(x, x0, fwhm):
    return np.abs(_bh_spectrum((x - x0) * BH_FWHM / fwhm))


# name: (function of (x, x0, *widths), width parameter names)
BASE = {"gauss": (gaussian, ("FWHM",)),
        "lorentz": (lorentzian, ("FWHM",)),
        "voigt": (voigt, ("FWHM G", "FWHM L")),
        "bh": (blackman_harris, ("FWHM",))}

PROFILES = {          # key: (label, base shape, doublet)
    "gauss": ("Gaussian", "gauss", False),
    "lorentz": ("Lorentzian", "lorentz", False),
    "voigt": ("Voigt", "voigt", False),
    "bh": ("Blackman-Harris (FT microwave)", "bh", False),
    "dgauss": ("Doppler doublet, Gaussian", "gauss", True),
    "dlorentz": ("Doppler doublet, Lorentzian", "lorentz", True),
    "dbh": ("Doppler doublet, Blackman-Harris", "bh", True),
}
DERIVATIVES = {0: "normal", 1: "first derivative", 2: "second derivative"}
START_DELTA_PPM = 2.75         # starting relative splitting of the doublets (ppm)
MAX_DELTA_FACTOR = 5           # splitting between 0 and this x the starting value
RATIO_BOUNDS = (0.1, 10.0)
CENTER_WINDOW = 0.5
LOCAL_WINDOW = 2.5       # data fitted: +/- LOCAL_WINDOW x FWHM around each line
FM_NAME = "FM deviation"            # centers within +/- this x the starting FWHM of the click


def _harmonic(func, n, x, x0, widths, fm):
    """n-th harmonic of a line seen through a frequency modulation of
    deviation fm (as detected by a lock-in at nf):
        S_n(x) = (1/pi) integral_0^2pi profile(x + fm cos t) cos(n t) dt
    For a small deviation it is the n-th derivative (x fm^n / (2^(n-1) n!));
    a large one broadens the trace and moves its lobes apart. Second harmonic
    negated (a line pointing up is positive, as for the -d2 trace)."""
    wmin = min(w for w in widths if w > 0) if any(w > 0 for w in widths) else fm
    k = int(min(max(32, 24 * fm / max(wmin, 1e-300)), 1024))   # samples of the period
    t = (np.arange(k) + 0.5) * (2 * np.pi / k)
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    for tt in t:
        out += func(x + fm * np.cos(tt), x0, *widths) * np.cos(n * tt)
    out *= 2.0 / k
    return -out if n == 2 else out


def _shape(base, derivative, x, x0, widths, fm=0.0):
    """Unit profile or its derivative at x (numerical derivatives); with an
    FM deviation, the first or second harmonic of the modulated line."""
    func = BASE[base][0]
    if derivative == 0:
        return func(x, x0, *widths)
    if fm and fm > 1e-3 * max(widths):
        return _harmonic(func, derivative, x, x0, widths, fm)
    h = 1e-3 * min(w for w in widths if w > 0) if any(w > 0 for w in widths) else 1e-6
    if derivative == 1:
        return (func(x + h, x0, *widths) - func(x - h, x0, *widths)) / (2 * h)
    # minus the second derivative (as Cat2spectrum): a line pointing up has a
    # positive amplitude, as on 2f lock-in spectra
    return -(func(x + h, x0, *widths) - 2 * func(x, x0, *widths) + func(x - h, x0, *widths)) / h**2


_NORMS = {}


def _norm(base, derivative, widths, fm=0.0):
    """Largest |value| of the unit profile (or derivative): amplitudes are
    heights. It only depends on the shape: computed once for a width of 1
    (for Voigt, per ratio of the widths) and scaled as width^-derivative."""
    if derivative == 0:
        return 1.0
    scale = max(widths)
    if scale <= 0:
        return 1.0
    shape = tuple(round(w / scale, 4) for w in widths)
    if fm and fm > 1e-3 * scale:        # harmonics: no width scaling (unit profile)
        r = float(f"{fm / scale:.6g}")    # (the height depends strongly on it)
        key = (base, derivative, shape, r)
        if len(_NORMS) > 20000:
            _NORMS.clear()
        if key not in _NORMS:
            u = np.linspace(-(6 + r), 6 + r, 6001)
            _NORMS[key] = float(np.max(np.abs(_shape(base, derivative, u, 0.0, shape, r)))) \
                or 1.0
        return _NORMS[key]
    key = (base, derivative, shape)
    if key not in _NORMS:
        u = np.linspace(-6, 6, 12001)
        _NORMS[key] = float(np.max(np.abs(_shape(base, derivative, u, 0.0, shape)))) or 1.0
    return _NORMS[key] / scale ** derivative


def line(x, profile, derivative, x0, amp, widths, delta_ppm=0.0, ratio=1.0, fm=0.0):
    """One line (or doublet) of the given profile and derivative (fm: FM
    deviation, for the harmonics of frequency-modulated spectra)."""
    _label, base, doublet = PROFILES[profile]
    fm = fm if derivative else 0.0
    norm = _norm(base, derivative, widths, fm)
    if not doublet:
        return amp * _shape(base, derivative, x, x0, widths, fm) / norm
    d = delta_ppm * 1e-6 * x0
    return amp * (_shape(base, derivative, x, x0 - d, widths, fm)
                  + ratio * _shape(base, derivative, x, x0 + d, widths, fm)) / norm


# ---------------------------------------------------------------- fit
class Model:
    """Parameters: [baseline...] then for each peak center, amplitude,
    widths (shared ones once), [delta (shared or per peak)], [ratio]."""

    def __init__(self, profile, derivative, n_peaks, same_width=False, baseline="none",
                 free_ratio=False, fm=0.0, fit_fm=False):
        self.profile, self.derivative, self.n = profile, derivative, n_peaks
        self.base = PROFILES[profile][1]
        self.doublet = PROFILES[profile][2]
        self.width_names = BASE[self.base][1]
        self.same, self.baseline, self.free_ratio = same_width, baseline, free_ratio
        self.fm = float(fm or 0.0) if derivative else 0.0
        self.fit_fm = bool(fit_fm) and derivative in (1, 2)
        self.names = []
        nb = {"none": 0, "constant": 1, "linear": 2}[baseline]
        self.names += [("baseline", "offset"), ("baseline", "slope")][:nb]
        if self.fit_fm:
            self.names.append(("shared", FM_NAME))
        if same_width:
            self.names += [("shared", w) for w in self.width_names]
            if self.doublet:
                self.names.append(("shared", "Delta (ppm)"))
        for i in range(n_peaks):
            self.names += [(i, "Center"), (i, "Amplitude")]
            if not same_width:
                self.names += [(i, w) for w in self.width_names]
                if self.doublet:
                    self.names.append((i, "Delta (ppm)"))
            if self.doublet and free_ratio:
                self.names.append((i, "Ratio high/low"))

    def value(self, p, key):
        return p[self.names.index(key)]

    def peak_params(self, p, i):
        def get(name):
            key = ("shared", name) if self.same and name != "Ratio high/low" else (i, name)
            return self.value(p, key)
        widths = [get(w) for w in self.width_names]
        delta = get("Delta (ppm)") if self.doublet else 0.0
        ratio = self.value(p, (i, "Ratio high/low")) if (self.doublet and self.free_ratio) \
            else 1.0
        return self.value(p, (i, "Center")), self.value(p, (i, "Amplitude")), widths, delta, \
            ratio

    def evaluate(self, x, p, xref=0.0):
        y = np.zeros_like(x, dtype=float)
        if self.baseline != "none":
            y = y + self.value(p, ("baseline", "offset"))
        if self.baseline == "linear":
            y = y + self.value(p, ("baseline", "slope")) * (x - xref)
        fm = self.value(p, ("shared", FM_NAME)) if self.fit_fm else self.fm
        for i in range(self.n):
            x0, amp, widths, delta, ratio = self.peak_params(p, i)
            y = y + line(x, self.profile, self.derivative, x0, amp, widths, delta, ratio,
                         abs(fm))
        return y


def polarity(x, y, x0, base=0.0, half=None):
    """+1 if the largest deviation from `base` within +/- half of x0 is
    positive (half None: the 3 points nearest x0). A click between the two
    components of a doublet is on the baseline: the strongest point nearby
    tells the polarity of the line."""
    x, y = np.asarray(x), np.asarray(y)
    if half:
        m = np.abs(x - x0) <= half
        if m.sum() >= 3:
            d = y[m] - base
            return 1.0 if d[np.argmax(np.abs(d))] >= 0 else -1.0
    i = np.argsort(np.abs(x - x0))[:3]
    return 1.0 if float(np.mean(y[i])) >= base else -1.0


def estimate_width(x, y, x0, base=None):
    """FWHM guess from the data: the half-height crossings around x0."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size < 5:
        return float(np.ptp(x)) / 10 or 1.0
    i = int(np.argmin(np.abs(x - x0)))
    base = np.median(y) if base is None else base
    top = y[i] - base
    if top == 0:
        return 10 * float(np.median(np.abs(np.diff(x))))
    half = base + top / 2
    lo, hi = i, i
    while lo > 0 and (y[lo] - half) * np.sign(top) > 0:
        lo -= 1
    while hi < y.size - 1 and (y[hi] - half) * np.sign(top) > 0:
        hi += 1
    w = abs(x[hi] - x[lo])
    return w if w > 0 else 10 * float(np.median(np.abs(np.diff(x))))


def refine_center(x, y, xc, w, derivative, sgn, base=0.0):
    """Starting center of the line clicked at xc (as in LLWP): the extremum of
    the data (smoothed over 3 points) within +/- w/2 of the click, the
    maximum for a line pointing up (sgn > 0) or the minimum; for a first
    derivative, the zero crossing between its two lobes nearest the click."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    step = float(np.median(np.abs(np.diff(x)))) if x.size > 1 else 1.0
    sm = np.convolve(y, np.ones(3) / 3, mode="same") if y.size >= 3 else y
    if derivative in (0, 2):
        m = np.where(np.abs(x - xc) <= max(0.5 * w, 2 * step))[0]
        if m.size < 1:
            return xc
        v = sgn * (sm - base)
        # the local extremum nearest to the click (not the largest one in the
        # window: a weak line next to a strong one keeps its own peak)
        cand = [i for i in m if 0 < i < v.size - 1 and v[i] >= v[i - 1] and v[i] >= v[i + 1]
                and v[i] > 0]
        if not cand:
            return float(x[m[int(np.argmax(v[m]))]])
        # a bump of the noise is not a peak: from the extremum nearest the
        # click, move on to a higher one when the dip between them is within
        # the noise (3 sigma, from the point-to-point differences)
        noise = 3 * float(np.median(np.abs(np.diff(y)))) / (0.6745 * np.sqrt(2)) / np.sqrt(3)
        cand.sort()
        k = min(range(len(cand)), key=lambda j: abs(x[cand[j]] - xc))
        moved = True
        while moved:
            moved = False
            for j in (k - 1, k + 1):
                if 0 <= j < len(cand) and v[cand[j]] > v[cand[k]]:
                    a, b = sorted((cand[j], cand[k]))
                    if v[a:b + 1].min() > v[cand[k]] - noise:
                        k, moved = j, True
                        break
        return float(x[cand[k]])
    m = np.abs(x - xc) <= max(w, 3 * step)
    if m.sum() < 3:
        return xc
    xs, ys = x[m], sm[m] - base
    i, j = sorted((int(np.argmax(ys)), int(np.argmin(ys))))
    seg = ys[i:j + 1]
    k = np.where(np.sign(seg[:-1]) != np.sign(seg[1:]))[0]
    if k.size == 0:
        return xc
    k = i + int(k[np.argmin(np.abs(xs[i + k] - xc))])
    y0, y1 = ys[k], ys[k + 1]
    return float(xs[k] + (xs[k + 1] - xs[k]) * (y0 / (y0 - y1) if y0 != y1 else 0.5))


def peak_region(x, y, ref, derivative, sgn, base=0.0):
    """Extent of the clicked peak around its extremum `ref`: where the data
    (smoothed over 3 points) stay above half the height of the peak (below,
    for a line pointing down); for a first derivative, between its two lobes.
    The center of the line must stay inside: it cannot move to a neighbour."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    sm = np.convolve(y, np.ones(3) / 3, mode="same") if y.size >= 3 else y
    i = int(np.argmin(np.abs(x - ref)))
    if derivative == 1:
        v = sm - base
        lo, hi = i, i                     # to the extremum of each lobe
        while lo > 0 and abs(v[lo - 1]) >= abs(v[lo]) * 0.999:
            lo -= 1
        while hi < v.size - 1 and abs(v[hi + 1]) >= abs(v[hi]) * 0.999:
            hi += 1
        return float(x[lo]), float(x[hi])
    v = sgn * (sm - base)
    half = 0.5 * v[i]
    lo, hi = i, i
    while lo > 0 and v[lo - 1] > half:
        lo -= 1
    while hi < v.size - 1 and v[hi + 1] > half:
        hi += 1
    return float(x[max(lo - 1, 0)]), float(x[min(hi + 1, x.size - 1)])


def fit(x, y, centers, profile="gauss", derivative=0, width=None, same_width=False,
        baseline="constant", free_ratio=False, delta_ppm=START_DELTA_PPM, start=None,
        center_window=CENTER_WINDOW, levels=None, fm=0.0, fit_fm=False):
    """Fit the lines clicked at `centers` (levels: the heights of the clicks,
    giving the polarity of each line: clicked above the baseline = a line
    pointing up). Each line starts at the extremum (or the zero crossing of
    a first derivative) near its click and its center stays within
    +/- center_window x the starting FWHM of that point; the other starting
    values come from a scan (scan_start). See _fit."""
    x_, y_ = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    step = float(np.median(np.abs(np.diff(x_)))) if x_.size > 1 else 1.0
    base = float(np.median(y_)) if baseline != "none" else 0.0
    levels = list(levels) if levels is not None else [None] * len(centers)
    peaks = []
    for c, lvl in zip(centers, levels):
        c = float(c)
        w0 = width if width else estimate_width(x_, y_, c, base)
        if derivative == 1:
            sgn = 0.0
        elif lvl is not None:                    # the click tells the polarity
            sgn = 1.0 if lvl >= base else -1.0
        else:
            sgn = polarity(x_, y_, c, base, max(center_window * w0, 2 * step))
        ref = refine_center(x_, y_, c, w0, derivative, sgn or 1.0, base)
        peaks.append((ref, sgn, w0))
    peaks.sort(key=lambda p: p[0])
    refs = [p[0] for p in peaks]
    if start is None:
        start = {}
        for i, (ref, sgn, w0) in enumerate(peaks):
            for name, val in scan_start(x_, y_, ref, profile, derivative, width, baseline,
                                        delta_ppm, center_window, sgn, w0, fm).items():
                if same_width and name not in ("Center", "Amplitude"):
                    start.setdefault(("shared", name), val)
                else:
                    start[(i, name)] = val
    ranges = []                      # each center stays on its line (not another one)
    for ref, sgn, w0 in peaks:
        r = max(center_window * w0, 2 * step)      # +/- center_window x the starting FWHM
        if PROFILES[profile][2]:                    # doublets: center between components
            r += 2 * delta_ppm * 1e-6 * abs(ref)
            ranges.append((ref - r, ref + r))
            continue
        lo, hi = peak_region(x_, y_, ref, derivative, sgn or 1.0, base)
        lo, hi = max(lo, ref - r), min(hi, ref + r)   # inside the clicked peak
        lo, hi = min(lo, ref - step), max(hi, ref + step)
        ranges.append((lo, hi))
    # only the data around the clicked lines are fitted (as when zooming on
    # them in LLWP): the other lines of the view would bias the fit
    names = BASE[PROFILES[profile][1]][1]
    split = 2 * delta_ppm * 1e-6 * max(abs(r) for r in refs) if PROFILES[profile][2] else 0.0
    def local(widths):
        m = np.zeros(x_.size, dtype=bool)
        for ref, w in zip(refs, widths):
            m |= np.abs(x_ - ref) <= LOCAL_WINDOW * w + split + 3 * step + 1.5 * fm_now
        return m if m.sum() >= 8 else np.ones(x_.size, dtype=bool)
    def start_width(i):
        v = [start.get((i, n), start.get(("shared", n))) for n in names]
        v = [a for a in v if a]
        return max(v) if v else peaks[i][2]
    fm_now = abs(fm or 0.0) if derivative else 0.0
    mask = local([start_width(i) for i in range(len(peaks))])
    x, y = x_[mask], y_[mask]
    result = _fit(x, y, refs, profile, derivative, width, same_width, baseline,
                  free_ratio, delta_ppm, start, 1.0, ranges, [p[1] for p in peaks],
                  fm=fm, fit_fm=fit_fm)
    if any(k[1] == "Center" for k in start):
        # safety net: also start directly from the clicked peaks (their height,
        # the starting width) and keep the better fit
        direct = {}
        for i, (ref, sgn, w0) in enumerate(peaks):
            j = int(np.argmin(np.abs(x_ - ref)))
            direct[(i, "Center")] = ref
            direct[(i, "Amplitude")] = y_[j] - base
            for name in BASE[PROFILES[profile][1]][1]:
                key = ("shared", name) if same_width else (i, name)
                direct[key] = (0.5 if name == "FWHM L" else 1.0) * (width or w0)
        try:
            other = _fit(x, y, refs, profile, derivative, width, same_width, baseline,
                         free_ratio, delta_ppm, direct, 1.0, ranges, [p[1] for p in peaks],
                         fm=fm, fit_fm=fit_fm)
            if other["rms"] < result["rms"]:
                result = other
        except ValueError:
            pass
    # once more on the region given by the fitted widths
    vals = result["values"]
    fitted = []
    for i in range(len(peaks)):
        w = [abs(vals.get((i, n), vals.get(("shared", n), 0.0))) for n in names]
        fitted.append(max(w) or peaks[i][2])
    if fit_fm:
        fm_now = abs(vals.get(("shared", FM_NAME), fm_now))
    mask2 = local(fitted)
    if not np.array_equal(mask2, mask):
        try:
            again = _fit(x_[mask2], y_[mask2], refs, profile, derivative, width, same_width,
                         baseline, free_ratio, delta_ppm, dict(vals), 1.0, ranges,
                         [p[1] for p in peaks], fm=fm, fit_fm=fit_fm)
            result = again
        except ValueError:
            pass
    return result


def scan_start(x, y, x0, profile, derivative, width, baseline, delta_ppm,
               center_window=CENTER_WINDOW, sgn=None, w_click=None, fm=0.0):
    """Starting values of one peak: centers within +/- 1 width of the click,
    a few widths (and splittings for doublets); amplitude (and offset)
    solved by linear least squares for each; the best combination (smallest
    residual near the peak) is returned as {parameter name: value}."""
    _label, base, doublet = PROFILES[profile]
    w0 = width if width else estimate_width(x, y, x0)
    # the half-height width of the data is a rough guess on derivative and
    # doublet traces: a wide range of widths (and of splittings) is scanned
    if width:              # the given width, and narrower ones (often over-estimated)
        widths = [w0 * f for f in (0.25, 0.35, 0.5, 0.7, 1.0, 1.4)]
    else:                  # from 3 points to a quarter of the view, the estimate included
        step = float(np.median(np.abs(np.diff(x)))) or 1e-12
        top = max(float(np.ptp(x)) / 4, 6 * step)
        widths = sorted(set(np.geomspace(3 * step, top, 10)) | {w0})
    deltas = [delta_ppm * f for f in np.linspace(0.5, 1.6, 12)] if doublet else [0.0]
    step = float(np.median(np.abs(np.diff(x)))) or 1e-12
    reach = max(center_window * (w_click or w0), 2 * step)   # centers near the clicked line
    if sgn is None:
        split = 2 * delta_ppm * 1e-6 * abs(x0) if doublet else 0.0
        sgn = (polarity(x, y, x0, np.median(y) if baseline != "none" else 0.0, reach + split)
               if derivative in (0, 2) else 0.0)
    # every candidate is judged on the same points around the clicked line
    # (a region growing with the width would favour wide, flat candidates)
    near = np.abs(x - x0) <= 3 * (w_click or w0) + (2 * max(deltas) * 1e-6 * abs(x0)) \
        + 1.5 * abs(fm or 0.0)
    if near.sum() < 5:
        near = np.argsort(np.abs(x - x0))[:5]
    xn, yn = x[near], y[near]
    best = None
    for w in widths:
        wl = [w, w / 2] if base == "voigt" else [w]
        for d in deltas:
            for c in x0 + reach * np.linspace(-1, 1, 21):
                shape = line(xn, profile, derivative, c, 1.0, wl, d, 1.0, fm)
                cols = [shape] + ([np.ones_like(xn)] if baseline != "none" else [])
                coef, *_ = np.linalg.lstsq(np.column_stack(cols), yn, rcond=None)
                if sgn and coef[0] * sgn < 0:          # wrong polarity for the click
                    continue
                r = yn - np.column_stack(cols) @ coef
                cost = float(r @ r) / xn.size
                if best is None or cost < best[0]:
                    best = (cost, c, coef[0], wl, d)
    if best is None:
        return {}
    _cost, c, amp, wl, d = best
    out = {"Center": c, "Amplitude": amp}
    out.update(dict(zip(BASE[base][1], wl)))
    if doublet:
        out["Delta (ppm)"] = d
    return out


def _fit(x, y, centers, profile, derivative, width, same_width, baseline, free_ratio,
         delta_ppm, start, width_factor, center_ranges=None, signs=None, fm=0.0,
         fit_fm=False):
    """Fit peaks starting at `centers` on (x, y). width: starting FWHM (None:
    from the data). start: previous parameters {name key: value} to start
    from. Returns dict model, params, errors, fitted (y of the model on x),
    residuals, rms, success, message."""
    if optimize is None:
        raise ValueError("The fit needs scipy (pip install scipy).")
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    centers = sorted(float(c) for c in centers)
    if not centers:
        raise ValueError("Click on the peaks to fit.")
    model = Model(profile, derivative, len(centers), same_width, baseline, free_ratio,
                  fm, fit_fm)
    if x.size < len(model.names) + 2:
        raise ValueError("Not enough points in the view for this fit: zoom out a little.")
    xref = float(np.mean(x))
    base0 = float(np.median(y))
    step = float(np.median(np.abs(np.diff(x)))) or 1e-12
    span = float(np.ptp(x))
    guesses, lows, highs = [], [], []
    for key in model.names:
        who, name = key
        if start is not None and key in start:
            g = start[key]
        elif name == "offset":
            g = base0
        elif name == "slope":
            g = 0.0
        elif name == "Center":
            g = centers[who]
        elif name == "Amplitude":
            i = int(np.argmin(np.abs(x - centers[who])))
            g = y[i] - (base0 if baseline != "none" else 0.0)
        elif name.startswith("FWHM"):
            ref = centers[0] if who == "shared" else centers[who]
            w = width if width else width_factor * estimate_width(x, y, ref, base0)
            g = w if name != "FWHM L" or profile != "voigt" else w / 2
        elif name == "Delta (ppm)":
            g = delta_ppm
        elif name == FM_NAME:            # (from 0 the fit would not move it)
            g = abs(fm) if fm else 0.5 * (width or estimate_width(x, y, centers[0], base0))
        else:                          # ratio
            g = 1.0
        if name == "Amplitude" and derivative in (0, 2):
            # the line keeps the polarity of the data at the click (a peak is not
            # fitted by an upside-down line on its dips); free for 1st derivatives
            if signs is not None and signs[who]:
                sgn = signs[who]
            else:
                half = (center_ranges[who][1] - center_ranges[who][0]) / 2 \
                    if center_ranges else None
                sgn = polarity(x, y, centers[who], base0 if baseline != "none" else 0.0, half)
            lo, hi = (0.0, np.inf) if sgn > 0 else (-np.inf, 0.0)
            g = sgn * max(abs(g), 1e-12)
        elif name == "Center":
            lo, hi = x.min(), x.max()
            if center_ranges:
                lo, hi = max(lo, center_ranges[who][0]), min(hi, center_ranges[who][1])
        elif name.startswith("FWHM"):
            lo, hi = step / 10, max(span, 2 * step)
        elif name == "Delta (ppm)":
            lo, hi = 0.0, MAX_DELTA_FACTOR * max(delta_ppm, 1e-6)
        elif name == "Ratio high/low":
            lo, hi = RATIO_BOUNDS
        elif name == FM_NAME:
            lo, hi = 0.0, max(span, 10 * abs(fm or 0.0), 2 * step)
        else:
            lo, hi = -np.inf, np.inf
        if np.isfinite(lo) and np.isfinite(hi):        # start strictly inside the bounds
            eps = 1e-9 * (hi - lo)
            g = min(max(float(g), lo + eps), hi - eps)
        elif lo == 0.0 and g <= 0 or hi == 0.0 and g >= 0:   # one-sided (amplitude)
            g = 1e-9 if lo == 0.0 else -1e-9
        guesses.append(float(g))
        lows.append(lo)
        highs.append(hi)

    def resid(p):
        return model.evaluate(x, p, xref) - y
    res = optimize.least_squares(resid, guesses, bounds=(lows, highs), x_scale="jac",
                                 max_nfev=2000)
    p = res.x
    r = res.fun
    dof = max(1, x.size - p.size)
    try:
        cov = np.linalg.pinv(res.jac.T @ res.jac) * (r @ r) / dof
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
    except (np.linalg.LinAlgError, ValueError):
        err = np.full(p.size, np.nan)
    fitted = model.evaluate(x, p, xref)
    return {"model": model, "params": p, "errors": err, "x": x, "y": y, "fitted": fitted,
            "residuals": y - fitted, "rms": float(np.sqrt(np.mean((y - fitted) ** 2))),
            "success": bool(res.success), "message": res.message, "xref": xref,
            "values": dict(zip(model.names, p))}


def curve(result, x):
    """The fitted model on other X points (e.g. a fine grid for the plot)."""
    return result["model"].evaluate(np.asarray(x, dtype=float), result["params"], result["xref"])
