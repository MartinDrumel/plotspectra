#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
"Fit" tab of PlotSpectra (Qt): line profile fits of one spectrum.

Left: the line profile (Gaussian, Lorentzian, Voigt, Blackman-Harris, Doppler
doublets), the trace (normal, first or second derivative), the fit options
and the results. Right (the main plot): top, the spectrum (black) and the fit
(#DC267F by default, colors editable) with a mark at each peak; bottom, the
residuals. A left click on the top plot adds a peak there and fits all the
peaks over the points around them, in view (zoom first); a right click on a
peak offers to remove it. Zooming keeps the peaks and the fit (Reset clears them):
the fit covers the view and every peak.

The host (PlotSpectra's main window) provides: figure, canvas, nav,
font_size, display_unit, tool, run_busy(text, func) (optional) and
tool_finished(panel, commit). Subclasses implement spectrum() -> {key,
label, x (display unit, sorted), y} or None, and default_save_path().
"""

import html
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import matplotlib as mpl
from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets
from matplotlib.ticker import FuncFormatter

import lineshapes as LS
import autofit as AF

Qt = QtCore.Qt
DEFAULT_DATA_COLOR = "#000000"
DEFAULT_FIT_COLOR = "#DC267F"
MAX_FIT_POINTS = 400000
PICK_PIXELS = 12                # a right click this close to a peak (pixels) picks it
KEEP_INFO = (
    "Keep and close saves the fitted lines as a peak list and closes the tab.\n\n"
    "The peak list is a text file in the Processed folder of the spectrum "
    "(<spectrum>_peaks_<range>.txt): one row per line with its center and "
    "uncertainty, its height (the fit at the center), amplitude, width(s) and SNR.\n\n"
    "It is added to the Files list as a \u201cPeak list\u201d, drawn as vertical lines at "
    "the centers; in the settings of the selected file, \u201cShow peaks as\u201d also "
    "offers sticks from 0 to the amplitude, or from the baseline to the top of each "
    "peak. It does not replace the spectrum, which stays as it was.\n\n"
    "The Calibrate tab can use it instead of its peak finder (\u201cPeaks from\u201d), "
    "e.g. to calibrate with the fitted centers.\n\n"
    "Close leaves without saving anything.")
DEFAULT_WIDTH_MHZ = 1.0          # starting FWHM of millimeter-wave spectra
DEFAULT_WIDTH_CM = 0.001         # starting FWHM of FT-IR spectra (cm-1)
CM1_MHZ = 29979.2458             # MHz per cm-1
FREQ_UNITS_MHZ = {"Hz": 1e-6, "kHz": 1e-3, "MHz": 1.0, "GHz": 1e3, "THz": 1e6}
PLOT_BINS = 20000


def qenum(owner, enum_name, member):
    try:
        return getattr(getattr(owner, enum_name), member)
    except AttributeError:
        return getattr(owner, member)


SI_PREFIX = {"p": -12, "n": -9, "\u00b5": -6, "m": -3, "": 0, "k": 3, "M": 6}
SI_BASE = ("V", "W", "A")


def unit_in_label(ax):
    """Small or large y values: the unit prefix of the label changes ("/ mV"
    -> "/ nV") or the power of ten goes into the label, instead of a "1e-5"
    above the axis; the data are not changed (clicks read the true values)."""
    label = ax.get_ylabel()
    lo, hi = ax.get_ylim()
    m = max(abs(lo), abs(hi))
    if not label or not np.isfinite(m) or m == 0 or 1 <= m < 1000:
        return
    q, _, unit = label.partition(" / ")
    base = unit[-1:] if unit[-1:] in SI_BASE else None
    prefix = unit[:-1] if base else None
    e = int(np.floor(np.log10(m)))
    if base and prefix in SI_PREFIX:
        e = 3 * (e // 3)                     # engineering steps: m, \u00b5, n...
        new = SI_PREFIX[prefix] + e
        names = {v: k for k, v in SI_PREFIX.items()}
        if new in names:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 10 ** e:g}"))
            ax.set_ylabel(f"{q} / {names[new]}{base}")
            return
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 10 ** e:g}"))
    ax.set_ylabel(f"{q} / 10$^{{{e}}}$ {unit}".rstrip())


def thin(x, y, bins=PLOT_BINS):
    """Min and max of `bins` intervals: same look, fast to draw."""
    if x.size <= 2 * bins:
        return x, y
    edges = np.linspace(0, x.size, bins + 1).astype(np.int64)[:-1]
    xs = np.add.reduceat(x, edges) / np.diff(np.append(edges, x.size))
    return np.repeat(xs, 2), np.column_stack([np.fmin.reduceat(y, edges),
                                              np.fmax.reduceat(y, edges)]).ravel()


def compact(combo, chars=12):
    """A combo box that shrinks to the panel width (long items elided)."""
    combo.setSizeAdjustPolicy(qenum(QtWidgets.QComboBox, "SizeAdjustPolicy",
                                    "AdjustToMinimumContentsLengthWithIcon"))
    combo.setMinimumContentsLength(chars)
    return combo


def fmt_pm(value, error):
    """Value and uncertainty with the uncertainty's two significant digits."""
    if error is None or not np.isfinite(error) or error <= 0:
        return f"{value:.6g}", ""
    digits = max(0, 1 - int(np.floor(np.log10(error))))
    return f"{value:.{digits}f}", f"{error:.{digits}f}"


def fmt_paren(value, error):
    """value(error) as in Pickett's programs: the error with two significant
    digits, in units of the last digit of the value, rounded at that digit:
    254.6143394 +/- 0.0000073 -> 254.6143394(73); 3.861 +/- 0.112 -> 3.86(11);
    12345 +/- 140 -> 12350(14) (error in units of 10). No error: the value."""
    if error is None or not np.isfinite(error) or error <= 0 or not np.isfinite(value):
        return f"{value:.10g}"
    d = int(np.floor(np.log10(error))) - 1        # decimal place of the last digit
    digits = int(round(error / 10.0 ** d))
    if digits >= 100:                             # 99.6 -> 100: one place up
        d += 1
        digits = int(round(error / 10.0 ** d))
    q = Decimal(repr(float(value))).quantize(Decimal(1).scaleb(d), rounding=ROUND_HALF_UP)
    text = f"{q:f}" if d < 0 else f"{int(q):d}"
    return f"{text}({digits})"


class FitPanel(QtWidgets.QWidget):
    """Line profile fits; see the module docstring."""

    def __init__(self, host):
        super().__init__()
        self.setWindowTitle("Line profile fit")
        self.host = host
        self.active = False
        self.spec, self.peaks, self.result = None, [], None
        self.data_color, self.fit_color = DEFAULT_DATA_COLOR, DEFAULT_FIT_COLOR
        self._cid, self._xlim_cid, self._view = None, None, None
        self._press, self._message = None, ""
        self._redraw_timer = QtCore.QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(250)
        self._redraw_timer.timeout.connect(lambda: self.draw(keep_view=True))

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.spec_label = QtWidgets.QLabel()
        self.spec_label.setWordWrap(True)
        self.spec_label.setStyleSheet("font-weight: bold; color: #1a5fb4;")
        lay.addWidget(self.spec_label)

        g = QtWidgets.QGroupBox("Colors")
        row = QtWidgets.QHBoxLayout(g)
        self.b_data_color = QtWidgets.QPushButton("Spectrum")
        self.b_fit_color = QtWidgets.QPushButton("Fit")
        self.b_data_color.clicked.connect(lambda: self.pick_color("data"))
        self.b_fit_color.clicked.connect(lambda: self.pick_color("fit"))
        row.addWidget(self.b_data_color)
        row.addWidget(self.b_fit_color)
        lay.addWidget(g)
        self._show_colors()

        g = QtWidgets.QGroupBox("Line profile")
        f = QtWidgets.QFormLayout(g)
        self.profile = QtWidgets.QComboBox()
        for key, (label, _b, _d) in LS.PROFILES.items():
            self.profile.addItem(label, key)
        for i in range(self.profile.count()):
            self.profile.setItemData(i, self.profile.itemText(i),
                                     qenum(Qt, "ItemDataRole", "ToolTipRole"))
        compact(self.profile)
        self.profile.currentIndexChanged.connect(lambda _i: self._profile_changed())
        f.addRow("Function:", self.profile)
        self.delta = QtWidgets.QDoubleSpinBox()
        self.delta.setRange(0.001, 1000)
        self.delta.setDecimals(3)
        self.delta.setValue(LS.START_DELTA_PPM)
        self.delta.setSuffix(" ppm")
        self.delta.setMinimumWidth(60)
        self.delta.setToolTip("Starting splitting of the doublets: each component at "
                              "± delta × 1e-6 × center (fitted between 0 and "
                              f"{LS.MAX_DELTA_FACTOR} × this value)")
        self.delta.valueChanged.connect(lambda _v: self.refit())
        self.delta_label = QtWidgets.QLabel("Splitting (start):")
        f.addRow(self.delta_label, self.delta)
        self.free_ratio = QtWidgets.QCheckBox("Free ratio (high/low)")
        self.free_ratio.setToolTip("Fit the amplitude ratio of the high and low frequency "
                                   "components (else 1)")
        self.free_ratio.toggled.connect(lambda _v: self.refit())
        f.addRow(self.free_ratio)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Trace")
        f = QtWidgets.QFormLayout(g)
        self.derivative = QtWidgets.QComboBox()
        for k, label in LS.DERIVATIVES.items():
            self.derivative.addItem(label, k)
        self.derivative.setToolTip("Normal profile, or its first or second derivative "
                                   "(second derivative negated: a line pointing up has a "
                                   "positive amplitude, as on 2f spectra)")
        compact(self.derivative, 10)
        self.derivative.currentIndexChanged.connect(lambda _i: (self._fm_enable(), self.refit()))
        f.addRow("Trace:", self.derivative)
        # frequency modulation: the 1f / 2f traces are the harmonics of the
        # line seen through the modulation, wider than the derivatives
        row = QtWidgets.QHBoxLayout()
        self.fm = QtWidgets.QDoubleSpinBox()
        self.fm.setDecimals(3)
        self.fm.setRange(0, 1e9)
        self.fm.setMinimumWidth(60)
        self.fm.setKeyboardTracking(False)
        self.fm.setToolTip("FM deviation of the radiation (mm-wave: at the output of the "
                           "multiplier, as written in the file headers; DFG: of the "
                           "difference frequency). The 1f / 2f trace is then the harmonic "
                           "of the line seen through the modulation, wider than the "
                           "derivative.")
        self.fm.valueChanged.connect(lambda _v: self._fm_edited())
        self.fm_unit = QtWidgets.QComboBox()
        self.fm_unit.addItem("kHz", 1.0)             # kHz per unit of the field
        self.fm_unit.addItem("MHz", 1000.0)
        self.fm_unit.addItem("cm-1", CM1_MHZ * 1000.0)
        self.fm_unit.currentIndexChanged.connect(lambda _i: self._fm_edited())
        # last choice for files without the deviation in their header: (value, unit, mode)
        self._fm_manual = (0.0, 0, "none")
        self._fm_from_header = False
        self._fm_from_header_hz = None
        self._fm_is_default = False     # the value is only the starting guess (DFG: 0.01 cm-1)
        self.fm_mode = QtWidgets.QComboBox()
        self.fm_mode.addItem("none (pure profile derivative)", "none")
        self.fm_mode.addItem("FM deviation fixed", "fixed")
        self.fm_mode.addItem("FM deviation fitted", "fitted")
        self.fm_mode.setToolTip(
            "None: the trace is the derivative of the profile (pure Gaussian, Lorentzian... "
            "derivative). Fixed: the harmonic of the modulated line, with the deviation "
            "given. Fitted: the deviation is fitted, starting from the value given (poorly "
            "determined when smaller than the line width).")
        compact(self.fm_mode, 10)
        self.fm_mode.currentIndexChanged.connect(lambda _i: self._fm_mode_changed())
        self.fm_mode_label = QtWidgets.QLabel("Modulation:")
        f.addRow(self.fm_mode_label, self.fm_mode)
        row.addWidget(self.fm, 1)
        row.addWidget(self.fm_unit)
        self.fm_label = QtWidgets.QLabel("FM deviation:")
        f.addRow(self.fm_label)
        f.addRow(row)
        self.fm_note = QtWidgets.QLabel()
        self.fm_note.setWordWrap(True)
        self.fm_note.setEnabled(False)
        f.addRow(self.fm_note)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Fit")
        f = QtWidgets.QFormLayout(g)
        self.baseline = QtWidgets.QComboBox()
        for key, label in (("none", "none"), ("constant", "constant"), ("linear", "linear"),
                           ("spline", "spline")):
            self.baseline.addItem(label, key)
        self.baseline.setCurrentIndex(1)
        self.baseline.setToolTip("Spline: a natural cubic spline through nodes equally spaced "
                                 "over the view, their values fitted with the lines (all the "
                                 "points of the view are then fitted)")
        self.baseline.currentIndexChanged.connect(
            lambda _i: (self._spline_enable(), self.refit()))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.baseline, 1)
        self.spline_n = QtWidgets.QSpinBox()
        self.spline_n.setRange(2, 50)
        self.spline_n.setValue(LS.SPLINE_NODES)
        self.spline_n.setSuffix(" nodes")
        self.spline_n.setKeyboardTracking(False)
        self.spline_n.setToolTip("Nodes of the spline baseline, equally spaced over the view "
                                 "(more nodes: a baseline that bends more; keep them well "
                                 "apart compared with the lines)")
        self.spline_n.valueChanged.connect(lambda _v: self.refit())
        row.addWidget(self.spline_n)
        f.addRow("Baseline:", row)
        self.same = QtWidgets.QCheckBox("Same width for all peaks")
        self.same.toggled.connect(lambda _v: self.refit())
        f.addRow(self.same)
        # Gaussian width fixed to the Doppler width of the molecule
        self.use_doppler = QtWidgets.QCheckBox("Gaussian FWHM = Doppler width")
        self.use_doppler.setToolTip(
            "Fix the Gaussian FWHM of each line to the Doppler width at its center, "
            "7.162e-7 \u00d7 center \u00d7 \u221a(T / M), from the mass M of the molecule "
            "(u) and the temperature T. Voigt: the Lorentzian part stays free (pressure, "
            "source linewidth...).")
        self.use_doppler.toggled.connect(lambda on: (self._doppler_enable(), self.refit()))
        f.addRow(self.use_doppler)
        row = QtWidgets.QHBoxLayout()
        self.mass = QtWidgets.QDoubleSpinBox()
        self.mass.setRange(1.0, 10000.0)
        self.mass.setDecimals(3)
        self.mass.setValue(32.026)
        self.mass.setSuffix(" u")
        self.mass.setToolTip("Mass of the molecule (u), e.g. 32.026 for CH3OH, 18.011 for H2O")
        self.temp = QtWidgets.QDoubleSpinBox()
        self.temp.setRange(1.0, 5000.0)
        self.temp.setDecimals(1)
        self.temp.setValue(296.0)
        self.temp.setSuffix(" K")
        self.temp.setToolTip("Temperature of the gas")
        for w in (self.mass, self.temp):
            w.setKeyboardTracking(False)
            w.setMinimumWidth(60)
            w.valueChanged.connect(lambda _v: self.refit())
        self.mass_label, self.temp_label = QtWidgets.QLabel("Mass:"), QtWidgets.QLabel("T:")
        row.addWidget(self.mass_label)
        row.addWidget(self.mass, 1)
        row.addWidget(self.temp_label)
        row.addWidget(self.temp, 1)
        f.addRow(row)
        self.direction = QtWidgets.QComboBox()
        for d in (0, 1, -1):
            self.direction.addItem("", d)
        self.direction.setToolTip("Direction of all the lines. From the clicks: a click above "
                                  "the baseline is a line pointing up (first derivatives: "
                                  "free). Forcing one direction helps with close doublets.")
        compact(self.direction, 10)
        self.direction.currentIndexChanged.connect(lambda _i: self.refit())
        f.addRow("Lines:", self.direction)
        row = QtWidgets.QHBoxLayout()
        self.auto_width = QtWidgets.QCheckBox("auto")
        self.auto_width.setChecked(True)
        self.auto_width.setToolTip("Starting width found from the data")
        self.width = QtWidgets.QDoubleSpinBox()
        self.width.setDecimals(6)
        self.width.setRange(1e-9, 1e9)
        self.width.setMinimumWidth(60)
        self.width.setValue(0.1)
        self.width.setEnabled(False)
        self.width.setKeyboardTracking(False)
        self.auto_width.toggled.connect(lambda on: (self.width.setEnabled(not on), self.refit()))
        self.width.valueChanged.connect(lambda _v: self.refit())
        row.addWidget(self.auto_width)
        row.addWidget(self.width, 1)
        self.width_label = QtWidgets.QLabel("Starting FWHM:")
        f.addRow(self.width_label)              # on its own line: narrow panels
        f.addRow(row)
        self.center_window = QtWidgets.QDoubleSpinBox()
        self.center_window.setRange(0.05, 10)
        self.center_window.setDecimals(2)
        self.center_window.setSingleStep(0.25)
        self.center_window.setValue(LS.CENTER_WINDOW)
        self.center_window.setPrefix("\u00b1 ")
        self.center_window.setSuffix(" \u00d7 FWHM")
        self.center_window.setKeyboardTracking(False)
        self.center_window.setToolTip("Each fitted center stays within this distance of its click, "
                                      "in units of the starting FWHM (0.5: a window one FWHM wide "
                                      "centered on the click), so that it cannot move to a "
                                      "neighbouring line")
        self.center_window.valueChanged.connect(lambda _v: self.refit())
        f.addRow("Center within:", self.center_window)
        row = QtWidgets.QHBoxLayout()
        b_fit = QtWidgets.QPushButton("Fit")
        b_fit.setToolTip("Fit again over the points in view and around every peak")
        b_fit.clicked.connect(self.refit)
        b_last = QtWidgets.QPushButton("Remove last")
        b_last.clicked.connect(self.remove_last)
        b_clear = QtWidgets.QPushButton("Reset")
        b_clear.setToolTip("Remove all the peaks and the fit (zooming keeps them)")
        b_clear.clicked.connect(self.clear_peaks)
        for b in (b_fit, b_last, b_clear):
            row.addWidget(b)
        f.addRow(row)
        self.show_lines = QtWidgets.QCheckBox("Show individual traces")
        self.show_lines.setToolTip("Draw each fitted line alone (on the fitted baseline); "
                                   "they are also saved with the results")
        self.show_lines.toggled.connect(lambda _v: self.draw(keep_view=True))
        f.addRow(self.show_lines)
        # where the noise of the SNR is measured (on the residuals: a blue box there)
        self._noise_win = None           # (lo, hi) set by the user; None: automatic
        self._noise_selector = None
        row = QtWidgets.QHBoxLayout()
        self.noise_lo, self.noise_hi = QtWidgets.QDoubleSpinBox(), QtWidgets.QDoubleSpinBox()
        for sb in (self.noise_lo, self.noise_hi):
            sb.setDecimals(6)
            sb.setRange(-1e12, 1e12)
            sb.setKeyboardTracking(False)
            sb.setMinimumWidth(60)
            sb.valueChanged.connect(lambda _v: self._noise_spin_changed())
            row.addWidget(sb, 1)
        b_sel = QtWidgets.QPushButton("Select")
        b_sel.setToolTip("Drag on the residuals plot to choose where the noise is measured")
        b_sel.clicked.connect(self.select_noise_window)
        b_auto = QtWidgets.QPushButton("Auto")
        b_auto.setToolTip("The longest stretch of the view away from all the lines")
        b_auto.clicked.connect(lambda: self.set_noise_window(None))
        for b in (b_sel, b_auto):
            b.setMaximumWidth(70)
            row.addWidget(b)
        self.noise_label = QtWidgets.QLabel("Noise window (SNR):")
        self.noise_label.setToolTip(
            "The noise of the SNR is the rms of the residuals in this window (blue box on "
            "the residuals plot), the full extent of the lines left out. Choose a quiet "
            "part: residual oscillations next to the lines would overestimate it.")
        f.addRow(self.noise_label)
        f.addRow(row)
        hint = QtWidgets.QLabel("Zoom on the lines, then click on each peak (right click on "
                                "a peak: remove it), also with the zoom tool on: a click "
                                "picks, a drag zooms. Zooming keeps the peaks and the fit "
                                "(Reset clears them); a new fit covers the view and every "
                                "peak.")
        hint.setWordWrap(True)
        hint.setEnabled(False)
        f.addRow(hint)
        lay.addWidget(g)

        # automatic: every line found by the peak finder, fitted with the settings above
        g = QtWidgets.QGroupBox("Fit all lines")
        f = QtWidgets.QFormLayout(g)
        self.all_scope = QtWidgets.QComboBox()
        self.all_scope.addItem("the range in view", "view")
        self.all_scope.addItem("the whole spectrum", "all")
        compact(self.all_scope, 10)
        f.addRow("Search in:", self.all_scope)
        self.all_snr = QtWidgets.QDoubleSpinBox()
        self.all_snr.setRange(1.0, 1000.0)
        self.all_snr.setDecimals(1)
        self.all_snr.setValue(10.0)
        self.all_snr.setToolTip("Lines kept when they stand out from the troughs around "
                                "them (their prominence) by this many times the "
                                "point-to-point noise: independent of the baseline, raw "
                                "scans with a drift work as well")
        f.addRow("SNR threshold:", self.all_snr)
        self.all_side = QtWidgets.QComboBox()
        for text, key in (("automatic", "auto"), ("up", "high"), ("down", "low")):
            self.all_side.addItem(text, key)
        self.all_side.setToolTip("Side where the lines point (first derivatives: up = up "
                                 "then down along X); automatic: from the data")
        compact(self.all_side, 10)
        f.addRow("Lines point:", self.all_side)
        row = QtWidgets.QHBoxLayout()
        self.all_imin, self.all_imax = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
        for e, ph in ((self.all_imin, "min"), (self.all_imax, "max")):
            e.setPlaceholderText(ph + " (none)")
            e.setMinimumWidth(50)
            e.setToolTip("Only the lines whose intensity (height of the trace at the line) "
                         "lies between min and max are fitted, e.g. 0.3 - 0.9 on a "
                         "transmittance: no saturated or very weak lines. Empty: no limit. "
                         "(Not used for first derivative traces.)")
            row.addWidget(e, 1)
        f.addRow("Intensity:", row)
        self.all_doppler = QtWidgets.QCheckBox("Starting FWHM = Doppler width")
        self.all_doppler.setChecked(True)
        self.all_doppler.setToolTip("The FWHM expected from Doppler broadening only, "
                                    "7.162e-7 x center x sqrt(T / M): the starting width of "
                                    "every line (and the distance under which lines are "
                                    "fitted together). Unticked: the starting FWHM above")
        f.addRow(self.all_doppler)
        row = QtWidgets.QHBoxLayout()
        self.all_mass = QtWidgets.QDoubleSpinBox()
        self.all_mass.setRange(1.0, 10000.0)
        self.all_mass.setDecimals(3)
        self.all_mass.setValue(32.026)
        self.all_mass.setSuffix(" u")
        self.all_mass.setToolTip("Mass of the molecule (u), e.g. 16.031 for CH4, 32.026 for "
                                 "CH3OH, 18.011 for H2O")
        self.all_temp = QtWidgets.QDoubleSpinBox()
        self.all_temp.setRange(1.0, 5000.0)
        self.all_temp.setDecimals(1)
        self.all_temp.setValue(296.0)
        self.all_temp.setSuffix(" K")
        for w in (self.all_mass, self.all_temp):
            w.setMinimumWidth(60)
        row.addWidget(QtWidgets.QLabel("Mass:"))
        row.addWidget(self.all_mass, 1)
        row.addWidget(QtWidgets.QLabel("T:"))
        row.addWidget(self.all_temp, 1)
        f.addRow(row)
        self.all_doppler.toggled.connect(lambda on: (self.all_mass.setEnabled(on),
                                                     self.all_temp.setEnabled(on)))
        self.all_saturated = QtWidgets.QCheckBox("Skip saturated lines (flat bottom)")
        self.all_saturated.setToolTip("Lines whose extreme is flat over several points: their "
                                      "profile cannot be fitted")
        f.addRow(self.all_saturated)
        self.all_max = QtWidgets.QSpinBox()
        self.all_max.setRange(1, 5000)
        self.all_max.setValue(300)
        self.all_max.setToolTip("At most this many lines (the most significant first)")
        f.addRow("At most:", self.all_max)
        b_all = QtWidgets.QPushButton("Find and fit all lines")
        b_all.setToolTip("Replaces the lines clicked so far. Lines a few widths apart are "
                         "fitted together, then everything once more; remove lines with "
                         "\u2715 in the table, add missed ones by clicking")
        b_all.clicked.connect(self.fit_all)
        f.addRow(b_all)
        lay.addWidget(g)

        # results: shown below the plots by the host (set_below_plot), plots : results = 3 : 1
        g = QtWidgets.QWidget()          # (no title: the table speaks for itself)
        gl = QtWidgets.QHBoxLayout(g)
        gl.setContentsMargins(0, 4, 0, 0)
        self.table = QtWidgets.QTableWidget(0, 0)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(60)
        self.table.setEditTriggers(qenum(QtWidgets.QAbstractItemView, "EditTrigger",
                                         "NoEditTriggers"))
        gl.addWidget(self.table, 1)
        side = QtWidgets.QVBoxLayout()
        # the fit settings and global results: a two-column table that scrolls
        self.summary = QtWidgets.QTextBrowser()
        self.summary.setMinimumWidth(340)
        self.summary.setMaximumWidth(460)
        self.summary.setOpenLinks(False)
        self.summary.setFrameShape(qenum(QtWidgets.QFrame, "Shape", "StyledPanel"))
        self.summary.setVerticalScrollBarPolicy(qenum(Qt, "ScrollBarPolicy",
                                                      "ScrollBarAsNeeded"))
        side.addWidget(self.summary, 1)
        row = QtWidgets.QHBoxLayout()
        b_copy = QtWidgets.QPushButton("Copy")
        b_copy.setToolTip("Copy the results (tab-separated) to the clipboard")
        b_copy.clicked.connect(self.copy_results)
        b_save = QtWidgets.QPushButton("Save…")
        b_save.setToolTip("Results, fit trace, residuals and individual lines (Processed folder)")
        b_save.clicked.connect(self.save_results)
        row.addWidget(b_copy)
        row.addWidget(b_save)
        side.addLayout(row)
        gl.addLayout(side)
        self.below_plot = g
        g.hide()

        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        row = QtWidgets.QHBoxLayout()
        self.btn_keep = QtWidgets.QPushButton("Keep and close")
        self.btn_keep.setToolTip("Save the fitted lines as a peak list (added to the Files list, "
                                 "drawn as vertical lines), then close")
        self.btn_keep.clicked.connect(self.keep_and_close)
        self.btn_cancel = QtWidgets.QPushButton("Close")
        self.btn_cancel.setToolTip("Close without saving the peak list")
        self.btn_cancel.clicked.connect(lambda: self.host.tool_finished(self, False))
        info = QtWidgets.QToolButton()
        info.setText("\u24d8")
        info.setAutoRaise(True)
        info.setToolTip("What does Keep and close do?")
        info.clicked.connect(lambda: QtWidgets.QMessageBox.information(
            self, "Keep and close", KEEP_INFO))
        row.addWidget(self.btn_keep, 1)
        row.addWidget(self.btn_cancel, 1)
        row.addWidget(info)
        lay.addLayout(row)
        lay.addStretch()
        self._profile_changed(refit=False)
        self._fm_enable()
        self._spline_enable()

    # ------------------------------------------------------------- host interface
    def spectrum(self):
        raise NotImplementedError

    def default_save_path(self):
        return f"fit_{self.range_tag()}.txt"

    def range_tag(self):
        """Spectral range of the fit for the file names, e.g. 254.598-254.6693cm-1."""
        r = self.result
        if r is None or "range" not in r:
            return ""
        lo, hi = r["range"]
        unit = self.unit().replace("\u00b5", "u").replace("/", "")
        return f"{lo:.8g}-{hi:.8g}{unit}"

    def header_fm_hz(self):
        """FM deviation (Hz) written in the header of the file, or None."""
        return None

    def header_harmonic(self):
        """Detection harmonic of the fitted channel (1 or 2) from the file
        header, or None: sets the default trace (first / second derivative)."""
        return None

    # ------------------------------------------------------------- FM deviation
    def _fm_units(self):
        """Display units per unit of the FM field (kHz or MHz); None when the
        plot unit is not linear in frequency (wavelength)."""
        u = self.unit()
        per_khz = (1e-3 / FREQ_UNITS_MHZ[u] if u in FREQ_UNITS_MHZ else
                   1e-3 / CM1_MHZ if u == "cm-1" else None)
        return None if per_khz is None else per_khz * self.fm_unit.currentData()

    def fm_mode_key(self):
        return self.fm_mode.currentData()

    def _set_fm_mode(self, mode):
        self.fm_mode.blockSignals(True)
        self.fm_mode.setCurrentIndex(self.fm_mode.findData(mode))
        self.fm_mode.blockSignals(False)
        self._fm_widgets()

    def _fm_widgets(self):
        used = self.fm_mode_key() != "none"
        for w in (self.fm, self.fm_unit):
            w.setEnabled(used)

    def _remember_manual(self):
        if not self._fm_from_header:     # for the next file without a header value
            self._fm_touched = True      # (the user's choice replaces the default)
            self._fm_manual = (self.fm.value(), self.fm_unit.currentIndex(), self.fm_mode_key())

    def _fm_edited(self):
        self._fm_is_default = False      # typed: used as it is
        if self.fm_mode_key() == "none" and self.fm.value() > 0:
            self._set_fm_mode("fixed")   # typing a deviation uses it
        self._remember_manual()
        self._set_fm_note()
        self.refit()

    def _fm_mode_changed(self):
        self._fm_widgets()
        self._remember_manual()
        self._set_fm_note()
        self.refit()

    def _set_fm_note(self):
        hz, mode = self._fm_from_header_hz, self.fm_mode_key()
        if mode == "none":
            text = ("Pure profile derivative (no modulation)"
                    + (f"; the file header gives {hz / 1e3:g} kHz" if hz else ""))
        elif hz:
            text = f"From the file header: {hz / 1e3:g} kHz" + (", fitted from it"
                                                                 if mode == "fitted" else "")
        elif self._fm_is_default and mode == "fitted":
            text = "Not in the file header: fitted, starting from 0.01 cm-1"
        else:
            text = ("Fitted, starting from this value" if mode == "fitted" else
                    "Fixed to this value") + " (kept for the next files)"
        self.fm_note.setText(text)

    def _direction_labels(self):
        first = self.derivative.currentData() == 1
        labels = (["free", "all up then down", "all down then up"] if first else
                  ["from the clicks", "all pointing up", "all pointing down"])
        for i, text in enumerate(labels):
            self.direction.setItemText(i, text)

    def _fm_enable(self):
        self._direction_labels()
        on = self._fm_units() is not None and self.derivative.currentData() in (1, 2)
        for w in (self.fm, self.fm_unit, self.fm_mode, self.fm_mode_label, self.fm_label,
                  self.fm_note):
            w.setVisible(on)

    def fm_value(self):
        """FM deviation in the display unit (0: no modulation)."""
        k = self._fm_units()
        if not k or self.derivative.currentData() not in (1, 2) or self.fm_mode_key() == "none":
            return 0.0
        return self.fm.value() * k

    def selected(self):          # nothing is hidden: the fit writes no spectrum
        return []

    def prepare(self):
        return False

    # ------------------------------------------------------------- opening
    def open(self):
        # the spectral region shown in the main plot: the fit tab opens on it
        axes = self.host.figure.axes
        self._start_xlim = tuple(sorted(axes[0].get_xlim())) if axes else None
        self.spec = self.spectrum()
        self.peaks, self.result, self._view = [], None, None
        self._warm = None
        self._noise_win = None           # a new spectrum: automatic noise window
        self.active = True
        self.status.setText("")
        if self.spec is None:
            self.spec_label.setText("Select a spectrum in the Files list first.")
        else:
            x = self.spec["x"]
            self.spec_label.setText(f"{self.spec['label']}<br><span style='font-weight:normal'>"
                                    f"{x.size} points, {x[0]:.8g} – {x[-1]:.8g} "
                                    f"{self.unit()}</span>")
            step = float(np.median(np.abs(np.diff(x)))) if x.size > 1 else 1.0
            unit = self.unit()        # default starting FWHM: 1 MHz (mm-wave), 0.001 cm-1
            given = unit in FREQ_UNITS_MHZ or unit == "cm-1"
            for w in (self.width, self.auto_width):
                w.blockSignals(True)
            self.width.setValue(DEFAULT_WIDTH_MHZ / FREQ_UNITS_MHZ[unit] if unit in FREQ_UNITS_MHZ
                                else DEFAULT_WIDTH_CM if unit == "cm-1" else 10 * step)
            self.auto_width.setChecked(not given)
            self.width.setEnabled(given)
            for w in (self.width, self.auto_width):
                w.blockSignals(False)
        self.width_label.setText(f"Starting FWHM ({self.unit()}):")
        harm = self.header_harmonic() if self.spec is not None else None
        if harm in (1, 2) and self.derivative.isEnabled():     # (not Blackman-Harris)
            self.derivative.blockSignals(True)
            self.derivative.setCurrentIndex(self.derivative.findData(harm))
            self.derivative.blockSignals(False)
        hz = self.header_fm_hz() if self.spec is not None else None
        for w in (self.fm, self.fm_unit):
            w.blockSignals(True)
        default = None
        if hz:                           # the header value, used as it is
            self.fm_unit.setCurrentIndex(0 if hz < 1e6 else 1)
            self.fm.setValue(hz / 1e3 / self.fm_unit.currentData())
            mode = "fixed"
        else:                            # (e.g. DFG scans: the last choice, or the default)
            manual = self._fm_manual
            default = None
            if not manual[0] and manual[2] == "none" and not getattr(self, "_fm_touched", False):
                default = self.default_fm()
            if default:                  # a guess: fitted, starting from it
                manual = (default[0], default[1], "fitted")
            self.fm_unit.setCurrentIndex(manual[1])
            self.fm.setValue(manual[0])
            mode = manual[2]
        self._fm_from_header = bool(hz)
        self._fm_from_header_hz = hz
        self._fm_is_default = bool(not hz and default)
        for w in (self.fm, self.fm_unit):
            w.blockSignals(False)
        self._set_fm_mode(mode)
        self._set_fm_note()
        self._fm_enable()
        if self._cid is None:      # a click = press and release without moving (zoom on or off)
            self._cid = (self.host.canvas.mpl_connect("button_press_event", self._on_press),
                         self.host.canvas.mpl_connect("button_release_event", self._on_click))
        self._show_table()
        self.draw()

    def unit(self):
        return getattr(self.host, "display_unit", "")

    def close_tool(self):
        self.active = False
        if self._cid is not None:
            for cid in self._cid:
                self.host.canvas.mpl_disconnect(cid)
            self._cid = None
        self._redraw_timer.stop()

    # ------------------------------------------------------------- settings
    def _profile_changed(self, refit=True):
        key = self.profile.currentData()
        doublet = LS.PROFILES[key][2]
        for w in (self.delta, self.delta_label, self.free_ratio):
            w.setVisible(doublet)
        bh = LS.PROFILES[key][1] == "bh"        # magnitude spectra: normal trace only
        self.derivative.blockSignals(True)
        if bh:
            self.derivative.setCurrentIndex(0)
        self.derivative.setEnabled(not bh)
        self.derivative.setToolTip("Blackman-Harris profiles describe FFT magnitude spectra: "
                                   "normal trace only" if bh else
                                   "Normal profile, or its first or second derivative "
                                   "(e.g. frequency-modulated spectra)")
        self.derivative.blockSignals(False)
        self._doppler_enable()
        if refit:
            self.refit()

    def _doppler_enable(self):
        gauss = LS.PROFILES[self.profile.currentData()][1] in LS.GAUSS_WIDTH
        self.use_doppler.setVisible(gauss)
        on = gauss and self.use_doppler.isChecked()
        for w in (self.mass, self.temp, self.mass_label, self.temp_label):
            w.setVisible(on)

    def doppler_value(self):
        if self.use_doppler.isChecked() and \
                LS.PROFILES[self.profile.currentData()][1] in LS.GAUSS_WIDTH:
            return LS.doppler_factor(self.mass.value(), self.temp.value())
        return None

    def _doppler_check(self, xs, ys, peaks, args):
        """Gaussian fixed to the Doppler width: compare with a fit of a free
        width; lines much wider than Doppler need a Voigt (Lorentzian part)."""
        self._doppler_note = ""
        model = self.result["model"]
        if not model.doppler or model.base != "gauss":
            return
        free = dict(args, doppler=None, fit_fm=False,
                    fm=abs(self.result["values"].get(("shared", LS.FM_NAME), args["fm"])))
        try:
            r = LS.fit(xs, ys, peaks, **free)
        except ValueError:
            return
        m, p = r["model"], r["params"]
        ratios = []
        for i in range(m.n):
            w = abs(m.peak_params(p, i)[2][0])
            ratios.append(w / (model.doppler * abs(m.value(p, (i, "Center")))))
        worst = max(ratios) if ratios else 1.0
        if worst > 1.5 and r["rms"] < 0.8 * self.result["rms"]:
            self._doppler_note = (
                f"The lines are up to {worst:.1f}\u00d7 wider than the Doppler width (a free "
                f"Gaussian fits better: rms {r['rms']:.3g} instead of "
                f"{self.result['rms']:.3g}): the extra width is not Doppler (pressure, source "
                f"linewidth...). Choose the Voigt profile: Gaussian = Doppler, Lorentzian "
                f"fitted.")

    def _spline_enable(self):
        self.spline_n.setVisible(self.baseline.currentData() == "spline")

    def baseline_value(self):
        b = self.baseline.currentData()
        return f"spline{self.spline_n.value()}" if b == "spline" else b

    def default_fm(self):
        """(value, unit index) of the FM deviation of a file without it in its
        header (subclasses: e.g. DFG scans), or None."""
        return None

    def _show_colors(self):
        for b, c in ((self.b_data_color, self.data_color), (self.b_fit_color, self.fit_color)):
            fg = "white" if QtGui.QColor(c).lightness() < 128 else "black"
            b.setStyleSheet(f"background-color: {c}; color: {fg};")

    def pick_color(self, which):
        cur = self.data_color if which == "data" else self.fit_color
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(cur), self, "Color")
        if c.isValid():
            if which == "data":
                self.data_color = c.name()
            else:
                self.fit_color = c.name()
            self._show_colors()
            self.draw(keep_view=True)

    # ------------------------------------------------------------- peaks
    def _on_press(self, event):
        self._press = (event.x, event.y, event.button)

    def _on_click(self, event):
        """Release: a click if the mouse did not move (a drag zooms or pans)."""
        press, self._press = self._press, None
        if not self.active or getattr(self.host, "tool", None) is not self or self.spec is None:
            return
        if press is None or event.x is None or press[2] != event.button \
                or abs(event.x - press[0]) >= 4 or abs(event.y - press[1]) >= 4:
            return
        axes = self.host.figure.axes
        if not axes or event.inaxes is not axes[0] or event.xdata is None:
            return
        if event.button == 1:              # where (and how high) the user clicked
            self.peaks.append((float(event.xdata), float(event.ydata)))
            self.peaks.sort(key=lambda p: p[0])
            self.refit()
        elif event.button == 3 and self.peaks:
            i = self.peak_near(event)
            if i is not None:
                self._remove_menu(i)

    def peak_positions(self):
        """Position of each peak: its fitted center, else its click."""
        pos = [p[0] for p in self.peaks]
        r = self.result
        if r is not None and r.get("clicks") == pos:
            for k in range(len(pos)):
                v = r.get("values", {}).get((k, "Center"))
                if v is not None and np.isfinite(v):
                    pos[k] = float(v)
        return pos

    def peak_near(self, event, pixels=PICK_PIXELS):
        """Index of the peak (fitted center or click) closest to the mouse along
        x, if within `pixels`; None otherwise."""
        ax = self.host.figure.axes[0]
        best, dist = None, pixels
        for k, (c, pos) in enumerate(zip(self.peaks, self.peak_positions())):
            for xv in {c[0], pos}:
                d = abs(ax.transData.transform((xv, 0))[0] - event.x)
                if d <= dist:
                    best, dist = k, d
        return best

    def _remove_menu(self, i):
        """Context menu of a peak: remove it (and fit the others again)."""
        menu = QtWidgets.QMenu(self)
        x0 = self.peak_positions()[i]
        act = menu.addAction(f"Remove peak ({x0:.10g} {self.unit()})")
        chosen = menu.exec(QtGui.QCursor.pos()) if hasattr(menu, "exec") else \
            menu.exec_(QtGui.QCursor.pos())
        if chosen is act:
            self.remove_peak(i)

    def remove_peak(self, i):
        if 0 <= i < len(self.peaks):
            del self.peaks[i]
            self.refit()

    def remove_last(self):
        if self.peaks:
            self.peaks.pop()
            self.refit()

    def clear_peaks(self):
        self.peaks, self.result = [], None
        self.status.setText("")
        self._show_table()
        self.draw(keep_view=True)

    # ------------------------------------------------------------- fit
    def view_range(self):
        axes = self.host.figure.axes
        if axes:
            lo, hi = axes[0].get_xlim()
            return min(lo, hi), max(lo, hi)
        x = self.spec["x"]
        return float(x[0]), float(x[-1])

    def fit_range(self):
        """Points of the fit: the view, widened to the range of the previous fit
        and to every peak (zooming in does not drop the peaks out of view)."""
        lo, hi = self.view_range()
        pad = 0.05 * (hi - lo)
        if self.result is not None and "range" in self.result:
            lo, hi = min(lo, self.result["range"][0]), max(hi, self.result["range"][1])
        pos = [p[0] for p in self.peaks]
        if pos:
            lo, hi = min(lo, min(pos) - pad), max(hi, max(pos) + pad)
        x = self.spec["x"]
        return max(lo, float(np.min(x))), min(hi, float(np.max(x)))

    def refit(self):
        if not self.active or self.spec is None:
            return
        if not self.peaks:
            self.result = None
            self._show_table()
            self.draw(keep_view=True)
            return
        lo, hi = self.fit_range()
        x, y = self.spec["x"], self.spec["y"]
        sel = (x >= lo) & (x <= hi)
        self._message = ""
        if sel.sum() > MAX_FIT_POINTS:
            self._message = (f"Zoom in on the lines to fit ({sel.sum():,} points to fit, "
                             f"at most {MAX_FIT_POINTS:,})")
            self.status.setText(self._message)
            self.result = None
            self._show_table()
            self.draw(keep_view=True)
            return
        args = self.fit_args([p[1] for p in self.peaks])
        if args["width"] and args["width"] > 0.2 * (hi - lo):   # e.g. a wrong unit
            args["width"] = None
            self._message = (f"The starting FWHM ({self.width.value():g} {self.unit()}) is "
                             f"wider than a fifth of the view: estimated from the data "
                             f"instead (check the unit of the file)")
        xs, ys, peaks = x[sel], y[sel], [p[0] for p in self.peaks]
        start = self._warm_start(args)

        def job():
            r = LS.fit(xs, ys, peaks, start=start, **args)
            m = r["model"]
            if m.fit_fm:          # an FM deviation the data do not determine makes the
                j = m.names.index(("shared", LS.FM_NAME))      # other errors meaningless
                if not r["errors"][j] < abs(r["params"][j]):
                    plain = LS.fit(xs, ys, peaks, **dict(args, fm=0.0, fit_fm=False))
                    plain["fm_undetermined"] = (abs(r["params"][j]), r["errors"][j])
                    return plain
            return r
        run = getattr(self.host, "run_busy", None)
        try:
            self.result = run("Fitting…", job) if run else job()
            self.result["range"] = (lo, hi)
            self.result["clicks"] = list(peaks)
            self.result["settings"] = args
            self._remember_fit(args)
            self._noise_away_from_lines()
            self._doppler_check(xs, ys, peaks, args)
            notes = [n for n in (self._message, getattr(self, "_doppler_note", "")) if n]
            self.status.setText(
                " ".join(notes) if self.result["success"] else
                f"The fit did not converge: {self.result['message']}")
        except ValueError as e:
            self.result = None
            self.status.setText(f"Cannot fit: {e}")
        self._show_table()
        self.draw(keep_view=True)

    def fit_args(self, levels=None):
        """Settings of the fit (LS.fit keyword arguments)."""
        return dict(profile=self.profile.currentData(),
                    derivative=self.derivative.currentData(),
                    width=None if self.auto_width.isChecked() else self.width.value(),
                    same_width=self.same.isChecked(), baseline=self.baseline_value(),
                    free_ratio=self.free_ratio.isChecked(), delta_ppm=self.delta.value(),
                    center_window=self.center_window.value(),
                    levels=levels, fm=self.fm_value(),
                    fit_fm=self.fm_mode_key() == "fitted" and self.fm_value() > 0,
                    direction=self.direction.currentData(), doppler=self.doppler_value())

    @staticmethod
    def value_of(edit):
        try:
            return float(edit.text().replace(",", "."))
        except ValueError:
            return None

    # ------------------------------------------------------------- all the lines
    def fit_all(self):
        """Find every line (peak finder of the calibration) in the view or the
        whole spectrum, fit the groups of close lines one by one, then all the
        lines together starting from these fits (the usual table follows)."""
        if not self.active or self.spec is None:
            return
        x, y = self.spec["x"], self.spec["y"]
        if self.all_scope.currentData() == "all":
            lo, hi = float(x[0]), float(x[-1])
            axes = self.host.figure.axes
            if axes:                       # the fit uses the points in view
                axes[0].set_xlim(lo, hi)
        else:
            lo, hi = self.view_range()
        sel = (x >= lo) & (x <= hi)
        if sel.sum() > MAX_FIT_POINTS:
            self.status.setText(f"{sel.sum():,} points: zoom in (at most {MAX_FIT_POINTS:,}) "
                                "or search in the range in view.")
            return
        xs, ys = x[sel], y[sel]
        deriv = self.derivative.currentData()
        lines, n_sat = AF.find_lines(xs, ys, deriv, self.all_snr.value(),
                                     self.all_side.currentData(),
                                     skip_saturated=self.all_saturated.isChecked(),
                                     max_lines=self.all_max.value())
        n_found = len(lines)
        lims = [self.value_of(e) for e in (self.all_imin, self.all_imax)]
        if deriv != 1 and any(v is not None for v in lims):     # intensity of the lines
            lo_i = lims[0] if lims[0] is not None else -np.inf
            hi_i = lims[1] if lims[1] is not None else np.inf
            lines = [(p, h) for p, h in lines if lo_i <= h <= hi_i]
        if not lines:
            self.status.setText(f"No line found ({n_found} before the intensity limits): "
                                "lower the SNR threshold, widen the intensity limits, or "
                                "check the side where the lines point.")
            return
        args = self.fit_args()
        if self.all_doppler.isChecked():        # start from the Doppler width
            k = LS.doppler_factor(self.all_mass.value(), self.all_temp.value())
            args["width"] = k * float(np.median([abs(p) for p, _h in lines]))
        w0 = AF.start_width(xs, ys, lines, args["width"])
        fm = args["fm"] or 0.0
        grp = AF.groups(lines, w0, fm)

        min_snr = min(AF.MIN_FIT_SNR, self.all_snr.value())

        def job():
            out = AF.fit_groups(xs, ys, lines, args, w0, fm, min_snr=min_snr)
            return out[0], out[1], out[2], out[5]
        run = getattr(self.host, "run_busy", None)
        try:
            fitted, shared, failed, rejected = (run(f"Fitting {len(lines)} lines\u2026", job)
                                                if run else job())
        except Exception as e:  # noqa: BLE001
            self.status.setText(f"Cannot fit the lines: {e}")
            return
        if not fitted:
            self.status.setText("None of the lines could be fitted.")
            return
        # the lines as clicks, the fits of the groups as the start of the final fit
        self.peaks = sorted(fitted, key=lambda t: t[0])
        self.result = None
        self._warm = {"sig": self._signature(self.fit_args()), "lines": fitted,
                      "shared": shared}
        self.refit()
        n_final, n_broad = self.drop_false_lines(w0, min_snr)
        n_rej = len(rejected) + n_final
        note = (f"{n_found} line(s) found, {len(lines)} within the intensity limits, "
                f"{len(grp)} group(s) fitted"
                + (f", {n_rej} rejected (not lines: fitted depth unlike the data, too weak, "
                   f"narrow or broad, undetermined)" if n_rej else "")
                + (f" (starting FWHM {args['width']:.3g} {self.unit()}, Doppler)"
                   if self.all_doppler.isChecked() else "")
                + (f", {failed} not fitted" if failed else "")
                + (f", {n_sat} saturated line(s) skipped" if n_sat else "") + "."
                + (f" {n_broad} line(s) much broader in the fit of all the lines: the baseline "
                   f"does not follow the data over this range (correct the baseline first, "
                   f"or use a spline baseline, or fit a smaller range)."
                   if n_broad > max(2, len(self.peaks) // 10) else ""))
        self.status.setText(note + (" " + self.status.text() if self.status.text() else ""))

    FINAL_REJECT = ("narrower than one point", "center not determined")

    def drop_false_lines(self, width, min_snr, rounds=3):
        """Final fit of all the lines: remove the lines put between two points
        or whose center is not determined (autofit.check_lines; the other tests
        were made in the fits of the groups, whose baselines are local: one
        baseline for a whole raw scan broadens the lines instead) and fit again.
        Returns (number removed, number of lines much broader than the others)."""
        removed, broad = 0, 0
        for _r in range(rounds):
            r = self.result
            if r is None or not self.peaks or len(self.peaks) != r["model"].n:
                break
            lo, hi = r["range"]
            x, y = self.spec["x"], self.spec["y"]
            m = (x >= lo) & (x <= hi)
            found = AF.check_lines(x[m], y[m], r, AF._noise(y[m]), min_snr, ref_width=width,
                                   depth=False)
            broad = sum(1 for why in found.values() if why == "too broad")
            bad = {i for i, why in found.items() if why in self.FINAL_REJECT}
            if not bad:
                break
            self.peaks = [p for k, p in enumerate(sorted(self.peaks, key=lambda t: t[0]))
                          if k not in bad]
            removed += len(bad)
            self.refit()
        return removed, broad

    # ------------------------------------------------------------- refits
    @staticmethod
    def _signature(args):
        """Settings that change the model (a refit with other settings starts anew)."""
        keys = ("profile", "derivative", "same_width", "baseline", "free_ratio", "fit_fm",
                "direction", "doppler", "width", "delta_ppm", "center_window")
        sig = tuple((k, args.get(k)) for k in keys)
        return sig if args.get("fit_fm") else sig + (("fm", args.get("fm")),)

    def _remember_fit(self, args):
        """The fitted values of each clicked line (lines are in order of
        frequency, as the clicks): the next fit starts from them."""
        vals = self.result["values"]
        clicks = sorted(self.peaks, key=lambda p: p[0])
        self._warm = {"sig": self._signature(args),
                      "lines": {c: {n: v for (who, n), v in vals.items() if who == k}
                                for k, c in enumerate(clicks)},
                      "shared": {key: v for key, v in vals.items()
                                 if not isinstance(key[0], int)}}

    def _warm_start(self, args):
        """Starting values from the previous fit for the lines clicked before
        (a new line is searched from its click); None: no previous fit."""
        warm = getattr(self, "_warm", None)
        if not warm or warm["sig"] != self._signature(args):
            return None
        start = {}
        for k, c in enumerate(sorted(self.peaks, key=lambda p: p[0])):
            for name, v in warm["lines"].get(c, {}).items():
                start[(k, name)] = v
        if not start:
            return None
        start.update(warm["shared"])
        return start

    # ------------------------------------------------------------- results
    def result_rows(self):
        """(column titles, rows of strings) of the fitted peaks."""
        r = self.result
        if r is None:
            return [], []
        model, p, err = r["model"], r["params"], r["errors"]
        names = ["Center"] + ["Amplitude"] + list(model.width_names)
        if model.doublet:
            names.append("Delta (ppm)")
            if model.free_ratio:
                names.append("Ratio high/low")
        u = self.unit()
        heads = ["#"]
        for n in names:
            unit = f" ({u})" if n == "Center" or n.startswith("FWHM") else ""
            heads += [n + unit, "±"]
        heads += ["SNR", "Check"]
        rows = []
        order = np.argsort([model.value(p, (i, "Center")) for i in range(model.n)])
        for k, i in enumerate(order):
            row = [str(k + 1)]
            for n in names:
                key = ("shared", n) if (model.same and n not in ("Center", "Amplitude",
                                                                  "Ratio high/low")) else (i, n)
                if key in model.names:
                    j = model.names.index(key)
                    row += list(fmt_pm(p[j], err[j]))
                else:                            # Doppler width: fixed, from the center
                    c = model.value(p, (i, "Center"))
                    row += [f"{model.doppler * abs(c):.6g}", "Doppler"]
            snr = self.line_snr(i)
            row.append(f"{snr:.1f}" if np.isfinite(snr) else "")
            row.append(self.line_check(i, snr))
            rows.append(row)
        return heads, rows

    def line_check(self, i, snr=None):
        """Doubtful fit of line i: width or centre not determined, weak line."""
        r = self.result
        model, p, err = r["model"], r["params"], r["errors"]
        notes = []
        x0, _amp, widths, _d, _ratio = model.peak_params(p, i)
        w = max(abs(v) for v in widths)
        for name in model.width_names:
            key = ("shared", name) if model.same else (i, name)
            if key in model.names:
                j = model.names.index(key)
                if not err[j] < abs(p[j]):
                    notes.append("width?")
                    break
        j = model.names.index((i, "Center"))
        if not err[j] < 0.5 * w:
            notes.append("centre?")
        if snr is not None and np.isfinite(snr) and snr < 3:
            notes.append("weak")
        return " ".join(notes)

    def _line_extents(self):
        """[(center, half extent)] of the fitted lines: +/- 2 FWHM (Gaussian,
        Blackman-Harris), 4 FWHM (Lorentzian wings), plus the FM deviation and
        the splitting of doublets."""
        r = self.result
        model, p = r["model"], r["params"]
        fm = abs(model.value(p, ("shared", LS.FM_NAME)) if model.fit_fm else model.fm)
        k = 4.0 if model.base in ("lorentz", "voigt") else 2.0
        out = []
        for i in range(model.n):
            x0, _amp, widths, delta, _ratio = model.peak_params(p, i)
            out.append((x0, k * max(abs(w) for w in widths) + 1.5 * fm
                        + (2 * abs(delta) * 1e-6 * abs(x0) if model.doublet else 0.0)))
        return out

    def _noise_away_from_lines(self, xs=None, ys=None):
        """Noise for the SNR: standard deviation of the residuals (data - fit)
        in the noise window, i.e. their rms about their mean (an offset of the
        baseline, not well fitted away from the lines, is not noise), the full
        extent of every line left out (a line badly fitted does not count as
        noise). The window is the user's (Select, or the
        fields), else the longest stretch of the view away from all lines."""
        r = self.result
        if r is None or self.spec is None:
            return
        x, y = self.spec["x"], self.spec["y"]
        extents = self._line_extents()

        def away_of(xx):
            m = np.ones(xx.size, dtype=bool)
            for c, h in extents:
                m &= np.abs(xx - c) > h
            return m
        if self._noise_win is None:              # automatic: the longest free stretch
            lo, hi = r.get("range", (x[0], x[-1]))
            xv = x[(x >= lo) & (x <= hi)]
            free = away_of(xv)
            win = None
            if free.any():
                idx = np.nonzero(free)[0]
                runs = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
                best = max(runs, key=len)
                if best.size >= 20:
                    win = (float(xv[best[0]]), float(xv[best[-1]]))
            if win is None:
                win = (float(lo), float(hi))
            r["noise_auto"] = True
        else:
            win = tuple(sorted(self._noise_win))
            r["noise_auto"] = False
        inw = (x >= win[0]) & (x <= win[1])
        xw, yw = x[inw], y[inw]
        res = yw - LS.curve(r, xw) if xw.size else np.array([])
        free = away_of(xw)
        r["noise_away"] = int(free.sum()) >= 20
        use = res[free] if r["noise_away"] else res
        if use.size:           # about their mean: an offset of the baseline is not noise
            use = use - use.mean()
        r["noise_window"] = win
        r["noise"] = float(np.sqrt(np.mean(use ** 2))) if use.size else np.nan
        r["noise_points"] = int(use.size)
        for sb, v in ((self.noise_lo, win[0]), (self.noise_hi, win[1])):
            sb.blockSignals(True)
            sb.setValue(v)
            sb.blockSignals(False)

    def set_noise_window(self, win):
        """Noise window (lo, hi) in the plot unit, or None (automatic): the
        noise and the SNR are computed again (no new fit)."""
        self._noise_win = None if win is None else tuple(sorted(map(float, win)))
        if self.result is not None:
            self._noise_away_from_lines()
            self._show_table()
            self.draw(keep_view=True)

    def _noise_spin_changed(self):
        lo, hi = self.noise_lo.value(), self.noise_hi.value()
        if hi > lo:
            self.set_noise_window((lo, hi))

    def select_noise_window(self):
        """Drag on the residuals plot: the noise window."""
        axes = self.host.figure.axes
        if self.result is None or len(axes) < 2:
            self.status.setText("Fit some lines first.")
            return
        nav = getattr(self.host, "nav", None)
        mode = str(getattr(nav, "mode", "") or "")
        if nav is not None and mode:              # the zoom / pan tool would take the drag
            (nav.zoom if "zoom" in mode else nav.pan)()
        from matplotlib.widgets import SpanSelector

        def done(lo, hi):
            self._noise_selector = None
            self.status.setText("")
            if hi > lo:
                self.set_noise_window((lo, hi))
        self._noise_selector = SpanSelector(axes[1], done, "horizontal", useblit=False,
                                            props=dict(alpha=0.2, facecolor="tab:blue"))
        self.status.setText("Drag on the residuals plot to choose the noise window.")

    def line_snr(self, i):
        """Signal-to-noise ratio of line i: its amplitude (height of the trace,
        of the largest lobe for derivatives) over the noise, the rms of the
        residuals away from all the lines (see _noise_away_from_lines)."""
        r = self.result
        noise = r.get("noise", np.nan)
        amp = r["model"].peak_params(r["params"], i)[1]
        return abs(amp) / noise if noise and noise > 0 else np.nan

    def summary_items(self):
        """[(setting, value), ...] describing the fit (shown as a table)."""
        r = self.result
        if r is None:
            return []
        model, p, err = r["model"], r["params"], r["errors"]
        u = self.unit()
        items = [("Profile", f"{LS.PROFILES[model.profile][0]}, "
                             f"{LS.DERIVATIVES[model.derivative]}"),
                 ("Points fitted", f"{r['x'].size} "
                                   + ("(all the view)" if model.spline_n else "(around the lines)")),
                 ("View", f"{r['range'][0]:.8g} \u2013 {r['range'][1]:.8g} {u}"),
                 ("Residual rms", f"{r['rms']:.4g}")]
        if np.isfinite(r.get("noise", np.nan)):
            w = r.get("noise_window", (np.nan, np.nan))
            items.append(("Noise (SNR)", f"{r['noise']:.3g}: standard deviation of the "
                          f"residuals, "
                          f"{r['noise_points']} points in {w[0]:.8g} \u2013 {w[1]:.8g} "
                          f"{u} ({'automatic' if r.get('noise_auto') else 'chosen'}, blue box)"
                          + ("" if r.get("noise_away") else
                             ", lines included: too few points away from them")))
        if model.fit_fm:
            j = model.names.index(("shared", LS.FM_NAME))
            k = self._fm_units() or 1.0
            v, e = fmt_pm(abs(p[j]) / k, err[j] / k)
            items.append(("FM deviation", f"{v} \u00b1 {e} {self.fm_unit.currentText()} (fitted)"
                          + (" \u2013 not determined by the data: choose \u201cnone\u201d or "
                             "fix it" if not err[j] < abs(p[j]) else "")))
        elif model.fm:
            items.append(("FM deviation", f"{model.fm / (self._fm_units() or 1.0):g} "
                                          f"{self.fm_unit.currentText()} (fixed)"))
        elif r.get("fm_undetermined"):
            k = self._fm_units() or 1.0
            v, e = fmt_pm(r["fm_undetermined"][0] / k, r["fm_undetermined"][1] / k)
            items.append(("FM deviation", f"not determined by the data ({v} \u00b1 {e} "
                          f"{self.fm_unit.currentText()}): lines fitted without modulation"))
        else:
            items.append(("FM deviation", "none (pure profile derivative)"
                          if model.derivative else "\u2013"))
        for name in ("offset", "slope"):
            if ("baseline", name) in model.names:
                j = model.names.index(("baseline", name))
                v, e = fmt_pm(p[j], err[j])
                items.append((f"Baseline {name}", f"{v} \u00b1 {e}"))
        if model.spline_n:
            items.append(("Baseline", f"cubic spline through {model.spline_n} nodes "
                                      f"({r['x'].size} points of the view fitted)"))
        if model.same:
            items.append(("Widths", "same for all peaks"))
        if model.doppler:
            items.append(("Gaussian FWHM", f"Doppler width (M = {self.mass.value():g} u, "
                                           f"T = {self.temp.value():g} K)"))
        return items

    def summary_html(self):
        rows = "".join(
            f"<tr><td style='padding:1px 8px 1px 0; white-space:nowrap; vertical-align:top'>"
            f"<b>{html.escape(k)}</b></td><td style='padding:1px 0'>{html.escape(v)}</td></tr>"
            for k, v in self.summary_items())
        return f"<table cellspacing='0'>{rows}</table>"

    def summary_text(self):
        """One line (copied and saved with the results)."""
        return "; ".join(f"{k}: {v}" for k, v in self.summary_items())

    def _show_table(self):
        heads, rows = self.result_rows()
        t = self.table
        t.clear()
        # first column: a button removing that line from the fit
        t.setColumnCount(len(heads) + 1 if rows else len(heads))
        t.setRowCount(len(rows))
        t.setHorizontalHeaderLabels([""] + heads if rows else heads)
        for i, row in enumerate(rows):
            b = QtWidgets.QToolButton()
            b.setText("\u2715")
            b.setAutoRaise(True)
            b.setToolTip(f"Remove line {i + 1} from the fit")
            b.clicked.connect(lambda _c=False, k=i: self.remove_line(k))
            t.setCellWidget(i, 0, b)
            for j, text in enumerate(row):
                t.setItem(i, j + 1, QtWidgets.QTableWidgetItem(text))
        t.resizeColumnsToContents()
        self.summary.setHtml(self.summary_html() if self.result is not None else
                             "Click on the peaks in the plot." if self.active else "")

    def remove_line(self, row):
        """Remove the line of table row `row` and fit the others again. The rows
        are in order of center and each center stays between its neighbours:
        row k is the k-th click in frequency order."""
        order = sorted(range(len(self.peaks)), key=lambda i: self.peaks[i][0])
        if 0 <= row < len(order):
            self.peaks.pop(order[row])
            self.refit()

    def results_text(self):
        heads, rows = self.result_rows()
        if not rows:
            return ""
        lo, hi = self.result.get("range", (np.nan, np.nan))
        lines = [f"# Line profile fit of {self.spec['label']}, {lo:.10g} - {hi:.10g} "
                 f"{self.unit()}", f"# {self.summary_text()}",
                 "\t".join(heads)]
        lines += ["\t".join(r) for r in rows]
        heads2, rows2 = self.paren_rows()
        lines += ["", "# The same values as value(error): the error on the last digits "
                      "(two significant digits; Pickett format)", "\t".join(heads2)]
        lines += ["\t".join(r) for r in rows2]
        return "\n".join(lines) + "\n"

    def paren_rows(self):
        """(column titles, rows) of the fitted values as value(error)."""
        r = self.result
        model, p, err = r["model"], r["params"], r["errors"]
        names = ["Center", "Amplitude"] + list(model.width_names)
        if model.doublet:
            names.append("Delta (ppm)")
            if model.free_ratio:
                names.append("Ratio high/low")
        u = self.unit()
        heads = ["#"] + [n + (f" ({u})" if n == "Center" or n.startswith("FWHM") else "")
                         for n in names] + ["SNR"]
        rows = []
        order = np.argsort([model.value(p, (i, "Center")) for i in range(model.n)])
        for k, i in enumerate(order):
            row = [str(k + 1)]
            for n in names:
                key = ("shared", n) if (model.same and n not in ("Center", "Amplitude",
                                                                  "Ratio high/low")) else (i, n)
                if key in model.names:
                    j = model.names.index(key)
                    row.append(fmt_paren(p[j], err[j]))
                else:                            # Doppler width: fixed
                    row.append(f"{model.doppler * abs(model.value(p, (i, 'Center'))):.6g}")
            snr = self.line_snr(i)
            row.append(f"{snr:.1f}" if np.isfinite(snr) else "")
            rows.append(row)
        return heads, rows

    def copy_results(self):
        text = self.results_text()
        if text:
            QtWidgets.QApplication.clipboard().setText(text)
            self.status.setText("Results copied.")

    def peak_list(self):
        """The fitted lines for a peak list: (column names, array), one row per
        line by center: center, ±, height (the fit at the center; the amplitude
        for first derivatives), amplitude, ±, each width and ±, SNR."""
        r = self.result
        model, p, err = r["model"], r["params"], r["errors"]
        u = self.unit()
        names = [f"center ({u})", "center_unc", "height", "amplitude", "amplitude_unc"]
        for w in model.width_names:
            names += [f"{w} ({u})", f"{w}_unc"]
        names.append("SNR")
        rows = []
        for i in sorted(range(model.n), key=lambda i: model.value(p, (i, "Center"))):
            row = []
            for n in ("Center", "Amplitude"):
                j = model.names.index((i, n))
                row += [p[j], err[j]]
            c = row[0]
            height = row[2] if model.derivative == 1 else \
                float(LS.curve(r, np.array([c]))[0])
            row = row[:2] + [height] + row[2:]
            for w in model.width_names:
                key = ("shared", w) if model.same else (i, w)
                if key in model.names:
                    j = model.names.index(key)
                    row += [p[j], err[j]]
                else:                            # Doppler width: fixed, from the center
                    row += [model.doppler * abs(c), np.nan]
            row.append(self.line_snr(i))
            rows.append(row)
        return names, np.array(rows, dtype=float).reshape(len(rows), len(names))

    def default_peaks_path(self):
        return f"peaks_{self.range_tag()}.txt"

    def write_peak_list(self, path, header=()):
        """Write the peak list (header lines first, '#' comments)."""
        names, arr = self.peak_list()
        lo, hi = self.result["range"]
        head = list(header) + [f"# Peak list: line profile fit of {self.spec['label']}, "
                               f"{lo:.10g} - {hi:.10g} {self.unit()}",
                               f"# {self.summary_text()}", "# " + "\t".join(names)]
        with open(path, "w", encoding="iso8859-15", errors="replace") as fh:
            fh.write("\n".join(h.replace("\n", " ").replace("\u2013", "-").replace("\u2014", "-")
                               for h in head) + "\n")
            for row in arr:
                fh.write("\t".join("nan" if not np.isfinite(v) else f"{v:.12g}"
                                   for v in row) + "\n")

    def keep_and_close(self):
        """Save the fitted lines as a peak list (the host adds it to its files),
        then close the tab."""
        if self.result is None or not self.peaks:
            self.status.setText("Nothing to keep: fit some peaks first (or Close).")
            return
        keep = getattr(self.host, "keep_peak_list", None)
        if keep is not None and not keep(self):
            return
        self.host.tool_finished(self, False)

    def save_results(self):
        """The results (table), the fit trace, the residuals and each line
        alone over the spectral range of the fit (the view when it was done):
        4 files named after that range, by default in the Processed folder."""
        text = self.results_text()
        if not text:
            self.status.setText("Nothing to save: fit some peaks first.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the fit results (also saves the fit trace, the residuals and the lines)",
            self.default_save_path(), "Text files (*.txt);;All files (*)")
        if not path:
            return
        import os
        root, ext = os.path.splitext(path)
        ext = ext or ".txt"
        paths = [root + ext, root + "_trace" + ext, root + "_residuals" + ext,
                 root + "_lines" + ext]
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(paths[0], "w", encoding="utf-8") as fh:
                fh.write(text)
            lo, hi = self.result["range"]           # only the range of the fit
            inside = (self.spec["x"] >= lo) & (self.spec["x"] <= hi)
            x, y = self.spec["x"][inside], self.spec["y"][inside]
            fit = LS.curve(self.result, x)
            head = [f"# Line profile fit of {self.spec['label']}, {lo:.10g} - {hi:.10g} "
                    f"{self.unit()}", f"# {self.summary_text()}"]
            for p_, col, name in ((paths[1], fit, "fit"), (paths[2], y - fit, "residual")):
                np.savetxt(p_, np.column_stack([x, col]), fmt="%.12g", delimiter="\t",
                           header="\n".join(h[2:] for h in head)
                           + f"\nx ({self.unit()})\t{name}", comments="# ")
            base, parts = LS.line_curves(self.result, x)
            np.savetxt(paths[3], np.column_stack([x, base] + parts), fmt="%.12g", delimiter="\t",
                       header="\n".join(h[2:] for h in head)
                       + "\neach line alone (no baseline), in the order of the results table"
                       + f"\nx ({self.unit()})\tbaseline\t"
                       + "\t".join(f"line {k + 1}" for k in range(len(parts))), comments="# ")
            self.status.setText("Saved: " + ", ".join(os.path.basename(q) for q in paths)
                                + f" in {os.path.dirname(os.path.abspath(path))}")
        except OSError as e:
            self.status.setText(f"Cannot save: {e}")

    # ------------------------------------------------------------- plotting
    def draw(self, keep_view=False, rescale=None):
        if not self.active:
            return
        fig = self.host.figure
        view = None
        if keep_view and len(fig.axes) == 2:
            view = (fig.axes[0].get_xlim(), fig.axes[0].get_ylim())
        elif rescale is False and len(fig.axes) == 2:
            view = (fig.axes[0].get_xlim(), fig.axes[0].get_ylim())
        with mpl.rc_context({"font.size": self.host.font_size}):
            # the same axes are kept while the tab is open: the toolbar's
            # previous / next views refer to them (new axes would lose them)
            own = getattr(self, "_axes", None)
            if own is not None and tuple(fig.axes) == own:
                ax, bx = own
                ax.cla()
                bx.cla()
            else:
                fig.clear()
                fig.set_layout_engine("constrained", h_pad=0, hspace=0)
                ax, bx = fig.subplots(2, 1, sharex=True,
                                      gridspec_kw={"height_ratios": [2.2, 1]})
                self._axes = (ax, bx)
                nav = getattr(self.host, "nav", None)
                if nav is not None:
                    nav.update()           # forget the views of the previous plots
            ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
            # opening: the region shown in the main plot (the points drawn come
            # from it, else a long spectrum would be thinned over its full range)
            start, self._start_xlim = getattr(self, "_start_xlim", None), None
            if self.spec is not None:
                x, y = self.spec["x"], self.spec["y"]
                if view is None and start is not None:
                    inside = (x >= start[0]) & (x <= start[1])
                    if inside.sum() < 2 or (start[0] <= x[0] and start[1] >= x[-1]):
                        start = None
                lo, hi = view[0] if view else start if start else (x[0], x[-1])
                m = (x >= min(lo, hi) - abs(hi - lo)) & (x <= max(lo, hi) + abs(hi - lo))
                if m.sum() < 2:
                    m = np.ones(x.size, dtype=bool)
                ax.plot(*thin(x[m], y[m]), color=self.data_color, linewidth=0.8)
                r = self.result
                if r is not None:
                    # fitted on the points around the lines, shown over the whole
                    # range plotted (with the fitted baseline)
                    xd, yd = x[m], y[m]
                    xf = np.linspace(xd.min(), xd.max(), int(min(max(2000, 4 * xd.size), 400000)))
                    if self.show_lines.isChecked():
                        base, parts = LS.line_curves(r, xf)
                        for part in parts:           # transparent, under the total
                            ax.fill_between(xf, base, base + part, color=self.fit_color,
                                            alpha=0.15, linewidth=0)
                            ax.plot(xf, base + part, color=self.fit_color, linewidth=1.0,
                                    alpha=0.4)
                    ax.plot(xf, LS.curve(r, xf), color=self.fit_color, linewidth=1.4)
                    win = r.get("noise_window")
                    if win is not None:             # where the noise is measured
                        bx.axvspan(win[0], win[1], color="tab:blue", alpha=0.15,
                                   linewidth=0, zorder=0)
                    bx.plot(*thin(xd, yd - LS.curve(r, xd)), color="0.45", linewidth=0.8)
                    centers = [r["model"].value(r["params"], (i, "Center"))
                               for i in range(r["model"].n)]
                    for c in centers:
                        ax.axvline(c, color=self.fit_color, linewidth=0.7, linestyle=":")
                for pk in self.peaks if r is None else []:
                    ax.axvline(pk[0], color=self.fit_color, linewidth=0.7, linestyle=":")
                if self._message and self.peaks and r is None:
                    ax.text(0.5, 0.95, self._message, transform=ax.transAxes, ha="center",
                            va="top", color=self.fit_color,
                            bbox=dict(facecolor="white", edgecolor=self.fit_color, alpha=0.9))
            unit = (self.spec or {}).get("yunit")
            unit = unit if unit and unit != "arb. u." else ""
            ax.set_ylabel("Intensity" + (f" / {unit}" if unit else ""))
            bx.set_ylabel("Residuals" + (f" / {unit}" if unit else ""))
            bx.set_xlabel(self.host.xlabel() if hasattr(self.host, "xlabel") else "")
            for a in (ax, bx):
                a.ticklabel_format(axis="x", useOffset=False, style="plain")
                a.fmt_xdata = lambda v: f"{v:.10g}"
            if view is None and start is not None and self.spec is not None:
                inside = (x >= start[0]) & (x <= start[1])
                ax.set_xlim(start)
                lo_y, hi_y = float(np.nanmin(y[inside])), float(np.nanmax(y[inside]))
                pad = 0.05 * (hi_y - lo_y or 1.0)
                ax.set_ylim(lo_y - pad, hi_y + pad)
            if view is not None:
                ax.set_xlim(view[0])
                ax.set_ylim(view[1])
            if self.result is not None:
                res = self.result["residuals"]
                if res.size:
                    span = float(np.nanmax(np.abs(res))) or 1.0
                    bx.set_ylim(-1.1 * span, 1.1 * span)
            for a in (ax, bx):          # unit prefix (or power of ten) in the label
                unit_in_label(a)
        self.host.canvas.draw_idle()
        if self._xlim_cid is not None:
            try:
                self._xlim_cid[0].callbacks.disconnect(self._xlim_cid[1])
            except Exception:  # noqa: BLE001
                pass
        cid = ax.callbacks.connect("xlim_changed", lambda _a: self._redraw_timer.start())
        self._xlim_cid = (ax, cid)
