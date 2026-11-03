#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
"Fit" tab of PlotSpectra (Qt): line profile fits of one spectrum.

Left: the line profile (Gaussian, Lorentzian, Voigt, Blackman-Harris, Doppler
doublets), the trace (normal, first or second derivative), the fit options
and the results. Right (the main plot): top, the spectrum (black) and the fit
(#DC267F by default, colors editable) with a mark at each peak; bottom, the
residuals. A left click on the top plot adds a peak there and fits all the
peaks over the points around them, in view (zoom first); a right click removes the
nearest peak.

The host (PlotSpectra's main window) provides: figure, canvas, nav,
font_size, display_unit, tool, run_busy(text, func) (optional) and
tool_finished(panel, commit). Subclasses implement spectrum() -> {key,
label, x (display unit, sorted), y} or None, and default_save_path().
"""

import numpy as np
import matplotlib as mpl
from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets

import lineshapes as LS

Qt = QtCore.Qt
DEFAULT_DATA_COLOR = "#000000"
DEFAULT_FIT_COLOR = "#DC267F"
MAX_FIT_POINTS = 400000
DEFAULT_WIDTH_MHZ = 1.0          # starting FWHM of millimeter-wave spectra
DEFAULT_WIDTH_CM = 0.001         # starting FWHM of FT-IR spectra (cm-1)
FREQ_UNITS_MHZ = {"Hz": 1e-6, "kHz": 1e-3, "MHz": 1.0, "GHz": 1e3, "THz": 1e6}
PLOT_BINS = 20000


def qenum(owner, enum_name, member):
    try:
        return getattr(getattr(owner, enum_name), member)
    except AttributeError:
        return getattr(owner, member)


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
        self.fm.setSuffix(" kHz")
        self.fm.setSpecialValueText("off")
        self.fm.setMinimumWidth(60)
        self.fm.setKeyboardTracking(False)
        self.fm.setToolTip("FM deviation of the source at the output frequency (after the "
                           "multiplier, as written in the file headers). Off: the "
                           "trace is the derivative of the profile (small deviation). Else "
                           "the 1f / 2f trace is the harmonic of the line seen through the "
                           "modulation, wider than the derivative.")
        self.fm.valueChanged.connect(lambda _v: self.refit())
        self.fit_fm = QtWidgets.QCheckBox("fit")
        self.fit_fm.setToolTip("Fit the FM deviation (starting from the value given). It is "
                               "poorly determined when smaller than the line width.")
        self.fit_fm.toggled.connect(lambda _v: self.refit())
        row.addWidget(self.fm, 1)
        row.addWidget(self.fit_fm)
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
        for key, label in (("none", "none"), ("constant", "constant"), ("linear", "linear")):
            self.baseline.addItem(label, key)
        self.baseline.setCurrentIndex(1)
        self.baseline.currentIndexChanged.connect(lambda _i: self.refit())
        f.addRow("Baseline:", self.baseline)
        self.same = QtWidgets.QCheckBox("Same width for all peaks")
        self.same.toggled.connect(lambda _v: self.refit())
        f.addRow(self.same)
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
        b_fit.setToolTip("Fit again over the points in view")
        b_fit.clicked.connect(self.refit)
        b_last = QtWidgets.QPushButton("Remove last")
        b_last.clicked.connect(self.remove_last)
        b_clear = QtWidgets.QPushButton("Clear")
        b_clear.setToolTip("Remove all the peaks")
        b_clear.clicked.connect(self.clear_peaks)
        for b in (b_fit, b_last, b_clear):
            row.addWidget(b)
        f.addRow(row)
        hint = QtWidgets.QLabel("Zoom on the lines, then click on each peak (right click: "
                                "remove the nearest), also with the zoom tool on: a click "
                                "picks, a drag zooms. The fit uses the points in view "
                                "around the clicked lines.")
        hint.setWordWrap(True)
        hint.setEnabled(False)
        f.addRow(hint)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Results")
        gl = QtWidgets.QVBoxLayout(g)
        self.table = QtWidgets.QTableWidget(0, 0)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(150)
        self.table.setMinimumWidth(60)
        self.table.setSizeAdjustPolicy(qenum(QtWidgets.QAbstractScrollArea, "SizeAdjustPolicy",
                                             "AdjustIgnored"))
        self.table.setEditTriggers(qenum(QtWidgets.QAbstractItemView, "EditTrigger",
                                         "NoEditTriggers"))
        gl.addWidget(self.table)
        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(qenum(Qt, "TextInteractionFlag",
                                                   "TextSelectableByMouse"))
        gl.addWidget(self.summary)
        row = QtWidgets.QHBoxLayout()
        b_copy = QtWidgets.QPushButton("Copy")
        b_copy.setToolTip("Copy the results (tab-separated) to the clipboard")
        b_copy.clicked.connect(self.copy_results)
        b_save = QtWidgets.QPushButton("Save…")
        b_save.clicked.connect(self.save_results)
        row.addWidget(b_copy)
        row.addWidget(b_save)
        gl.addLayout(row)
        lay.addWidget(g)

        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.btn_cancel = QtWidgets.QPushButton("Close")
        self.btn_cancel.clicked.connect(lambda: self.host.tool_finished(self, False))
        lay.addWidget(self.btn_cancel)
        lay.addStretch()
        self._profile_changed(refit=False)
        self._fm_enable()

    # ------------------------------------------------------------- host interface
    def spectrum(self):
        raise NotImplementedError

    def default_save_path(self):
        return "fit_results.txt"

    def header_fm_hz(self):
        """FM deviation (Hz) written in the header of the file, or None."""
        return None

    def header_harmonic(self):
        """Detection harmonic of the fitted channel (1 or 2) from the file
        header, or None: sets the default trace (first / second derivative)."""
        return None

    # ------------------------------------------------------------- FM deviation
    def _fm_units(self):
        """Display units per kHz (None: no FM for this unit, e.g. cm-1)."""
        u = self.unit()
        return 1e-3 / FREQ_UNITS_MHZ[u] if u in FREQ_UNITS_MHZ else None

    def _fm_enable(self):
        on = self._fm_units() is not None and self.derivative.currentData() in (1, 2)
        for w in (self.fm, self.fit_fm, self.fm_label, self.fm_note):
            w.setVisible(on)

    def fm_value(self):
        """FM deviation in the display unit (0: off)."""
        k = self._fm_units()
        return self.fm.value() * k if k and self.derivative.currentData() in (1, 2) else 0.0

    def selected(self):          # nothing is hidden: the fit writes no spectrum
        return []

    def prepare(self):
        return False

    # ------------------------------------------------------------- opening
    def open(self):
        self.spec = self.spectrum()
        self.peaks, self.result, self._view = [], None, None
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
        self.fm.blockSignals(True)
        self.fm.setValue(hz / 1e3 if hz else 0.0)
        self.fm.blockSignals(False)
        self.fm_note.setText(f"From the file header: {hz / 1e3:g} kHz" if hz else
                             "Not in the file header: type it if known")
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
        if refit:
            self.refit()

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
            self.refit()
        elif event.button == 3 and self.peaks:
            i = int(np.argmin([abs(p[0] - event.xdata) for p in self.peaks]))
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

    def refit(self):
        if not self.active or self.spec is None:
            return
        if not self.peaks:
            self.result = None
            self._show_table()
            self.draw(keep_view=True)
            return
        lo, hi = self.view_range()
        x, y = self.spec["x"], self.spec["y"]
        sel = (x >= lo) & (x <= hi)
        self._message = ""
        if sel.sum() > MAX_FIT_POINTS:
            self._message = (f"Zoom in on the lines to fit ({sel.sum():,} points in view, "
                             f"at most {MAX_FIT_POINTS:,})")
            self.status.setText(self._message)
            self.result = None
            self._show_table()
            self.draw(keep_view=True)
            return
        inside = [p for p in self.peaks if lo <= p[0] <= hi]
        if len(inside) < len(self.peaks):
            self.peaks = inside
            self.status.setText("Peaks outside the view were removed.")
        if not self.peaks:
            self.result = None
            self._show_table()
            self.draw(keep_view=True)
            return
        args = dict(profile=self.profile.currentData(),
                    derivative=self.derivative.currentData(),
                    width=None if self.auto_width.isChecked() else self.width.value(),
                    same_width=self.same.isChecked(), baseline=self.baseline.currentData(),
                    free_ratio=self.free_ratio.isChecked(), delta_ppm=self.delta.value(),
                    center_window=self.center_window.value(),
                    levels=[p[1] for p in self.peaks], fm=self.fm_value(),
                    fit_fm=self.fit_fm.isChecked() and self.fm_value() > 0)
        xs, ys, peaks = x[sel], y[sel], [p[0] for p in self.peaks]

        def job():
            return LS.fit(xs, ys, peaks, **args)
        run = getattr(self.host, "run_busy", None)
        try:
            self.result = run("Fitting…", job) if run else job()
            self.result["range"] = (lo, hi)
            self.result["settings"] = args
            self.status.setText("" if self.result["success"] else
                                f"The fit did not converge: {self.result['message']}")
        except ValueError as e:
            self.result = None
            self.status.setText(f"Cannot fit: {e}")
        self._show_table()
        self.draw(keep_view=True)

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
        rows = []
        order = np.argsort([model.value(p, (i, "Center")) for i in range(model.n)])
        for k, i in enumerate(order):
            row = [str(k + 1)]
            for n in names:
                key = ("shared", n) if (model.same and n not in ("Center", "Amplitude",
                                                                  "Ratio high/low")) else (i, n)
                j = model.names.index(key)
                row += list(fmt_pm(p[j], err[j]))
            rows.append(row)
        return heads, rows

    def summary_text(self):
        r = self.result
        if r is None:
            return ""
        model, p, err = r["model"], r["params"], r["errors"]
        parts = [f"{LS.PROFILES[model.profile][0]}, {LS.DERIVATIVES[model.derivative]}, "
                 f"{r['x'].size} points around the lines (view {r['range'][0]:.8g} – {r['range'][1]:.8g} "
                 f"{self.unit()}), residual rms {r['rms']:.4g}"]
        if model.fit_fm:
            j = model.names.index(("shared", LS.FM_NAME))
            k = self._fm_units() or 1.0
            v, e = fmt_pm(abs(p[j]) / k, err[j] / k)
            parts.append(f"FM deviation (fitted): {v} ± {e} kHz"
                         + (" (not determined by the data: fix it)" if not err[j] < abs(p[j])
                            else ""))
        elif model.fm:
            parts.append(f"FM deviation: {model.fm / (self._fm_units() or 1.0):g} kHz (fixed)")
        for name in ("offset", "slope"):
            if ("baseline", name) in model.names:
                j = model.names.index(("baseline", name))
                v, e = fmt_pm(p[j], err[j])
                parts.append(f"baseline {name}: {v} ± {e}")
        if model.same:
            parts.append("same width for all peaks")
        return "; ".join(parts)

    def _show_table(self):
        heads, rows = self.result_rows()
        t = self.table
        t.clear()
        t.setColumnCount(len(heads))
        t.setRowCount(len(rows))
        t.setHorizontalHeaderLabels(heads)
        for i, row in enumerate(rows):
            for j, text in enumerate(row):
                t.setItem(i, j, QtWidgets.QTableWidgetItem(text))
        t.resizeColumnsToContents()
        self.summary.setText(self.summary_text() if self.result is not None else
                             "Click on the peaks in the plot." if self.active else "")

    def results_text(self):
        heads, rows = self.result_rows()
        if not rows:
            return ""
        lines = [f"# Line profile fit of {self.spec['label']}", f"# {self.summary_text()}",
                 "\t".join(heads)]
        lines += ["\t".join(r) for r in rows]
        return "\n".join(lines) + "\n"

    def copy_results(self):
        text = self.results_text()
        if text:
            QtWidgets.QApplication.clipboard().setText(text)
            self.status.setText("Results copied.")

    def save_results(self):
        """The results (table), and the fit trace and the residuals over the
        whole spectrum: 3 files, by default in the Processed folder."""
        text = self.results_text()
        if not text:
            self.status.setText("Nothing to save: fit some peaks first.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the fit results (also saves the fit trace and the residuals)",
            self.default_save_path(), "Text files (*.txt);;All files (*)")
        if not path:
            return
        import os
        root, ext = os.path.splitext(path)
        ext = ext or ".txt"
        if root.endswith("_fit"):
            root = root[:-4]
        paths = [root + "_fit" + ext, root + "_fit_trace" + ext, root + "_fit_residuals" + ext]
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(paths[0], "w", encoding="utf-8") as fh:
                fh.write(text)
            x, y = self.spec["x"], self.spec["y"]
            fit = LS.curve(self.result, x)
            head = [f"# Line profile fit of {self.spec['label']}", f"# {self.summary_text()}"]
            for p_, col, name in ((paths[1], fit, "fit"), (paths[2], y - fit, "residual")):
                np.savetxt(p_, np.column_stack([x, col]), fmt="%.12g", delimiter="\t",
                           header="\n".join(h[2:] for h in head)
                           + f"\nx ({self.unit()})\t{name}", comments="# ")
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
            fig.clear()
            fig.set_layout_engine("constrained", h_pad=0, hspace=0)
            ax, bx = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
            ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
            if self.spec is not None:
                x, y = self.spec["x"], self.spec["y"]
                lo, hi = view[0] if view else (x[0], x[-1])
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
                    ax.plot(xf, LS.curve(r, xf), color=self.fit_color, linewidth=1.4)
                    bx.plot(*thin(xd, yd - LS.curve(r, xd)), color="0.45", linewidth=0.8)
                    bx.axhline(0, color="0.5", linewidth=0.8, linestyle="--")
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
            ax.set_ylabel("Intensity")
            bx.set_ylabel("Residuals")
            bx.set_xlabel(self.host.xlabel() if hasattr(self.host, "xlabel") else "")
            for a in (ax, bx):
                a.ticklabel_format(axis="x", useOffset=False, style="plain")
                a.fmt_xdata = lambda v: f"{v:.10g}"
            if view is not None:
                ax.set_xlim(view[0])
                ax.set_ylim(view[1])
            if self.result is not None:
                res = self.result["residuals"]
                if res.size:
                    span = float(np.nanmax(np.abs(res))) or 1.0
                    bx.set_ylim(-1.1 * span, 1.1 * span)
        self.host.canvas.draw_idle()
        if self._xlim_cid is not None:
            try:
                self._xlim_cid[0].callbacks.disconnect(self._xlim_cid[1])
            except Exception:  # noqa: BLE001
                pass
        cid = ax.callbacks.connect("xlim_changed", lambda _a: self._redraw_timer.start())
        self._xlim_cid = (ax, cid)
