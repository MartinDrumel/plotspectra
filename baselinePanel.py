#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
"Baseline" tab of PlotSpectra (Qt), after the Baseline tab of
Submm/SubmmDataTreatment/main.py.

The panel lives in a tab of the left part of the main window and draws in the
main plot: top, raw spectrum, spectrum with the outliers interpolated (gray)
and baseline (red); bottom, corrected spectrum. The files are corrected one at
a time, only the selected file (default), or all the files starting with the selected
or the first loaded file: "Apply &
next" keeps the correction, "Skip" leaves the file unchanged, "Previous" goes
back. After the last file the corrections are saved and the main display comes
back (Cancel drops them).

The host (PlotSpectra's main window) provides: figure, canvas, nav,
font_size, to_display(x_mhz), from_display(x), xlabel(), current_key() and
tool_finished(panel, commit). Writing the results is done by the host
(CorrectBaselinePanel in plotSpectraGUI.py) from corrected().
"""

import numpy as np
import matplotlib as mpl
from matplotlib.widgets import SpanSelector
from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets

import baseline as B

Qt = QtCore.Qt


def qenum(owner, enum_name, member):
    try:
        return getattr(getattr(owner, enum_name), member)
    except AttributeError:
        return getattr(owner, member)


def _odd(n):
    n = int(n)
    return n if n % 2 else n + 1


class BaselinePanel(QtWidgets.QWidget):
    """Subclasses implement items() -> list of dicts {key, label, x (MHz,
    sorted), ch {name: y}, plot} and optionally kind (file type), unit and xs
    (x in that unit, used by the slices method)."""

    def __init__(self, host):
        super().__init__()
        self.setWindowTitle("Baseline correction")
        self.host = host
        self.active = False
        self.items_by_key, self.all_keys, self.selected_key = {}, [], None
        self.decisions = {}          # key -> {"x", "ch", "settings"} or "skip"
        self.keys, self.pos = [], 0
        self.discard = {"first": 0, "last": 0, "windows": []}
        self.result, self.preview, self.span = None, None, None

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        # which files: one compact list (the selected file by default)
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(6, 4, 6, 0)
        row.addWidget(QtWidgets.QLabel("Files:"))
        self.walk = QtWidgets.QComboBox()
        self.walk.addItem("Only the selected file", "only")
        self.walk.addItem("All loaded files, from the selected one", "selected")
        self.walk.addItem("All loaded files, from the first one", "first")
        self.walk.setToolTip("Only the selected file, or every loaded file one after the other "
                             "(Apply & next keeps a correction, Skip leaves a file unchanged)")
        self.walk.currentIndexChanged.connect(lambda _i: self.active and self.restart())
        row.addWidget(self.walk, 1)
        lay.addLayout(row)
        self.progress = QtWidgets.QLabel()
        self.progress.setWordWrap(True)
        self.progress.setContentsMargins(6, 0, 6, 4)
        self.progress.setStyleSheet("font-weight: bold; color: #1a5fb4;")
        lay.addWidget(self.progress)

        g = QtWidgets.QGroupBox("Discard points")
        f = QtWidgets.QGridLayout(g)
        self.n_first, self.n_last = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
        for sp, v in ((self.n_first, 10), (self.n_last, 5)):
            sp.setRange(0, 999999)
            sp.setValue(v)
        b_first, b_last = QtWidgets.QPushButton("Apply"), QtWidgets.QPushButton("Apply")
        b_first.clicked.connect(lambda: self.add_discard("first", self.n_first.value()))
        b_last.clicked.connect(lambda: self.add_discard("last", self.n_last.value()))
        f.addWidget(QtWidgets.QLabel("Discard first:"), 0, 0)
        f.addWidget(self.n_first, 0, 1)
        f.addWidget(b_first, 0, 2)
        f.addWidget(QtWidgets.QLabel("Discard last:"), 1, 0)
        f.addWidget(self.n_last, 1, 1)
        f.addWidget(b_last, 1, 2)
        self.b_windows = QtWidgets.QPushButton("Select windows on the plot")
        self.b_windows.setCheckable(True)
        self.b_windows.toggled.connect(self.toggle_windows)
        f.addWidget(self.b_windows, 2, 0, 1, 3)
        b_reset = QtWidgets.QPushButton("Reset discards")
        b_reset.clicked.connect(self.reset_discards)
        f.addWidget(b_reset, 3, 0, 1, 3)
        lay.addWidget(g)

        # sudden steps of the signal: the parts on each side get their own baseline
        g = QtWidgets.QGroupBox("Jumps (signal steps)")
        gl = QtWidgets.QVBoxLayout(g)
        row = QtWidgets.QHBoxLayout()
        b_detect = QtWidgets.QPushButton("Detect")
        b_detect.setToolTip("Find the sudden steps of the signal level: the medians of the "
                            f"{B.JUMP_WINDOW} points on each side differ by more than "
                            f"{B.JUMP_K:g} x the noise and the minimum step below, the step "
                            "happens over two points and the signal is flat just before "
                            "and after it (not a line edge)")
        b_detect.clicked.connect(lambda: self.detect_jumps(recompute=True))
        self.b_mark = QtWidgets.QPushButton("Mark on the plot")
        self.b_mark.setCheckable(True)
        self.b_mark.setToolTip("Click on the plot where the signal jumps (right click: "
                               "remove the nearest jump)")
        self.b_mark.toggled.connect(self.toggle_mark)
        b_clear = QtWidgets.QPushButton("Clear")
        b_clear.clicked.connect(self.clear_jumps)
        for b in (b_detect, self.b_mark, b_clear):
            row.addWidget(b)
        gl.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Minimum step:"))
        self.jump_rel = QtWidgets.QDoubleSpinBox()
        self.jump_rel.setRange(0.1, 100)
        self.jump_rel.setDecimals(1)
        self.jump_rel.setValue(100 * B.JUMP_MIN_REL)
        self.jump_rel.setSuffix(" % of the signal")
        self.jump_rel.setToolTip("Smaller steps are not detected (the baseline follows them)")
        row.addWidget(self.jump_rel, 1)
        gl.addLayout(row)
        self.jump_info = QtWidgets.QLabel()
        self.jump_info.setWordWrap(True)
        gl.addWidget(self.jump_info)
        lay.addWidget(g)
        self.jumps = []           # positions (MHz) of the jumps of the current file
        self._mark_cid = None

        g = QtWidgets.QGroupBox("Baseline")
        gl = QtWidgets.QVBoxLayout(g)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Method:"))
        self.method = QtWidgets.QComboBox()
        self.method.addItem("Savitzky-Golay (window in points)", "savgol")
        self.method.addItem("Slices (width in the spectrum unit)", "slices")
        self.method.setToolTip("Savitzky-Golay: submm scans (default). Slices: large spectra "
                               "with dense lines, e.g. FT-IR (default for FT-IR files)")
        self.method.currentIndexChanged.connect(lambda _i: (self._show_method(),
                                                            self.recompute()))
        row.addWidget(self.method, 1)
        gl.addLayout(row)

        # Savitzky-Golay
        self.sg_box = QtWidgets.QWidget()
        f = QtWidgets.QGridLayout(self.sg_box)
        f.setContentsMargins(0, 0, 0, 0)
        self.win = QtWidgets.QSpinBox()
        self.win.setRange(3, 999999)
        self.win.setSingleStep(2)
        self.win.setValue(B.DEFAULT_WINDOW)
        self.win.setToolTip("Savitzky-Golay window (points, odd)")
        self.outlier = QtWidgets.QDoubleSpinBox()
        self.outlier.setRange(0.1, 1000)
        self.outlier.setDecimals(2)
        self.outlier.setValue(B.DEFAULT_OUTLIER)
        self.outlier.setToolTip("Outliers: |residual| > factor x MAD of the residuals")
        b_win, b_out = QtWidgets.QPushButton("Change window"), QtWidgets.QPushButton("Reprocess")
        b_win.clicked.connect(lambda: self.recompute())
        b_out.clicked.connect(lambda: self.recompute())
        f.addWidget(QtWidgets.QLabel("Window:"), 0, 0)
        f.addWidget(self.win, 0, 1)
        f.addWidget(b_win, 0, 2)
        f.addWidget(QtWidgets.QLabel("Outlier:"), 1, 0)
        f.addWidget(self.outlier, 1, 1)
        f.addWidget(b_out, 1, 2)
        self.straight = QtWidgets.QCheckBox("Straight line (first-last point)")
        self.anchor_first = QtWidgets.QCheckBox("first point")
        self.anchor_last = QtWidgets.QCheckBox("last point")
        for cb in (self.straight, self.anchor_first, self.anchor_last):
            cb.toggled.connect(lambda _v: self.recompute())
        f.addWidget(self.straight, 2, 0, 1, 3)
        f.addWidget(QtWidgets.QLabel("Anchor baseline:"), 3, 0)
        f.addWidget(self.anchor_first, 3, 1)
        f.addWidget(self.anchor_last, 3, 2)
        self.sg_ratio = QtWidgets.QCheckBox("Transmittance I/I0 (original / baseline)")
        self.sg_ratio.setToolTip("Divide by the baseline (taken as I0) instead of subtracting "
                                 "it: the result is a transmittance file")
        self.sg_ratio.toggled.connect(lambda _v: self.recompute(fit_y=True))
        f.addWidget(self.sg_ratio, 4, 0, 1, 3)
        gl.addWidget(self.sg_box)

        # slices
        self.sl_box = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(self.sl_box)
        f.setContentsMargins(0, 0, 0, 0)

        def width_spin(tip):
            sp = QtWidgets.QDoubleSpinBox()
            sp.setDecimals(4)
            sp.setRange(1e-4, 1e9)
            sp.setKeyboardTracking(False)
            sp.setToolTip(tip)
            sp.valueChanged.connect(lambda _v: self.changed())
            return sp
        self.width1 = width_spin("Profile #1: one baseline value per slice of this width. Fine "
                                 "enough to follow the fringes (e.g. 0.5 cm-1)")
        self.width1_label = QtWidgets.QLabel("Profile #1 width:")
        f.addRow(self.width1_label, self.width1)
        self.b_add2 = QtWidgets.QPushButton("+ Add a second profile (#2)")
        self.b_add2.setToolTip("A coarser profile: slow baseline and contour of the unresolved "
                               "bands, added back with \u201coriginal \u2212 #1 + #2\u201d")
        self.b_add2.clicked.connect(lambda: self.set_second(True))
        f.addRow(self.b_add2)
        self.row2 = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(self.row2)
        hl.setContentsMargins(0, 0, 0, 0)
        self.width2 = width_spin(f"Profile #2 width (default {B.SECOND_FACTOR} x profile #1)")
        self.b_rm2 = QtWidgets.QToolButton()
        self.b_rm2.setText("\u2715")
        self.b_rm2.setToolTip("Remove profile #2")
        self.b_rm2.clicked.connect(lambda: self.set_second(False))
        self.has_second = False
        hl.addWidget(self.width2, 1)
        hl.addWidget(self.b_rm2)
        self.width2_label = QtWidgets.QLabel("Profile #2 width:")
        f.addRow(self.width2_label, self.row2)
        self.src2 = QtWidgets.QComboBox()
        for key, text in B.PROFILE2_SOURCES.items():
            self.src2.addItem(text, key)
        self.src2.setToolTip("Local minima (absorbance) or maxima (transmittance) of each slice: "
                             "the floor under the lines and the unresolved bands. Smoothed slices: "
                             "as profile #1, with wider slices")
        self.src2.currentIndexChanged.connect(lambda _i: (self._show_shift(), self.changed()))
        self.src2_label = QtWidgets.QLabel("Profile #2 from:")
        f.addRow(self.src2_label, self.src2)
        self.env_shift = QtWidgets.QDoubleSpinBox()
        self.env_shift.setRange(-20, 50)
        self.env_shift.setDecimals(1)
        self.env_shift.setSingleStep(0.5)
        self.env_shift.setValue(B.DEFAULT_ENV_SHIFT)
        self.env_shift.setKeyboardTracking(False)
        self.env_shift.setSuffix(" \u00d7 noise")
        self.env_shift.setToolTip("The trace of the local minima (maxima) is moved up (down) by "
                                  "this x the noise level: the extremes of noisy data lie a few "
                                  "noise sigma beyond the true level")
        self.env_shift.valueChanged.connect(lambda _v: self.changed())
        self.shift_label = QtWidgets.QLabel("Profile #2 shift:")
        f.addRow(self.shift_label, self.env_shift)
        self.mode = QtWidgets.QComboBox()
        for key, text in B.RESULT_MODES.items():
            self.mode.addItem(text, key)
        self.mode.setToolTip("original \u2212 #1 + 1: back to values around 1. original / #1: "
                             "the baseline taken as I0, the result is a transmittance I/I0 "
                             "(saved as a transmittance file)")
        self.mode.currentIndexChanged.connect(lambda _i: (self.changed(), self._show_custom()))
        f.addRow("Result:", self.mode)
        self.custom = QtWidgets.QLineEdit(B.DEFAULT_CUSTOM)
        self.custom.setToolTip("Formula of original, #1, #2 and numbers with + \u2212 * / ^ "
                               "and parentheses, e.g. original - #1 + 2*#2 - 1")
        self.custom.setPlaceholderText("e.g. original - #1 + 2*#2 - 1")
        self.custom.textChanged.connect(lambda _t: self._check_custom())
        self.custom_label = QtWidgets.QLabel("Formula:")
        f.addRow(self.custom_label, self.custom)
        self.lines = QtWidgets.QComboBox()
        self.lines.addItem("up (absorbance)", "up")
        self.lines.addItem("down (transmittance)", "down")
        self.lines.setToolTip("Side of the baseline where the molecular lines are: they are "
                              "ignored when the baseline is computed")
        self.lines.currentIndexChanged.connect(lambda _i: self._lines_changed())
        f.addRow("Lines point:", self.lines)
        self.percentile = QtWidgets.QDoubleSpinBox()
        self.percentile.setRange(1, 50)
        self.percentile.setDecimals(0)
        self.percentile.setValue(B.DEFAULT_PERCENTILE)
        self.percentile.setKeyboardTracking(False)
        self.percentile.setToolTip("First guess of each slice: this percentile on the side away "
                                   "from the lines; then the median of the points kept")
        self.percentile.valueChanged.connect(lambda _v: self.changed())
        f.addRow("First guess (percentile):", self.percentile)
        self.k = QtWidgets.QDoubleSpinBox()
        self.k.setRange(0.5, 100)
        self.k.setDecimals(1)
        self.k.setValue(B.DEFAULT_K)
        self.k.setKeyboardTracking(False)
        self.k.setToolTip("Points farther than this x the local noise on the side of the lines "
                          "are ignored (as the outlier removal of the Savitzky-Golay method)")
        self.k.valueChanged.connect(lambda _v: self.changed())
        f.addRow("Reject lines above (\u00d7 noise):", self.k)
        self.coarse = QtWidgets.QDoubleSpinBox()
        self.coarse.setRange(1.0, 50.0)
        self.coarse.setDecimals(1)
        self.coarse.setValue(B.COARSE_FACTOR)
        self.coarse.setPrefix("\u00d7 ")
        self.coarse.setSuffix(" the width")
        self.coarse.setKeyboardTracking(False)
        self.coarse.setToolTip(
            "The first guess of the baseline is made on slices this many times wider "
            "(FT-IR: 10). Baselines with fast fringes need a smaller value (2-3), else no "
            "slice keeps enough points")
        self.coarse.valueChanged.connect(lambda _v: self.changed())
        f.addRow("First guess over:", self.coarse)
        self.widen = QtWidgets.QDoubleSpinBox()
        self.widen.setRange(0, 20)
        self.widen.setDecimals(1)
        self.widen.setSingleStep(0.5)
        self.widen.setValue(B.DEFAULT_WIDEN)
        self.widen.setKeyboardTracking(False)
        self.widen.setPrefix("\u00b1 ")
        self.widen.setSuffix(" \u00d7 line width")
        self.widen.setToolTip("How much is taken out around each line: the points rejected "
                              "as a line are widened by this factor x their width on each side, "
                              "so the wings of the strong lines are left out too (0: only the "
                              "points above the threshold). Check the black curve: points used.")
        self.widen.valueChanged.connect(lambda _v: self.changed())
        f.addRow("Remove around lines:", self.widen)
        row = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(row)
        hl.setContentsMargins(0, 0, 0, 0)
        self.mask_lines = QtWidgets.QCheckBox("\u00b1")
        self.mask_lines.setToolTip("Also ignore the lines found by a rough peak finder, over "
                                   "\u00b1 this number of FWHM around each line")
        self.mask_lines.toggled.connect(lambda _v: self.changed())
        self.fwhm_n = QtWidgets.QDoubleSpinBox()
        self.fwhm_n.setRange(0.5, 20)
        self.fwhm_n.setDecimals(1)
        self.fwhm_n.setValue(B.DEFAULT_FWHM_N)
        self.fwhm_n.setKeyboardTracking(False)
        self.fwhm_n.setSuffix(" FWHM")
        self.fwhm_n.valueChanged.connect(lambda _v: self.mask_lines.isChecked() and self.changed())
        hl.addWidget(self.mask_lines)
        hl.addWidget(self.fwhm_n, 1)
        f.addRow("Mask peak-finder lines:", row)
        self.b_test = QtWidgets.QPushButton("Test")
        self.b_test.setToolTip("Compute and show the baseline with the current settings "
                               "(changes are not applied until you test them)")
        self.b_test.clicked.connect(lambda: self.recompute(fit_y=True))
        f.addRow(self.b_test)
        gl.addWidget(self.sl_box)
        self._dirty = False
        self.unit = None
        self.set_second(False, recompute=False)
        self._show_method()
        lay.addWidget(g)

        # several files: previous / skip (hidden when one file only)
        self.walk_row = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(self.walk_row)
        hl.setContentsMargins(0, 0, 0, 0)
        self.b_prev = QtWidgets.QPushButton("\u25c0 Previous")
        self.b_skip = QtWidgets.QPushButton("Skip \u25b6")
        self.b_skip.setToolTip("Leave this file unchanged and go to the next file")
        self.b_prev.clicked.connect(self.previous)
        self.b_skip.clicked.connect(self.skip)
        hl.addWidget(self.b_prev)
        hl.addWidget(self.b_skip)
        lay.addWidget(self.walk_row)

        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.load_check = QtWidgets.QCheckBox("Load the corrected files and hide the originals")
        self.load_check.setChecked(True)
        lay.addWidget(self.load_check)
        row = QtWidgets.QHBoxLayout()
        self.b_next = QtWidgets.QPushButton("Apply")
        self.b_next.clicked.connect(self.apply_next)
        self.btn_cancel = QtWidgets.QPushButton("Cancel")
        self.btn_cancel.setToolTip("Stop and drop the corrections (no file is changed)")
        self.btn_cancel.clicked.connect(lambda: self.host.tool_finished(self, False))
        row.addWidget(self.b_next)
        row.addWidget(self.btn_cancel)
        lay.addLayout(row)
        lay.addStretch()
        self.set_enabled()

    # ------------------------------------------------------------- opening
    def items(self):
        raise NotImplementedError

    def open(self):
        """(Re)start the tool with the files currently loaded."""
        items = self.items()
        self.items_by_key = {it["key"]: it for it in items}
        self.all_keys = [it["key"] for it in items]
        self.selected_key = self.host.current_key(self)
        self.decisions = {}
        self.active = True
        self.status.setText("")
        self.restart()

    def restart(self):
        """(Re)start the walk over the files (the selected one, or all of
        them); decisions are kept."""
        keys = self.all_keys
        mode = self.walk.currentData()
        if mode == "only":
            keys = [self.selected_key if self.selected_key in keys else keys[0]] if keys else []
        elif mode == "selected" and self.selected_key in keys:
            i = keys.index(self.selected_key)
            keys = keys[i:] + keys[:i]
        self.keys, self.pos = list(keys), 0
        self.show_file()

    def _show_method(self):
        slices = self.method.currentData() == "slices"
        self.sg_box.setVisible(not slices)
        self.sl_box.setVisible(slices)

    def set_second(self, on, recompute=True):
        """Add / remove profile #2 (default width: SECOND_FACTOR x profile #1)."""
        if on and not self.has_second:
            self.width2.blockSignals(True)
            self.width2.setValue(B.SECOND_FACTOR * self.width1.value())
            self.width2.blockSignals(False)
        self.has_second = bool(on)
        for w in (self.row2, self.width2_label, self.src2, self.src2_label):
            w.setVisible(on)
        self._show_shift()
        self.b_add2.setVisible(not on)
        item = self.mode.model().item(2)
        if item is not None:
            item.setEnabled(on)
        self.mode.blockSignals(True)
        if on and self.mode.currentData() != "custom":
            self.mode.setCurrentIndex(2)
        elif not on and self.mode.currentIndex() == 2:
            self.mode.setCurrentIndex(0)
        self.mode.blockSignals(False)
        self._show_custom()
        if recompute:            # adding / removing profile #2: the result is shown at once
            if self.active and self.key() is not None:
                self.recompute(fit_y=True)
            else:
                self.changed()

    def _show_custom(self):
        on = self.mode.currentData() == "custom"
        self.custom.setVisible(on)
        self.custom_label.setVisible(on)
        if on:
            self._check_custom()

    def _check_custom(self):
        """Check the formula as it is typed (red when it cannot be used)."""
        try:
            B.result_expression(self.custom.text(), np.zeros(1), np.zeros(1),
                                np.zeros(1) if self.has_second else None)
            self.custom.setStyleSheet("")
            self.custom.setToolTip("Formula of original, #1, #2 and numbers with + \u2212 * / ^ "
                                   "and parentheses, e.g. original - #1 + 2*#2 - 1")
            ok = True
        except ValueError as e:
            self.custom.setStyleSheet("color: #c0392b;")
            self.custom.setToolTip(str(e))
            ok = False
        if self.mode.currentData() == "custom":
            if self.custom.hasFocus() or not ok:
                self.changed()
            if not ok and self.active:
                self.status.setText(f"Formula: {self.custom.toolTip()}")
        return ok

    def _show_shift(self):
        on = self.has_second and self.src2.currentData() in ("min", "max")
        self.env_shift.setVisible(on)
        self.shift_label.setVisible(on)

    def _lines_changed(self):
        """Lines up (absorbance): profile #2 from the minima; down: the maxima."""
        if self.src2.currentData() in ("min", "max"):
            self.src2.blockSignals(True)
            self.src2.setCurrentIndex(self.src2.findData(
                "min" if self.lines.currentData() == "up" else "max"))
            self.src2.blockSignals(False)
        self.changed()

    def changed(self):
        """A setting of the slices method changed: shown after Test."""
        if not self.active or self.key() is None:
            return
        self._dirty = True
        self.status.setText("Settings changed: press <b>Test</b> to see them.")
        self.b_test.setStyleSheet("font-weight: bold;")

    def defaults_for(self, it):
        """Method, side of the lines and slice width from the file type and unit."""
        kind, unit = it.get("kind", ""), it.get("unit")
        widgets = (self.method, self.lines, self.width1, self.width2, self.src2)
        for w in widgets:
            w.blockSignals(True)
        self.method.setCurrentIndex(1 if kind.startswith("ftir") else 0)
        down = kind in ("ftir_transmittance", "ftir_transmission")
        if not kind.startswith("ftir"):          # other files: from the data (dips or peaks)
            y = np.asarray(it["ch"][it["plot"]], dtype=float)
            y = y[np.isfinite(y)]
            if y.size > 20:
                med = float(np.median(y))
                down = med - float(np.percentile(y, 0.5)) > float(np.percentile(y, 99.5)) - med
        self.lines.setCurrentIndex(1 if down else 0)
        self.src2.setCurrentIndex(self.src2.findData("slices"))   # default: smoothed slices
        if unit != self.unit:            # new unit: default widths
            xs = np.asarray(it.get("xs", it["x"]), dtype=float)
            span = float(np.nanmax(xs) - np.nanmin(xs)) if xs.size else 1.0
            w1 = B.DEFAULT_WIDTH_CM if unit == "cm-1" else float(f"{span / 200:.2g}" or 1)
            self.width1.setValue(w1)
            self.width2.setValue(B.SECOND_FACTOR * w1)
            self.unit = unit
            label = f" ({unit})" if unit else ""
            self.width1_label.setText(f"Profile #1 width{label}:")
            self.width2_label.setText(f"Profile #2 width{label}:")
        for w in widgets:
            w.blockSignals(False)
        self._apply_mode_defaults(self.mode_defaults(kind))
        self._show_method()
        self._show_shift()

    def mode_defaults(self, kind):
        """Baseline settings of the file mode (host: e.g. TOPO scans), {} if none."""
        return {}

    def _apply_mode_defaults(self, d):
        """The baseline settings of the file mode; for a file without them, the
        settings used before the last such file come back (they do not carry
        over to the files of other kinds)."""
        combos = {"method": self.method, "mode": self.mode, "lines": self.lines,
                  "profile2": self.src2}
        spins = {"width1": self.width1, "width2": self.width2, "percentile": self.percentile,
                 "k": self.k, "widen": self.widen, "coarse": self.coarse, "window": self.win}
        saved = getattr(self, "_before_mode", None)
        if not d:
            if saved:                      # back to the settings of the other files
                self._before_mode = None
                skip = {"method", "lines", "_unit"} | (
                    {"width1", "width2"} if saved.get("_unit") != self.unit else set())
                keep = {k: v for k, v in saved.items() if k not in skip}
                self._apply_mode_defaults_values(keep, combos, spins)
            return
        if saved is None:
            self._before_mode = {**{n: b.currentData() for n, b in combos.items()},
                                 **{n: sp.value() for n, sp in spins.items()},
                                 "mask_lines": self.mask_lines.isChecked(), "_unit": self.unit}
        self._apply_mode_defaults_values(d, combos, spins)

    def _apply_mode_defaults_values(self, d, combos, spins):
        for name, box in combos.items():
            if name in d and box.findData(d[name]) >= 0:
                box.blockSignals(True)
                box.setCurrentIndex(box.findData(d[name]))
                box.blockSignals(False)
        for name, spin in spins.items():
            if name in d:
                spin.blockSignals(True)
                spin.setValue(type(spin.value())(d[name]))
                spin.blockSignals(False)
        if "width1" in d and "width2" not in d:
            self.width2.blockSignals(True)
            self.width2.setValue(B.SECOND_FACTOR * float(d["width1"]))
            self.width2.blockSignals(False)
        if "mask_lines" in d:
            self.mask_lines.blockSignals(True)
            self.mask_lines.setChecked(bool(d["mask_lines"]))
            self.mask_lines.blockSignals(False)
        self._show_custom()

    def set_enabled(self):
        k = self.key() if self.active else None
        for w in (self.b_next, self.b_skip):
            w.setEnabled(k is not None)
        last = self.pos >= len(self.keys) - 1
        self.b_next.setText("Apply" if last else "Apply && next \u25b6")
        self.b_next.setToolTip("Keep the corrected spectrum" if last else
                               "Keep the corrected spectrum and go to the next file")
        self.b_prev.setEnabled(self.active and self.pos > 0)
        self.walk_row.setVisible(len(self.keys) > 1)     # one file: no previous / skip
        self.btn_cancel.setEnabled(self.active)

    def key(self):
        return self.keys[self.pos] if self.pos < len(self.keys) else None

    def show_file(self):
        self.cancel_windows()
        self.cancel_mark()
        self.discard = {"first": 0, "last": 0, "windows": []}
        self.jumps = []
        k = self.key()
        if k is None:      # all done: save (if anything was corrected), back to the display
            self.result = self.preview = None
            self.host.tool_finished(self, bool(self.corrected()))
            return
        d = self.decisions.get(k)
        state = " (skipped before)" if d == "skip" else " (corrected before)" if d else ""
        self.progress.setText(f"File {self.pos + 1}/{len(self.keys)}: "
                              f"{self.items_by_key[k]['label']}{state}")
        if d and d != "skip":
            s = d["settings"]
            self.discard = {"first": s["n_first"], "last": s["n_last"],
                            "windows": list(s["windows"])}
            self.jumps = list(s.get("jumps", []))
        self.defaults_for(self.items_by_key[k])
        if not (d and d != "skip"):
            self.detect_jumps(recompute=False)       # proposed at once (Clear to ignore)
        else:
            self._show_jumps()
        self.set_enabled()
        self.recompute(rescale=True)

    def settings(self):
        s = {"window": B.ensure_odd(self.win.value()), "poly": B.DEFAULT_POLY,
             "outlier": self.outlier.value(), "n_first": self.discard["first"],
             "n_last": self.discard["last"], "windows": list(self.discard["windows"]),
             "jumps": sorted(self.jumps),
             "straight": self.straight.isChecked(),
             "anchor_first": self.anchor_first.isChecked(),
             "anchor_last": self.anchor_last.isChecked(),
             "method": self.method.currentData(),
             "mode": "ratio1" if self.sg_ratio.isChecked() else "minus1"}
        if s["method"] == "slices":
            s.update({"width1": self.width1.value(),
                      "width2": self.width2.value() if self.has_second else None,
                      "profile2": self.src2.currentData(),
                      "env_shift": self.env_shift.value(),
                      "lines": self.lines.currentData(), "percentile": self.percentile.value(),
                      "k": self.k.value(), "widen": self.widen.value(),
                      "coarse": self.coarse.value(),
                      "mask_lines": self.mask_lines.isChecked(),
                      "fwhm_n": self.fwhm_n.value(), "mode": self.mode.currentData(),
                      "custom": self.custom.text().strip(),
                      "unit": self.unit})
        return s

    def recompute(self, rescale=False, fit_y=False):
        k = self.key() if self.active else None
        if k is None:
            return
        self._dirty = False
        self.b_test.setStyleSheet("")
        if self.win.value() != B.ensure_odd(self.win.value()):
            self.win.setValue(B.ensure_odd(self.win.value()))
        it = self.items_by_key[k]
        s = self.settings()
        args = {key: v for key, v in s.items() if key != "unit"}
        QtWidgets.QApplication.setOverrideCursor(
            QtGui.QCursor(qenum(Qt, "CursorShape", "WaitCursor")))
        try:
            run = getattr(self.host, "run_busy", None)     # keeps the window answering
            job = (lambda: B.correct(it["x"], it["ch"], it["plot"], xs=it.get("xs"), **args))
            x, ch, pv = (run("Computing the baseline\u2026", job) if run and len(it["x"]) > 200000
                         else job())
            self.result, self.preview = (x, ch, s), pv
            ratio_note = ""
            if s.get("mode") in B.TRANSMITTANCE_MODES and pv is not None:
                b = np.asarray(pv["baseline"], dtype=float)
                b = b[np.isfinite(b)]
                if b.size and (np.mean(b <= 0) > 0.01 or np.median(np.abs(b)) < 0.05 *
                               np.nanpercentile(np.abs(pv["raw"]), 99)):
                    ratio_note = ("<br><span style='color:#b9770e'>The baseline is close to or "
                                  "below zero: I/I0 is not meaningful here (e.g. lock-in "
                                  "derivative spectra); subtract it instead.</span>")
            seg_note = ""
            if pv.get("segments"):
                failed = pv.get("failed") or []
                seg_note = f"<br>{pv['segments']} parts (jumps), each its own baseline."
                if failed:
                    seg_note += (f"<br><span style='color:#b9770e'>{len(failed)} part(s) got a "
                                 f"straight line instead: {failed[0]}"
                                 + (" (try a smaller \u201cFirst guess over\u201d)"
                                    if s["method"] == "slices" else "") + "</span>")
            if s["method"] == "slices":
                self.status.setText(
                    f"{len(x)}/{len(it['x'])} points kept; profile #1: {pv.get('nodes', 0)} "
                    f"slices, {pv.get('outliers', 0)} line point(s) ignored"
                    + (f", {pv.get('masked', 0)} masked by the peak finder"
                       if s["mask_lines"] else "")
                    + "." + seg_note + ratio_note)
            else:
                text = (f"{len(x)}/{len(it['x'])} points kept, "
                        f"{pv['outliers']} outlier point(s) interpolated.")
                wide, win = pv.get("widest", 0), pv.get("window", 0)
                if win and wide * 3 > win:      # the filter is about as wide as the lines
                    text += (f"<br><span style='color:#b9770e'>The lines span up to {wide} "
                             f"points, too many for a window of {win}: the baseline follows "
                             f"them. Use a window of at least {_odd(5 * wide)} points.</span>")
                self.status.setText(text + seg_note + ratio_note)
        except (ValueError, np.linalg.LinAlgError) as e:
            self.result = self.preview = None
            if s.get("mode") == "custom" and not self._check_custom():
                self.status.setText(f"Formula: {e} \u2013 correct it, then Test.")
            else:
                self.status.setText(f"Cannot compute a baseline ({e}): use Skip.")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.draw(rescale, fit_y=fit_y)

    # ------------------------------------------------------------- plotting
    @staticmethod
    def _fit_y(ax, lo, hi):
        """Vertical range of the curves of `ax` between lo and hi (x), 4 % margins."""
        ymin, ymax = np.inf, -np.inf
        for line in ax.get_lines():
            if line.get_gid() == "jump":     # (drawn over the whole height: not data)
                continue
            x = np.asarray(line.get_xdata(), dtype=float)
            y = np.asarray(line.get_ydata(), dtype=float)
            sel = (x >= min(lo, hi)) & (x <= max(lo, hi)) & np.isfinite(y)
            if sel.any():
                ymin, ymax = min(ymin, y[sel].min()), max(ymax, y[sel].max())
        if np.isfinite(ymin) and np.isfinite(ymax):
            pad = 0.04 * (ymax - ymin) or 0.5 * abs(ymax) or 1.0
            ax.set_ylim(ymin - pad, ymax + pad)

    def draw(self, rescale=True, fit_y=False):
        """Draw the current file in the main plot (keeps the zoom unless rescale;
        fit_y: keeps the horizontal zoom, both panels fitted vertically)."""
        if not self.active:
            return
        fig = self.host.figure
        view = None
        if not rescale and len(fig.axes) == 2:
            a1, a2 = fig.axes
            view = (a1.get_xlim(), a1.get_ylim(), a2.get_ylim())
        k = self.key()
        with mpl.rc_context({"font.size": self.host.font_size}):
            fig.clear()
            fig.set_layout_engine("constrained", h_pad=0, hspace=0)
            if k is None:
                ax = fig.add_subplot()
                ax.set_axis_off()
                ax.text(0.5, 0.5, "Baseline correction done",
                        ha="center", va="center", color="0.5", transform=ax.transAxes)
                self.host.canvas.draw_idle()
                return
            # two touching panels sharing one x axis (labels at the bottom only)
            ax1, ax2 = fig.subplots(2, 1, sharex=True)
            ax1.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
            it, pv = self.items_by_key[k], self.preview
            if pv is not None:
                xd = self.host.to_display(pv["x"])
                slices = self.method.currentData() == "slices"
                if pv.get("used") is not None:     # slices: the points the baseline is made of
                    ax1.plot(xd, pv["raw"], color="0.75", linewidth=1,
                             label="Raw spectrum (lines left out: gray)")
                    ax1.plot(xd, pv["used"], color="black", linewidth=1,
                             label="Points used for the baseline")
                else:
                    ax1.plot(xd, pv["raw"], color="black", linewidth=1, label="Raw spectrum")
                if pv["clean"] is not None:
                    ax1.plot(xd, pv["clean"], color="0.7", linewidth=1,
                             label="Outliers removed (interp.)")
                u = f" {self.unit}" if self.unit else ""
                lab = (f"Profile #1 ({self.width1.value():g}{u})" if slices else
                       "Straight line baseline" if self.straight.isChecked()
                       else f"SavGol baseline (win={B.ensure_odd(self.win.value())})")
                ax1.plot(xd, pv["baseline"], color="red", linewidth=1.5, label=lab)
                if pv.get("baseline2") is not None:
                    ax1.plot(xd, pv["baseline2"], color="tab:blue", linewidth=1.5,
                             label=f"Profile #2 ({self.width2.value():g}{u})")
                formula = (self.custom.text().strip() if self.mode.currentData() == "custom"
                           else self.mode.currentText())
                ax2.plot(xd, pv["corrected"], color="green", linewidth=1,
                         label=("Corrected: " + formula) if slices else "Corrected")
                ax2.legend(fontsize="small", loc="upper right")
            else:
                ax1.plot(self.host.to_display(it["x"]), it["ch"][it["plot"]], color="black",
                         linewidth=1)
            for lo, hi in self.discard["windows"]:
                a, b = self.host.to_display(np.array([lo, hi]))
                ax1.axvspan(min(a, b), max(a, b), color="red", alpha=0.15)
            for j in self.jumps:                     # separate baselines on each side
                xj = float(self.host.to_display(np.array([j]))[0])
                for ax in (ax1, ax2):
                    ax.axvline(xj, color="darkorange", linewidth=1.2, linestyle="--", gid="jump")
            if ax1.get_legend_handles_labels()[0]:
                ax1.legend(fontsize="small", loc="upper right")
            ax1.set_ylabel("Intensity")
            ax2.set_ylabel("Corrected")
            ax2.set_xlabel(self.host.xlabel())
            for ax in (ax1, ax2):
                ax.ticklabel_format(axis="x", useOffset=False, style="plain")
                ax.fmt_xdata = lambda v: f"{v:.10g}"
            if view is not None:
                ax1.set_xlim(view[0])
                if fit_y:                  # after Test: the new result fills the panels
                    for ax in (ax1, ax2):
                        self._fit_y(ax, *view[0])
                else:
                    ax1.set_ylim(view[1])
                    ax2.set_ylim(view[2])
        self.host.canvas.draw_idle()
        if self.b_windows.isChecked():
            self.make_span()

    # ------------------------------------------------------------- discards
    def add_discard(self, which, n):
        if self.key() is None:
            return
        self.discard[which] += max(0, n)
        self.status.setText(f"Discarding {self.discard[which]} {which} point(s) in total.")
        self.recompute(rescale=True)

    def reset_discards(self):
        self.discard = {"first": 0, "last": 0, "windows": []}
        self.recompute(rescale=True)

    def toggle_windows(self, on):
        if on:
            nav = self.host.nav
            if nav.mode:          # leave zoom / pan so the drag reaches the selector
                (nav.zoom if "zoom" in str(nav.mode) else nav.pan)()
            self.make_span()
            self.status.setText("Drag windows on the top plot to discard their points.")
        else:
            self.cancel_windows()

    def make_span(self):
        if self.span is not None:
            self.span.disconnect_events()
        axes = self.host.figure.axes
        if len(axes) != 2:
            return
        self.span = SpanSelector(axes[0], self.on_span, "horizontal", useblit=False,
                                 props=dict(facecolor="red", alpha=0.3))

    def cancel_windows(self):
        if self.span is not None:
            self.span.disconnect_events()
            self.span = None
        if self.b_windows.isChecked():
            self.b_windows.blockSignals(True)
            self.b_windows.setChecked(False)
            self.b_windows.blockSignals(False)

    def on_span(self, a, b):
        if abs(b - a) < 1e-12:
            return
        lo, hi = sorted(float(v) for v in self.host.from_display(np.array([a, b])))
        self.discard["windows"].append((lo, hi))
        self.recompute(rescale=False)

    # ------------------------------------------------------------- jumps
    def _show_jumps(self):
        if not self.jumps:
            self.jump_info.setText("No jump: one baseline for the whole spectrum.")
            return
        xs = sorted(float(v) for v in self.host.to_display(np.array(self.jumps)))
        du = getattr(self.host, "display_unit", "")
        u = f" {du}" if du else ""
        self.jump_info.setText(f"{len(xs)} jump(s) at " + ", ".join(f"{v:.8g}" for v in xs)
                               + f"{u}: a separate baseline on each side.")

    def detect_jumps(self, recompute=True):
        k = self.key()
        if k is None:
            return
        it = self.items_by_key[k]
        found = B.find_jumps(it["x"], it["ch"][it["plot"]],
                             min_rel=self.jump_rel.value() / 100.0)
        self.jumps = [p for p, _step in found]
        self._show_jumps()
        if recompute:
            self.recompute(fit_y=True)

    def clear_jumps(self):
        self.jumps = []
        self._show_jumps()
        if self.key() is not None:
            self.recompute(fit_y=True)

    def toggle_mark(self, on):
        if on:
            self.cancel_windows()
            nav = self.host.nav
            if nav.mode:          # leave zoom / pan so the click reaches the plot
                (nav.zoom if "zoom" in str(nav.mode) else nav.pan)()
            if self._mark_cid is None:
                self._mark_cid = self.host.canvas.mpl_connect("button_release_event",
                                                              self._on_mark)
            self.status.setText("Click on the plot where the signal jumps (right click: "
                                "remove the nearest jump).")
        else:
            self.cancel_mark()

    def cancel_mark(self):
        if self._mark_cid is not None:
            self.host.canvas.mpl_disconnect(self._mark_cid)
            self._mark_cid = None
        if self.b_mark.isChecked():
            self.b_mark.blockSignals(True)
            self.b_mark.setChecked(False)
            self.b_mark.blockSignals(False)

    def _on_mark(self, event):
        if not self.active or self.key() is None or event.xdata is None \
                or event.inaxes not in self.host.figure.axes:
            return
        x = float(self.host.from_display(np.array([event.xdata]))[0])
        if event.button == 3:
            if self.jumps:
                self.jumps.pop(int(np.argmin([abs(j - x) for j in self.jumps])))
        elif event.button == 1:          # at the steepest step next to the click
            it = self.items_by_key[self.key()]
            self.jumps.append(B.snap_jump(it["x"], it["ch"][it["plot"]], x))
        else:
            return
        self._show_jumps()
        self.recompute(fit_y=False)

    # ------------------------------------------------------------- navigation
    def apply_next(self):
        k = self.key()
        if k is None:
            return
        if self._dirty and self.method.currentData() == "slices":
            self.recompute()          # show what will be applied before keeping it
            self.status.setText(self.status.text() + "<br><b>The settings had changed: the "
                                "result above uses them now. Press Apply again to keep it.</b>")
            return
        if self.result is None:
            self.status.setText("No baseline for this file: use Skip.")
            return
        x, ch, s = self.result
        self.decisions[k] = {"x": x, "ch": ch, "settings": s}
        self.pos += 1
        self.show_file()

    def skip(self):
        if self.key() is None:
            return
        self.decisions[self.key()] = "skip"
        self.pos += 1
        self.show_file()

    def previous(self):
        if self.pos > 0:
            self.pos -= 1
            self.show_file()

    def corrected(self):
        """{key: (x, ch, settings)} of the files whose correction was applied."""
        return {k: (d["x"], d["ch"], d["settings"]) for k, d in self.decisions.items()
                if d != "skip"}

    def close_tool(self):
        self.cancel_windows()
        self.cancel_mark()
        self.active = False
        self.decisions, self.keys, self.pos = {}, [], 0
        self.progress.setText("")
        self.status.setText("")
        self.set_enabled()
