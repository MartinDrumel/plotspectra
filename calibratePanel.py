#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
"Calibrate" tab of PlotSpectra (Qt): frequency calibration of a spectrum
with reference lines, after FT-IR/Calibration/calibration.py (logic in
calibration.py).

Steps, from top to bottom of the panel: find the peaks of the spectrum,
choose the peaks used (intensity / frequency window), tick the references
(grouped by molecule, then range and source), fit, apply. The main plot shows
the spectrum and its peaks (top), the reference lines (middle, normalised per
file) and Exp - Ref before / after calibration with the fitted line (bottom).

The host provides: figure, canvas, nav, font_size, tool_finished(panel, commit).
Subclasses implement spectrum() -> {key, label, x (cm-1, sorted), y} and
reference_folder(); the host writes the calibrated files (prepare()).
"""

import os

import numpy as np
import matplotlib as mpl
from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets

import calibration as K

Qt = QtCore.Qt


def qenum(owner, enum_name, member):
    try:
        return getattr(getattr(owner, enum_name), member)
    except AttributeError:
        return getattr(owner, member)


def envelope(x, y, n_bins=20000):
    """Min / max per bin: the look of a huge trace with few points."""
    if len(x) <= 2 * n_bins:
        return x, y
    edges = np.linspace(0, len(x), n_bins + 1).astype(int)
    xs, ys = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = y[a:b]
        i, j = a + int(np.argmin(seg)), a + int(np.argmax(seg))
        for k in sorted((i, j)):
            xs.append(x[k])
            ys.append(y[k])
    return np.array(xs), np.array(ys)


def number_edit(text, tip=""):
    e = QtWidgets.QLineEdit(text)
    e.setToolTip(tip)
    return e


class CalibratePanel(QtWidgets.QWidget):
    COLORS = mpl.rcParams["axes.prop_cycle"].by_key()["color"]

    def __init__(self, host):
        super().__init__()
        self.setWindowTitle("Calibration with references")
        self.host = host
        self.active = False
        self.spec, self.peaks, self.fit, self.ref_cache = None, None, None, {}
        self.refs = []

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        g = QtWidgets.QGroupBox("Spectrum")
        gl = QtWidgets.QVBoxLayout(g)
        self.spec_label = QtWidgets.QLabel()
        self.spec_label.setWordWrap(True)
        gl.addWidget(self.spec_label)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("1. Peak finder")
        f = QtWidgets.QFormLayout(g)
        self.snr = QtWidgets.QDoubleSpinBox()
        self.snr.setRange(0.1, 1000)
        self.snr.setValue(3.0)
        self.snr.setToolTip("Peaks kept when (y - baseline) / noise >= this value")
        self.window = QtWidgets.QSpinBox()
        self.window.setRange(11, 10_000_001)
        self.window.setSingleStep(100)
        self.window.setValue(1001)
        self.window.setToolTip("Window (points) of the rolling baseline and noise")
        self.side = QtWidgets.QComboBox()
        for text, key in (("Automatic", "auto"), ("Peaks up (absorbance, emission)", "high"),
                          ("Peaks down (transmittance)", "low")):
            self.side.addItem(text, key)
        self.refine = QtWidgets.QCheckBox("Refine the centres (parabola, sub-point accuracy)")
        self.refine.setChecked(True)
        b = QtWidgets.QPushButton("Find peaks")
        b.clicked.connect(self.find_peaks)
        self.peak_info = QtWidgets.QLabel()
        f.addRow("SNR threshold:", self.snr)
        f.addRow("Window:", self.window)
        f.addRow("Peaks:", self.side)
        f.addRow(self.refine)
        f.addRow(b)
        f.addRow(self.peak_info)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("2. Peaks used")
        f = QtWidgets.QFormLayout(g)
        self.int_low = number_edit("0.3", "Peaks with intensity above this value")
        self.int_high = number_edit("0.9", "Peaks with intensity below this value")
        self.f_low = number_edit("", "Minimum wavenumber (cm-1)")
        self.f_high = number_edit("", "Maximum wavenumber (cm-1)")
        for e in (self.int_low, self.int_high, self.f_low, self.f_high):
            e.editingFinished.connect(self.draw)
        f.addRow("Intensity min:", self.int_low)
        f.addRow("Intensity max:", self.int_high)
        f.addRow("From (cm-1):", self.f_low)
        f.addRow("To (cm-1):", self.f_high)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("3. References")
        gl = QtWidgets.QVBoxLayout(g)
        self.only_cover = QtWidgets.QCheckBox("Only the references covering the spectrum")
        self.only_cover.setChecked(True)
        self.only_cover.toggled.connect(lambda _v: self.fill_tree())
        gl.addWidget(self.only_cover)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Reference", "Range", "Source"])
        self.tree.setMinimumHeight(180)
        self.tree.itemChanged.connect(lambda _i, _c: self.refs_changed())
        gl.addWidget(self.tree)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("HITRAN intensity cutoff:"))
        self.cutoff = number_edit("1e-22", "HITRAN lines weaker than this are not used")
        self.cutoff.editingFinished.connect(self.refs_changed)
        row.addWidget(self.cutoff)
        gl.addLayout(row)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("4. Fit")
        f = QtWidgets.QFormLayout(g)
        self.tol = number_edit("1e-6", "Match when |peak - reference| < tolerance x peak")
        self.outlier = QtWidgets.QDoubleSpinBox()
        self.outlier.setRange(0.1, 100)
        self.outlier.setValue(1.5)
        self.outlier.setToolTip("Second pass without the matches with |residual| > k sigma")
        self.zero = QtWidgets.QCheckBox("Intercept = 0 (multiplicative correction only)")
        b = QtWidgets.QPushButton("Fit")
        b.clicked.connect(self.do_fit)
        self.fit_info = QtWidgets.QLabel()
        self.fit_info.setWordWrap(True)
        self.fit_info.setTextInteractionFlags(qenum(Qt, "TextInteractionFlag",
                                                    "TextSelectableByMouse"))
        f.addRow("Tolerance (relative):", self.tol)
        f.addRow("Outlier rejection (k):", self.outlier)
        f.addRow(self.zero)
        f.addRow(b)
        f.addRow(self.fit_info)
        lay.addWidget(g)

        self.apply_others = QtWidgets.QCheckBox("Also calibrate the other displayed files")
        self.save_peaks = QtWidgets.QCheckBox("Also save the calibrated peak list")
        self.load_check = QtWidgets.QCheckBox("Load the calibrated files and hide the originals")
        self.load_check.setChecked(True)
        for w in (self.apply_others, self.save_peaks, self.load_check):
            lay.addWidget(w)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        row = QtWidgets.QHBoxLayout()
        self.btn_apply = QtWidgets.QPushButton("Apply calibration")
        self.btn_apply.clicked.connect(self.apply)
        b = self.btn_cancel = QtWidgets.QPushButton("Cancel")
        b.clicked.connect(lambda: self.host.tool_finished(self, False))
        row.addWidget(self.btn_apply)
        row.addWidget(b)
        lay.addLayout(row)
        lay.addStretch()

    # ------------------------------------------------------------- opening
    def spectrum(self):
        raise NotImplementedError

    def reference_folder(self):
        raise NotImplementedError

    def open(self):
        self.spec = self.spectrum()
        self.peaks, self.fit = None, None
        self.active = True
        self.status.setText("")
        self.fit_info.setText("")
        self.peak_info.setText("")
        if self.spec is None:
            self.spec_label.setText("Select a spectrum in the Files list first.")
            self.draw()
            return
        x = self.spec["x"]
        self.spec_label.setText(f"<b>{self.spec['label']}</b><br>{x.size} points, "
                                f"{x[0]:.4f} - {x[-1]:.4f} cm<sup>-1</sup>")
        self.f_low.setText(f"{x[0]:.4f}")
        self.f_high.setText(f"{x[-1]:.4f}")
        self.zero.setChecked(bool(x[-1] >= 1000))   # as calibration.py: through 0 above FIR
        self.refs = K.list_references(self.reference_folder())
        self.fill_tree()
        self.find_peaks()

    def covers(self, r):
        x = self.spec["x"]
        return r["lo"] is None or (r["hi"] >= x[0] and r["lo"] <= x[-1])

    def fill_tree(self):
        """References grouped by molecule; those covering the spectrum first."""
        if self.spec is None:
            return
        checked = set(self.checked_paths())
        self.tree.blockSignals(True)
        self.tree.clear()
        groups = {}
        for r in self.refs:
            if self.only_cover.isChecked() and not self.covers(r):
                continue
            groups.setdefault(r["molecule"], []).append(r)
        for mol in sorted(groups, key=lambda m: (not any(self.covers(r) for r in groups[m]), m)):
            top = QtWidgets.QTreeWidgetItem([mol, "", ""])
            top.setFlags(top.flags() | qenum(Qt, "ItemFlag", "ItemIsAutoTristate")
                         | qenum(Qt, "ItemFlag", "ItemIsUserCheckable"))
            self.tree.addTopLevelItem(top)
            for r in sorted(groups[mol], key=lambda r: (not self.covers(r), r["lo"] or 0)):
                it = QtWidgets.QTreeWidgetItem([r["file"], r["range"], r["source"]])
                it.setFlags(it.flags() | qenum(Qt, "ItemFlag", "ItemIsUserCheckable"))
                it.setCheckState(0, qenum(Qt, "CheckState",
                                          "Checked" if r["path"] in checked else "Unchecked"))
                it.setData(0, qenum(Qt, "ItemDataRole", "UserRole"), r["path"])
                it.setToolTip(0, r["path"])
                if not self.covers(r):
                    for c in range(3):
                        it.setForeground(c, QtGui.QBrush(QtGui.QColor("gray")))
                top.addChild(it)
            top.setExpanded(any(self.covers(r) for r in groups[mol]))
        self.tree.resizeColumnToContents(1)
        self.tree.blockSignals(False)

    def checked_paths(self):
        out = []
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            for j in range(top.childCount()):
                it = top.child(j)
                if it.checkState(0) == qenum(Qt, "CheckState", "Checked"):
                    out.append(it.data(0, qenum(Qt, "ItemDataRole", "UserRole")))
        return out

    # ------------------------------------------------------------- steps
    def value(self, edit, default):
        try:
            return float(edit.text().replace(",", "."))
        except ValueError:
            return default

    def find_peaks(self):
        if self.spec is None:
            return
        QtWidgets.QApplication.setOverrideCursor(QtGui.QCursor(qenum(Qt, "CursorShape",
                                                                     "WaitCursor")))
        try:
            px, py, z, side = K.find_peaks(self.spec["x"], self.spec["y"], self.snr.value(),
                                           side=self.side.currentData(),
                                           window=self.window.value(),
                                           refine=self.refine.isChecked())
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.peaks = {"x": px, "y": py, "side": side}
        self.fit = None
        self.peak_info.setText(f"{px.size} peaks ({'up' if side == 'high' else 'down'})")
        self.draw(rescale=True)

    def references(self):
        """(per-file list of (path, freq, int), all frequencies) within the spectrum."""
        cutoff = self.value(self.cutoff, 1e-22)
        x = self.spec["x"]
        sets = []
        for path in self.checked_paths():
            key = (path, cutoff)
            if key not in self.ref_cache:
                self.ref_cache[key] = K.read_reference(path, cutoff)
            fr, it = self.ref_cache[key]
            m = (fr >= x[0]) & (fr <= x[-1])
            sets.append((path, fr[m], it[m]))
        allf = np.concatenate([s[1] for s in sets]) if sets else np.array([])
        return sets, allf

    def refs_changed(self):
        self.fit = None
        self.draw()

    def used_peaks(self):
        p = self.peaks
        return K.select_peaks(p["x"], p["y"], self.value(self.int_low, 0.3),
                              self.value(self.int_high, 0.9),
                              self.value(self.f_low, None), self.value(self.f_high, None))

    def do_fit(self):
        if self.peaks is None:
            return False
        sets, allf = self.references()
        if not sets:
            self.fit_info.setText("Tick at least one reference.")
            return False
        sp, _ = self.used_peaks()
        mp, mr = K.find_matches(allf, sp, self.value(self.tol, 1e-6))
        try:
            fit = K.calibrate(mp, mr, self.zero.isChecked(), self.outlier.value())
        except ValueError as e:
            self.fit = None
            self.fit_info.setText(f"{e} ({len(mp)} match(es), {len(sp)} peaks used, "
                                  f"{len(allf)} reference lines in range)")
            self.draw()
            return False
        self.fit = fit
        before = np.std(fit["final"]["diff"], ddof=1) if len(fit["final"]["diff"]) > 1 else 0
        self.fit_info.setText(
            f"{len(mp)} matches, {fit['rejected']} rejected (> {self.outlier.value():g} "
            f"σ)\nslope = {fit['slope']:.6e}\nintercept = {fit['intercept']:.6e} cm-1\n"
            f"σ before: {before:.3e} cm-1, after: {fit['sigma']:.3e} cm-1")
        self.draw()
        return True

    def apply(self):
        if self.fit is None and not self.do_fit():
            self.status.setText("Fit first (peaks, references).")
            return
        self.host.tool_finished(self, True)

    # ------------------------------------------------------------- plotting
    def draw(self, rescale=False):
        if not self.active:
            return
        fig = self.host.figure
        view = None
        if not rescale and len(fig.axes) == 3:
            view = fig.axes[0].get_xlim()
        with mpl.rc_context({"font.size": self.host.font_size}):
            fig.clear()
            fig.set_layout_engine("constrained", h_pad=0, hspace=0)
            gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 0.55, 1.0])
            ax = fig.add_subplot(gs[0])
            rx = fig.add_subplot(gs[1], sharex=ax)
            bx = fig.add_subplot(gs[2], sharex=ax)
            for a in (ax, rx):
                a.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
            if self.spec is not None:
                x, y = self.spec["x"], self.spec["y"]
                ex, ey = envelope(x, y)
                ax.plot(ex, ey, color="0.6", linewidth=0.7, label="Spectrum")
                if self.peaks is not None:
                    p = self.peaks
                    ax.plot(p["x"], p["y"], ".", color="0.45", markersize=3, label="Peaks")
                    sp, sy = self.used_peaks()
                    ax.plot(sp, sy, ".", color="black", markersize=5, label="Peaks used")
                    for v in (self.value(self.int_low, None), self.value(self.int_high, None)):
                        if v is not None:
                            ax.axhline(v, color="red", linestyle="--", linewidth=1)
                ax.legend(fontsize="small", loc="upper right")
                sets, _ = self.references()
                for k, (path, fr, it) in enumerate(sets):
                    if fr.size and it.max() > 0:
                        rx.vlines(fr, 0, it / it.max(), color=self.COLORS[k % len(self.COLORS)],
                                  linewidth=1, label=os.path.basename(path))
                if sets:
                    rx.legend(fontsize="x-small", loc="upper right")
                rx.set_ylim(0, 1.05)
                if self.fit is not None:
                    p1, p2 = self.fit["pass1"], self.fit["final"]
                    bx.plot(p1["mp"], p1["diff"], "o", color="tab:blue", alpha=0.2)
                    bx.plot(p1["mp"], p1["resid"], "o", color="tab:red", alpha=0.2)
                    bx.plot(p2["mp"], p2["diff"], "o", color="tab:blue", label="before calibration")
                    bx.plot(p2["mp"], p2["resid"], "o", color="tab:red", label="after calibration")
                    order = np.argsort(p2["mp"])
                    bx.plot(p2["mp"][order], p2["line"][order], color="tab:green", label="fit")
                    bx.axhline(0, color="black", linestyle="--", linewidth=1)
                    bx.legend(fontsize="small", loc="upper left")
                else:
                    bx.text(0.5, 0.5, "Tick references, then Fit", ha="center", va="center",
                            color="0.5", transform=bx.transAxes)
                ax.set_xlim(*(view or (x[0], x[-1])))
            ax.set_ylabel("Intensity")
            rx.set_ylabel("Ref. (norm.)")
            bx.set_ylabel("Exp. − Ref. / cm$^{-1}$")
            bx.set_xlabel("Wavenumber / cm$^{-1}$")
            for a in (ax, rx, bx):
                a.ticklabel_format(axis="x", useOffset=False, style="plain")
                a.fmt_xdata = lambda v: f"{v:.10g}"
        self.host.canvas.draw_idle()

    def close_tool(self):
        self.active = False
        self.peaks = self.fit = None
        self.status.setText("")
