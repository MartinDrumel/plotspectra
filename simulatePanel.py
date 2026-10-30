#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
"Simulate" tab of PlotSpectra (Qt): spectrum simulated from a loaded catalog,
after Pickett/Cat2spectrum/Cat2spectrum_GUI.py (logic in catconv.py).

The panel lives in a (hidden by default) tab of the left part of the main
window and draws in the main plot: catalog sticks on top, simulated trace
below (touching panels, one x axis). "Simulate" computes the trace, "Add the
simulated trace" saves it and loads it, Cancel closes the tab.

The host (PlotSpectra's main window) provides: figure, canvas, font_size,
xlabel_mhz is not needed (frequencies are in MHz here) and
tool_finished(panel, commit). Subclasses implement catalogs() and
default_range(); writing the trace is done by the host (prepare()).
"""

import numpy as np
import matplotlib as mpl
from matplotlib.backends.qt_compat import QtCore, QtWidgets

import catconv as C

Qt = QtCore.Qt


class SimulatePanel(QtWidgets.QWidget):
    """Subclasses implement catalogs() -> list of dicts {key, label, x (MHz,
    sorted), y (linear intensities)}, default_key() and default_range()
    -> (lo, hi) in MHz or None."""

    DEFAULTS = {"step": 0.1, "fwhm": 0.34, "cutoff": 0.01, "T": 300.0, "M": 1.0}

    def __init__(self, host):
        super().__init__()
        self.setWindowTitle("Simulate catalog spectrum")
        self.host = host
        self.active = False
        self.cats, self.sim = {}, None     # sim: dict of the last simulation

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        g = QtWidgets.QGroupBox("Catalog")
        gl = QtWidgets.QVBoxLayout(g)
        self.cat_box = QtWidgets.QComboBox()
        self.cat_box.currentIndexChanged.connect(lambda _i: self.catalog_changed())
        gl.addWidget(self.cat_box)
        self.cat_info = QtWidgets.QLabel()
        self.cat_info.setEnabled(False)
        gl.addWidget(self.cat_info)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Mode")
        gl = QtWidgets.QVBoxLayout(g)
        self.mode_fixed = QtWidgets.QRadioButton("Fixed width")
        self.mode_doppler = QtWidgets.QRadioButton("Doppler")
        self.mode_preset = QtWidgets.QRadioButton(C.PRESETS["cp_hdr_4us"]["label"])
        self.mode_fixed.setChecked(True)
        for rb in (self.mode_fixed, self.mode_doppler, self.mode_preset):
            rb.toggled.connect(lambda on: on and self.mode_changed())
            gl.addWidget(rb)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Parameters")
        f = QtWidgets.QFormLayout(g)

        def spin(lo, hi, dec, val, step=None):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setValue(val)
            if step:
                s.setSingleStep(step)
            return s

        self.f_min = spin(0, 1e12, 4, 0, 10)
        self.f_max = spin(0, 1e12, 4, 0, 10)
        self.step = spin(1e-6, 1e6, 6, self.DEFAULTS["step"], 0.01)
        self.fwhm = spin(1e-6, 1e6, 4, self.DEFAULTS["fwhm"], 0.01)
        self.cutoff = spin(0, 1, 6, self.DEFAULTS["cutoff"], 0.001)
        self.temp = spin(1e-3, 1e5, 2, self.DEFAULTS["T"], 10)
        self.mass = spin(1e-3, 1e6, 3, self.DEFAULTS["M"], 1)
        self.cutoff.setToolTip("Lines weaker than this fraction of the strongest line are "
                               "left out")
        self.mass.setToolTip("Molar mass of the molecule (g/mol)")
        for label, w in (("Freq min (MHz):", self.f_min), ("Freq max (MHz):", self.f_max),
                         ("Step (MHz):", self.step), ("FWHM (MHz):", self.fwhm),
                         ("Cutoff fraction:", self.cutoff), ("Temperature (K):", self.temp),
                         ("Molar mass (g/mol):", self.mass)):
            f.addRow(label, w)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Trace")
        gl = QtWidgets.QVBoxLayout(g)
        self.trace_buttons = {}
        for key, text in C.TRACES.items():
            rb = QtWidgets.QRadioButton(text)
            rb.toggled.connect(lambda on: on and self.draw())
            gl.addWidget(rb)
            self.trace_buttons[key] = rb
        self.trace_buttons["absorbance"].setChecked(True)
        note = QtWidgets.QLabel("Catalog intensity = integrated intensity: the simulated "
                                "peak area equals it.")
        note.setWordWrap(True)
        note.setEnabled(False)
        gl.addWidget(note)
        lay.addWidget(g)

        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.btn_sim = QtWidgets.QPushButton("Simulate")
        self.btn_sim.clicked.connect(self.simulate)
        self.btn_add = QtWidgets.QPushButton("Add the simulated trace")
        self.btn_add.setToolTip("Save the trace (in the Processed folder of the catalog) and "
                                "load it")
        self.btn_add.clicked.connect(self.add)
        self.btn_cancel = QtWidgets.QPushButton("Cancel")
        self.btn_cancel.clicked.connect(lambda: self.host.tool_finished(self, False))
        lay.addWidget(self.btn_sim)
        lay.addWidget(self.btn_add)
        lay.addWidget(self.btn_cancel)
        self.load_check = QtWidgets.QCheckBox("Load the simulated trace")
        self.load_check.setChecked(True)
        self.load_check.hide()
        lay.addWidget(self.load_check)
        lay.addStretch()
        self.mode_changed()

    # ------------------------------------------------------------- opening
    def catalogs(self):
        raise NotImplementedError

    def default_key(self):
        return None

    def default_range(self):
        return None

    def open(self):
        items = self.catalogs()
        self.cats = {it["key"]: it for it in items}
        self.cat_box.blockSignals(True)
        self.cat_box.clear()
        for it in items:
            self.cat_box.addItem(it["label"], it["key"])
        k = self.default_key()
        if k in self.cats:
            self.cat_box.setCurrentIndex(self.cat_box.findData(k))
        self.cat_box.blockSignals(False)
        self.active = True
        self.status.setText("")
        self.catalog_changed(initial=True)

    def catalog(self):
        return self.cats.get(self.cat_box.currentData())

    def catalog_changed(self, initial=False):
        """New catalog: default window = part of it in the current view (or all)."""
        self.sim = None
        cat = self.catalog()
        if cat is None:
            self.cat_info.setText("No catalog loaded.")
            self.set_enabled()
            self.draw()
            return
        lo, hi = float(cat["x"][0]), float(cat["x"][-1])
        self.cat_info.setText(f"{len(cat['x'])} lines, {lo:.0f} - {hi:.0f} MHz")
        if not self.mode_preset.isChecked():
            view = self.default_range() if initial else None
            if view and view[1] > lo and view[0] < hi:
                lo, hi = max(lo, view[0]), min(hi, view[1])
            self.f_min.setValue(np.floor(lo))
            self.f_max.setValue(np.ceil(hi))
        self.set_enabled()
        self.draw()

    def mode(self):
        if self.mode_doppler.isChecked():
            return "doppler"
        return "cp_hdr_4us" if self.mode_preset.isChecked() else "fixed"

    def mode_changed(self):
        mode = self.mode()
        doppler = mode == "doppler"
        for w in (self.temp, self.mass):
            w.setEnabled(doppler)
        self.fwhm.setEnabled(not doppler)
        if mode in C.PRESETS:
            p = C.PRESETS[mode]
            self.f_min.setValue(p["f_min"])
            self.f_max.setValue(p["f_max"])
            self.step.setValue(p["step"])
            self.fwhm.setValue(p["fwhm"])
            self.cutoff.setValue(p["cutoff"])
        if self.active:
            self.draw()

    def params(self):
        return {"mode": self.mode(), "f_min": self.f_min.value(), "f_max": self.f_max.value(),
                "step": self.step.value(), "fwhm": self.fwhm.value(),
                "cutoff": self.cutoff.value(), "temperature": self.temp.value(),
                "molar_mass": self.mass.value()}

    def trace_kind(self):
        return next(k for k, rb in self.trace_buttons.items() if rb.isChecked())

    def set_enabled(self):
        has_cat = self.active and self.catalog() is not None
        self.btn_sim.setEnabled(has_cat)
        self.btn_add.setEnabled(has_cat)

    # ------------------------------------------------------------- computing
    def simulate(self):
        cat = self.catalog()
        if cat is None:
            return False
        p = self.params()
        try:
            grid, absorbance, n = C.simulate(
                cat["x"], cat["y"], "doppler" if p["mode"] == "doppler" else "fixed",
                p["f_min"], p["f_max"], p["step"], p["fwhm"], p["cutoff"],
                p["temperature"], p["molar_mass"])
        except ValueError as e:
            self.status.setText(str(e))
            return False
        self.sim = {"key": cat["key"], "params": p, "x": grid, "absorbance": absorbance,
                    "lines": n}
        self.status.setText(f"{n} line(s) used, {len(grid)} points.")
        self.draw()
        return True

    def current_trace(self):
        if self.sim is None:
            return None
        return C.trace(self.sim["x"], self.sim["absorbance"], self.trace_kind())

    def add(self):
        """Simulate again if the catalog or parameters changed, then add."""
        cat = self.catalog()
        if (self.sim is None or self.sim["key"] != cat["key"]
                or self.sim["params"] != self.params()):
            if not self.simulate():
                return
        self.host.tool_finished(self, True)

    # ------------------------------------------------------------- plotting
    def draw(self):
        if not self.active:
            return
        cat = self.catalog()
        fig = self.host.figure
        with mpl.rc_context({"font.size": self.host.font_size}):
            fig.clear()
            fig.set_layout_engine("constrained", h_pad=0, hspace=0)
            ax1, ax2 = fig.subplots(2, 1, sharex=True)
            ax1.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
            lo, hi = self.f_min.value(), self.f_max.value()
            if cat is not None and hi > lo:
                i0, i1 = np.searchsorted(cat["x"], [lo, hi])
                x, y = cat["x"][i0:i1], cat["y"][i0:i1]
                if x.size > 4000:        # strongest line per pixel column (same look)
                    bins = ((x - lo) * (4000 / (hi - lo))).astype(np.int64)
                    order = np.lexsort((-y, bins))
                    first = np.flatnonzero(np.r_[True, np.diff(bins[order]) != 0])
                    x, y = x[order[first]], y[order[first]]
                label = "Catalog"
                if y.size and y.max() > 0:    # power of ten in the label, not above the axis
                    e = 3 * int(np.floor(np.log10(y.max()) / 3))
                    if e:
                        y = y / 10.0 ** e
                        label = f"Catalog / 10$^{{{e}}}$"
                ax1.vlines(x, 0, y, color="tab:red", linewidth=1)
                ax1.set_xlim(lo, hi)
                if y.size:
                    ax1.set_ylim(0, 1.05 * y.max())
                ax1.set_ylabel(label)
            else:
                ax1.set_ylabel("Catalog")
            tr = self.current_trace()
            if tr is not None:
                ax2.plot(self.sim["x"], tr, color="black", linewidth=1)
                ax2.set_xlim(lo, hi)
            else:
                ax2.text(0.5, 0.5, "Press Simulate", ha="center", va="center", color="0.5",
                         transform=ax2.transAxes)
            ax2.set_ylabel(C.TRACES[self.trace_kind()])
            ax2.set_xlabel("Frequency /MHz")
            for ax in (ax1, ax2):
                ax.ticklabel_format(axis="x", useOffset=False, style="plain")
                ax.fmt_xdata = lambda v: f"{v:.10g}"
        self.host.canvas.draw_idle()

    def close_tool(self):
        self.active = False
        self.sim = None
        self.status.setText("")
        self.set_enabled()
