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
from matplotlib.backends.qt_compat import QtCore, QtWidgets

import baseline as B

Qt = QtCore.Qt


def qenum(owner, enum_name, member):
    try:
        return getattr(getattr(owner, enum_name), member)
    except AttributeError:
        return getattr(owner, member)


class BaselinePanel(QtWidgets.QWidget):
    """Subclasses implement items() -> list of dicts {key, label, x (MHz,
    sorted), ch {name: y}, plot}."""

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

        g = QtWidgets.QGroupBox("Files")
        gl = QtWidgets.QVBoxLayout(g)
        self.start_selected = QtWidgets.QRadioButton("Start with the selected file")
        self.start_first = QtWidgets.QRadioButton("Start with the first loaded file")
        self.only_current = QtWidgets.QRadioButton("Only the selected file")
        self.start_selected.setToolTip("Then the next loaded files (Skip leaves a file unchanged)")
        self.only_current.setToolTip("Correct the selected file only, then back to the display")
        self.only_current.setChecked(True)
        for rb in (self.start_selected, self.start_first, self.only_current):
            rb.toggled.connect(lambda on: on and self.active and self.restart())
            gl.addWidget(rb)
        self.progress = QtWidgets.QLabel()
        self.progress.setWordWrap(True)
        self.progress.setStyleSheet("font-weight: bold; color: #1a5fb4;")
        gl.addWidget(self.progress)
        lay.addWidget(g)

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

        g = QtWidgets.QGroupBox("Baseline")
        f = QtWidgets.QGridLayout(g)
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
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("File")
        f = QtWidgets.QGridLayout(g)
        self.b_prev = QtWidgets.QPushButton("◀ Previous")
        self.b_next = QtWidgets.QPushButton("Apply && next ▶")
        self.b_skip = QtWidgets.QPushButton("Skip ▶")
        self.b_next.setToolTip("Keep the corrected spectrum and go to the next file")
        self.b_skip.setToolTip("Leave this file unchanged and go to the next file")
        self.b_prev.clicked.connect(self.previous)
        self.b_next.clicked.connect(self.apply_next)
        self.b_skip.clicked.connect(self.skip)
        f.addWidget(self.b_prev, 0, 0)
        f.addWidget(self.b_next, 0, 1)
        f.addWidget(self.b_skip, 1, 0, 1, 2)
        lay.addWidget(g)

        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.load_check = QtWidgets.QCheckBox("Load the corrected files and hide the originals")
        self.load_check.setChecked(True)
        lay.addWidget(self.load_check)
        self.btn_cancel = QtWidgets.QPushButton("Cancel")
        self.btn_cancel.setToolTip("Stop and drop the corrections (no file is changed)")
        self.btn_cancel.clicked.connect(lambda: self.host.tool_finished(self, False))
        lay.addWidget(self.btn_cancel)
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
        """(Re)start the walk over all the files; decisions are kept."""
        keys = self.all_keys
        if self.only_current.isChecked():
            keys = [self.selected_key if self.selected_key in keys else keys[0]] if keys else []
        elif self.start_selected.isChecked() and self.selected_key in keys:
            i = keys.index(self.selected_key)
            keys = keys[i:] + keys[:i]
        self.keys, self.pos = list(keys), 0
        self.show_file()

    def set_enabled(self):
        k = self.key() if self.active else None
        for w in (self.b_next, self.b_skip):
            w.setEnabled(k is not None)
        self.b_prev.setEnabled(self.active and self.pos > 0)
        self.btn_cancel.setEnabled(self.active)

    def key(self):
        return self.keys[self.pos] if self.pos < len(self.keys) else None

    def show_file(self):
        self.cancel_windows()
        self.discard = {"first": 0, "last": 0, "windows": []}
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
        self.set_enabled()
        self.recompute(rescale=True)

    def settings(self):
        return {"window": B.ensure_odd(self.win.value()), "poly": B.DEFAULT_POLY,
                "outlier": self.outlier.value(), "n_first": self.discard["first"],
                "n_last": self.discard["last"], "windows": list(self.discard["windows"]),
                "straight": self.straight.isChecked(),
                "anchor_first": self.anchor_first.isChecked(),
                "anchor_last": self.anchor_last.isChecked()}

    def recompute(self, rescale=False):
        k = self.key() if self.active else None
        if k is None:
            return
        if self.win.value() != B.ensure_odd(self.win.value()):
            self.win.setValue(B.ensure_odd(self.win.value()))
        it = self.items_by_key[k]
        s = self.settings()
        try:
            x, ch, pv = B.correct(it["x"], it["ch"], it["plot"], **s)
            self.result, self.preview = (x, ch, s), pv
            self.status.setText(f"{len(x)}/{len(it['x'])} points kept, "
                                f"{pv['outliers']} outlier point(s) interpolated.")
        except (ValueError, np.linalg.LinAlgError) as e:
            self.result = self.preview = None
            self.status.setText(f"Cannot compute a baseline ({e}): use Skip.")
        self.draw(rescale)

    # ------------------------------------------------------------- plotting
    def draw(self, rescale=True):
        """Draw the current file in the main plot (keeps the zoom unless rescale)."""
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
                ax1.plot(xd, pv["raw"], color="black", linewidth=1, label="Raw spectrum")
                ax1.plot(xd, pv["clean"], color="0.7", linewidth=1,
                         label="Outliers removed (interp.)")
                lab = ("Straight line baseline" if self.straight.isChecked()
                       else f"SavGol baseline (win={B.ensure_odd(self.win.value())})")
                ax1.plot(xd, pv["baseline"], color="red", linewidth=1.5, label=lab)
                ax2.plot(xd, pv["raw"] - pv["baseline"], color="green", linewidth=1,
                         label="Corrected")
                ax2.legend(fontsize="small", loc="upper right")
            else:
                ax1.plot(self.host.to_display(it["x"]), it["ch"][it["plot"]], color="black",
                         linewidth=1)
            for lo, hi in self.discard["windows"]:
                a, b = self.host.to_display(np.array([lo, hi]))
                ax1.axvspan(min(a, b), max(a, b), color="red", alpha=0.15)
            ax1.legend(fontsize="small", loc="upper right")
            ax1.set_ylabel("Intensity")
            ax2.set_ylabel("Corrected")
            ax2.set_xlabel(self.host.xlabel())
            for ax in (ax1, ax2):
                ax.ticklabel_format(axis="x", useOffset=False, style="plain")
                ax.fmt_xdata = lambda v: f"{v:.10g}"
            if view is not None:
                ax1.set_xlim(view[0])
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

    # ------------------------------------------------------------- navigation
    def apply_next(self):
        k = self.key()
        if k is None:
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
        self.active = False
        self.decisions, self.keys, self.pos = {}, [], 0
        self.progress.setText("")
        self.status.setText("")
        self.set_enabled()
