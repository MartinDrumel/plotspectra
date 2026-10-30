#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
"Clean duplicates" tab of PlotSpectra (Qt), after SelectBestScans/cleanDuplicatesGUI.py.

The panel lives in a tab of the left part of the main window and draws in the
main plot. Top: the files to clean (ticked by default, except the gray =
processed ones) and a summary. Below: the spectra of the current region -
tick one to keep it, two or more to average their common points -, the
"extra frequency points" to keep, a gear per spectrum to trim it, Apply /
Undo / Previous / Next, then Finish / Cancel.

The host (PlotSpectra's main window) provides: figure, canvas, nav,
font_size, to_display(x_mhz), xlabel() and tool_finished(panel, commit).
Writing and loading the results is done by the host (CleanDuplicatesPanel in
plotSpectraGUI.py) from `applied`, `groups` and `data`.
"""

import colorsys

import numpy as np
import matplotlib as mpl
from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets

import duplicates as D

Qt = QtCore.Qt


def qenum(owner, enum_name, member):
    try:
        return getattr(getattr(owner, enum_name), member)
    except AttributeError:
        return getattr(owner, member)


def make_palette(n):
    """n well separated colours (golden-angle hue steps)."""
    return [colorsys.hsv_to_rgb((i * 0.618033988749895) % 1.0, 0.85, 0.92) for i in range(n)]


def hex_color(rgb):
    return "#%02x%02x%02x" % tuple(int(round(255 * c)) for c in rgb[:3])


def gear_icon(color):
    pix = QtGui.QPixmap(32, 32)
    pix.fill(qenum(Qt, "GlobalColor", "transparent"))
    p = QtGui.QPainter(pix)
    p.setRenderHint(qenum(QtGui.QPainter, "RenderHint", "Antialiasing"))
    pen = QtGui.QPen(color, 3)
    pen.setCapStyle(qenum(Qt, "PenCapStyle", "RoundCap"))
    p.setPen(pen)
    for k in range(8):
        a = k * np.pi / 4
        p.drawLine(QtCore.QPointF(16 + 8 * np.cos(a), 16 + 8 * np.sin(a)),
                   QtCore.QPointF(16 + 13 * np.cos(a), 16 + 13 * np.sin(a)))
    p.setBrush(color)
    p.drawEllipse(QtCore.QPointF(16, 16), 8, 8)
    p.setBrush(qenum(Qt, "GlobalColor", "white"))
    p.drawEllipse(QtCore.QPointF(16, 16), 3, 3)
    p.end()
    return QtGui.QIcon(pix)


def elided(widget, text, width):
    """Text shortened in the middle (keeps the [scan number] at the end)."""
    return widget.fontMetrics().elidedText(text, qenum(Qt, "TextElideMode", "ElideMiddle"), width)


def clear_layout(layout):
    """Remove (and hide at once) every widget of a layout."""
    while layout.count():
        w = layout.takeAt(0).widget()
        if w is not None:
            w.hide()
            w.setParent(None)
            w.deleteLater()


class TrimDialog(QtWidgets.QDialog):
    """Remove n first / n last points of a spectrum (or reset it)."""

    def __init__(self, parent, name, cfg):
        super().__init__(parent)
        self.setWindowTitle("Trim spectrum")
        self.reset = False
        lay = QtWidgets.QGridLayout(self)
        lay.addWidget(QtWidgets.QLabel(f"<b>{name}</b>"), 0, 0, 1, 2)
        self.first = QtWidgets.QCheckBox("Remove n first points")
        self.last = QtWidgets.QCheckBox("Remove n last points")
        self.n_first, self.n_last = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
        for i, (cb, sp, on, n) in enumerate(((self.first, self.n_first, cfg[0], cfg[1]),
                                             (self.last, self.n_last, cfg[2], cfg[3]))):
            cb.setChecked(on)
            sp.setRange(0, 999999)
            sp.setValue(n)
            lay.addWidget(cb, i + 1, 0)
            lay.addWidget(sp, i + 1, 1)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("Apply", self.accept), ("Reset", self._reset), ("Cancel", self.reject)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addLayout(row, 3, 0, 1, 2)

    def _reset(self):
        self.reset = True
        self.accept()

    def values(self):
        return (self.first.isChecked(), self.n_first.value(),
                self.last.isChecked(), self.n_last.value())


class DuplicatesPanel(QtWidgets.QWidget):
    """Subclasses implement spectra() -> list of dicts {key, label, x (MHz),
    ch {name: y}, plot (channel drawn), checked (default tick), gray}."""

    NAME_WIDTH = 230    # pixels for the file names in the selection

    def __init__(self, host):
        super().__init__()
        self.setWindowTitle("Clean duplicates")
        self.host = host
        self.active = False
        self.spectra, self.order, self.data = {}, [], {}
        self.trims, self.groups, self.index, self.applied = {}, [], 0, {}
        self.cleaning, self.colors, self.ticks, self.extra_ticks = False, {}, {}, {}
        self.view = ("overview", None)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        g = QtWidgets.QGroupBox("Files to clean")
        gl = QtWidgets.QVBoxLayout(g)
        self.file_list = QtWidgets.QListWidget()
        self.file_list.setMinimumHeight(150)
        self.file_list.setTextElideMode(qenum(Qt, "TextElideMode", "ElideMiddle"))
        self.file_list.itemChanged.connect(lambda _i: self.files_changed())
        gl.addWidget(self.file_list)
        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        gl.addWidget(self.summary)
        row = QtWidgets.QHBoxLayout()
        self.btn_clean = QtWidgets.QPushButton("Clean duplicates")
        self.btn_clean.setToolTip("Go through the regions with duplicates, one at a time")
        self.btn_clean.clicked.connect(self.start)
        self.btn_all = QtWidgets.QPushButton("Show all")
        self.btn_all.clicked.connect(self.show_overview)
        row.addWidget(self.btn_clean)
        row.addWidget(self.btn_all)
        gl.addLayout(row)
        lay.addWidget(g)

        self.sel_group = QtWidgets.QGroupBox("Selection")
        sl = QtWidgets.QVBoxLayout(self.sel_group)
        self.sel_box = QtWidgets.QWidget()
        self.sel_layout = QtWidgets.QVBoxLayout(self.sel_box)
        self.sel_layout.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(self.sel_box)
        grid = QtWidgets.QGridLayout()
        self.btn_apply = QtWidgets.QPushButton("Apply selection")
        self.btn_undo = QtWidgets.QPushButton("Undo")
        self.btn_prev = QtWidgets.QPushButton("◀ Previous")
        self.btn_next = QtWidgets.QPushButton("Apply && next ▶")
        self.btn_next.setToolTip("Apply the selection to this region and go to the next one")
        self.btn_apply.clicked.connect(self.apply)
        self.btn_undo.clicked.connect(self.undo)
        self.btn_prev.clicked.connect(lambda: self.go(-1))
        self.btn_next.clicked.connect(self.next)
        grid.addWidget(self.btn_apply, 0, 0)
        grid.addWidget(self.btn_undo, 0, 1)
        grid.addWidget(self.btn_prev, 1, 0)
        grid.addWidget(self.btn_next, 1, 1)
        sl.addLayout(grid)
        self.hint = QtWidgets.QLabel()
        self.hint.setWordWrap(True)
        self.hint.setEnabled(False)
        sl.addWidget(self.hint)
        lay.addWidget(self.sel_group)

        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.load_check = QtWidgets.QCheckBox("Load the results and hide the removed files")
        self.load_check.setChecked(True)
        lay.addWidget(self.load_check)
        row = QtWidgets.QHBoxLayout()
        self.btn_finish = QtWidgets.QPushButton("Finish")
        self.btn_finish.setToolTip("Save the combined spectra and hide the removed files")
        self.btn_cancel = QtWidgets.QPushButton("Cancel")
        self.btn_finish.clicked.connect(lambda: self.host.tool_finished(self, True))
        self.btn_cancel.clicked.connect(lambda: self.host.tool_finished(self, False))
        row.addWidget(self.btn_finish)
        row.addWidget(self.btn_cancel)
        lay.addLayout(row)
        lay.addStretch()
        self.set_buttons()

    # ------------------------------------------------------------- opening
    def spectra_list(self):
        raise NotImplementedError

    def open(self):
        """(Re)start the tool with the files currently loaded."""
        spectra = self.spectra_list()
        self.spectra = {s["key"]: s for s in spectra}
        self.order = [s["key"] for s in spectra]
        self.data = {s["key"]: (s["x"], dict(s["ch"])) for s in spectra}
        self.trims, self.groups, self.applied, self.index = {}, [], {}, 0
        self.cleaning = False
        self.file_list.blockSignals(True)
        self.file_list.clear()
        for k in self.order:
            s = self.spectra[k]
            item = QtWidgets.QListWidgetItem(s["label"])
            item.setFlags(item.flags() | qenum(Qt, "ItemFlag", "ItemIsUserCheckable"))
            item.setCheckState(qenum(Qt, "CheckState", "Checked" if s["checked"] else "Unchecked"))
            item.setToolTip(s["label"] + ("  (processed file, unticked by default)"
                                          if s["gray"] else ""))
            if s["gray"]:
                item.setForeground(QtGui.QBrush(QtGui.QColor("lightgray")))
            self.file_list.addItem(item)
        self.file_list.blockSignals(False)
        self.active = True
        self.status.setText("")
        self.show_overview()

    # ------------------------------------------------------------- helpers
    def name(self, key):
        return self.spectra[key]["label"]

    def checked_keys(self):
        on = qenum(Qt, "CheckState", "Checked")
        return [k for i, k in enumerate(self.order) if self.file_list.item(i).checkState() == on]

    def ranges(self, keys):
        return {k: D.freq_range(self.data[k][0]) for k in keys}

    def removed(self):
        out = set()
        for info in self.applied.values():
            out |= set(info["removed"])
        return out

    def kept_keys(self):
        rem = self.removed()
        return [k for k in self.checked_keys() if k not in rem]

    def region_done(self, i):
        rem = self.removed() - set(self.applied.get(i, {}).get("removed", []))
        return sum(1 for k in self.groups[i] if k not in rem) <= 1

    def set_buttons(self):
        for b in (self.btn_apply, self.btn_undo, self.btn_prev, self.btn_next):
            b.setEnabled(self.cleaning)
        for b in (self.btn_clean, self.btn_all, self.btn_finish):
            b.setEnabled(self.active)

    def update_summary(self):
        keys = self.checked_keys()
        groups = [g for g in D.find_groups(keys, self.ranges(keys)) if len(g) > 1]
        self.summary.setText(
            f"Files ticked: {len(keys)}   Regions with duplicates: {len(groups)}   "
            f"Files in regions: {sum(len(g) for g in groups)}"
            + (f"   Applied: {len(self.applied)}/{len(self.groups)}" if self.groups else ""))
        self.set_buttons()

    # ------------------------------------------------------------- plotting
    def draw(self):
        """Draw the current view in the main plot: all the files (overview), or
        the spectra of the region on top and, below, the trace given by the
        current selection (or the applied result)."""
        if not self.active:
            return
        kind, _arg = self.view
        with mpl.rc_context({"font.size": self.host.font_size}):
            fig = self.host.figure
            fig.clear()
            if kind == "overview":
                fig.set_layout_engine("constrained")
                axes = [fig.add_subplot()]
                self._draw_overview(axes[0])
            else:
                fig.set_layout_engine("constrained", h_pad=0, hspace=0)
                axes = list(fig.subplots(2, 1, sharex=True))
                axes[0].tick_params(axis="x", which="both", bottom=False, labelbottom=False)
                self._draw_region(*axes)
            axes[-1].set_xlabel(self.host.xlabel())
            for ax in axes:
                ax.ticklabel_format(axis="x", useOffset=False, style="plain")
                ax.fmt_xdata = lambda v: f"{v:.10g}"
        self.host.canvas.draw_idle()

    def _plot(self, ax, keys, colors, faded=False):
        for k in keys:
            x, ch = self.data[k]
            c = self.spectra[k]["plot"]
            c = c if c in ch else next(iter(ch))
            ax.plot(self.host.to_display(x), ch[c], color=colors.get(k, "black"),
                    linewidth=0.8 if faded else 1.0, alpha=0.35 if faded else 1.0,
                    label=self.name(k))

    def _draw_overview(self, ax):
        keys = self.kept_keys()
        colors = {}
        for g in D.find_groups(keys, self.ranges(keys)):
            if len(g) > 1:
                for k, c in zip(g, make_palette(len(g))):
                    colors[k] = hex_color(c)
        self._plot(ax, keys, colors)
        for info in self.applied.values():
            if info["outcome"]["combined"] is not None:
                x, ch = info["outcome"]["combined"]
                ax.plot(self.host.to_display(x), ch[next(iter(ch))], color="black",
                        linewidth=1.0)

    def preview(self):
        """(x, ch, label) of the trace given by the region: the applied outcome,
        or the outcome of the current ticks (overlapping extra points: average
        when allowed, else the first file - Apply asks). None + message if invalid."""
        info = self.applied.get(self.index)
        if info:
            out, label = info["outcome"], "applied result"
        else:
            group = self.groups[self.index]
            rem = self.removed()
            active = [k for k in group if k not in rem]
            sel = [k for k in self.ticked() if k in active]
            extras = [k for k, cb in self.extra_ticks.items() if cb.isChecked() and k in active]
            try:
                out = D.region_outcome(active, self.data, sel, extras,
                                       lambda fs, lo, hi, avg: "AVERAGE" if avg else fs[0],
                                       self.name)
            except ValueError as e:
                return None, str(e)
            label = "result of the selection"
        if out is None:
            return None, ""
        if out["keep"] is not None:
            x, ch = self.data[out["keep"]]
        else:
            x, ch = out["combined"]
        return (x, ch, label), ""

    def _draw_region(self, ax, ax2):
        group = self.groups[self.index]
        self._plot(ax, group, self.colors)
        if len(ax.get_lines()) <= 10:
            ax.legend(fontsize="small", loc="upper right")
        res, msg = self.preview()
        if res is not None:
            x, ch, label = res
            first = self.spectra[group[0]]["plot"]
            c = first if first in ch else next(iter(ch))
            ax2.plot(self.host.to_display(x), ch[c], color="black", linewidth=1.2, label=label)
            ax2.legend(fontsize="small", loc="upper right")
        else:
            ax2.text(0.5, 0.5, msg or "No result", ha="center", va="center", color="0.5",
                     transform=ax2.transAxes)
        ax.set_ylabel("Spectra")
        ax2.set_ylabel("Result")

    def show_overview(self):
        self.cleaning = False
        self.clear_selection()
        self.sel_group.setTitle("Selection")
        self.hint.setText("Press “Clean duplicates” to choose one spectrum per region.")
        self.view = ("overview", None)
        self.update_summary()
        self.draw()

    # ------------------------------------------------------------- cleaning
    def files_changed(self):
        self.groups, self.applied, self.index, self.cleaning = [], {}, 0, False
        self.show_overview()

    def start(self):
        keys = self.checked_keys()
        self.groups = [g for g in D.find_groups(keys, self.ranges(keys)) if len(g) > 1]
        self.groups.sort(key=lambda g: min(self.data[k][0][0] for k in g))
        self.applied, self.index = {}, 0
        if not self.groups:
            self.status.setText("No region with duplicates.")
            self.show_overview()
            return
        self.cleaning = True
        self.show_region()

    def clear_selection(self):
        clear_layout(self.sel_layout)
        self.ticks, self.extra_ticks = {}, {}

    def show_region(self, keep=None):
        """keep: (ticked keys, extras keys) to restore instead of the defaults."""
        if self.index >= len(self.groups):
            self.status.setText("All the regions have been treated. Press Finish.")
            self.show_overview()
            return
        group = self.groups[self.index]
        self.colors = {k: hex_color(c) for k, c in zip(group, make_palette(len(group)))}
        self.sel_group.setTitle(f"Region {self.index + 1}/{len(self.groups)}")
        self.clear_selection()
        self.sel_layout.addWidget(QtWidgets.QLabel("Spectra to keep or average:"))
        prev = self.applied.get(self.index)
        for k in group:
            row = QtWidgets.QWidget()
            hl = QtWidgets.QHBoxLayout(row)
            hl.setContentsMargins(0, 0, 0, 0)
            label = self.name(k) + ("  (trimmed)" if k in self.trims else "")
            cb = QtWidgets.QCheckBox(elided(self, label, self.NAME_WIDTH))
            cb.setToolTip(label)
            cb.setStyleSheet(f"color: {self.colors[k]};")
            cb.setChecked(k in keep[0] if keep else
                          k in prev["selected"] if prev else k == group[0])
            cb.toggled.connect(lambda _v: (self.update_extras(), self.draw()))
            gear = QtWidgets.QToolButton()
            gear.setIcon(gear_icon(self.palette().color(qenum(QtGui.QPalette, "ColorRole",
                                                              "WindowText"))))
            gear.setToolTip("Trim this spectrum")
            gear.clicked.connect(lambda _=False, k=k: self.trim(k))
            hl.addWidget(cb, 1)
            hl.addWidget(gear)
            self.sel_layout.addWidget(row)
            self.ticks[k] = cb
        self.sel_layout.addWidget(QtWidgets.QLabel("Extra frequency points:"))
        self.extras_box = QtWidgets.QWidget()
        self.extras_layout = QtWidgets.QVBoxLayout(self.extras_box)
        self.extras_layout.setContentsMargins(0, 0, 0, 0)
        self.sel_layout.addWidget(self.extras_box)
        self.prev_extras = set(keep[1]) if keep else set(prev["extras"]) if prev else set()
        self.update_extras()
        self.hint.setText("Tick one spectrum to keep it whole, or two or more to average their "
                          "common points; keep the points outside if needed. Next applies "
                          "the selection.")
        self.view = ("region", self.index)
        self.update_summary()
        self.draw()

    def ticked(self):
        """Ticked spectra of the current region (not called selected(): the host
        uses that name for the files to hide)."""
        return [k for k in self.groups[self.index] if self.ticks[k].isChecked()]

    def update_extras(self):
        clear_layout(self.extras_layout)
        sel = self.ticked()
        old = {k for k, cb in self.extra_ticks.items() if cb.isChecked()} | self.prev_extras
        self.extra_ticks = {}

        def note(text, color=None):     # short one-line notes (no wrapping)
            lab = QtWidgets.QLabel(text)
            if color:
                lab.setStyleSheet(f"color: {color};")
            else:
                lab.setEnabled(False)
            self.extras_layout.addWidget(lab)

        if not sel:
            note("Tick at least one spectrum.")
            return
        if len(sel) == 1:
            lo, hi = D.freq_range(self.data[sel[0]][0])
            note("Keep the points outside the ticked range:")
        else:
            common = D.common_points([self.data[k][0] for k in sel])
            if len(common) == 0:
                note("No common frequency point.", "#c0392b")
                return
            lo, hi = D.freq_range(common)
            note("Keep the points outside the averaged range:")
        for k in self.groups[self.index]:
            x = self.data[k][0]
            n = int(np.count_nonzero((x < lo) | (x > hi)))
            if n:
                cb = QtWidgets.QCheckBox(elided(self, f"{self.name(k)} ({n} points)",
                                                self.NAME_WIDTH + 20))
                cb.setToolTip(f"Keep the {n} points of {self.name(k)} outside this range")
                cb.setStyleSheet(f"color: {self.colors[k]};")
                cb.setChecked(k in old)
                cb.toggled.connect(lambda _v: self.draw())
                self.extras_layout.addWidget(cb)
                self.extra_ticks[k] = cb
        if not self.extra_ticks:
            note("(no point outside this selection)")
        self.prev_extras = set()

    def ask_band(self, files, lo, hi, allow_average):
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Overlapping extra points")
        lay = QtWidgets.QVBoxLayout(dlg)
        a, b = sorted(float(v) for v in self.host.to_display(np.array([lo, hi])))
        lay.addWidget(QtWidgets.QLabel(f"The extra points of these spectra overlap between "
                                       f"{a:.6g} and {b:.6g}.\nWhich one should be kept there?"))
        group = QtWidgets.QButtonGroup(dlg)
        buttons = {}
        for k in files:
            rb = QtWidgets.QRadioButton(self.name(k))
            rb.setStyleSheet(f"color: {self.colors.get(k, 'black')};")
            group.addButton(rb)
            lay.addWidget(rb)
            buttons[k] = rb
        if allow_average:
            rb = QtWidgets.QRadioButton("Average the overlapping points")
            group.addButton(rb)
            lay.addWidget(rb)
            buttons["AVERAGE"] = rb
        buttons[files[0]].setChecked(True)
        box = QtWidgets.QDialogButtonBox(
            qenum(QtWidgets.QDialogButtonBox, "StandardButton", "Ok")
            | qenum(QtWidgets.QDialogButtonBox, "StandardButton", "Cancel"))
        box.accepted.connect(dlg.accept)
        box.rejected.connect(dlg.reject)
        lay.addWidget(box)
        if dlg.exec() != qenum(QtWidgets.QDialog, "DialogCode", "Accepted"):
            return None
        return next(k for k, b in buttons.items() if b.isChecked())

    def apply(self):
        """Apply the ticked selection to the current region (replaces a previous
        application of the same region). Returns True on success."""
        if not self.cleaning or self.index >= len(self.groups):
            return False
        group = self.groups[self.index]
        info = self.applied.pop(self.index, None)
        rem = self.removed()
        active = [k for k in group if k not in rem]
        if len(active) <= 1:
            self.draw()
            return True
        sel = [k for k in self.ticked() if k in active]
        extras = [k for k, cb in self.extra_ticks.items() if cb.isChecked() and k in active]
        try:
            out = D.region_outcome(active, self.data, sel, extras, self.ask_band, self.name)
        except ValueError as e:
            if info:
                self.applied[self.index] = info
            self.status.setText(str(e))
            return False
        if out is None:
            if info:
                self.applied[self.index] = info
            self.status.setText("Apply cancelled.")
            return False
        if out["keep"] is not None and out["keep"] in self.trims:   # trimmed: new data
            out = {"keep": None, "combined": self.data[out["keep"]],
                   "notes": out["notes"] + [f"{self.name(out['keep'])} trimmed"]}
        removed = [k for k in active if k != out["keep"]]
        self.applied[self.index] = {"group": group, "selected": sel, "extras": extras,
                                    "outcome": out, "removed": removed}
        what = (f"kept {self.name(out['keep'])}" if out["keep"] is not None
                else f"combined trace, {len(out['combined'][0])} points")
        self.status.setText(f"Region {self.index + 1}: {what}.")
        self.update_summary()
        self.draw()
        return True

    def undo(self):
        if self.applied.pop(self.index, None) is None:
            self.status.setText("Nothing to undo in this region.")
            return
        self.status.setText(f"Region {self.index + 1}: undone, choose again.")
        self.show_region()

    def go(self, step):
        self.index = max(0, min(len(self.groups) - 1, self.index + step))
        self.show_region()

    def next(self):
        if self.index not in self.applied and not self.region_done(self.index):
            if not self.apply():
                return
        self.index += 1
        while self.index < len(self.groups) and self.region_done(self.index) \
                and self.index not in self.applied:
            self.index += 1
        self.show_region()

    def trim(self, key):
        dlg = TrimDialog(self, self.name(key), self.trims.get(key, (True, 5, False, 5)))
        if dlg.exec() != qenum(QtWidgets.QDialog, "DialogCode", "Accepted"):
            return
        s = self.spectra[key]
        if dlg.reset:
            self.data[key] = (s["x"], dict(s["ch"]))
            self.trims.pop(key, None)
            self.status.setText(f"{self.name(key)}: original length restored.")
        else:
            first, nf, last, nl = dlg.values()
            try:
                self.data[key] = D.trim(s["x"], s["ch"], nf if first else 0, nl if last else 0)
            except ValueError as e:
                self.status.setText(str(e))
                return
            self.trims[key] = dlg.values()
            self.status.setText(f"{self.name(key)}: trimmed ({nf if first else 0} first, "
                                f"{nl if last else 0} last points).")
        if self.cleaning:   # same region, same ticks, trimmed data
            self.show_region(keep=(set(self.ticked()),
                                   {k for k, cb in self.extra_ticks.items() if cb.isChecked()}))

    def close_tool(self):
        self.active = False
        self.cleaning = False
        self.groups, self.applied = [], {}
        self.clear_selection()
        self.file_list.clear()
        self.summary.setText("")
        self.hint.setText("")
        self.sel_group.setTitle("Selection")
        self.set_buttons()
