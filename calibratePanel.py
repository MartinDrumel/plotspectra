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
import autofit as AF
import lineshapes as LS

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


TOLERANCE_INFO = (
    "A peak of the spectrum and a reference line are matched when\n\n"
    "    |exp \u2212 ref| < tolerance \u00d7 exp\n\n"
    "(relative to the experimental peak position; e.g. 1e-5 at 3000 cm-1: "
    "\u00b10.03 cm-1).\n\n"
    "Every reference line inside this window is matched to the peak: with dense "
    "lines, a peak can give several pairs, the wrong ones being removed by the "
    "outlier rejection. Choose the tolerance a bit larger than the expected error of "
    "the frequency scale, not much more.")
SOURCE_INFO = (
    "Peak finder: the peaks are searched in the spectrum with the settings below.\n\n"
    "A peak list: the lines fitted in the Fit tab and kept there (\u201cKeep and "
    "close\u201d), loaded in the Files list or saved next to the spectrum "
    "(Processed/<spectrum>_peaks_<range>.txt). Their fitted centers are used as they "
    "are; the intensity limits below apply to their heights.")
CENTRES_INFO = (
    "How the centre of each peak found is measured:\n\n"
    "Highest point: the data point at the extremum (precision: one step).\n\n"
    "Parabola: a parabola through the extremum and its two neighbours "
    "(sub-step precision, fast).\n\n"
    "Line profile fit: each peak (with its close neighbours) is fitted with the "
    "chosen profile (Gaussian, Lorentzian or Voigt) on a constant baseline, over "
    "\u00b16 FWHM; the fitted centres are used. Changing the profile fits the same "
    "peaks again (no new search), and the rms of the residuals of each profile is "
    "shown to compare them. Slower with many peaks.")
PROFILE_KEYS = ("gauss", "lorentz", "voigt")
OUTLIER_INFO = (
    "Every pair within the tolerance is used at first (the calibration may be far "
    "off). Then, until the kept pairs no longer change:\n\n"
    "1. the residuals r = calibrated exp \u2212 ref of all the pairs are computed with "
    "the current fit;\n"
    "2. their centre (median) and spread \u03c3 (1.4826 \u00d7 median absolute "
    "deviation) are taken from the pairs kept so far: the wrong matches hardly move "
    "them, unlike a standard deviation;\n"
    "3. pairs with |r \u2212 centre| > k \u00d7 \u03c3 are rejected; a peak matched to "
    "several lines keeps only the pair closest to the centre;\n"
    "4. the fit is done again with the kept pairs.\n\n"
    "A pair rejected early comes back if the improved fit agrees with it. With "
    "random residuals, k = 2 keeps about 95 % of the good pairs, k = 3 about 99.7 %; "
    "a small k also removes good pairs.\n\n"
    "On the residual plot: faded points = rejected pairs.")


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
        self._found, self._fits = None, {}   # peak finder output; profile fits of it
        self.refs = []
        self.cutoffs = {}         # (molecule, source) -> HITRAN cutoff, % of the strongest line
        self.gear_icon = None     # set by the host (same icon as its other gear buttons)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        g = QtWidgets.QGroupBox("Spectrum")
        gl = QtWidgets.QVBoxLayout(g)
        self.spec_label = QtWidgets.QLabel()
        self.spec_label.setWordWrap(True)
        gl.addWidget(self.spec_label)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("1. Peaks")
        f = QtWidgets.QFormLayout(g)
        self.source = QtWidgets.QComboBox()
        self.source.addItem("Peak finder (settings below)", None)
        self.source.setToolTip("Find the peaks in the spectrum, or use a peak list kept "
                               "from the Fit tab")
        self.source.currentIndexChanged.connect(lambda _i: self.find_peaks())
        f.addRow("Peaks from:", self._with_info(self.source, "Peaks from", SOURCE_INFO))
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
        self.centres = QtWidgets.QComboBox()
        for text, key in (("Highest point", "point"), ("Parabola (3 points)", "parabola"),
                          ("Line profile fit", "profile")):
            self.centres.addItem(text, key)
        self.centres.setCurrentIndex(1)
        self.centres.currentIndexChanged.connect(lambda _i: self._centres_changed())
        self.profile = QtWidgets.QComboBox()
        for key in PROFILE_KEYS:
            self.profile.addItem(LS.PROFILES[key][0], key)
        self.profile.setToolTip("Profile of the fit of each peak (the same peaks are fitted "
                                "again when it changes)")
        self.profile.currentIndexChanged.connect(lambda _i: self.fit_profiles())
        self.profile_label = QtWidgets.QLabel("Profile:")
        self.prominent = QtWidgets.QCheckBox("Only prominent peaks (no noise wiggles)")
        self.prominent.setChecked(True)
        self.prominent.setToolTip(
            "A peak must also stand out from its own surroundings (its prominence) by the SNR "
            "threshold x the point-to-point noise: the wiggles of the noise on a broad dip or "
            "on the shoulder of a line are not taken as peaks")
        b = self.b_find = QtWidgets.QPushButton("Find peaks")
        b.clicked.connect(self.find_peaks)
        self.peak_info = QtWidgets.QLabel()
        self.peak_info.setWordWrap(True)
        f.addRow("SNR threshold:", self.snr)
        f.addRow("Window:", self.window)
        f.addRow("Peaks:", self.side)
        f.addRow("Centres:", self._with_info(self.centres, "Centres", CENTRES_INFO))
        f.addRow(self.profile_label, self.profile)
        f.addRow(self.prominent)
        f.addRow(b)
        f.addRow(self.peak_info)
        self.finder_widgets = (self.snr, self.window, self.side, self.centres, self.profile,
                               self.prominent, self.b_find)
        self.profile.setVisible(False)
        self.profile_label.setVisible(False)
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
        self.tree.setHeaderLabels(["Source", "Spectral range", "Cutoff"])
        self.tree.headerItem().setToolTip(
            2, "HITRAN references: lines weaker than this percentage of the strongest line "
               "(within the spectrum range) are not used. Click the wheel to change it.")
        self.tree.setMinimumHeight(180)
        header = self.tree.header()
        header.setStretchLastSection(False)      # the range column takes the free width,
        header.setSectionResizeMode(1, qenum(QtWidgets.QHeaderView, "ResizeMode", "Stretch"))
        self.tree.itemChanged.connect(lambda _i, _c: self.refs_changed())
        gl.addWidget(self.tree)
        # line lists of the user, anywhere on the disk (remembered between sessions)
        row = QtWidgets.QHBoxLayout()
        b_add = QtWidgets.QPushButton("Add reference files\u2026")
        b_add.setToolTip(
            "Use your own line lists: HITRAN .par files, or text files with the reference "
            "wavenumber (cm-1) as first number of each line. Name them as the provided ones "
            "(molecule_source_range, e.g. CO_Smith_2000-2200wn.txt) to see the molecule and "
            "the range; they are listed with \u201c(added)\u201d and kept for the next sessions.")
        b_add.clicked.connect(self.add_reference_files)
        b_rm = QtWidgets.QPushButton("Remove added")
        b_rm.setToolTip("Forget the reference files you added (the files are not deleted)")
        b_rm.clicked.connect(self.remove_added_references)
        row.addWidget(b_add)
        row.addWidget(b_rm)
        gl.addLayout(row)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("4. Fit")
        f = QtWidgets.QFormLayout(g)
        self.tol = number_edit("1e-6", "Match when |peak - reference| < tolerance x peak")
        self.outlier = QtWidgets.QDoubleSpinBox()
        self.outlier.setRange(0.1, 100)
        self.outlier.setValue(1.5)
        self.outlier.setToolTip("Second pass without the matches with |residual| > k sigma")
        self.correction = QtWidgets.QComboBox()
        for key, text in K.CORRECTIONS.items():
            self.correction.addItem(text, key)
        self.correction.setToolTip(
            "Exp - Ref = slope x Exp + intercept, corrected f = f (1 - slope) - intercept.\n"
            "Linear: both fitted. Scale only: intercept = 0 (multiplicative). Constant "
            "offset: slope = 0, every frequency shifted by the mean difference.")
        b = QtWidgets.QPushButton("Fit")
        b.clicked.connect(self.do_fit)
        self.fit_info = QtWidgets.QLabel()
        self.fit_info.setWordWrap(True)
        self.fit_info.setTextInteractionFlags(qenum(Qt, "TextInteractionFlag",
                                                    "TextSelectableByMouse"))
        f.addRow("Tolerance (relative):", self._with_info(self.tol, "Tolerance", TOLERANCE_INFO))
        f.addRow("Outlier rejection (k):", self._with_info(self.outlier, "Outlier rejection",
                                                           OUTLIER_INFO))
        f.addRow("Correction:", self.correction)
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
    def _with_info(self, widget, title, text):
        """The widget with an \u24d8 button showing `text` when clicked."""
        box = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(widget, 1)
        b = QtWidgets.QToolButton()
        b.setText("\u24d8")
        b.setAutoRaise(True)
        b.setToolTip(f"What is the {title.lower()}?")
        b.clicked.connect(lambda: QtWidgets.QMessageBox.information(self, title, text))
        row.addWidget(b)
        return box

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
        # as calibration.py: through 0 (scale only) above the far infrared
        self.correction.setCurrentIndex(self.correction.findData(
            "scale" if x[-1] >= 1000 else "linear"))
        self.load_references()
        self.fill_tree()
        self.source.blockSignals(True)
        while self.source.count() > 1:
            self.source.removeItem(1)
        for label, key in self.peak_lists():
            self.source.addItem(label, key)
        self.source.setCurrentIndex(0)
        self.source.blockSignals(False)
        self.find_peaks()

    # ------------------------------------------------------------- user references
    def _settings(self):
        return getattr(self.host, "settings", None)

    def added_reference_paths(self):
        st = self._settings()
        v = st.value("calibration/added_references", []) if st is not None else []
        if isinstance(v, str):
            v = [v] if v else []
        return [p for p in (v or []) if isinstance(p, str)]

    def load_references(self):
        """The provided references, then the files added by the user (that still exist)."""
        self.refs = K.list_references(self.reference_folder())
        for path in self.added_reference_paths():
            if os.path.isfile(path):
                r = K.parse_reference_name(path)
                r["source"] = (r["source"] if r["source"] != "-" else
                               os.path.splitext(os.path.basename(path))[0]) + " (added)"
                self.refs.append(r)

    def add_reference_files(self):
        st = self._settings()
        start = os.path.dirname(self.added_reference_paths()[-1]) \
            if self.added_reference_paths() else os.path.expanduser("~")
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Add reference line lists", start,
            "Line lists (*.par *.txt *.dat *.csv);;All files (*)")
        if not paths:
            return
        paths = [os.path.abspath(p) for p in paths]
        bad = []
        for p in paths:
            try:
                if K.read_reference(p)[0].size == 0:
                    bad.append(os.path.basename(p))
            except (OSError, ValueError, IndexError):
                bad.append(os.path.basename(p))
        good = [p for p in paths if os.path.basename(p) not in bad]
        added = self.added_reference_paths()
        added += [p for p in good if p not in added]
        if st is not None:
            st.setValue("calibration/added_references", added)
        self.load_references()
        self._check_after_fill = set(good)
        self.fill_tree()
        if good:
            self.refs_changed()
        self.status.setText(
            (f"Added: {', '.join(os.path.basename(p) for p in good)}." if good else "")
            + (f" No line read in: {', '.join(bad)} (first number of each line, in cm-1)."
               if bad else ""))

    def remove_added_references(self):
        st = self._settings()
        if st is not None:
            st.setValue("calibration/added_references", [])
        self.load_references()
        self.fill_tree()
        self.refs_changed()
        self.status.setText("The added reference files are no longer listed.")

    def covers(self, r):
        """A reference file (or a merged reference) has lines in the spectrum."""
        x = self.spec["x"]
        if "intervals" in r:
            return r["unknown"] or any(hi >= x[0] and lo <= x[-1] for lo, hi in r["intervals"])
        return r["lo"] is None or (r["hi"] >= x[0] and r["lo"] <= x[-1])

    def fill_tree(self):
        """References grouped by molecule (H2O, CO2, then the others), the files
        of one source merged; those covering the spectrum first."""
        if self.spec is None:
            return
        checked = set(self.checked_paths()) | getattr(self, "_check_after_fill", set())
        self._check_after_fill = set()
        self.tree.blockSignals(True)
        self.tree.clear()
        groups = {}
        for g in K.group_references(self.refs):
            if self.only_cover.isChecked() and not self.covers(g):
                continue
            groups.setdefault(g["molecule"], []).append(g)
        role = qenum(Qt, "ItemDataRole", "UserRole")
        for mol in sorted(groups, key=lambda m: K.molecule_order(
                m, any(self.covers(g) for g in groups[m]))):
            top = QtWidgets.QTreeWidgetItem([mol, ""])
            top.setFlags(top.flags() | qenum(Qt, "ItemFlag", "ItemIsAutoTristate")
                         | qenum(Qt, "ItemFlag", "ItemIsUserCheckable"))
            self.tree.addTopLevelItem(top)
            for g in sorted(groups[mol], key=lambda g: (not self.covers(g), g["source"] == "-",
                                                        g["source"].lower())):
                it = QtWidgets.QTreeWidgetItem([g["source"] if g["source"] != "-"
                                                else "(no source)", g["range"]])
                paths = [r["path"] for r in g["files"]]
                it.setFlags(it.flags() | qenum(Qt, "ItemFlag", "ItemIsUserCheckable"))
                it.setCheckState(0, qenum(Qt, "CheckState", "Checked" if checked & set(paths)
                                          else "Unchecked"))
                it.setData(0, role, paths)
                key = (mol, g["source"])
                it.setData(1, role, key)
                if any(p.lower().endswith(".par") for p in paths):   # HITRAN: intensities
                    self.cutoffs.setdefault(key, K.default_cutoff(mol))
                tip = (f"{mol} \u2013 {it.text(0)}: {g['range']}\nFiles:\n"
                       + "\n".join(f"  {r['file']}   ({r['range']})" for r in g["files"]))
                for c in range(2):
                    it.setToolTip(c, tip)
                if not self.covers(g):
                    for c in range(2):
                        it.setForeground(c, QtGui.QBrush(QtGui.QColor("gray")))
                top.addChild(it)
                if key in self.cutoffs:
                    self.tree.setItemWidget(it, 2, self._cutoff_widget(key))
            top.setExpanded(any(self.covers(g) for g in groups[mol]))
        self.tree.resizeColumnToContents(0)
        widths = [self.tree.itemWidget(top.child(j), 2).sizeHint().width()
                  for top in (self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount()))
                  for j in range(top.childCount()) if self.tree.itemWidget(top.child(j), 2)]
        self.tree.header().resizeSection(2, max(widths + [self.tree.header().sectionSizeHint(2)]))
        self.tree.blockSignals(False)

    def _cutoff_widget(self, key):
        """ "1 %" and a wheel button changing the cutoff of one HITRAN reference."""
        w = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(w)
        hl.setContentsMargins(2, 0, 2, 0)
        hl.setSpacing(2)
        label = QtWidgets.QLabel(f"{self.cutoffs[key]:g} %")
        b = QtWidgets.QToolButton()
        if self.gear_icon is not None:
            b.setIcon(self.gear_icon)
        else:
            b.setText("\u2699")
        b.setAutoRaise(True)
        b.setToolTip(f"{key[0]} {key[1]}: HITRAN lines above {self.cutoffs[key]:g} % of the "
                     "strongest line in the spectrum range. Click to change.")
        b.clicked.connect(lambda: self.edit_cutoff(key, label, b))
        hl.addWidget(label)
        hl.addWidget(b)
        return w

    def edit_cutoff(self, key, label=None, button=None):
        value, ok = QtWidgets.QInputDialog.getDouble(
            self, "HITRAN cutoff",
            f"{key[0]} \u2013 {key[1]}\nKeep the lines above this percentage of the strongest "
            f"line\nin the spectrum range (default {K.default_cutoff(key[0]):g} %):",
            self.cutoffs[key], 0.0, 100.0, 4)
        if not ok:
            return
        self.cutoffs[key] = value
        if label is not None:
            label.setText(f"{value:g} %")
        if button is not None:
            button.setToolTip(f"{key[0]} {key[1]}: HITRAN lines above {value:g} % of the "
                              "strongest line in the spectrum range. Click to change.")
        self.refs_changed()

    def checked_entries(self):
        """[(label, [paths], cutoff % or None), ...] of the ticked references."""
        out = []
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            for j in range(top.childCount()):
                it = top.child(j)
                if it.checkState(0) == qenum(Qt, "CheckState", "Checked"):
                    role = qenum(Qt, "ItemDataRole", "UserRole")
                    paths = it.data(0, role) or []
                    key = tuple(it.data(1, role) or ())
                    out.append((f"{top.text(0)} {it.text(0)}", list(paths),
                                self.cutoffs.get(key)))
        return out

    def checked_paths(self):
        return [p for _label, paths, _c in self.checked_entries() for p in paths]

    # ------------------------------------------------------------- steps
    def value(self, edit, default):
        try:
            return float(edit.text().replace(",", "."))
        except ValueError:
            return default

    # ------------------------------------------------------------- peaks
    def peak_lists(self):
        """[(label, key)] of the peak lists offered instead of the peak finder."""
        return []

    def read_peak_list(self, key):
        """(centers in cm-1, heights) of a peak list."""
        raise NotImplementedError

    def centre_text(self):
        if self.source.currentData() is not None:
            return f"peak list {self.source.currentText()}"
        c = self.centres.currentData()
        return (f"{self.profile.currentText()} profile fit" if c == "profile" else
                "parabola" if c == "parabola" else "highest point")

    def _centres_changed(self):
        prof = self.centres.currentData() == "profile"
        self.profile.setVisible(prof)
        self.profile_label.setVisible(prof)
        if prof and self._found is not None and self._found.get("refined"):
            self.fit_profiles()          # the peaks already found: fitted, no new search
        else:
            self.find_peaks()

    def find_peaks(self):
        if self.spec is None:
            return
        from_list = self.source.currentData() is not None
        for w in self.finder_widgets:
            w.setEnabled(not from_list)
        self.fit = None
        if from_list:
            self._found, self._fits = None, {}
            self.use_peak_list()
            return
        QtWidgets.QApplication.setOverrideCursor(QtGui.QCursor(qenum(Qt, "CursorShape",
                                                                     "WaitCursor")))
        try:
            px, py, z, side = K.find_peaks(self.spec["x"], self.spec["y"], self.snr.value(),
                                           side=self.side.currentData(),
                                           window=self.window.value(),
                                           refine=self.centres.currentData() != "point",
                                           prominence=self.prominent.isChecked())
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._found = {"x": px, "y": py, "side": side,
                       "refined": self.centres.currentData() != "point"}
        self._fits = {}
        if self.centres.currentData() == "profile":
            self.fit_profiles(rescale=True)
            return
        self.peaks = {"x": px, "y": py, "side": side}
        n_lists = self.source.count() - 1
        self.peak_info.setText(f"{px.size} peaks ({'up' if side == 'high' else 'down'})"
                               + (f"; {n_lists} peak list(s) available in \u201cPeaks from\u201d"
                                  if n_lists else ""))
        self.draw(rescale=True)

    def use_peak_list(self):
        key = self.source.currentData()
        try:
            px, py = self.read_peak_list(key)
        except (OSError, ValueError, IndexError) as e:
            self.peaks = None
            self.peak_info.setText(f"Cannot read the peak list: {e}")
            self.draw(rescale=True)
            return
        ok = np.isfinite(px) & np.isfinite(py)
        order = np.argsort(px[ok])
        px, py = px[ok][order], py[ok][order]
        side = "low" if py.size and np.median(py) < np.median(self.spec["y"]) else "high"
        self.peaks = {"x": px, "y": py, "side": side}
        self.peak_info.setText(f"{px.size} peaks from the peak list (fitted centres)")
        self.draw(rescale=True)

    def fit_profiles(self, rescale=False):
        """Line profile fit of the peaks found (once per profile: the other
        profiles fit the same peaks, their residuals compared)."""
        found = self._found
        if found is None or self.centres.currentData() != "profile" \
                or self.source.currentData() is not None:
            return
        prof = self.profile.currentData()
        x, y = self.spec["x"], self.spec["y"]
        lines = [(float(a), float(b)) for a, b in zip(found["x"], found["y"])]
        if prof not in self._fits:
            args = dict(profile=prof, derivative=0, width=None, baseline="constant",
                        direction=-1 if found["side"] == "low" else 1)

            def job():
                if not lines:
                    return {}, {}, 0, {}, float("nan"), {}
                return AF.fit_groups(x, y, lines, args, AF.start_width(x, y, lines),
                                     min_snr=min(AF.MIN_FIT_SNR, self.snr.value()))
            run = getattr(self.host, "run_busy", None)
            try:
                self._fits[prof] = (run(f"Fitting {len(lines)} peaks "
                                        f"({self.profile.currentText()})\u2026", job)
                                    if run else job())
            except Exception as e:  # noqa: BLE001
                self.peaks, self.fit = None, None
                self.peak_info.setText(f"Cannot fit the peaks: {e}")
                self.draw(rescale=rescale)
                return
        _f, _s, failed, centers, rms, rejected = self._fits[prof]
        keep = [k for k, c in enumerate(lines) if c in centers and np.isfinite(centers[c][0])]
        self.peaks = {"x": np.array([centers[lines[k]][0] for k in keep]),
                      "y": np.array([lines[k][1] for k in keep]), "side": found["side"],
                      "err": np.array([centers[lines[k]][1] for k in keep])}
        self.fit = None
        others = [f"{LS.PROFILES[p][0]} {r[4]:.3g}" for p, r in self._fits.items() if p != prof]
        self.peak_info.setText(
            f"{len(lines)} peaks ({'up' if found['side'] == 'high' else 'down'}), "
            f"{len(keep)} fitted ({self.profile.currentText()})"
            + (f", {len(rejected)} rejected (not lines: fitted depth unlike the data, "
               f"too weak, narrow or broad, undetermined)" if rejected else "")
            + (f", {failed} not fitted" if failed else "")
            + f"; rms of the residuals {rms:.3g}"
            + (f" (other profiles: {', '.join(others)})" if others else ""))
        self.draw(rescale=rescale)

    def references(self):
        """(per-reference list of (label, freq, int, files used, cutoff %), all
        frequencies) within the spectrum. Only the files of a merged reference
        that overlap the spectrum are read; lines listed in two files are kept
        once; HITRAN lines below the cutoff of their reference are left out."""
        x = self.spec["x"]
        info = {r["path"]: r for r in self.refs}
        sets = []
        for label, paths, percent in self.checked_entries():
            frs, its, used = [], [], []
            for path in paths:
                if path in info and not self.covers(info[path]):
                    continue
                if path not in self.ref_cache:
                    self.ref_cache[path] = K.read_reference(path, cutoff=0.0)
                fr, it = self.ref_cache[path]
                m = (fr >= x[0]) & (fr <= x[-1])
                frs.append(fr[m])
                its.append(it[m])
                used.append(os.path.basename(path))
            fr = np.concatenate(frs) if frs else np.array([])
            it = np.concatenate(its) if its else np.array([])
            _u, first = np.unique(np.round(fr, 6), return_index=True)    # duplicates
            first = np.sort(first)
            fr, it = fr[first], it[first]
            if fr.size and percent is not None and any(p.lower().endswith(".par") for p in used):
                keep = it >= percent / 100.0 * it.max()     # relative to the strongest line
                fr, it = fr[keep], it[keep]
            sets.append((label, fr, it, used, percent))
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
            fit = K.calibrate(mp, mr, outlier_k=self.outlier.value(),
                              model=self.correction.currentData())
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
            f"σ from the median), {K.CORRECTIONS[fit['model']].split(' (')[0]}\nslope = {fit['slope']:.6e}"
            f"\nintercept = {fit['intercept']:.6e} cm-1\n"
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
                for k, (label, fr, it, _used, _pct) in enumerate(sets):
                    if fr.size and it.max() > 0:
                        rx.vlines(fr, 0, it / it.max(), color=self.COLORS[k % len(self.COLORS)],
                                  linewidth=1, label=f"{label} ({fr.size} lines)")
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
