#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PlotSpectra GUI -- Qt interface to display spectra and line catalogs.

Run with:  python plotSpectraGUI.py [files or project.json ...]

Works with PyQt6, PySide6, PyQt5 or PySide2 (whichever is installed; this is
handled by matplotlib's qt_compat layer) on Windows, Linux and macOS.
"""

# Import
import sys
import os
import copy
import json
import shutil
import re
import threading
import weakref

# the other modules of PlotSpectra live next to this script: importable from anywhere
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dependencies  # noqa: E402   (standard library only)
dependencies.check()       # missing packages: offer to install them, before importing them

import numpy as np
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.widgets import SpanSelector
from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)

from functionsPlots import read_spectrum  # noqa: E402
import manipulations as M  # noqa: E402
import modes as MODES  # noqa: E402
from duplicatesPanel import DuplicatesPanel  # noqa: E402
from baselinePanel import BaselinePanel  # noqa: E402
from baseline import RESULT_MODES as B_RESULT_MODES, PROFILE2_SOURCES as B_PROFILE2  # noqa: E402
from baseline import TRANSMITTANCE_MODES as B_TRANSMITTANCE  # noqa: E402
from simulatePanel import SimulatePanel  # noqa: E402
import catconv  # noqa: E402
import calibration as K  # noqa: E402
import linedb  # noqa: E402
from calibratePanel import CalibratePanel  # noqa: E402
from fitPanel import FitPanel  # noqa: E402



def find_reference_dir():
    """Folder of the calibration reference files: $PLOTSPECTRA_REFERENCES, next to
    this file (run from the source folder), or where pip installed them."""
    import site
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [os.environ.get("PLOTSPECTRA_REFERENCES", ""),
                  os.path.join(here, "CalibrationReferences"),
                  os.path.join(sys.prefix, "share", "plotspectra", "CalibrationReferences"),
                  os.path.join(site.USER_BASE or "", "share", "plotspectra",
                               "CalibrationReferences")]
    return next((d for d in candidates if d and os.path.isdir(d)), candidates[1])


REFERENCE_DIR = find_reference_dir()

Qt = QtCore.Qt


class PlotNavigationToolbar(NavigationToolbar):
    """Matplotlib toolbar whose Home button shows the full spectral range. The
    plot is redrawn often (new view, files, settings), so matplotlib's stored
    home view would be out of date: Home calls the window instead."""

    toolitems = [("Home", "Show the full spectral range", "home", "home")
                 if t[0] == "Home" else t for t in NavigationToolbar.toolitems]

    def __init__(self, canvas, parent, home=None):
        self._home_callback = home
        super().__init__(canvas, parent)

    def home(self, *args):
        if self._home_callback is not None:
            self._home_callback()
        else:
            super().home(*args)
QAction = getattr(QtGui, "QAction", None) or QtWidgets.QAction  # Qt6 / Qt5


def qenum(owner, enum_name, member):
    """Return an enum value in a way that works with both Qt5 and Qt6 bindings."""
    try:
        return getattr(getattr(owner, enum_name), member)
    except AttributeError:
        return getattr(owner, member)


#############################################################################
""" CONSTANTS """

APP_NAME = "PlotSpectra"
PROJECT_VERSION = 1

# conversion factor: value_in_unit * factor = value_in_MHz (linear units)
UNIT_TO_MHZ = {"Hz": 1.0e-6, "kHz": 1.0e-3, "MHz": 1.0, "GHz": 1.0e3, "THz": 1.0e6, "cm-1": 29979.2458}
# wavelength in micrometers: nu (MHz) = C_UM_MHZ / lambda (um), and back
C_UM_MHZ = 299792458.0
# wavelengths: nu (MHz) = constant / lambda (in that unit)
WAVELENGTH_UNITS = {"\u00b5m": C_UM_MHZ, "nm": C_UM_MHZ * 1e3}
UNITS = list(UNIT_TO_MHZ) + list(WAVELENGTH_UNITS)
UNIT_AXIS_LABEL = {
    "Hz": "Frequency /Hz",
    "kHz": "Frequency /kHz",
    "MHz": "Frequency /MHz",
    "GHz": "Frequency /GHz",
    "THz": "Frequency /THz",
    "cm-1": r"Wavenumber /cm$^{-1}$",
    "\u00b5m": "Wavelength /\u00b5m",
    "nm": "Wavelength /nm",
}
PLOT_UNIT_CYCLE = ["MHz", "GHz", "THz", "cm-1", "\u00b5m", "nm"]   # units of the toolbar button
UNIT_ICON_TEXT = {"cm-1": "cm\u207b\u00b9"}
UNIT_DECIMALS = {"Hz": 0, "kHz": 2, "MHz": 4, "GHz": 6, "THz": 7, "cm-1": 5, "\u00b5m": 6, "nm": 4}


def to_mhz(values, unit):
    """Frequencies (or wavelengths) in `unit` -> MHz."""
    values = np.asarray(values, dtype=float)
    if unit in WAVELENGTH_UNITS:
        with np.errstate(divide="ignore"):
            return WAVELENGTH_UNITS[unit] / values
    return values * UNIT_TO_MHZ[unit]


def from_mhz(values, unit):
    """MHz -> `unit` (the wavelength conversion is its own inverse)."""
    return to_mhz(values, unit) if unit in WAVELENGTH_UNITS else \
        np.asarray(values, dtype=float) / UNIT_TO_MHZ[unit]


def convert_freq(values, src, dst):
    return from_mhz(to_mhz(values, src), dst)


def range_to_mhz(a, b, unit):
    """(min, max) in MHz of a displayed range (wavelengths swap the order)."""
    lo, hi = sorted(float(v) for v in to_mhz([a, b], unit))
    return lo, hi


def range_from_mhz(a, b, unit):
    lo, hi = sorted(float(v) for v in from_mhz([a, b], unit))
    return lo, hi

SPECTRUM_EXT = {".txt", ".dat", ".csv", ".tsv", ".xy", ".asc", ".spe", ".prn", ".dpt", ".fft"}
CATALOG_EXT = {".cat", ".mrg", ".par"}
KINDS = ["spectrum", "amfm", "cpmmw", "dfg", "ftir_transmission", "ftir_transmittance",
         "ftir_absorbance",
         "catalog", "simulation", "peaks"]
SIM_MARK = "Simulated from catalog"     # header of the simulated traces
KIND_LABEL = {
    "spectrum": "Spectrum",
    "amfm": "AM/FM spectrum",
    "cpmmw": "CP-MMW",
    "dfg": "DFG",
    "ftir_transmission": "FT-IR transmission",
    "ftir_transmittance": "FT-IR transmittance",
    "ftir_absorbance": "FT-IR absorbance",
    "ftir": "FT-IR",
    "catalog": "Catalog",
    "simulation": "Simulated (catalog)",
    "peaks": "Peak list",
}
KIND_UNIT = {"cpmmw": "MHz", "dfg": "cm-1", "ftir": "cm-1", "ftir_transmission": "cm-1",
             "ftir_transmittance": "cm-1", "ftir_absorbance": "cm-1"}
# types offered when loading / in the file settings: one FT-IR entry, its
# quantity (transmission, transmittance, absorbance) chosen separately
# file modes: Spectrum, catalogs and simulated traces always; the others are
# switched on by the user (library: built-in readers and definitions; their
# own definitions), see modes.py and Files > Modes
MODE_CFG = {"active": list(MODES.ALWAYS), "custom": []}
DEFS = {}                  # key -> definition (library and user's) of the definition modes
ALWAYS_CHOICES = ("spectrum", "catalog", "simulation", "peaks")


def apply_modes(cfg):
    """Use a mode configuration: the definitions become file types."""
    global MODE_CFG, DEFS
    MODE_CFG, DEFS = cfg, MODES.definitions(cfg)
    for key, d in DEFS.items():
        if key not in KINDS:
            KINDS.append(key)
        KIND_LABEL[key] = d["name"]
        KIND_QUANTITY[key] = ("Intensity", None)
        if d["x"]["unit"] in UNITS:
            KIND_UNIT[key] = d["x"]["unit"]
        else:
            KIND_UNIT.pop(key, None)


def mode_active(choice):
    return choice in ALWAYS_CHOICES or choice in MODE_CFG.get("active", [])


def choice_kinds(extra=None):
    """Types offered (load dialog, file settings): the active modes, plus
    `extra` (the type of a loaded file whose mode is not active)."""
    out = ["spectrum"] + [k for k in MODES.LIBRARY_ORDER if mode_active(k)]
    out += [d["key"] for d in MODE_CFG.get("custom", []) if mode_active(d["key"])]
    if extra and extra not in out and extra not in ("catalog", "simulation", "peaks"):
        out.append(extra)
    return out + ["catalog", "simulation", "peaks"]


def fill_kind_combo(box, extra=None, first=None):
    box.blockSignals(True)
    box.clear()
    if first is not None:
        box.addItem(first, None)
    for k in choice_kinds(extra):
        box.addItem(KIND_LABEL.get(k, k), k)
    box.blockSignals(False)


def is_column_kind(kind):
    """Scans read with all their columns (X and Y chosen by the user)."""
    return kind == "dfg" or kind in DEFS
FTIR_KINDS = ["ftir_transmission", "ftir_transmittance", "ftir_absorbance"]
FTIR_LABEL = {"ftir_transmission": "Transmission", "ftir_transmittance": "Transmittance",
              "ftir_absorbance": "Absorbance"}


def choice_kind(kind):
    """Entry of CHOICE_KINDS for a file type (the FT-IR types share one)."""
    return "ftir" if kind in FTIR_KINDS else kind


def ftir_kind(path):
    """FT-IR type from the file name: absorbance, transmittance, else transmission."""
    name = os.path.basename(path).lower()
    return ("ftir_absorbance" if "absorbance" in name else
            "ftir_transmittance" if "transmittance" in name else "ftir_transmission")

# AM/FM (lock-in) intensities: X/Y projections of each demodulation, R the signal
# projected on the residual phase error a: R = X cos(a) + Y sin(a), and the
# magnitude |R| = sqrt(X^2 + Y^2). The lock-in already applied the phase written
# in the header, so a is estimated from the data (see estimate_angle).
AMFM_CHANNELS = ["X1", "Y1", "R1", "|R1|", "X2", "Y2", "R2", "|R2|"]
AMFM_DEFAULT_CHANNELS = ["X1"]
LINESTYLES = ["-", "--", ":", "-."]

PLOT_STYLES = ["line", "scatter", "both"]
PLOT_STYLE_LABEL = {"line": "Line", "scatter": "Scatter", "both": "Scatter + line"}
MARKERS = [("Circle", "o"), ("Point", "."), ("Square", "s"), ("Triangle", "^"),
           ("Diamond", "D"), ("Plus", "+"), ("Cross", "x"), ("Star", "*")]
DEFAULT_MARKER, DEFAULT_MARKER_SIZE, DEFAULT_MARKER_EDGE = "o", 3.0, 1.0

# y quantity and unit of each file type (None = dimensionless, or read from the header)
KIND_QUANTITY = {
    "spectrum": ("Intensity", "arb. u."),
    "amfm": ("Intensity", None),               # unit = lock-in sensitivity unit
    "cpmmw": ("FT intensity", "arb. u."),      # chirped-pulse spectrum (FFT of the FID)
    "dfg": ("Intensity", None),                # name and unit of the chosen Y column
    "ftir_transmission": ("Transmission", "arb. u."),
    "ftir_transmittance": ("Transmittance", None),
    "ftir_absorbance": ("Absorbance", None),
    "catalog": ("Catalog intensity", None),
    "simulation": ("Simulated intensity", None),
    "peaks": ("Peak height", None),            # fitted lines (Fit tab, Keep and close)
}
NOT_TRACES = ("catalog", "simulation", "peaks")     # not spectra the tools work on
PEAK_STYLES = [                   # how a peak list is drawn (file settings)
    ("Vertical lines (positions only)", "lines"),
    ("Sticks from 0 to the amplitude", "amplitude"),
    ("Sticks from the baseline to the peak", "baseline"),
]
ARB = "arb. u."
RAW_X = "(raw values)"            # X column used as it is (not a frequency)
DFG_YUNIT = "\u00b5V"              # intensity of DFG scans without a unit in the header
Y_UNITS = [ARB, "V", "mV", "\u00b5V", "nV", "dB", "dBm"]   # choices for a file's y unit
# catalog intensity units: Pickett (SPCAT .cat/.mrg) and HITRAN (.par)
CATALOG_UNIT = {".cat": "nm$^2$ MHz", ".mrg": "nm$^2$ MHz",
                ".par": "cm$^{-1}$/(molecule cm$^{-2}$)"}
# units that can be converted into each other (factor to the base unit)
VOLTAGE_UNITS = {"V": 1.0, "mV": 1e-3, "\u00b5V": 1e-6, "nV": 1e-9}


def normalize_unit(u):
    """Common spelling of a unit read from a file header (uV, \u03bcV -> \u00b5V)."""
    if not u:
        return None
    u = u.strip().replace("\u03bc", "\u00b5")
    if u in ("C", "degC", "deg C"):
        u = "\u00b0C"
    if u in ("uV", "microV"):
        u = "\u00b5V"
    return u


def axis_label(quantity, unit):
    return f"{quantity} / {unit}" if unit else quantity


def common_axis(quantities):
    """Label for one y axis shared by series of (quantity, unit).

    Returns (label, {unit: conversion factor}, shared) where shared is False when
    the series are not comparable (label is then "Intensity / arb. u.").
    - all identical -> that label
    - all voltages (V, mV, \u00b5V, nV) -> converted to the smallest one
    - otherwise -> Intensity / arb. u.
    """
    pairs = set(quantities)
    if len(pairs) == 1:
        q, u = pairs.pop()
        return axis_label(q, u), {}, True
    units = {u for _, u in pairs}
    if units and all(u in VOLTAGE_UNITS for u in units):
        smallest = min(units, key=VOLTAGE_UNITS.get)
        names = {q for q, _ in pairs}
        q = names.pop() if len(names) == 1 else "Intensity"
        factors = {u: VOLTAGE_UNITS[u] / VOLTAGE_UNITS[smallest] for u in units}
        return axis_label(q, smallest), factors, True
    return axis_label("Intensity", ARB), {}, False

COLORS = [mpl.colors.to_hex(c) for c in mpl.colormaps["tab10"].colors]

DEFAULT_EXPORT = {
    "format": "png",
    "width": 12.0,
    "height": 9.0,
    "size_unit": "in",
    "dpi": 300,
    "transparent": False,
    "tight": True,
}


#############################################################################
""" DATA """


def detect_kind(path):
    """Guess the file type from its extension (None if unknown)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in CATALOG_EXT:
        return "catalog"
    if ext in SPECTRUM_EXT:
        return "spectrum"
    return None


UNITS_LINE = re.compile(r"\[PlotSpectra\] Units: x ([^,;\s]+)(?:, y ([^;]+))?"
                        r"(?:; type: (\S+))?")


def header_kind(path):
    """Type written by PlotSpectra in a file it saved (None if not written)."""
    try:
        header, history = M.header_lines(path)
    except (OSError, UnicodeDecodeError):
        return None
    for ln in reversed(history + header):
        m = UNITS_LINE.search(ln)
        if m:
            return m.group(3)
    return None


def written_by_plotspectra(path):
    """A result written by PlotSpectra (a units line): read as it was saved, not
    recognised from the header it kept from its original file."""
    return header_units(path)[0] is not None


def kind_of_result(f, ch, dlg=None):
    """Type of a result written from file f (the type the result is loaded as)."""
    if getattr(dlg, "result_kind", None):
        return dlg.result_kind
    if f.kind == "amfm" and "X1" in ch:
        return "amfm"
    if f.kind.startswith("ftir") or f.kind == "cpmmw":
        return f.kind
    return "spectrum"           # spectra, DFG, TOPO and calculator results: two columns


def header_units(path):
    """(x unit, y unit) written by PlotSpectra in a file it saved, else (None, None)."""
    try:
        header, history = M.header_lines(path)
    except (OSError, UnicodeDecodeError):
        return None, None
    for ln in reversed(history + header):
        m = UNITS_LINE.search(ln)
        if m:
            return m.group(1), (m.group(2) or "").strip() or None
    return None, None


def units_header(header, f, kind=None, yunit="auto"):
    """The header of a file written by PlotSpectra, with its units and type
    (read back when the file is loaded again):
    '## [PlotSpectra] Units: x cm-1, y uV; type: spectrum'."""
    header = [ln for ln in header if not UNITS_LINE.search(ln)]
    kind = kind or f.kind
    if yunit == "auto":
        yunit = None if f.kind == "amfm" or kind in ("ftir_transmittance",
                                                     "ftir_absorbance") \
            else main_series(f)[1]
    line = (f"{M.HISTORY} Units: x {f.unit}" + (f", y {yunit}" if yunit and yunit != ARB
                                                 else "") + f"; type: {kind}")
    return header + [line]


def default_unit(path, kind):
    """The unit written by PlotSpectra in the file, else: FT-IR files and
    HITRAN .par catalogs in cm-1, everything else in MHz."""
    if kind != "catalog":
        xu, _yu = header_units(path)
        if xu in UNITS:
            return xu
    if kind in KIND_UNIT:
        return KIND_UNIT[kind]
    return "cm-1" if os.path.splitext(path)[1].lower() == ".par" else "MHz"


def split_numbers(line):
    """Parse a data line (whitespace, comma, semicolon or tab separated) into floats.

    Returns None for header / text lines. Comma decimals are accepted when the
    separator is whitespace or a semicolon.
    """
    s = line.strip()
    if not s or s[0] in "#!":
        return None
    candidates = []
    if ";" in s:
        candidates.append(s.replace(",", ".").split(";"))
    elif "," in s:
        candidates.append(s.split(","))
        candidates.append(s.replace(",", ".").split())
    else:
        candidates.append(s.split())
    for parts in candidates:
        try:
            return [float(p) for p in parts if p.strip()]
        except ValueError:
            continue
    return None


FAST_READ_BYTES = 5_000_000      # larger plain numeric files: fast reader (pandas)


def _read_columns_fast(path, text):
    """Fast path for large tables of plain numbers (comma, tab, semicolon-free
    or whitespace separated, # comments). Returns (header, array) or None when
    the file does not fit (the general reader is used then)."""
    try:
        import pandas as pd
    except ImportError:
        return None
    if "!" in text[:2000]:
        return None
    header = re.findall(r"^[ \t]*#.*$", text, flags=re.MULTILINE)
    first = next((ln for ln in text.splitlines()[:200]
                  if ln.strip() and not ln.lstrip().startswith("#")), "")
    vals = split_numbers(first)
    if not vals or len(vals) < 2 or ";" in first:
        return None
    sep = "," if "," in first else r"\s+"
    try:
        import io
        df = pd.read_csv(io.StringIO(text), sep=sep, header=None, comment="#",
                         engine="c", skip_blank_lines=True)
    except Exception:  # noqa: BLE001
        return None
    arr = df.to_numpy(dtype=float, na_value=np.nan) if df.shape[1] >= 2 else None
    if arr is None or np.isnan(arr[:, :2]).any() or arr.shape[1] != len(vals):
        return None
    return header, arr


def read_columns(path):
    """Read a numeric table. Returns (header_lines, 2D array).

    Lines starting with # or ! are returned as header; data rows are those
    with the same number of columns as the first numeric row.
    """
    with open(path, "r", encoding="iso8859-15") as f:
        text = f.read()
    if len(text) > FAST_READ_BYTES:
        fast = _read_columns_fast(path, text)
        if fast is not None:
            return fast
    lines = text.splitlines()
    header, rows, ncol = [], [], None
    for line in lines:
        if line.lstrip().startswith(("#", "!")):
            header.append(line)
            continue
        vals = split_numbers(line)
        if not vals or len(vals) < 2:
            continue
        if ncol is None:
            ncol = len(vals)
        if len(vals) == ncol:
            rows.append(vals)
    if not rows:
        raise ValueError("no numeric data found in file")
    return header, np.array(rows, dtype=float)


def count_columns(path, max_lines=500):
    """Number of numeric columns of the first data line (0 if none found)."""
    try:
        with open(path, "r", encoding="iso8859-15") as f:
            for i, line in enumerate(f):
                if i == 0 and line.startswith("Trace, Start Freq"):
                    return 2  # spectrum analyzer export, read by read_spectrum
                if i >= max_lines:
                    break
                vals = split_numbers(line)
                if vals and len(vals) >= 2:
                    return len(vals)
    except OSError:
        pass
    return 0


def is_dfg(path, max_lines=60):
    """DFG files have a commented column header such as
    "# time(s)  wavenumber(cm^-1)  diff(cm^-1)  diff(THz)  X(V)  Y(V)  Bolo W"."""
    try:
        with open(path, "r", encoding="iso8859-15") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                if line.lstrip().startswith("#") and "wavenumber(" in line and "diff(" in line:
                    return True
    except OSError:
        pass
    return False


# frequency units written in column headers -> units of the program
COLUMN_FREQ_UNIT = {"cm^-1": "cm-1", "cm-1": "cm-1", "1/cm": "cm-1", "Hz": "Hz", "kHz": "kHz",
                    "MHz": "MHz", "GHz": "GHz", "THz": "THz",
                    "um": "\u00b5m", "\u00b5m": "\u00b5m", "micron": "\u00b5m", "nm": "nm"}
# X columns named as a frequency but without a unit ("freq"): a frequency
# in the unit chosen for the file (cm-1 by default for DFG files)
FREQ_COLUMN_NAME = re.compile(r"^\s*(freq(uency|uencies)?|wave\s*numbers?|wn|nu|\u03bd|"
                              r"diff(erence)?\s*freq(uency)?)\s*$", re.IGNORECASE)
KNOWN_UNITS = {"V", "mV", "\u00b5V", "uV", "nV", "W", "mW", "\u00b5W", "nW", "A", "mA", "s",
               "ms", "K", "C", "\u00b0C", "Hz", "kHz", "MHz", "GHz", "THz", "dB", "dBm",
               "cm-1", "cm^-1", "um", "\u00b5m", "nm", "deg"}


def split_column_name(text):
    """ "X(V)" -> ("X", "V"); "Bolo W" -> ("Bolo", "W"); "time" -> ("time", None)."""
    text = text.strip()
    m = re.match(r"^(.*?)\s*\((.*)\)\s*$", text)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    parts = text.rsplit(None, 1)
    if len(parts) == 2 and parts[1] in KNOWN_UNITS:
        return parts[0], parts[1]
    parts = text.rsplit("_", 1)          # "avg_x_V" -> ("avg x", "V"), "temp_C" -> °C
    if len(parts) == 2 and parts[0] and parts[1] in KNOWN_UNITS:
        return parts[0].replace("_", " "), "\u00b0C" if parts[1] == "C" else parts[1]
    return text.replace("_", " ") if "_" in text.strip("_") else text, None


def _name_tokens(text, spaces=False):
    """Column names of a header line, separated by tabs, commas, semicolons or
    several spaces (single spaces too when `spaces`)."""
    sep = r"[\t,;]|\s+" if spaces else r"[\t,;]|\s{2,}"
    return [t.strip() for t in re.split(sep, text.strip()) if t.strip()]


def find_column_names(lines, max_lines=400):
    """Names of the data columns written in the header, [] if none:
    - "# columns: a,b,c";
    - a DFG header "# time(s)  wavenumber(cm^-1)  diff(cm^-1) ...";
    - the last comment line made of at least two names (not "key: value",
      not "Column1 Column2 ...") before the data;
    - an uncommented line of names just before the data ("temperature_C,power_mW")."""
    comments, prev_text = [], None
    for line in lines[:max_lines]:
        s = line.strip()
        if not s:
            continue
        if s.startswith(("#", "!")):
            comments.append(s.lstrip("#!").strip())
            continue
        if split_numbers(s):
            break
        prev_text = s
    for c in comments:
        m = re.match(r"^columns?\s*:\s*(.+)$", c, flags=re.IGNORECASE)
        if m:
            return _name_tokens(m.group(1), spaces=True)
    for c in reversed(comments):
        if "wavenumber(" in c and "diff(" in c:
            return _name_tokens(c)

    def names_of(text):
        if re.match(r"^[^,\t]*:\s", text) or re.match(r"^column\s*\d", text, re.IGNORECASE):
            return []
        toks = _name_tokens(text)
        if len(toks) < 2 or any(split_numbers(t) for t in toks):
            return []
        return toks
    if prev_text:
        names = names_of(prev_text)
        if names:
            return names
    for c in reversed(comments):
        names = names_of(c)
        if names:
            return names
    return []


def is_lockin_file(path, max_lines=80):
    """AM/FM spectra of the submillimeter program: "##" header with the lock-in
    settings ("##Sensibility : ...", "##Phase : ...", "##Frequency(MHz)  Channel_X ...")."""
    try:
        with open(path, "r", encoding="iso8859-15") as fh:
            for _i, line in zip(range(max_lines), fh):
                if re.match(r"^##\s*(Sensibility|Phase|Time constant|Frequency\(MHz\)\s+Channel_X)",
                            line, flags=re.IGNORECASE):
                    return True
    except OSError:
        pass
    return False


def has_column_names(path, max_lines=400):
    try:
        with open(path, "r", encoding="iso8859-15") as fh:
            lines = [ln for _i, ln in zip(range(max_lines), fh)]
    except OSError:
        return False
    return bool(find_column_names(lines))


def read_named_columns(path):
    """Read every column of a table. Returns [(key, name, unit, values), ...];
    key is the header text ("diff(THz)", "avg_x_V") or "Column n"."""
    with open(path, "r", encoding="iso8859-15") as fh:
        text = fh.read()
    lines = text.splitlines()
    names = find_column_names(lines)
    arr = None
    if len(text) > FAST_READ_BYTES:
        try:
            fast = _read_columns_fast(path, "\n".join(
                ln if split_numbers(ln) or ln.lstrip().startswith("#") else "#" + ln
                for ln in lines))
        except Exception:  # noqa: BLE001
            fast = None
        arr = fast[1] if fast is not None else None
    if arr is None:
        rows = [v for v in (split_numbers(ln) for ln in lines) if v and len(v) >= 2]
        if not rows:
            raise ValueError("no numeric data found in file")
        # rows may have different lengths (e.g. DFB temperatures written only in
        # some rows): missing values are NaN, columns without any value are dropped
        ncol = max(len(r) for r in rows)
        arr = np.full((len(rows), ncol), np.nan)
        for i, r in enumerate(rows):
            arr[i, :len(r)] = r
    ncol = arr.shape[1]
    # names are matched to the data from the left (the header may list more
    # columns than are written, e.g. DFB temperatures)
    names = names[:ncol] + [f"Column {i + 1}" for i in range(len(names), ncol)]
    seen = {}
    for i, n in enumerate(names):          # unique keys
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[i] = f"{n} ({seen[n]})"
    return [(n, *split_column_name(n), arr[:, i]) for i, n in enumerate(names)
            if not np.all(np.isnan(arr[:, i]))]


read_dfg = read_named_columns


def is_freq_column(col):
    """A frequency unit, or a frequency name without a unit ("freq")."""
    return COLUMN_FREQ_UNIT.get(col[2]) is not None or \
        (not col[2] and bool(FREQ_COLUMN_NAME.match(col[1] or "")))


def default_columns(columns):
    """Default X and Y columns of a multi-column spectrum: X the first
    frequency column (else the measured temperature, else the first column),
    Y the lock-in X projection (else the first voltage, else the next column)."""
    keys = [c[0] for c in columns]
    low = lambda c: c[1].lower()  # noqa: E731
    xcol = next((c[0] for c in columns if is_freq_column(c)), None) or \
        next((c[0] for c in columns if "temp" in low(c) and "actual" in low(c)), None) or \
        next((c[0] for c in columns if "temp" in low(c) and "set" not in low(c)), None) or \
        keys[0]
    rest = [c for c in columns if c[0] != xcol]
    ycol = next((c[0] for c in rest if re.search(r"(^|[\s_])x$", low(c))), None) or \
        next((c[0] for c in rest if c[2] in ("V", "mV", "\u00b5V", "uV", "nV")), None) or \
        next((c[0] for c in rest if c[2] and c[2] not in ("\u00b0C", "C", "K", "s", "ms")
              and not is_freq_column(c)), None) or \
        next((c[0] for c in rest if re.search(r"signal|intens|absorb|transm|power|amp", low(c))),
             None) or \
        next((c[0] for c in rest if not re.search(r"time|temp|^t$", low(c))
              and not is_freq_column(c)), None) or \
        (rest[0][0] if rest else keys[0])
    return xcol, ycol


UNIT_FILE_TAG = {"\u00b5m": "um"}   # unit as written in file names


def _fmt_width(v, width=13):
    """Number in a fixed width field with as many decimals as fit (SPCAT columns)."""
    digits = len(str(int(abs(v)))) + (1 if v < 0 else 0)
    return f"{v:{width}.{max(0, width - digits - 1)}f}"[:width]


def write_converted(f, dst, out_path):
    """Write a copy of file `f` with its frequencies converted from f.unit to dst.

    Comment lines (# or !) are kept, plus one line saying what was converted.
    - SPCAT catalogs (.cat/.mrg): the frequency field (13 characters) is replaced,
      the rest of each line is kept.
    - AM/FM, FT-IR: all columns, the first one converted.
    - DFG: all columns, the chosen X column converted and renamed.
    - other spectra and catalogs: two columns, frequency and intensity.
    """
    src = f.unit
    ext = os.path.splitext(f.path)[1].lower()
    with open(f.path, "r", encoding="iso8859-15") as fh:
        lines = fh.read().splitlines()
    header = [ln for ln in lines if ln.lstrip().startswith(("#", "!"))]
    note = f"# Frequencies converted from {src} to {dst} by {APP_NAME}"

    if f.kind == "catalog" and ext in (".cat", ".mrg"):
        out = []
        for ln in lines:
            try:
                v = float(ln[0:13])
            except ValueError:
                out.append(ln)
                continue
            out.append(_fmt_width(float(convert_freq([v], src, dst)[0])) + ln[13:])
        text = "\n".join(out)          # no comment line: SPCAT files have no header
    else:
        if is_column_kind(f.kind):
            keys = [c[0] for c in f.columns]
            arr = np.column_stack([c[3] for c in f.columns])
            i = keys.index(f.xcol)
            arr[:, i] = convert_freq(arr[:, i], src, dst)
            keys[i] = f"{f.column(f.xcol)[1]}({dst})"
            names_line = next((ln for ln in reversed(header) if f.xcol in ln), None)
            header = [ln for ln in header if ln is not names_line]
            header.append("# " + "\t".join(keys))
        elif f.kind in ("amfm", "ftir_transmission", "ftir_transmittance", "ftir_absorbance"):
            _, arr = read_columns(f.path)
            arr[:, 0] = convert_freq(arr[:, 0], src, dst)
            # column header such as "##Frequency(MHz)": write the new unit
            header = [re.sub(r"(Frequency|Wavenumber|Wavelength)\s*\([^)]*\)", rf"\1({dst})", ln,
                             flags=re.IGNORECASE) for ln in header]
        else:
            arr = np.column_stack([convert_freq(f.freq, src, dst), f.intensity])
        rows = ["\t".join(f"{v:.12g}" for v in row) for row in arr]
        text = "\n".join([note] + header + rows)
    with open(out_path, "w", encoding="iso8859-15", errors="replace") as fh:
        fh.write(text + "\n")


def is_simulation(path, max_lines=40):
    """Trace simulated from a catalog by PlotSpectra (header mark)."""
    try:
        with open(path, "r", encoding="iso8859-15") as f:
            for i, line in enumerate(f):
                if i >= max_lines or not line.lstrip().startswith("#"):
                    break
                if SIM_MARK in line:
                    return True
    except OSError:
        pass
    return False


CPMMW_EXPERIMENT = re.compile(r"^!\w*Experiment\s*$")


def cpmmw_header(path, max_lines=80):
    """BlackChirp FFT export (chirped-pulse millimeter-wave spectrometer):
    "!...Experiment" first line, "!Key=Value" lines, then "frequency,intensity"
    and two columns (MHz, FT intensity). Returns {key: value} of the header,
    or None if the file is not one (several columns: targeted experiments)."""
    try:
        with open(path, "r", encoding="iso8859-15") as fh:
            lines = [ln.rstrip("\r\n") for _i, ln in zip(range(max_lines), fh)]
    except OSError:
        return None
    if not lines or not CPMMW_EXPERIMENT.match(lines[0].strip()):
        return None
    info = {"Experiment": lines[0].strip().lstrip("!")}
    for ln in lines[1:]:
        if ln.startswith("!") and "=" in ln:
            k, v = ln[1:].split("=", 1)
            info.setdefault(k.strip(), v.strip())
        elif ln.startswith("#") or not ln.strip():      # PlotSpectra history, blank lines
            continue
        elif not ln.startswith("!"):
            return info if ln.strip().lower().replace(" ", "") == "frequency,intensity" \
                or (split_numbers(ln) and len(split_numbers(ln)) == 2) else None
    return None


def cpmmw_summary(info):
    """One line of the experiment parameters for the file tooltip."""
    parts = [info.get("Experiment", "").replace("Experiment", " experiment").strip()]
    for key, fmt in (("Name", "sample {}"), ("Date", "{}"), ("Averages", "{} averages"),
                     ("FID Length", "FID {} \u00b5s"), ("Pulse Length", "pulse {} \u00b5s"),
                     ("Apodization", "{} window")):
        v = info.get(key)
        if v:
            try:
                num = float(v)
                v = str(int(num)) if num.is_integer() else f"{num:g}"
            except ValueError:
                pass
            parts.append(fmt.format(v))
    return ", ".join(p for p in parts if p)


def read_cpmmw(path):
    """Frequencies (MHz) and FT intensities of a CP-MMW file (fast: pandas
    after the header; also the files written back by PlotSpectra)."""
    skip, first = 0, None
    with open(path, "r", encoding="iso8859-15") as fh:
        for i, ln in enumerate(fh):
            vals = split_numbers(ln)
            if vals and len(vals) >= 2:
                skip, first = i, ln
                break
    if first is None:
        raise ValueError("no numeric data found in file")
    try:
        import pandas as pd
        df = pd.read_csv(path, sep="," if "," in first else r"\s+", header=None,
                         skiprows=skip, usecols=[0, 1], engine="c", encoding="iso8859-15")
        arr = df.to_numpy(dtype=float)
    except Exception:  # noqa: BLE001  (no pandas, odd lines: general reader)
        arr = read_columns(path)[1][:, :2]
    return arr[:, 0], arr[:, 1]


def first_lines_and_columns(path, n=400):
    """(first lines, column names of the header) of a file, for the detection."""
    try:
        with open(path, "r", encoding="iso8859-15") as fh:
            lines = [ln.rstrip("\r\n") for _i, ln in zip(range(n), fh)]
    except OSError:
        return [], []
    try:
        names = find_column_names(lines)
    except Exception:  # noqa: BLE001
        names = []
    return lines, names


def guess_kind(path):
    """Type of a file: an active mode defined by the user or the library
    (detection rules), else from the extension and the content (see
    _guess_builtin); a type whose mode is not active falls back on Spectrum.
    Returns (kind, extension_known)."""
    kind = detect_kind(path)
    if kind != "catalog" and written_by_plotspectra(path):
        written = header_kind(path)            # read back as it was saved
        if written in KINDS and written not in ("catalog",):
            return written, True
        if is_simulation(path):
            return "simulation", True
        k = _guess_builtin(path)[0]
        return (k if k in ("amfm", "cpmmw") or k.startswith("ftir") else "spectrum"), True
    if kind != "catalog" and DEFS:
        lines, names = first_lines_and_columns(path)
        for key, d in DEFS.items():
            if mode_active(key) and MODES.matches(d, path, lines, names):
                return key, True
    kind, known = _guess_builtin(path)
    if not mode_active(choice_kind(kind)):
        kind = "spectrum"          # (all the columns of a table, X and Y chosen)
    return kind, known


def _guess_builtin(path):
    """Type from the extension, then from the content: a DFG column header means
    a DFG scan, more than two columns (frequency + intensity) an AM/FM lock-in
    spectrum. Returns (kind, extension_known)."""
    kind = detect_kind(path)
    if kind != "catalog" and is_simulation(path):
        return "simulation", True
    if kind != "catalog" and is_dfg(path):
        return "dfg", True
    if kind != "catalog" and cpmmw_header(path) is not None:
        return "cpmmw", True
    if kind != "catalog" and count_columns(path) > 2:
        # named columns: a multi-column spectrum (X and Y chosen by the user),
        # except the AM/FM lock-in files ("##" header with the lock-in settings)
        return ("amfm" if is_lockin_file(path) or not has_column_names(path)
                else "spectrum"), True
    if os.path.splitext(path)[1].lower() == ".dpt":     # Bruker OPUS export: FT-IR, cm-1
        return ftir_kind(path), True
    if os.path.splitext(path)[1].lower() == ".fft":     # chirped-pulse FFT, even headerless
        return "cpmmw", True
    return kind or "spectrum", kind is not None


def _header_text(header, pattern):
    for line in header:
        m = re.match(pattern, line)
        if m:
            return m.group(1)
    return None


def first_data_line(path):
    """Values of the first line of a file when it is data (not a header)."""
    try:
        with open(path, "r", encoding="iso8859-15") as fh:
            line = fh.readline()
    except OSError:
        return None
    if line.startswith("Trace, Start Freq"):
        return None
    vals = split_numbers(line)
    return vals if vals and len(vals) >= 2 else None


def amfm_time_per_step(path):
    """ "##Time per Freq step (ms) : 160" of an AM/FM scan (None if absent)."""
    return _header_number(M.header_lines(path)[0],
                          r"^#+\s*Time per Freq step \(ms\)\s*:\s*([-+0-9.,Ee]+)")


def _header_number(header, pattern):
    for line in header:
        m = re.match(pattern, line)
        if m:
            try:
                return float(m.group(1).replace(",", "."))
            except ValueError:
                return None
    return None


def estimate_angle(x, y):
    """Residual phase error (degrees, in [-90, 90]) of a lock-in signal.

    Direction of largest variance of the (X, Y) points (principal axis), i.e.
    the angle a for which X cos(a) + Y sin(a) carries the most signal. Keeping
    a within +-90 deg makes R keep the sign of X.
    """
    x = x - np.nanmean(x)
    y = y - np.nanmean(y)
    sxx, syy, sxy = np.nanmean(x * x), np.nanmean(y * y), np.nanmean(x * y)
    return float(np.degrees(0.5 * np.arctan2(2 * sxy, sxx - syy)))


def read_amfm(path):
    """Read an AM/FM lock-in spectrum.

    Columns: frequency, X1, Y1 [, X2, Y2]. X2/Y2 are dropped if they only
    contain zeros. Phases are read from the header: "##Phase : <deg>" for the
    first demodulation and "##Manual phase SR : <deg>" for the second one.
    The intensity unit of each demodulation is the unit of its sensitivity.
    Returns (freq, channels dict, [phase1, phase2], [unit1, unit2]), None when
    not found.
    """
    header, arr = read_columns(path)
    if arr.shape[1] < 3:
        raise ValueError("an AM/FM spectrum needs at least 3 columns (freq, X, Y)")
    channels = {"X1": arr[:, 1], "Y1": arr[:, 2]}
    if arr.shape[1] >= 5 and np.any(arr[:, 3:5] != 0):
        channels["X2"], channels["Y2"] = arr[:, 3], arr[:, 4]
    phases = [_header_number(header, r"^#+\s*Phase\s*:\s*([-+0-9.,Ee]+)"),
              _header_number(header, r"^#+\s*Manual phase SR\s*:\s*([-+0-9.,Ee]+)")]
    num = r"[-+0-9.,Ee]+"
    units = [_header_text(header, r"^#+\s*7230 Lock-in 1st Voltage Unit\s*:\s*(\S+)")
             or _header_text(header, rf"^#+\s*Sensibility\s*:\s*{num}\s*(\S+)"),
             _header_text(header, rf"^#+\s*Sensibility 2\s*:\s*{num}\s*(\S+)")
             or _header_text(header, rf"^#+\s*Sensitivity SR\s*:\s*{num}\s*([^\s/]+)")]
    return arr[:, 0], channels, phases, [normalize_unit(u) for u in units]


def read_catalog(path):
    """Read a line catalog and return (frequencies, linear intensities).

    - .cat / .mrg (SPCAT fixed width): freq = cols 0-13, log10(I) = cols 21-29
    - .par (HITRAN): whitespace columns 1 (freq) and 2 (intensity)
    - other extensions: SPCAT fixed width first, then two free columns (freq, I)
    """
    ext = os.path.splitext(path)[1].lower()
    with open(path, "r", encoding="iso8859-15") as f:
        lines = f.read().splitlines()

    freq, inten = [], []
    for line in lines:
        if not line.strip() or line.lstrip().startswith(("#", "!")):
            continue
        try:
            if ext == ".par":
                parts = line.split()
                fr, it = float(parts[1]), float(parts[2])
            else:
                try:
                    fr, it = float(line[0:13]), 10 ** float(line[21:29])
                except ValueError:
                    if ext in (".cat", ".mrg"):
                        raise
                    parts = line.replace(",", " ").split()
                    fr, it = float(parts[0]), float(parts[1])
        except (ValueError, IndexError):
            continue
        freq.append(fr)
        inten.append(it)
    return np.array(freq), np.array(inten)


class DataFile:
    """A loaded spectrum or catalog and its display settings."""

    raw_unit = "MHz"      # the plot unit: unit given to non-frequency X columns

    def __init__(self, path, kind, unit="MHz", label=None, color=None,
                 visible=True, scale=1.0, offset=0.0, channels_shown=None, angles=None,
                 yunit=None, xcol=None, ycol=None):
        self.path = os.path.abspath(path)
        self.kind = kind
        self.unit = unit
        self.given_unit = unit    # unit of X columns named as frequencies without a unit
        self.label = label or os.path.basename(path)
        self.color = color or COLORS[0]
        self.visible = visible
        self.scale = scale
        self.offset = offset
        self.yunit = yunit        # None = automatic (from the file type / header)
        self.processed = False    # hidden because a manipulation used it (Processed list)
        self.sources = []         # files this one was produced from (Show / Restore original)
        self.norm_offset = 0.0    # vertical shift used in the normalized views (normalized units)
        self._plot_base = 0.0     # baseline of the plotted curve (catalog sticks start there)
        self.freq = np.array([])
        self.intensity = np.array([])
        # AM/FM only
        self.channels = {}
        self.channels_shown = list(AMFM_DEFAULT_CHANNELS if channels_shown is None
                                   else channels_shown)
        self.angles = list(angles) if angles else None   # residual phase errors (deg)
        self.header_phases = [None, None]                # lock-in settings, for information
        self.units = [None, None]                        # intensity unit of each demodulation
        self.time_per_step = None                        # ms, from the header (weights)
        # DFG and multi-column spectra: all columns and the keys of the columns
        # used as X and Y; xraw: the X column is not a frequency (temperature,
        # time...): its values are plotted as they are, whatever the plot unit
        self.columns = []
        self.xcol, self.ycol = xcol, ycol
        self.xraw = False
        self.col_units = {}       # X columns given a frequency unit by the user (no unit in
                                  # their header, e.g. "wn_mean" in cm-1)
        # peak lists: drawn as lines, amplitude sticks or baseline-to-peak sticks
        self.peak_style = "lines"
        self.peak_height = self.peak_amp = np.array([])

    def load(self):
        if self.kind == "amfm":
            freq, self.channels, self.header_phases, self.units = read_amfm(self.path)
            self.time_per_step = amfm_time_per_step(self.path)
            if self.angles is None:
                self.angles = self.estimated_angles()
            inten = self.channel("X1")
        elif self.kind == "dfg":
            self.columns = read_dfg(self.path)
            keys = [c[0] for c in self.columns]
            if self.xcol not in keys:   # default: the difference frequency in cm-1
                diffs = [c[0] for c in self.columns if c[1].lower().startswith("diff")]
                self.xcol = next((c[0] for c in self.columns if c[1].lower().startswith("diff")
                                  and COLUMN_FREQ_UNIT.get(c[2]) == "cm-1"),
                                 diffs[0] if diffs else
                                 next((c[0] for c in self.columns if is_freq_column(c)),
                                      keys[0]))
            if self.ycol not in keys:   # default: the lock-in X projection
                self.ycol = next((c[0] for c in self.columns if c[1] == "X"), None) or \
                    default_columns(self.columns)[1]
            self.set_columns(self.xcol, self.ycol)
            freq, inten = self.freq, self.intensity
        elif self.kind in DEFS:          # a mode defined by the user or the library
            d = DEFS[self.kind]
            self.columns = read_named_columns(self.path)
            keys = [c[0] for c in self.columns]
            dx, dy = default_columns(self.columns)
            if self.xcol not in keys:
                self.xcol = d["x"]["column"] if d["x"]["column"] in keys else dx
            if self.ycol not in keys:
                self.ycol = d["y"]["column"] if d["y"]["column"] in keys else dy
            self.set_columns(self.xcol, self.ycol)
            freq, inten = self.freq, self.intensity
        elif self.kind == "spectrum" and not is_lockin_file(self.path) and (
                count_columns(self.path) > 2 or (has_column_names(self.path)
                                                 and not written_by_plotspectra(self.path))):
            self.columns = read_named_columns(self.path)   # all columns, X and Y chosen
            keys = [c[0] for c in self.columns]
            dx, dy = default_columns(self.columns)
            self.set_columns(self.xcol if self.xcol in keys else dx,
                             self.ycol if self.ycol in keys else dy)
            freq, inten = self.freq, self.intensity
        elif self.kind == "spectrum":
            self.columns = []
            freq, inten = read_spectrum(self.path)
            first = first_data_line(self.path)   # read_spectrum always skips line 1
            if first is not None:
                col = 2 if "old" in os.path.basename(self.path) else 1
                if len(first) > col:
                    freq = np.concatenate([[first[0]], freq])
                    inten = np.concatenate([[first[col]], inten])
        elif self.kind == "catalog":
            freq, inten = read_catalog(self.path)
        elif self.kind == "peaks":        # peak list: center, ±, height, ...
            _h, arr = read_columns(self.path)
            arr = arr.reshape(len(arr), -1)
            freq = arr[:, 0]
            inten = arr[:, 2] if arr.shape[1] > 2 else arr[:, 1] if arr.shape[1] > 1 \
                else np.zeros(len(arr))
            self.peak_height = np.asarray(inten, dtype=float)
            # amplitude: from the baseline (height - amplitude) to the peak
            self.peak_amp = arr[:, 3] if arr.shape[1] > 3 else self.peak_height
        elif self.kind == "simulation":   # trace simulated from a catalog
            header, arr = read_columns(self.path)
            freq, inten = arr[:, 0], arr[:, 1]
            self.sim_quantity = next((ln.split(":", 1)[1].strip() for ln in header
                                      if "Simulated trace:" in ln), "Simulated intensity")
        elif self.kind == "cpmmw":       # chirped-pulse FFT (BlackChirp export)
            freq, inten = read_cpmmw(self.path)
            self.cp_info = cpmmw_header(self.path) or {}
        else:  # FT-IR: first two columns
            _, arr = read_columns(self.path)
            freq, inten = arr[:, 0], arr[:, 1]
        freq = np.asarray(freq, dtype=float)
        inten = np.asarray(inten, dtype=float)
        if freq.size == 0:
            raise ValueError("no data found in file")
        self.freq, self.intensity = freq, inten

    @property
    def freq_mhz(self):
        return to_mhz(self.freq, self.unit)

    def column(self, name):
        return next(c for c in self.columns if c[0] == name)

    def set_columns(self, xcol, ycol):
        """DFG and multi-column spectra: choose the X and Y columns (header keys).
        Rows where X or Y is missing are left out."""
        self.xcol, self.ycol = xcol, ycol
        x, y = self.column(xcol)[3], self.column(ycol)[3]
        ok = np.isfinite(x) & np.isfinite(y)
        self.freq, self.intensity = (x, y) if ok.all() else (x[ok], y[ok])
        _k, name, cunit = self.column(xcol)[:3]
        unit = COLUMN_FREQ_UNIT.get(cunit)
        rule = MODES.column_unit(DEFS[self.kind], xcol) if self.kind in DEFS else None
        if self.col_units.get(xcol) in UNITS:          # the user's choice for this column
            unit = self.col_units[xcol]
        elif unit is None and not cunit and (FREQ_COLUMN_NAME.match(name or "") or rule in UNITS):
            unit = self.given_unit if self.given_unit in UNITS else \
                rule if rule in UNITS else KIND_UNIT.get(self.kind, "MHz")
        self.xraw = unit is None
        self.unit = unit or DataFile.raw_unit

    def xlabel(self):
        """Axis label of a non-frequency X column, e.g. "actual temp /°C"."""
        _k, name, unit = self.column(self.xcol)[:3]
        return f"{name} /{unit}" if unit else name

    def available_channels(self):
        return [c for c in AMFM_CHANNELS if f"X{c.strip('|')[1]}" in self.channels]

    def estimated_angles(self):
        return [estimate_angle(self.channels[f"X{i}"], self.channels[f"Y{i}"])
                if f"X{i}" in self.channels else 0.0 for i in (1, 2)]

    def channel(self, name):
        n = name.strip("|")
        i = int(n[1])
        x, y = self.channels[f"X{i}"], self.channels[f"Y{i}"]
        if name.startswith("|"):
            return np.hypot(x, y)
        if n[0] == "R":
            a = np.radians(self.angles[i - 1])
            return x * np.cos(a) + y * np.sin(a)
        return self.channels[name]

    def quantity(self, name=None):
        """(quantity, unit) of the plotted intensity (unit None = dimensionless)."""
        q, u = KIND_QUANTITY[self.kind]
        if self.kind == "amfm":
            u = self.units[int(name.strip("|")[1]) - 1] or ARB
        elif self.columns:
            q, u = self.column(self.ycol)[1:3]
            u = normalize_unit(u)
            if self.kind == "dfg" and not u and not re.search(r"time|temp|freq", q or "",
                                                              re.IGNORECASE):
                u = DFG_YUNIT            # the lock-in signal of the DFG scans, in µV
            if self.kind in DEFS and not u:     # unit rules of the mode
                r = MODES.column_unit(DEFS[self.kind], self.ycol)
                u = r if r and r not in UNITS else None
        elif self.kind == "simulation":
            q = getattr(self, "sim_quantity", q)
        if not self.yunit and (not u or u == ARB) and self.kind != "amfm":
            u = self._header_yunit() or u       # written by PlotSpectra in the file
        return q, (self.yunit or u)

    def _header_yunit(self):
        if not hasattr(self, "_hy"):
            self._hy = header_units(self.path)[1]
        return self._hy

    def series(self):
        """[(channel name or None, intensity array), ...] to plot for this file."""
        if self.kind != "amfm":
            return [(None, self.intensity)]
        avail = self.available_channels()
        return [(c, self.channel(c)) for c in self.channels_shown if c in avail]

    def to_dict(self, project_dir=None):
        d = {
            "path": self.path,
            "kind": self.kind,
            "unit": self.unit,
            "label": self.label,
            "color": self.color,
            "visible": self.visible,
            "scale": self.scale,
            "offset": self.offset,
            "yunit": self.yunit,
            "processed": self.processed,
            "sources": [g.path for g in self.sources],
            "norm_offset": self.norm_offset,
        }
        if self.kind == "peaks":
            d["peak_style"] = self.peak_style
        if self.kind == "amfm":
            d["channels_shown"] = self.channels_shown
            d["angles"] = self.angles
        if self.columns:
            d["xcol"], d["ycol"] = self.xcol, self.ycol
            if self.col_units:
                d["col_units"] = dict(self.col_units)
        if project_dir:
            try:
                d["rel_path"] = os.path.relpath(self.path, project_dir)
            except ValueError:  # different drive on Windows
                pass
        return d


#############################################################################
""" ICONS (drawn with QPainter so they look the same on every OS) """


def make_icon(name, color):
    pix = QtGui.QPixmap(64, 64)
    pix.fill(qenum(Qt, "GlobalColor", "transparent"))
    p = QtGui.QPainter(pix)
    p.setRenderHint(qenum(QtGui.QPainter, "RenderHint", "Antialiasing"))
    pen = QtGui.QPen(color, 4)
    pen.setCapStyle(qenum(Qt, "PenCapStyle", "RoundCap"))
    pen.setJoinStyle(qenum(Qt, "PenJoinStyle", "RoundJoin"))
    p.setPen(pen)
    P = QtCore.QPointF

    def polyline(*pts):
        p.drawPolyline(QtGui.QPolygonF([P(x, y) for x, y in pts]))

    def wave(x0, x1, yc, amp, cycles=1.5):
        xs = np.linspace(x0, x1, 30)
        polyline(*zip(xs, yc - amp * np.sin((xs - x0) / (x1 - x0) * 2 * np.pi * cycles)))

    if name == "disk":
        polyline((10, 8), (46, 8), (56, 18), (56, 56), (8, 56), (8, 8), (10, 8))
        p.drawRect(QtCore.QRectF(19, 8, 24, 14))
        p.fillRect(QtCore.QRectF(34, 11, 5, 8), color)
        p.drawRect(QtCore.QRectF(17, 34, 30, 22))
    elif name == "open":
        polyline((6, 52), (6, 12), (22, 12), (28, 18), (50, 18), (50, 27))
        p.drawPolygon(QtGui.QPolygonF([P(6, 52), (P(15, 27)), P(60, 27), P(51, 52)]))
    elif name == "stacktype":
        p.drawRect(QtCore.QRectF(8, 6, 48, 52))
        pen.setWidth(3)
        p.setPen(pen)
        p.drawLine(P(8, 30), P(56, 30))
        for x, h in ((16, 14), (23, 7), (30, 18), (38, 9), (46, 15)):   # catalog sticks
            p.drawLine(P(x, 27), P(x, 27 - h))
        wave(13, 51, 44, 6, cycles=2)                                     # overlapped spectra
        wave(13, 51, 44, -4, cycles=2)
    elif name == "stacktype_below":        # same, catalog panel below the spectra
        p.drawRect(QtCore.QRectF(8, 6, 48, 52))
        pen.setWidth(3)
        p.setPen(pen)
        p.drawLine(P(8, 34), P(56, 34))
        wave(13, 51, 20, 6, cycles=2)
        wave(13, 51, 20, -4, cycles=2)
        for x, h in ((16, 14), (23, 7), (30, 18), (38, 9), (46, 15)):
            p.drawLine(P(x, 55), P(x, 55 - h))
    elif name in ("style_line", "style_scatter", "style_both"):
        xs = np.linspace(9, 55, 5)
        ys = np.array([46, 16, 38, 22, 44])
        if name != "style_scatter":
            pen.setWidth(3)
            p.setPen(pen)
            polyline(*zip(xs, ys))
        if name != "style_line":
            p.setPen(qenum(Qt, "PenStyle", "NoPen"))
            p.setBrush(color)
            for x, y in zip(xs, ys):
                p.drawEllipse(P(x, y), 7, 7)
    elif name == "normalize":
        dash = QtGui.QPen(color, 3)
        dash.setStyle(qenum(Qt, "PenStyle", "DashLine"))
        p.setPen(dash)
        p.drawLine(P(4, 10), P(60, 10))
        p.setPen(pen)
        polyline((6, 54), (20, 52), (27, 30), (32, 11), (37, 30), (44, 52), (58, 54))
    elif name == "reset":
        pen.setWidth(5)
        p.setPen(pen)
        p.drawArc(QtCore.QRectF(12, 12, 40, 40), 100 * 16, 290 * 16)
        p.setPen(QtGui.QPen(color, 1))
        p.setBrush(color)
        p.drawPolygon(QtGui.QPolygonF([P(19, 4), P(33, 13), P(18, 22)]))
    elif name == "shift":
        pen.setWidth(3)
        p.setPen(pen)
        wave(5, 40, 30, 8)
        p.drawLine(P(52, 8), P(52, 56))
        polyline((45, 15), (52, 8), (59, 15))
        polyline((45, 49), (52, 56), (59, 49))
    elif name == "average":
        thin = QtGui.QColor(color)
        thin.setAlpha(120)
        p.setPen(QtGui.QPen(thin, 2))
        wave(8, 56, 22, 7)
        wave(8, 56, 42, 7)
        pen.setWidth(5)
        p.setPen(pen)
        wave(8, 56, 32, 7)
    elif name == "smooth":
        thin = QtGui.QColor(color)
        thin.setAlpha(120)
        p.setPen(QtGui.QPen(thin, 2))
        polyline(*[(6 + 4 * i, 32 + (9 if i % 2 else -9) * (1 if i % 3 else 0.5)
                    - 12 * np.sin(np.pi * i / 6)) for i in range(13)])
        pen.setWidth(5)
        p.setPen(pen)
        polyline(*[(6 + i, 32 - 12 * np.sin(np.pi * i / 24)) for i in range(0, 49, 2)])
    elif name == "concat":
        pen.setWidth(3)
        p.setPen(pen)
        wave(6, 29, 32, 9, cycles=1)
        wave(35, 58, 32, 9, cycles=1)
        p.drawLine(P(32, 14), P(32, 50))
    elif name == "cut":
        p.drawEllipse(P(15, 18), 7, 7)
        p.drawEllipse(P(15, 46), 7, 7)
        p.drawLine(P(21, 22), P(57, 43))
        p.drawLine(P(21, 42), P(57, 21))
    elif name == "line":
        pen.setWidth(3)
        p.setPen(pen)
        wave(6, 23, 32, 10, cycles=1)
        p.drawLine(P(23, 32), P(41, 32))
        wave(41, 58, 32, 10, cycles=1)
        pen.setWidth(2)
        p.setPen(pen)
        p.drawLine(P(23, 16), P(23, 48))
        p.drawLine(P(41, 16), P(41, 48))
    elif name == "baseline":
        red = QtGui.QPen(QtGui.QColor("#c0392b"), 3)
        red.setStyle(qenum(Qt, "PenStyle", "DashLine"))
        p.setPen(red)
        p.drawLine(P(5, 50), P(59, 30))
        p.setPen(pen)
        xs = np.linspace(5, 59, 40)
        ys = 50 - (xs - 5) * 20 / 54 - 16 * np.exp(-((xs - 30) / 4) ** 2)
        polyline(*zip(xs, ys))
    elif name == "duplicates":
        faded = QtGui.QColor(color)
        faded.setAlpha(110)
        p.setPen(QtGui.QPen(faded, 3))
        wave(6, 58, 24, 8)
        pen.setWidth(4)
        p.setPen(pen)
        wave(6, 58, 40, 8)
        p.setPen(QtGui.QPen(QtGui.QColor("#c0392b"), 4))
        p.drawLine(P(14, 10), P(50, 36))
    elif name == "fit":                # data points and a fitted profile
        pen.setWidth(3)
        p.setPen(pen)
        xs = np.linspace(4, 60, 60)
        polyline(*zip(xs, 54 - 40 * np.exp(-((xs - 32) / 9) ** 2)))
        p.setPen(QtGui.QPen(QtGui.QColor("#DC267F"), 1))
        p.setBrush(QtGui.QColor("#DC267F"))
        for xx in (10, 18, 24, 28, 32, 36, 40, 46, 54):
            yy = 54 - 40 * np.exp(-((xx - 32) / 9) ** 2)
            p.drawEllipse(QtCore.QPointF(xx, yy), 2.6, 2.6)
    elif name == "identify":           # a peak and a question mark
        polyline((4, 56), (16, 54), (22, 44), (26, 14), (30, 44), (36, 54), (60, 56))
        font = QtGui.QFont()
        font.setBold(True)
        font.setPixelSize(30)
        p.setFont(font)
        p.drawText(QtCore.QRectF(34, 0, 30, 40), qenum(Qt, "AlignmentFlag", "AlignCenter"), "?")
    elif name == "transabs":           # T <-> A
        font = QtGui.QFont()
        font.setBold(True)
        font.setPixelSize(26)
        p.setFont(font)
        p.drawText(QtCore.QRectF(0, 2, 30, 32), qenum(Qt, "AlignmentFlag", "AlignCenter"), "T")
        p.drawText(QtCore.QRectF(34, 30, 30, 32), qenum(Qt, "AlignmentFlag", "AlignCenter"), "A")
        pen.setWidth(3)
        p.setPen(pen)
        polyline((22, 30), (42, 30))
        polyline((36, 25), (42, 30), (36, 35))
        polyline((42, 38), (22, 38))
        polyline((28, 33), (22, 38), (28, 43))
    elif name == "calfunc":            # x -> f(x)
        font = QtGui.QFont()
        font.setBold(True)
        font.setItalic(True)
        font.setPixelSize(24)
        p.setFont(font)
        p.drawText(QtCore.QRectF(0, 4, 64, 28), qenum(Qt, "AlignmentFlag", "AlignCenter"), "f(x)")
        polyline((10, 44), (54, 44))
        polyline((46, 37), (54, 44), (46, 51))
    elif name == "calref":             # reference ruler and lines
        p.drawLine(P(6, 24), P(58, 24))
        for k, xx in enumerate(range(8, 60, 7)):
            p.drawLine(P(xx, 24), P(xx, 16 if k % 2 else 12))
        pen.setWidth(3)
        p.setPen(pen)
        for xx, h in ((15, 18), (29, 26), (36, 12), (50, 22)):
            p.drawLine(P(xx, 58), P(xx, 58 - h))
    elif name == "simulate":
        pen.setWidth(3)
        p.setPen(pen)
        for x, h in ((14, 10), (27, 30), (37, 18), (50, 24)):    # catalog sticks
            p.drawLine(P(x, 58), P(x, 58 - h))
        xs = np.linspace(4, 60, 60)
        ys = 30 - sum(a * np.exp(-((xs - c) / 3.0) ** 2)
                      for c, a in ((14, 6), (27, 20), (37, 11), (50, 15)))
        polyline(*zip(xs, ys))
    elif name == "calc":
        pen.setWidth(3)
        p.setPen(pen)
        p.drawRoundedRect(QtCore.QRectF(13, 5, 38, 54), 5, 5)
        p.drawRect(QtCore.QRectF(19, 11, 26, 11))
        p.setBrush(color)
        for cx in (22, 32, 42):
            for cy in (32, 41, 50):
                p.drawRect(QtCore.QRectF(cx - 3, cy - 3, 6, 6))
    elif name == "gear":
        for k in range(8):
            a = k * np.pi / 4
            p.drawLine(P(32 + 17 * np.cos(a), 32 + 17 * np.sin(a)),
                       P(32 + 26 * np.cos(a), 32 + 26 * np.sin(a)))
        pen.setWidth(6)
        p.setPen(pen)
        p.drawEllipse(P(32, 32), 16, 16)
        pen.setWidth(4)
        p.setPen(pen)
        p.drawEllipse(P(32, 32), 5, 5)
    elif name == "camera":
        p.drawRoundedRect(QtCore.QRectF(6, 20, 52, 34), 6, 6)
        polyline((20, 20), (25, 12), (39, 12), (44, 20))
        p.drawEllipse(P(32, 37), 11, 11)
        p.drawEllipse(P(32, 37), 3, 3)
        p.drawPoint(P(50, 27))
    elif name == "rescale":
        for pts in [((8, 20), (8, 8), (20, 8)), ((44, 8), (56, 8), (56, 20)),
                    ((8, 44), (8, 56), (20, 56)), ((56, 44), (56, 56), (44, 56))]:
            polyline(*pts)
        pen.setWidth(3)
        p.setPen(pen)
        polyline((14, 44), (22, 44), (27, 18), (32, 44), (38, 34), (42, 44), (50, 44))
    elif name == "vscale":
        p.drawLine(P(6, 7), P(58, 7))
        p.drawLine(P(6, 57), P(58, 57))
        p.drawLine(P(14, 14), P(14, 50))
        polyline((8, 20), (14, 14), (20, 20))
        polyline((8, 44), (14, 50), (20, 44))
        pen.setWidth(3)
        p.setPen(pen)
        polyline((25, 50), (33, 50), (40, 14), (47, 50), (56, 50))
    elif name == "range":
        p.drawLine(P(9, 10), P(9, 54))
        p.drawLine(P(55, 10), P(55, 54))
        p.drawLine(P(16, 32), P(48, 32))
        polyline((23, 25), (16, 32), (23, 39))
        polyline((41, 25), (48, 32), (41, 39))
    elif name == "stack":
        p.drawRect(QtCore.QRectF(8, 6, 48, 52))
        pen.setWidth(3)
        p.setPen(pen)
        p.drawLine(P(8, 23), P(56, 23))
        p.drawLine(P(8, 41), P(56, 41))
        for yc in (15, 32, 50):
            wave(13, 51, yc, 3.5, cycles=2)
    p.end()
    return QtGui.QIcon(pix)


def fit_ylim(assignments, xmin, xmax):
    """Set each axis' y limits to fit its data between xmin and xmax (5 % margin)."""
    lo, hi = min(xmin, xmax), max(xmin, xmax)
    for ax, items in assignments:
        ys = []
        for f, x, y in items:
            m = (x >= lo) & (x <= hi)
            if np.any(m):
                ys.append(y[m])
                if f is not None and f.kind == "catalog":
                    ys.append(np.array([f._plot_base]))
        if ys:
            ys = np.concatenate(ys)
            ymin, ymax = np.nanmin(ys), np.nanmax(ys)
            pad = 0.05 * (ymax - ymin) if ymax > ymin else (abs(ymax) * 0.05 or 1)
            ax.set_ylim(ymin - pad, ymax + pad)


class FittingLocator(MaxNLocator):
    """Tick locator for plain (no offset) frequency labels: uses as many ticks
    as fit in the axis width, so long labels such as 140280.05 never overlap."""

    def __init__(self, fontsize):
        super().__init__(nbins=10, steps=[1, 2, 2.5, 5, 10])
        self.fontsize = fontsize   # tick label size (points)

    def __call__(self):
        vmin, vmax = self.axis.get_view_interval()
        ax = self.axis.axes
        width = ax.bbox.width
        char = 0.6 * self.fontsize * ax.figure.dpi / 72   # average digit width (px)
        fmt = self.axis.get_major_formatter()
        ticks = None
        for n in range(10, 1, -1):
            self.set_params(nbins=n)
            ticks = self.tick_values(vmin, vmax)
            shown = [t for t in ticks if min(vmin, vmax) <= t <= max(vmin, vmax)]
            fmt.set_locs(shown)
            text = sum(len(fmt(t)) + 2 for t in shown) * char   # 2 chars of spacing
            if text < 0.9 * width:
                break
        return self.raise_if_exceeds(ticks)


SI_PREFIX = {"p": -12, "n": -9, "\u00b5": -6, "m": -3, "": 0, "k": 3, "M": 6}
SI_BASE = ("V", "W", "A")


def exponent_in_label(ax):
    """Very small or large y values: change the unit prefix ("X / V" -> "X / mV")
    or write the power of ten before the unit ("Absorbance / 10^-3") instead of
    a "1e-3" above the axis, which would also push stacked panels apart."""
    label = ax.get_ylabel()
    lo, hi = ax.get_ylim()
    m = max(abs(lo), abs(hi))
    if not label or m == 0 or 1e-2 <= m < 1e4:
        return
    e = int(np.floor(np.log10(m)))
    q, _, unit = label.partition(" / ")
    base = unit[-1:] if unit[-1:] in SI_BASE else None
    prefix = unit[:-1] if base else None
    if base and prefix in SI_PREFIX:
        e = 3 * (e // 3)                      # engineering steps: m, \u00b5, n...
        new = SI_PREFIX[prefix] + e
        names = {v: k for k, v in SI_PREFIX.items()}
        if new in names:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 10 ** e:g}"))
            ax.set_ylabel(f"{q} / {names[new]}{base}")
            return
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 10 ** e:g}"))
    ax.set_ylabel(f"{q} / 10$^{{{e}}}$ {unit}".rstrip())


def make_text_icon(text, color):
    """Icon showing a short text (the current plot unit)."""
    pix = QtGui.QPixmap(64, 64)
    pix.fill(qenum(Qt, "GlobalColor", "transparent"))
    p = QtGui.QPainter(pix)
    p.setRenderHint(qenum(QtGui.QPainter, "RenderHint", "Antialiasing"))
    font = QtGui.QFont()
    font.setBold(True)
    font.setPixelSize(30 if len(text) <= 3 else 24)
    p.setFont(font)
    p.setPen(color)
    p.drawText(QtCore.QRectF(0, 0, 64, 64), qenum(Qt, "AlignmentFlag", "AlignCenter"), text)
    p.end()
    return QtGui.QIcon(pix)


# logo: a spectrum (white) on a dark blue rounded square, one line fitted (magenta)
LOGO_BG = ("#14324f", "#2a6f97")
LOGO_FIT = "#DC267F"


def logo_spectrum(n=200):
    """Points (0-1 units, y up) of the trace of the logo."""
    x = np.linspace(0.12, 0.88, n)
    y = 0.30 + 0.03 * np.sin(x * 9.0)
    for c, h, w in ((0.30, 0.22, 0.012), (0.47, 0.50, 0.010), (0.58, 0.16, 0.010),
                    (0.72, 0.36, 0.011)):
        y = y + h * np.exp(-((x - c) / w) ** 2 / 2)
    return x, y


def logo_fit(n=80):
    """The fitted profile of the logo (under the strongest line, a bit wider)."""
    xf = np.linspace(0.38, 0.56, n)
    return xf, 0.30 + 0.47 * np.exp(-((xf - 0.47) / 0.021) ** 2 / 2)


def make_app_icon(size=256):
    """The PlotSpectra logo as a QIcon (drawn: no image file needed)."""
    pix = QtGui.QPixmap(size, size)
    pix.fill(qenum(Qt, "GlobalColor", "transparent"))
    p = QtGui.QPainter(pix)
    p.setRenderHint(qenum(QtGui.QPainter, "RenderHint", "Antialiasing"))
    r = QtCore.QRectF(size * 0.04, size * 0.04, size * 0.92, size * 0.92)
    grad = QtGui.QLinearGradient(r.topLeft(), r.bottomRight())
    grad.setColorAt(0, QtGui.QColor(LOGO_BG[0]))
    grad.setColorAt(1, QtGui.QColor(LOGO_BG[1]))
    p.setPen(qenum(Qt, "PenStyle", "NoPen"))
    p.setBrush(QtGui.QBrush(grad))
    p.drawRoundedRect(r, size * 0.2, size * 0.2)
    pt = lambda x, y: QtCore.QPointF(size * x, size * (1 - y))        # noqa: E731
    # fitted Gaussian under the strongest line
    xf, yf = logo_fit()
    p.setPen(QtGui.QPen(QtGui.QColor(LOGO_FIT), size * 0.045,
                        qenum(Qt, "PenStyle", "SolidLine"), qenum(Qt, "PenCapStyle", "RoundCap"),
                        qenum(Qt, "PenJoinStyle", "RoundJoin")))
    p.drawPolyline(QtGui.QPolygonF([pt(a, b) for a, b in zip(xf, yf)]))
    x, y = logo_spectrum()
    p.setPen(QtGui.QPen(QtGui.QColor("white"), size * 0.028,
                        qenum(Qt, "PenStyle", "SolidLine"), qenum(Qt, "PenCapStyle", "RoundCap"),
                        qenum(Qt, "PenJoinStyle", "RoundJoin")))
    p.drawPolyline(QtGui.QPolygonF([pt(a, b) for a, b in zip(x, y)]))
    # axes
    p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 150), size * 0.018,
                        qenum(Qt, "PenStyle", "SolidLine"), qenum(Qt, "PenCapStyle", "RoundCap")))
    p.drawLine(pt(0.12, 0.18), pt(0.88, 0.18))
    p.drawLine(pt(0.12, 0.18), pt(0.12, 0.86))
    p.end()
    return QtGui.QIcon(pix)


DESKTOP_ID = "plotspectra"       # desktop entry / application id (dock icon on Linux)


def _logo_file(name):
    """A logo file next to the program, or where pip installed it (None if absent)."""
    import site
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (os.path.join(here, "logo"),
              os.path.join(sys.prefix, "share", "plotspectra", "logo"),
              os.path.join(site.USER_BASE or "", "share", "plotspectra", "logo")):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return None


def install_desktop_entry():
    """Linux: the desktop entry and the icons of PlotSpectra in the user's
    folders (~/.local/share), so that the dock and the applications menu show
    the logo (GNOME / Wayland take the icon from the desktop entry, not from
    the window). Written only when missing or different; errors are ignored."""
    if not sys.platform.startswith("linux"):
        return
    try:
        share = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
        icons = os.path.join(share, "icons", "hicolor")
        for sub, name, size in (("scalable", "plotspectra.svg", None),
                                ("256x256", "plotspectra_256.png", 256),
                                ("48x48", "plotspectra_48.png", 48)):
            ext = os.path.splitext(name)[1]
            dst = os.path.join(icons, sub, "apps", DESKTOP_ID + ext)
            src = _logo_file(name)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if src is not None:
                if not os.path.isfile(dst) or read_bytes(src) != read_bytes(dst):
                    shutil.copyfile(src, dst)
            elif size and not os.path.isfile(dst):        # drawn by the program
                make_app_icon(size).pixmap(size, size).save(dst)
        launcher = shutil.which("plotspectra")
        if launcher:
            cmd = f'"{launcher}"'
        else:
            cmd = f'"{sys.executable}" "{os.path.abspath(__file__)}"'
        text = ("[Desktop Entry]\n"
                "Type=Application\n"
                f"Name={APP_NAME}\n"
                "Comment=Plot, process, calibrate and fit spectra\n"
                f"Exec={cmd} %F\n"
                f"Icon={DESKTOP_ID}\n"
                "Terminal=false\n"
                "Categories=Science;Physics;\n"
                f"StartupWMClass={DESKTOP_ID}\n")
        apps = os.path.join(share, "applications")
        os.makedirs(apps, exist_ok=True)
        path = os.path.join(apps, DESKTOP_ID + ".desktop")
        old = None
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                old = fh.read()
        if old != text:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
    except Exception:  # noqa: BLE001  (an icon is not worth an error)
        pass


def color_swatch(color, kind):
    """Small icon in the file list showing the color and the file type."""
    pix = QtGui.QPixmap(18, 18)
    pix.fill(qenum(Qt, "GlobalColor", "transparent"))
    p = QtGui.QPainter(pix)
    p.setRenderHint(qenum(QtGui.QPainter, "RenderHint", "Antialiasing"))
    pen = QtGui.QPen(QtGui.QColor(color), 2)
    p.setPen(pen)
    if kind == "catalog":
        for x, h in ((3, 10), (7, 5), (10, 14), (14, 7)):
            p.drawLine(x, 16, x, 16 - h)
    elif kind == "peaks":             # full-height dashed lines, as on the plot
        pen.setStyle(qenum(Qt, "PenStyle", "DashLine"))
        pen.setWidth(1)
        p.setPen(pen)
        for x in (4, 9, 14):
            p.drawLine(x, 1, x, 17)
    else:
        xs = np.linspace(1, 17, 20)
        ys = 9 - 6 * np.sin((xs - 1) / 16 * 3 * np.pi) * np.exp(-((xs - 9) / 6) ** 2)
        p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in zip(xs, ys)]))
    p.end()
    return QtGui.QIcon(pix)


#############################################################################
""" DIALOGS """


def ok_cancel_buttons(dialog):
    sb = QtWidgets.QDialogButtonBox.StandardButton if hasattr(
        QtWidgets.QDialogButtonBox, "StandardButton") else QtWidgets.QDialogButtonBox
    box = QtWidgets.QDialogButtonBox(sb.Ok | sb.Cancel)
    box.accepted.connect(dialog.accept)
    box.rejected.connect(dialog.reject)
    return box


def dialog_accepted(dialog):
    return dialog.exec() == qenum(QtWidgets.QDialog, "DialogCode", "Accepted")


class LoadOptionsDialog(QtWidgets.QDialog):
    """Choose, for each selected file, its type (spectrum/catalog) and unit."""

    def __init__(self, paths, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Load files")
        self.paths = paths
        layout = QtWidgets.QVBoxLayout(self)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Type for all files:"))
        self.all_kind = QtWidgets.QComboBox()
        fill_kind_combo(self.all_kind, first="(per file)")
        self.all_kind.setToolTip("Give all the files this type (e.g. DFG), with its default unit")
        self.all_kind.currentIndexChanged.connect(self._set_all_kinds)
        top.addWidget(self.all_kind)
        top.addSpacing(16)
        top.addWidget(QtWidgets.QLabel("Frequency unit for all files:"))
        self.all_unit = QtWidgets.QComboBox()
        self.all_unit.addItems(["(per file)"] + UNITS)
        self.all_unit.currentTextChanged.connect(self._set_all_units)
        top.addWidget(self.all_unit)
        top.addStretch()
        layout.addLayout(top)

        self.table = QtWidgets.QTableWidget(len(paths), 3)
        self.table.setHorizontalHeaderLabels(["File", "Type", "Unit"])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, qenum(QtWidgets.QHeaderView, "ResizeMode", "Stretch"))
        header.setSectionResizeMode(1, qenum(QtWidgets.QHeaderView, "ResizeMode", "ResizeToContents"))
        header.setSectionResizeMode(2, qenum(QtWidgets.QHeaderView, "ResizeMode", "ResizeToContents"))
        self.table.verticalHeader().setVisible(False)

        self.kind_boxes, self.unit_boxes, self.guessed = [], [], []
        any_unknown = False
        for row, path in enumerate(paths):
            kind, known = guess_kind(path)
            self.guessed.append(kind)
            name = QtWidgets.QTableWidgetItem(os.path.basename(path))
            name.setToolTip(path)
            name.setFlags(name.flags() & ~qenum(Qt, "ItemFlag", "ItemIsEditable"))
            if not known:
                any_unknown = True
                name.setText("⚠ " + name.text())
                name.setToolTip(path + "\nUnknown extension: please check the type.")
            self.table.setItem(row, 0, name)

            kbox = QtWidgets.QComboBox()
            fill_kind_combo(kbox, extra=choice_kind(kind))
            kbox.setCurrentIndex(max(0, kbox.findData(choice_kind(kind))))
            kbox.setToolTip("FT-IR: transmission, transmittance or absorbance from the file "
                            "name; change it in the file settings (Files tab) or Files menu")
            self.table.setCellWidget(row, 1, kbox)
            self.kind_boxes.append(kbox)

            ubox = QtWidgets.QComboBox()
            ubox.addItems(UNITS)
            ubox.setCurrentText(default_unit(path, kind))
            self.table.setCellWidget(row, 2, ubox)
            self.unit_boxes.append(ubox)
            kbox.currentIndexChanged.connect(
                lambda i, p=path, u=ubox, b=kbox: self._kind_changed(p, b.itemData(i), u))
        layout.addWidget(self.table)

        note = ("The type is detected from the active modes (Files \u203a Modes), the "
                "extension and the content. Change the type to force another one.")
        if any_unknown:
            note += "\n⚠ marks files with an unknown extension (loaded as spectrum by default)."
        lbl = QtWidgets.QLabel(note)
        lbl.setWordWrap(True)
        layout.addWidget(lbl)
        layout.addWidget(ok_cancel_buttons(self))
        self.resize(720, min(170 + 34 * len(paths), 600))

    def _kind_changed(self, path, kind, unit_box):
        if self.all_unit.currentText() not in UNITS:
            unit_box.setCurrentText(default_unit(path, kind))

    def _set_all_kinds(self, index):
        key = self.all_kind.itemData(index)
        if key is not None:     # (the unit of each file follows its type)
            for box in self.kind_boxes:
                j = box.findData(key)
                if j >= 0:
                    box.setCurrentIndex(j)

    def _set_all_units(self, unit):
        if unit in UNITS:
            for box in self.unit_boxes:
                box.setCurrentText(unit)

    def results(self):
        out = []
        for path, k, u, g in zip(self.paths, self.kind_boxes, self.unit_boxes, self.guessed):
            kind = k.currentData() or "spectrum"
            if kind == "ftir":           # the detected FT-IR type (e.g. written in the file)
                kind = g if g in FTIR_KINDS else ftir_kind(path)
            out.append((path, kind, u.currentText()))
        return out


class ModeEditDialog(QtWidgets.QDialog):
    """A mode defined by the user: how its files are recognised, the default X
    and Y columns and the units of the columns."""

    def __init__(self, definition=None, columns=None, parent=None, title="File mode"):
        super().__init__(parent)
        self.setWindowTitle(title)
        base = dict(definition or {})
        given_name = base.get("name") or ""
        base["key"], base["name"] = base.get("key") or "_", given_name or "_"
        d = MODES._clean(base) or MODES._clean({"key": "_", "name": "_"})
        form = QtWidgets.QFormLayout(self)
        self.name = QtWidgets.QLineEdit(given_name)
        self.name.setPlaceholderText("e.g. TOPO")
        form.addRow("Name:", self.name)
        self.description = QtWidgets.QLineEdit(d.get("description", ""))
        form.addRow("Description:", self.description)
        lab = QtWidgets.QLabel("<b>Recognised by</b> (every criterion given must hold)")
        form.addRow(lab)
        self.first = QtWidgets.QLineEdit(d.get("detect", {}).get("first_lines", ""))
        self.first.setPlaceholderText("text of the first lines, e.g. # TOPO scan")
        self.first.setToolTip(f"Searched in the first {MODES.DETECT_LINES} lines of the file "
                              "(case ignored)")
        form.addRow("Text in the first lines:", self.first)
        self.regex = QtWidgets.QCheckBox("regular expression")
        self.regex.setChecked(bool(d.get("detect", {}).get("regex")))
        form.addRow("", self.regex)
        self.ext = QtWidgets.QLineEdit(", ".join(d.get("detect", {}).get("extensions", [])))
        self.ext.setPlaceholderText("e.g. .csv (empty: any)")
        form.addRow("Extensions:", self.ext)
        self.cols = QtWidgets.QLineEdit(", ".join(d.get("detect", {}).get("columns", [])))
        self.cols.setPlaceholderText("column names that must be present, e.g. wn_mean")
        form.addRow("Columns:", self.cols)
        lab = QtWidgets.QLabel("<b>Plotted by default</b>")
        form.addRow(lab)
        names = list(columns or [])

        def col_box(value):
            b = QtWidgets.QComboBox()
            b.setEditable(True)
            b.addItems(names)
            b.setCurrentText(value)
            return b
        self.xcol = col_box(d.get("x", {}).get("column", ""))
        self.xunit = QtWidgets.QComboBox()
        self.xunit.addItem("(not a frequency: raw values)", "")
        for u in UNITS:
            self.xunit.addItem(u, u)
        self.xunit.setCurrentIndex(max(0, self.xunit.findData(d.get("x", {}).get("unit", ""))))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.xcol, 1)
        row.addWidget(self.xunit)
        form.addRow("X column, unit:", row)
        self.ycol = col_box(d.get("y", {}).get("column", ""))
        self.yunit = QtWidgets.QComboBox()
        self.yunit.setEditable(True)
        self.yunit.addItems([""] + [u for u in Y_UNITS if u != ARB])
        self.yunit.setCurrentText(d.get("y", {}).get("unit", ""))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.ycol, 1)
        row.addWidget(self.yunit)
        form.addRow("Y column, unit:", row)
        self.rules = QtWidgets.QPlainTextEdit("\n".join(f"{p} = {u}" for p, u in d.get("units", [])))
        self.rules.setPlaceholderText("one rule per line: column name pattern = unit\n"
                                      "e.g. ^fine_in_\\d+_mean$ = V")
        self.rules.setToolTip("Units of the columns without a unit in their header (regular "
                              "expressions on the column names). A frequency or wavelength "
                              "unit (cm-1, MHz, nm...) makes the column usable as X in that unit.")
        self.rules.setMaximumHeight(90)
        form.addRow("Column units:", self.rules)
        self.error = QtWidgets.QLabel()
        self.error.setStyleSheet("color: #c0392b;")
        self.error.setWordWrap(True)
        form.addRow(self.error)
        buttons = ok_cancel_buttons(self)
        form.addRow(buttons)
        self._key = (definition or {}).get("key")
        self.result_definition = None
        self.resize(560, 0)

    def accept(self):
        rules = []
        for ln in self.rules.toPlainText().splitlines():
            if not ln.strip():
                continue
            pat, sep, unit = ln.rpartition("=")
            if not sep or not pat.strip() or not unit.strip():
                self.error.setText(f"Column units: write \u201cpattern = unit\u201d ({ln!r}).")
                return
            rules.append([pat.strip(), unit.strip()])
        d = {"key": self._key or "_", "name": self.name.text().strip(),
             "description": self.description.text().strip(),
             "detect": {"first_lines": self.first.text().strip(),
                        "regex": self.regex.isChecked(),
                        "extensions": [e for e in re.split(r"[,;\s]+", self.ext.text()) if e],
                        "columns": [c for c in re.split(r"[,;]+", self.cols.text())
                                    if c.strip()]},
             "x": {"column": self.xcol.currentText().strip(),
                   "unit": self.xunit.currentData() or ""},
             "y": {"column": self.ycol.currentText().strip(),
                   "unit": self.yunit.currentText().strip()},
             "units": rules}
        try:
            self.result_definition = MODES.validate(d)
        except ValueError as e:
            self.error.setText(str(e))
            return
        super().accept()


class ModesDialog(QtWidgets.QDialog):
    """Files > File modes: switch the modes of the library on or off, define
    your own (also from the file selected), edit or delete them. Saved in
    modes.json (config folder of PlotSpectra)."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("File modes")
        self.cfg = copy.deepcopy(MODE_CFG)
        lay = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "The kinds of files offered when loading and recognised automatically. "
            "Spectrum (any table: X and Y columns chosen), catalogs and simulated traces "
            "are always there. Tick the modes you use; add your own.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Mode", "Origin", "Description"])
        self.tree.setRootIsDecorated(False)
        self.tree.itemSelectionChanged.connect(self._selection)
        self.tree.itemDoubleClicked.connect(lambda _i, _c: self.edit())
        lay.addWidget(self.tree, 1)
        row = QtWidgets.QHBoxLayout()
        self.b_new = QtWidgets.QPushButton("New mode\u2026")
        self.b_new.clicked.connect(self.new)
        self.b_from = QtWidgets.QPushButton("From the selected file\u2026")
        self.b_from.setToolTip("A mode made from the file selected in the Files list: its "
                               "first line, its columns and the X / Y columns and units "
                               "chosen for it")
        self.b_from.clicked.connect(self.from_file)
        self.b_edit = QtWidgets.QPushButton("Edit\u2026")
        self.b_edit.clicked.connect(self.edit)
        self.b_del = QtWidgets.QPushButton("Delete")
        self.b_del.clicked.connect(self.delete)
        for b in (self.b_new, self.b_from, self.b_edit, self.b_del):
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        path = QtWidgets.QLabel(f"Saved in {MODES.config_path()}")
        path.setTextInteractionFlags(qenum(Qt, "TextInteractionFlag", "TextSelectableByMouse"))
        path.setEnabled(False)
        path.setWordWrap(True)
        lay.addWidget(path)
        lay.addWidget(ok_cancel_buttons(self))
        self.resize(760, 420)
        self._fill()

    def _fill(self, select=None):
        self.tree.clear()
        checked = qenum(Qt, "CheckState", "Checked")
        unchecked = qenum(Qt, "CheckState", "Unchecked")
        it = QtWidgets.QTreeWidgetItem(["Spectrum", "always", "Any table: all its columns, "
                                        "X and Y chosen in the file settings"])
        it.setFlags(it.flags() & ~qenum(Qt, "ItemFlag", "ItemIsUserCheckable"))
        it.setCheckState(0, checked)
        it.setDisabled(True)
        self.tree.addTopLevelItem(it)
        for key, name, origin, desc in MODES.all_modes(self.cfg):
            it = QtWidgets.QTreeWidgetItem([name, origin, desc])
            it.setFlags(it.flags() | qenum(Qt, "ItemFlag", "ItemIsUserCheckable"))
            it.setCheckState(0, checked if key in self.cfg["active"] else unchecked)
            it.setData(0, qenum(Qt, "ItemDataRole", "UserRole"), key)
            it.setToolTip(2, desc)
            self.tree.addTopLevelItem(it)
            if key == select:
                self.tree.setCurrentItem(it)
        for c in range(2):
            self.tree.resizeColumnToContents(c)
        self._selection()

    def _active_from_tree(self):
        role = qenum(Qt, "ItemDataRole", "UserRole")
        checked = qenum(Qt, "CheckState", "Checked")
        active = list(MODES.ALWAYS)
        for i in range(self.tree.topLevelItemCount()):
            it = self.tree.topLevelItem(i)
            key = it.data(0, role)
            if key and it.checkState(0) == checked:
                active.append(key)
        self.cfg["active"] = active

    def _current_custom(self):
        it = self.tree.currentItem()
        key = it.data(0, qenum(Qt, "ItemDataRole", "UserRole")) if it else None
        return next((d for d in self.cfg["custom"] if d["key"] == key), None)

    def _selection(self):
        mine = self._current_custom() is not None
        self.b_edit.setEnabled(mine)
        self.b_del.setEnabled(mine)
        f = self.main.current_file()
        self.b_from.setEnabled(f is not None and f.kind not in NOT_TRACES)

    def _add(self, d):
        self._active_from_tree()
        d["key"] = MODES.make_key(d["name"], {x["key"] for x in self.cfg["custom"]}
                                  | set(MODES.definitions({})))
        self.cfg["custom"].append(d)
        self.cfg["active"].append(d["key"])          # a new mode is used at once
        self._fill(select=d["key"])

    def new(self):
        dlg = ModeEditDialog(None, parent=self, title="New file mode")
        if dialog_accepted(dlg):
            self._add(dlg.result_definition)

    def from_file(self):
        f = self.main.current_file()
        if f is None:
            return
        lines, names = first_lines_and_columns(f.path)
        keys = [c[0] for c in f.columns] or names
        first = next((ln.strip() for ln in lines if ln.strip()), "")
        first = re.sub(r"\s*\d{4}-\d\d-\d\d.*$", "", first)      # (date, time of the scan)
        if split_numbers(first):
            first = ""
        xcol, ycol = (f.xcol, f.ycol) if f.columns else ("", "")
        rules = []
        for key in keys:
            unit = f.column(key)[2] if f.columns else None
            if key == xcol and not f.xraw and not unit:
                rules.append([f"^{re.escape(key)}$", f.unit])
        yq = f.quantity()[1]
        d = {"key": "_", "name": "",
             "description": f"Made from {os.path.basename(f.path)}",
             "detect": {"first_lines": first, "regex": False,
                        "extensions": [] if first else [os.path.splitext(f.path)[1].lower()],
                        "columns": [c for c in (xcol, ycol) if c]},
             "x": {"column": xcol, "unit": "" if f.xraw else f.unit},
             "y": {"column": ycol, "unit": yq if yq and yq != ARB else ""},
             "units": rules}
        dlg = ModeEditDialog(d, columns=keys, parent=self, title="New file mode from a file")
        if dialog_accepted(dlg):
            self._add(dlg.result_definition)

    def edit(self):
        d = self._current_custom()
        if d is None:
            return
        cols = []
        f = self.main.current_file()
        if f is not None and f.columns:
            cols = [c[0] for c in f.columns]
        dlg = ModeEditDialog(d, columns=cols, parent=self, title=f"Edit {d['name']}")
        if dialog_accepted(dlg):
            self._active_from_tree()
            new = dlg.result_definition
            new["key"] = d["key"]
            self.cfg["custom"] = [new if x["key"] == d["key"] else x for x in self.cfg["custom"]]
            self._fill(select=d["key"])

    def delete(self):
        d = self._current_custom()
        if d is None:
            return
        if QtWidgets.QMessageBox.question(
                self, "File modes", f"Delete the mode \u201c{d['name']}\u201d?\nFiles already "
                "loaded with it keep their columns until they are loaded again.") != \
                qenum(QtWidgets.QMessageBox, "StandardButton", "Yes"):
            return
        self._active_from_tree()
        self.cfg["custom"] = [x for x in self.cfg["custom"] if x["key"] != d["key"]]
        self.cfg["active"] = [k for k in self.cfg["active"] if k != d["key"]]
        self._fill()

    def accept(self):
        self._active_from_tree()
        try:
            MODES.save(self.cfg)
        except OSError as e:
            QtWidgets.QMessageBox.critical(self, "File modes", f"Cannot save the modes:\n{e}")
            return
        super().accept()


class IntensitiesDialog(QtWidgets.QDialog):
    """Choose which lock-in intensities of an AM/FM file are plotted, and the angles for R."""

    # emitted on every change so the plot can be updated while the dialog is open
    changed = QtCore.Signal() if hasattr(QtCore, "Signal") else QtCore.pyqtSignal()

    def __init__(self, f, n_amfm, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select intensities")
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel(f"<b>{f.label}</b>"))

        self.checks = {}
        self.angle_spins = []
        estimated = f.estimated_angles()
        pairs = [int(c[1]) for c in f.available_channels() if c[0] == "X"]
        for i in pairs:
            g = QtWidgets.QGroupBox("First demodulation" if i == 1 else "Second demodulation")
            gl = QtWidgets.QGridLayout(g)
            for col, c in enumerate((f"X{i}", f"Y{i}", f"R{i}", f"|R{i}|")):
                cb = QtWidgets.QCheckBox(c)
                cb.setChecked(c in f.channels_shown)
                cb.toggled.connect(self.changed)
                # left-aligned, natural size: the whole visible checkbox is clickable
                gl.addWidget(cb, 0, col, qenum(Qt, "AlignmentFlag", "AlignLeft"))
                self.checks[c] = cb
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(-180, 180)
            spin.setDecimals(2)
            spin.setSuffix(" \u00b0")
            spin.setValue(f.angles[i - 1])
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self.changed)
            est = QtWidgets.QPushButton("Estimate")
            est.setToolTip(f"Reset to the angle estimated from the data ({estimated[i - 1]:.2f}\u00b0)")
            est.clicked.connect(lambda _=False, s=spin, v=estimated[i - 1]: s.setValue(v))
            gl.addWidget(QtWidgets.QLabel(f"Angle \u03b1 for R{i}:"), 1, 0)
            gl.addWidget(spin, 1, 1, 1, 2)
            gl.addWidget(est, 1, 3)
            hp = f.header_phases[i - 1]
            info = QtWidgets.QLabel(
                f"Estimated from the data: {estimated[i - 1]:.2f}\u00b0.  "
                + (f"Lock-in phase in header (already applied): {hp:g}\u00b0" if hp is not None
                   else "No lock-in phase in header."))
            info.setWordWrap(True)
            info.setEnabled(False)
            gl.addWidget(info, 2, 0, 1, 4)
            self.angle_spins.append((i, spin))
            lay.addWidget(g)

        lbl = QtWidgets.QLabel(
            "R = X\u00b7cos \u03b1 + Y\u00b7sin \u03b1, with \u03b1 the residual phase error "
            "(R = X when \u03b1 = 0).\n|R| = \u221a(X\u00b2 + Y\u00b2), always positive.")
        lbl.setEnabled(False)
        lay.addWidget(lbl)
        self.apply_all = QtWidgets.QCheckBox("Apply this intensity selection to all AM/FM files")
        self.apply_all.setVisible(n_amfm > 1)
        self.apply_all.toggled.connect(self.changed)
        lay.addWidget(self.apply_all)
        lay.addWidget(ok_cancel_buttons(self))

    def channels(self):
        return [c for c in AMFM_CHANNELS if c in self.checks and self.checks[c].isChecked()]

    def angles(self, old):
        new = list(old)
        for i, s in self.angle_spins:
            new[i - 1] = s.value()
        return new


class ConvertDialog(QtWidgets.QDialog):
    """Convert the frequencies of a file to another unit and save a new file."""

    def __init__(self, f, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Convert file units")
        self.f = f
        form = QtWidgets.QFormLayout(self)
        form.addRow("File:", QtWidgets.QLabel(f"<b>{f.label}</b>"))
        what = f"column {f.xcol}" if f.columns else "frequencies"
        form.addRow("Convert:", QtWidgets.QLabel(f"{what}, now in {f.unit}"))
        self.target = QtWidgets.QComboBox()
        self.target.addItems([u for u in UNITS if u != f.unit])
        self.target.currentTextChanged.connect(self._default_path)
        form.addRow("Into:", self.target)
        row = QtWidgets.QHBoxLayout()
        self.path = QtWidgets.QLineEdit()
        browse = QtWidgets.QPushButton("Browse\u2026")
        browse.clicked.connect(self._browse)
        row.addWidget(self.path, 1)
        row.addWidget(browse)
        form.addRow("Save as:", row)
        self.load_new = QtWidgets.QCheckBox("Load the converted file")
        form.addRow(self.load_new)
        note = QtWidgets.QLabel("Wavelengths (\u00b5m, nm): \u03bb = c / \u03bd. "
                                "The original file is not modified.")
        note.setEnabled(False)
        form.addRow(note)
        form.addRow(ok_cancel_buttons(self))
        self._default_path(self.target.currentText())
        self.resize(560, self.sizeHint().height())

    def _default_path(self, unit):
        base, ext = os.path.splitext(os.path.basename(self.f.path))
        self.path.setText(os.path.join(processed_dir(self.f.path),
                                       f"{base}_{UNIT_FILE_TAG.get(unit, unit)}{ext or '.txt'}"))

    def _browse(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save converted file",
                                                        self.path.text())
        if path:
            self.path.setText(path)


PROCESSED_DIR = "Processed"


def processed_dir(path):
    """Folder for files derived from `path`: a "Processed" subfolder next to the
    original data (files already in such a folder stay there, no nesting)."""
    d = os.path.dirname(os.path.abspath(path))
    return d if os.path.basename(d) == PROCESSED_DIR else os.path.join(d, PROCESSED_DIR)


def read_bytes(path):
    """Content of a file, or None if it does not exist (for undo / redo)."""
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except OSError:
        return None


ORIGIN_ROLE = int(qenum(Qt, "ItemDataRole", "UserRole")) + 1   # item has an original file


class OriginDelegate(QtWidgets.QStyledItemDelegate):
    """Draws a small icon on the right of the files produced by PlotSpectra
    (click: Show / Restore original)."""

    ICON = 18

    def __init__(self, parent, icon):
        super().__init__(parent)
        self.icon = icon

    @staticmethod
    def visible_right(option):
        """Right edge of the row inside the visible part of the list."""
        w = option.widget
        right = option.rect.right()
        if w is not None and hasattr(w, "viewport"):
            right = min(right, w.viewport().width() - 1)
        return right

    def paint(self, painter, option, index):
        right = self.visible_right(option)
        opt = QtWidgets.QStyleOptionViewItem(option)
        opt.rect = QtCore.QRect(option.rect.left(), option.rect.top(),
                                right - option.rect.left() + 1, option.rect.height())
        if not index.data(ORIGIN_ROLE):
            super().paint(painter, opt, index)     # long names elided in the visible width
            return
        widget = option.widget
        style = widget.style() if widget is not None else QtWidgets.QApplication.style()
        style.drawPrimitive(qenum(QtWidgets.QStyle, "PrimitiveElement", "PE_PanelItemViewItem"),
                            opt, painter, widget)
        n = self.ICON
        opt.rect = opt.rect.adjusted(0, 0, -(n + 6), 0)
        super().paint(painter, opt, index)
        self.icon.paint(painter, QtCore.QRect(right - n - 2,
                                              option.rect.top() + (option.rect.height() - n) // 2,
                                              n, n))


def derived_result(f, x, ch, description, suffix):
    """Result of an operation on one file: original data -> new file
    <name>_<suffix> in Processed; a file already produced by PlotSpectra is
    edited in place and its history extended."""
    base, history = M.header_lines(f.path)
    lines = description if isinstance(description, list) else [description]
    lines = [f"{M.HISTORY} {ln}" for ln in lines]
    lines[0] += f" ({M.stamp()})"
    if history:
        return (f, x, ch, base + history + lines, f.path)
    stem, ext = os.path.splitext(os.path.basename(f.path))
    lines[0] += f" on {os.path.basename(f.path)}"
    return (f, x, ch, base + lines,
            os.path.join(processed_dir(f.path), f"{stem}_{suffix}{ext or '.txt'}"))


def trace_of(f):
    """Raw data of a loaded file for the manipulations (MHz, all its channels;
    scale factor, offset and normalization are display settings and not used)."""
    ch = dict(f.channels) if f.kind == "amfm" else {"I": f.intensity}
    return M.Trace(f.label, f.freq_mhz, ch, path=f.path)


def preview_channel(f):
    if f.kind != "amfm":
        return "I"
    return next((c for c in f.channels_shown if c in f.channels), "X1")


PREVIEW_BINS = 10000     # previews of long spectra: min and max of this many intervals


def thin(x, y, bins=PREVIEW_BINS):
    """Points for drawing a long curve in a small preview: the minimum and the
    maximum of each of `bins` consecutive intervals (same look at that size,
    lines and noise band included; much faster than millions of points)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size <= 2 * bins:
        return x, y
    edges = np.linspace(0, x.size, bins + 1).astype(np.int64)[:-1]
    ymin = np.fmin.reduceat(y, edges)        # NaN ignored unless a whole interval is NaN
    ymax = np.fmax.reduceat(y, edges)
    xs = np.add.reduceat(x, edges) / np.diff(np.append(edges, x.size))
    return np.repeat(xs, 2), np.column_stack([ymin, ymax]).ravel()


class ManipulateDialog(QtWidgets.QDialog):
    """Base of the Manipulate dialogs: files on the left, live preview on the right.
    Subclasses add their controls, then call _finish(), and implement compute()
    which returns [(template file, x (MHz), channels, header lines, output path)]."""

    prefix = ""
    single_output = True      # one result file, or one per selected file
    extra_columns = []

    def __init__(self, main, title):
        super().__init__(main)
        self.main = main
        self.setWindowTitle(title)
        self.candidates = [f for f in main.files if f.kind not in ("catalog", "peaks")
                           and f.freq.size]
        self.results = []
        self.info = ""
        self._auto_path = True
        outer = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        outer.addLayout(left, 0)

        self.table = QtWidgets.QTableWidget(len(self.candidates), 1 + len(self.extra_columns))
        self.table.setHorizontalHeaderLabels(["File"] + self.extra_columns)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, qenum(QtWidgets.QHeaderView, "ResizeMode", "Stretch"))
        for c in range(1, 1 + len(self.extra_columns)):
            header.setSectionResizeMode(c, qenum(QtWidgets.QHeaderView, "ResizeMode",
                                                 "ResizeToContents"))
        checked = qenum(Qt, "CheckState", "Checked")
        unchecked = qenum(Qt, "CheckState", "Unchecked")
        for row, f in enumerate(self.candidates):
            item = QtWidgets.QTableWidgetItem(color_swatch(f.color, f.kind), f.label)
            item.setFlags((item.flags() | qenum(Qt, "ItemFlag", "ItemIsUserCheckable"))
                          & ~qenum(Qt, "ItemFlag", "ItemIsEditable"))
            item.setCheckState(checked if f.visible else unchecked)   # default: displayed files
            item.setToolTip(f.path)
            self.table.setItem(row, 0, item)
        self.table.setMinimumWidth(420)
        self.table.setTextElideMode(qenum(Qt, "TextElideMode", "ElideMiddle"))   # keep [scan number]
        left.addWidget(self.table, 1)
        self.controls = QtWidgets.QFormLayout()
        left.addLayout(self.controls)
        self._left = left

        right = QtWidgets.QVBoxLayout()
        right.addWidget(QtWidgets.QLabel("Preview (black: result)"))
        self.figure = Figure(figsize=(6, 4.2))
        self.figure.set_layout_engine("constrained")
        self.canvas = FigureCanvas(self.figure)
        right.addWidget(self.canvas, 1)
        outer.addLayout(right, 1)
        self.resize(1150, 620)

    def _finish(self):
        left = self._left
        if self.single_output:
            row = QtWidgets.QHBoxLayout()
            self.path = QtWidgets.QLineEdit()
            self.path.textEdited.connect(lambda _t: setattr(self, "_auto_path", False))
            browse = QtWidgets.QPushButton("Browse\u2026")
            browse.clicked.connect(self._browse)
            row.addWidget(QtWidgets.QLabel("Save as:"))
            row.addWidget(self.path, 1)
            row.addWidget(browse)
            left.addLayout(row)
        else:
            note = QtWidgets.QLabel(getattr(self, "result_note", None) or
                                    f"Original files: the result is saved in the "
                                    f"{PROCESSED_DIR} subfolder as <file name>_{self.prefix}. Files already produced by "
                                    f"PlotSpectra are edited in place (Undo restores them).")
            note.setWordWrap(True)
            note.setEnabled(False)
            left.addWidget(note)
        self.load_check = QtWidgets.QCheckBox("Load the result and hide the original files")
        self.load_check.setChecked(True)
        left.addWidget(self.load_check)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        left.addWidget(self.status)
        buttons = ok_cancel_buttons(self)
        self.ok_button = buttons.button(
            qenum(QtWidgets.QDialogButtonBox, "StandardButton", "Ok"))
        left.addWidget(buttons)
        self.table.itemChanged.connect(lambda _item: self.update_preview())
        self.update_preview()

    def _browse(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save result", self.path.text())
        if path:
            self.path.setText(path)
            self._auto_path = False

    def selected(self):
        checked = qenum(Qt, "CheckState", "Checked")
        return [f for row, f in enumerate(self.candidates)
                if self.table.item(row, 0).checkState() == checked]

    def selected_rows(self):
        checked = qenum(Qt, "CheckState", "Checked")
        return [row for row in range(len(self.candidates))
                if self.table.item(row, 0).checkState() == checked]

    def range_mhz(self):
        return range_to_mhz(self.fmin.value(), self.fmax.value(), self.main.display_unit)

    def add_range_controls(self):
        """Min / max frequency, default: the current view of the main plot."""
        unit = self.main.display_unit
        self.fmin, self.fmax = make_freq_spin(unit), make_freq_spin(unit)
        lo, hi = self.main.current_xlim()
        self.fmin.setValue(lo)
        self.fmax.setValue(hi)
        for s in (self.fmin, self.fmax):
            s.valueChanged.connect(lambda _v: self.update_preview())
        self.controls.addRow(f"Minimum ({unit}):", self.fmin)
        self.controls.addRow(f"Maximum ({unit}):", self.fmax)

    def compute(self):
        raise NotImplementedError

    def file_result(self, f, x, ch, description):
        return derived_result(f, x, ch, description, self.prefix)

    def default_file(self, lo, hi):
        """Tick by default the only spectrum displayed between lo and hi (MHz),
        otherwise the file selected in the main list (even if several are plotted)."""
        shown = [f for f in self.candidates
                 if f.visible and np.any((f.freq_mhz >= lo) & (f.freq_mhz <= hi))]
        cur = self.main.current_file()
        target = shown[0] if len(shown) == 1 else cur if cur in self.candidates else None
        checked = qenum(Qt, "CheckState", "Checked")
        unchecked = qenum(Qt, "CheckState", "Unchecked")
        for row, f in enumerate(self.candidates):
            self.table.item(row, 0).setCheckState(checked if f is target else unchecked)

    def check_kinds(self, files):
        if len({f.kind == "amfm" for f in files}) > 1:
            raise ValueError("AM/FM scans cannot be combined with other file types.")

    def update_preview(self):
        self.info = ""
        self.warning = False
        try:
            self.results = self.compute()
            self.status.setStyleSheet("color: #b9770e;" if self.warning
                                      else "color: palette(window-text);")
            self.status.setText(self.info)
        except ValueError as e:
            self.results = []
            self.status.setStyleSheet("color: #c0392b;")
            self.status.setText(str(e))
        self.ok_button.setEnabled(bool(self.results))
        if self.single_output and self.results and self._auto_path:
            self.path.setText(self.results[0][4])
        self.draw_preview()

    def draw_preview(self):
        fig = self.figure
        fig.clear()
        ax = fig.add_subplot()
        unit = self.main.display_unit
        for f in self.selected():
            t = trace_of(f)
            c = preview_channel(f)
            if c in t.ch:
                ax.plot(*thin(from_mhz(t.x, unit), t.ch[c]), color=f.color, linewidth=0.8,
                        alpha=0.7, label=f.label)
        for f, x, ch, _h, _p in self.results:
            c = preview_channel(f)
            c = c if c in ch else next(iter(ch))
            if c in ch:
                ax.plot(*thin(from_mhz(x, unit), ch[c]), color="black", linewidth=1.3,
                        label="result" if len(self.results) == 1 else None)
        self.draw_extra(ax)
        ax.set_xlabel(UNIT_AXIS_LABEL[unit], fontsize=9)
        ax.tick_params(labelsize=8)
        ax.ticklabel_format(axis="x", useOffset=False, style="plain")
        ax.xaxis.set_major_locator(FittingLocator(8))
        if ax.get_lines() and len(ax.get_lines()) <= 8:
            ax.legend(fontsize=7, loc="best")
        self.canvas.draw_idle()

    def draw_extra(self, ax):
        pass

    def output_path(self, files, x):
        """Default name: <common part of the names>_<range>[scan numbers]_<action>."""
        f = files[0]
        lo, hi = range_from_mhz(x[0], x[-1], f.unit)
        ext = os.path.splitext(f.path)[1] or ".txt"
        return os.path.join(processed_dir(f.path),
                            M.result_name(self.prefix, lo, hi, [g.path for g in files], ext))


class AverageDialog(ManipulateDialog):
    prefix = "average"
    extra_columns = ["Step (MHz)", "Weight"]

    def __init__(self, main):
        super().__init__(main, "Average")
        self.weights = []
        for row, f in enumerate(self.candidates):
            step = QtWidgets.QTableWidgetItem(f"{trace_of(f).step:.6g}")
            step.setFlags(step.flags() & ~qenum(Qt, "ItemFlag", "ItemIsEditable"))
            self.table.setItem(row, 1, step)
            w = QtWidgets.QDoubleSpinBox()
            w.setRange(0, 1e9)
            w.setDecimals(3)
            w.setValue(f.time_per_step if f.time_per_step else 1.0)
            if f.time_per_step:
                w.setToolTip("Time per Freq step (ms) from the header")
            w.valueChanged.connect(lambda _v: self.update_preview())
            self.table.setCellWidget(row, 2, w)
            self.weights.append(w)
        self.weighted = QtWidgets.QCheckBox(
            "Weighted average (weights in the table; AM/FM: Time per Freq step)")
        self.weighted.toggled.connect(self._weighted_toggled)
        self.controls.addRow(self.weighted)
        self.grid_label = QtWidgets.QLabel()
        self.grid_label.setWordWrap(True)
        self.grid_label.setStyleSheet("color: #b9770e;")
        self.interp = QtWidgets.QCheckBox(
            "Interpolate onto the frequency grid of the file with the most points")
        self.interp.setChecked(True)
        self.interp.toggled.connect(lambda _v: self.update_preview())
        self.controls.addRow(self.grid_label)
        self.controls.addRow(self.interp)
        self.weighted.setChecked(True)   # weighted by default (AM/FM: Time per Freq step)
        self._weighted_toggled(True)
        self._finish()

    def _weighted_toggled(self, on):
        for w in self.weights:
            w.setEnabled(on)
        if hasattr(self, "ok_button"):
            self.update_preview()

    def compute(self):
        files, rows = self.selected(), self.selected_rows()
        if len(files) < 2:
            self.grid_label.hide()
            self.interp.hide()
            raise ValueError("Select at least two files to average.")
        self.check_kinds(files)
        traces = [trace_of(f) for f in files]
        bad = M.grid_problems(traces)
        self.grid_label.setVisible(bool(bad))
        self.interp.setVisible(bool(bad))
        if bad:
            ref = files[M.finest(traces)]
            self.grid_label.setText(
                f"Not the same frequency spacing (or grid) as {ref.label} (most points): "
                + ", ".join(files[i].label for i in bad))
            if not self.interp.isChecked():
                raise ValueError("The files do not have the same frequency spacing. "
                                 "Tick \u201cInterpolate\u201d to average them anyway.")
        weighted = self.weighted.isChecked()
        weights = [self.weights[r].value() if weighted else 1.0 for r in rows]
        x, ch, interpolated = M.average(traces, weights, interpolate=self.interp.isChecked())

        base, _ = M.header_lines(files[0].path)
        times = [f.time_per_step for f in files]
        total = sum(times) if all(t is not None for t in times) else None
        if total is not None:   # the average integrates the time of all the scans
            base = [re.sub(r"(Time per Freq step \(ms\)\s*:\s*).*", rf"\g<1>{total:g}", ln)
                    for ln in base]
        H = M.HISTORY
        lines = [f"{H} Average of {len(files)} files, "
                 f"{'weighted' if weighted else 'not weighted'} ({M.stamp()})"]
        for f, t, w in zip(files, times, weights):
            lines.append(f"{H}   {os.path.basename(f.path)}"
                         + (f" | Time per Freq step (ms): {t:g}" if t is not None else "")
                         + (f" | weight: {w:g}" if weighted else ""))
        if total is not None:
            lines.append(f"{H}   result: Time per Freq step (ms): {total:g}")
        if interpolated:
            lines.append(f"{H}   interpolated onto the grid of {files[M.finest(traces)].label}: "
                         + ", ".join(interpolated))
        header = base + lines + M.history_block([f.path for f in files])
        self.info = f"{len(files)} files, {x.size} points."
        return [(files[0], x, ch, header, self.output_path(files, x))]


class ConcatenateDialog(ManipulateDialog):
    prefix = "concatenate"
    extra_columns = ["Range"]

    def __init__(self, main):
        super().__init__(main, "Concatenate")
        unit = main.display_unit
        for row, f in enumerate(self.candidates):
            t = trace_of(f)
            lo, hi = range_from_mhz(t.lo, t.hi, unit)
            item = QtWidgets.QTableWidgetItem(f"{lo:.6g} \u2013 {hi:.6g} {unit}")
            item.setFlags(item.flags() & ~qenum(Qt, "ItemFlag", "ItemIsEditable"))
            self.table.setItem(row, 1, item)
        self.mode = QtWidgets.QComboBox()
        for key, text in M.OVERLAP_MODES.items():
            self.mode.addItem(text, key)
        self.mode.currentIndexChanged.connect(lambda _i: self.update_preview())
        self.controls.addRow("Overlaps:", self.mode)
        self._finish()

    def compute(self):
        files = self.selected()
        if len(files) < 2:
            raise ValueError("Select at least two files to concatenate.")
        self.check_kinds(files)
        traces = [trace_of(f) for f in files]
        mode = self.mode.currentData()
        x, ch, notes = M.concatenate(traces, mode)
        files = [f for _, f in sorted(zip([t.lo for t in traces], files), key=lambda p: p[0])]
        base, _ = M.header_lines(files[0].path)
        H = M.HISTORY
        lines = [f"{H} Concatenation of {len(files)} portions, overlaps: "
                 f"{M.OVERLAP_MODES[mode]} ({M.stamp()})"]
        for f in files:
            t = trace_of(f)
            lines.append(f"{H}   {os.path.basename(f.path)} | {t.lo:.6f} - {t.hi:.6f} MHz")
        lines += [f"{H}   {n}" for n in notes]
        header = base + lines + M.history_block([f.path for f in files])
        self.info = "; ".join(notes)
        return [(files[0], x, ch, header, self.output_path(files, x))]


class FunctionCalDialog(ManipulateDialog):
    """Calibration of the X values only: add a constant, or X' = f(x)."""

    prefix = "cal"
    single_output = False

    def __init__(self, main):
        super().__init__(main, "Calibrate using a function")
        self.use_const = QtWidgets.QRadioButton("Add a constant:")
        self.const = QtWidgets.QLineEdit("0")
        self.use_func = QtWidgets.QRadioButton("Function of the frequency x:")
        self.func = QtWidgets.QLineEdit("x")
        self.func.setPlaceholderText("e.g. x*(1 - 2.3e-7) - 0.0001")
        self.use_const.setChecked(True)
        self.unit = QtWidgets.QComboBox()
        self.unit.addItems(UNITS)
        self.unit.setCurrentText(main.display_unit)
        self.unit.setToolTip("Unit of x and of the constant")
        for w in (self.use_const, self.use_func):
            w.toggled.connect(lambda _v: self.update_preview())
        for w in (self.const, self.func):
            w.textChanged.connect(lambda _t: self.update_preview())
        self.unit.currentIndexChanged.connect(lambda _i: self.update_preview())
        self.controls.addRow(self.use_const, self.const)
        self.controls.addRow(self.use_func, self.func)
        self.controls.addRow("Unit of x:", self.unit)
        note = QtWidgets.QLabel("Only the frequencies (X) change; the intensities are kept. "
                                "Numbers, x, + \u2212 \u00d7 / ^ and parentheses.")
        note.setWordWrap(True)
        note.setEnabled(False)
        self.controls.addRow(note)
        self.default_file(*range_to_mhz(*main.current_xlim(), main.display_unit))
        self._finish()

    def compute(self):
        files = self.selected()
        if not files:
            raise ValueError("Select at least one file.")
        unit = self.unit.currentText()
        if self.use_const.isChecked():
            try:
                c = float(self.const.text().replace(",", "."))
            except ValueError:
                raise ValueError("Enter a number.") from None
            func, text = (lambda x: x + c), f"x + {c:g}"
        else:
            expr = self.func.text().strip()
            K.eval_function(expr, np.array([1.0]))       # syntax check
            func, text = (lambda x: K.eval_function(expr, x)), expr
        out, warn, shift = [], [], ""
        for f in files:
            t = trace_of(f)
            xu = from_mhz(t.x, unit)
            xn = func(xu)
            new = to_mhz(xn, unit)
            if not shift and xu.size:
                i, j = int(np.argmin(xu)), int(np.argmax(xu))
                shift = (f"; shift {xn[i] - xu[i]:+.6g} at {xu[i]:g}, "
                         f"{xn[j] - xu[j]:+.6g} at {xu[j]:g} {unit}")
            if not (np.all(np.diff(new) > 0) or np.all(np.diff(new) < 0)):
                warn.append(f.label)
            out.append(self.file_result(f, new, t.ch, f"Calibration: x -> {text} "
                                                      f"(x in {unit})"))
        self.warning = bool(warn)
        self.info = (f"X' = {text}  (x in {unit}){shift}" if not warn else
                     "The function changes the order of the points of: " + ", ".join(warn))
        return out


DEFAULT_LOWEST_T = 0.001        # lowest transmittance after rescaling
DEFAULT_SPIKES_PERCENT = 0.01   # lowest points ignored when choosing the scaling (spikes)


def rescale_transmittance(t, lowest=DEFAULT_LOWEST_T, spikes=DEFAULT_SPIKES_PERCENT):
    """Transmittance without negative values (noise near 0), 1 kept at 1:
    T' = 1 + (T - 1) k. The reference low point is the `spikes` percentile of
    T (isolated spikes do not set the scaling); it becomes `lowest`, and the
    few points still below `lowest` (the spikes) are set to `lowest`.
    Spectra whose reference point is already above `lowest` are not scaled.
    Returns (T', k, reference low point, number of points set to `lowest`)."""
    t = np.asarray(t, dtype=float)
    ref = float(np.nanpercentile(t, spikes)) if spikes > 0 else float(np.nanmin(t))
    k = (1.0 - lowest) / (1.0 - ref) if ref < lowest < 1.0 else 1.0
    out = 1.0 + (t - 1.0) * k
    low = out < lowest
    out[low] = lowest
    return out, k, ref, int(low.sum())


def swap_name(path, src, dst, suffix):
    """Result name: "absorbance" -> "transmittance" in the file name (any case),
    else <name>_<suffix>; saved in the Processed folder."""
    stem, ext = os.path.splitext(os.path.basename(path))
    new = re.sub(src, dst, stem, flags=re.IGNORECASE)
    if new == stem:
        new = f"{stem}_{suffix}"
    return os.path.join(processed_dir(path), new + (ext or ".txt"))


class TransAbsDialog(ManipulateDialog):
    """Transmittance -> absorbance (A = -log10 T, after removing the negative
    transmittance values by a scaling around 1), transmittance ->
    pseudo-absorbance (1 - T, no scaling needed) or absorbance ->
    transmittance (T = 10^-A)."""

    single_output = False
    prefix = "absorbance"
    T2A, T2P, A2T = "t2a", "t2p", "a2t"
    result_note = (f"The result is saved in the {PROCESSED_DIR} subfolder, \"absorbance\" and "
                   "\"transmittance\" swapped in the file name (else <file name>_absorbance or "
                   "_transmittance). Undo removes it.")

    def __init__(self, main):
        super().__init__(main, "Transmittance \u21c4 absorbance")
        self.direction = QtWidgets.QComboBox()
        self.direction.addItem("Transmittance \u2192 absorbance", self.T2A)
        self.direction.addItem("Transmittance \u2192 pseudo-absorbance (1 \u2212 T)", self.T2P)
        self.direction.addItem("Absorbance \u2192 transmittance", self.A2T)
        cur = main.current_file()
        self.direction.setCurrentIndex(self.direction.findData(
            self.A2T if cur is not None and cur.kind == "ftir_absorbance" else self.T2A))
        self.percent = QtWidgets.QComboBox()
        self.percent.addItems(["automatic", "0 \u2013 1", "%"])
        self.percent.setToolTip("Transmittance unit; automatic: % when values above 2 are found")
        self.low = QtWidgets.QDoubleSpinBox()
        self.low.setDecimals(5)
        self.low.setRange(0.00001, 0.9)
        self.low.setSingleStep(0.001)
        self.low.setValue(DEFAULT_LOWEST_T)
        self.low.setKeyboardTracking(False)
        self.low.setToolTip("Negative transmittances (noise) are removed by a scaling around 1, "
                            "T' = 1 + (T \u2212 1) k: the lowest point becomes this value (the "
                            "highest absorbance is \u2212log10 of it)")
        self.spikes = QtWidgets.QDoubleSpinBox()
        self.spikes.setDecimals(3)
        self.spikes.setRange(0.0, 10.0)
        self.spikes.setSingleStep(0.01)
        self.spikes.setValue(DEFAULT_SPIKES_PERCENT)
        self.spikes.setSuffix(" %")
        self.spikes.setKeyboardTracking(False)
        self.spikes.setToolTip("Isolated spikes do not set the scaling: it uses this percentile "
                               "of T (lowest points for the absorbance, highest points for the "
                               "pseudo-absorbance); the spikes still beyond are clipped")
        self.low.valueChanged.connect(lambda _v: self.update_preview())
        self.spikes.valueChanged.connect(lambda _v: self.update_preview())
        for w in (self.direction, self.percent):
            w.currentIndexChanged.connect(lambda _i: (self._update_widgets(),
                                                      self.update_preview()))
        self.controls.addRow("Conversion:", self.direction)
        self.controls.addRow("Transmittance in:", self.percent)
        self.controls.addRow("Lowest transmittance:", self.low)
        self.controls.addRow("Ignore spikes:", self.spikes)
        # pseudo-absorbance: T <= 1 in a window (default: the full range), set with a wheel
        self.norm_range = None            # (lo, hi) in MHz, None = full spectral range
        row = QtWidgets.QHBoxLayout()
        self.norm_label = QtWidgets.QLabel()
        self.norm_button = QtWidgets.QToolButton()
        self.norm_button.setIcon(make_icon("gear", self.palette().color(
            qenum(QtGui.QPalette, "ColorRole", "WindowText"))))
        self.norm_button.setToolTip("Window in which the transmittance is brought to 1 or less")
        self.norm_button.clicked.connect(self.edit_norm_range)
        row.addWidget(self.norm_label, 1)
        row.addWidget(self.norm_button)
        self.norm_row_label = QtWidgets.QLabel("T \u2264 1 in:")
        self.controls.addRow(self.norm_row_label, row)
        self._norm_text()
        note = QtWidgets.QLabel("A = \u2212log10(T). Negative transmittances are first removed by "
                                "scaling around 1 (1 stays 1): the lowest point becomes the "
                                "lowest transmittance, isolated spikes excepted. Pseudo-absorbance: "
                                "1 \u2212 T, no scaling.")
        note.setWordWrap(True)
        note.setEnabled(False)
        self.controls.addRow(note)
        self._update_widgets()
        self.default_file(*range_to_mhz(*main.current_xlim(), main.display_unit))
        self._finish()

    def _norm_text(self):
        if self.norm_range is None:
            self.norm_label.setText("full spectral range")
        else:
            lo, hi = range_from_mhz(*self.norm_range, self.main.display_unit)
            self.norm_label.setText(f"{lo:.6g} \u2013 {hi:.6g} {self.main.display_unit}")

    def edit_norm_range(self):
        """Wheel: the window where the transmittance must be 1 or less."""
        unit = self.main.display_unit
        files = self.selected() or self.candidates
        allx = np.concatenate([f.freq_mhz for f in files]) if files else np.array([0.0, 1.0])
        full = range_from_mhz(float(np.nanmin(allx)), float(np.nanmax(allx)), unit)
        cur = range_from_mhz(*self.norm_range, unit) if self.norm_range else full
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Window for T \u2264 1")
        form = QtWidgets.QFormLayout(dlg)
        whole = QtWidgets.QCheckBox("Full spectral range")
        whole.setChecked(self.norm_range is None)
        spins = []
        for v in cur:
            sp = make_freq_spin(unit)
            sp.setValue(v)
            spins.append(sp)
        whole.toggled.connect(lambda on: [sp.setEnabled(not on) for sp in spins])
        for sp in spins:
            sp.setEnabled(self.norm_range is not None)
        form.addRow(whole)
        form.addRow(f"From ({unit}):", spins[0])
        form.addRow(f"To ({unit}):", spins[1])
        form.addRow(ok_cancel_buttons(dlg))
        if not dialog_accepted(dlg):
            return
        if whole.isChecked() or spins[0].value() == spins[1].value():
            self.norm_range = None
        else:
            self.norm_range = range_to_mhz(spins[0].value(), spins[1].value(), unit)
        self._norm_text()
        self.update_preview()

    def _update_widgets(self):
        mode = self.direction.currentData()
        self.low.setEnabled(mode == self.T2A)         # -log10 only
        self.spikes.setEnabled(mode in (self.T2A, self.T2P))
        for w in (self.norm_label, self.norm_button, self.norm_row_label):
            w.setEnabled(mode == self.T2P)
        self.percent.setEnabled(mode in (self.T2A, self.T2P))
        self.result_kind = "ftir_transmittance" if mode == self.A2T else "ftir_absorbance"

    def compute(self):
        files = self.selected()
        if not files:
            raise ValueError("Select at least one file.")
        mode = self.direction.currentData()
        t2a = mode == self.T2A
        out, notes = [], []
        for f in files:
            t = trace_of(f)
            y = np.asarray(t.ch["I"] if "I" in t.ch else next(iter(t.ch.values())), dtype=float)
            if t2a:
                pct = self.is_percent(y)
                tr = y / 100.0 if pct else y
                tr, k, ref, n_low = rescale_transmittance(tr, self.low.value(),
                                                          self.spikes.value())
                res = -np.log10(tr)
                scale = (f"T' = 1 + (T \u2212 1) \u00d7 {k:.6g} (T {ref:.4g} at the "
                         f"{self.spikes.value():g} % percentile \u2192 {self.low.value():g})"
                         if k != 1.0 else "not scaled")
                if n_low:
                    scale += f", {n_low} spike point(s) set to {self.low.value():g}"
                if k < 0.5:       # whole noisy regions, not spikes: the spectrum is squashed
                    self.warning = True
                    scale += (" \u26a0 strong scaling: the spectrum has large negative regions "
                              "(noisy edges?) \u2013 cut them first (Manipulate \u2192 Cut)")
                line = (f"Transmittance{' (%)' if pct else ''} -> absorbance, A = -log10(T'); "
                        + scale.replace("\u2212", "-").replace("\u00d7", "x")
                        .replace("\u2192", "->"))
                notes.append(f"{f.label}: {scale}, A max {np.nanmax(res):.3g}")
                path = swap_name(f.path, "transmittance", "absorbance", "absorbance")
            elif mode == self.T2P:
                pct = self.is_percent(y)
                tr = y / 100.0 if pct else y
                win = (np.ones(tr.size, dtype=bool) if self.norm_range is None else
                       (t.x >= self.norm_range[0]) & (t.x <= self.norm_range[1]))
                if not win.any():
                    raise ValueError(f"{f.label}: no point in the window for T \u2264 1.")
                sp = self.spikes.value()
                ref = float(np.nanpercentile(tr[win], 100 - sp) if sp > 0
                            else np.nanmax(tr[win]))
                k = 1.0 / ref if ref > 1 else 1.0          # T' = T / max: 0 stays 0
                tr = tr * k
                n_clip = int(np.sum(win & (tr > 1)))
                tr = np.where(win & (tr > 1), 1.0, tr)     # spikes inside the window
                res = 1.0 - tr
                where = ("the full range" if self.norm_range is None else
                         self.norm_label.text())
                scale = (f"T' = T / {ref:.6g} (T \u2264 1 in {where})" if k != 1.0
                         else f"not scaled (T \u2264 1 already in {where})")
                if n_clip:
                    scale += f", {n_clip} spike point(s) set to 1"
                line = (f"Transmittance{' (%)' if pct else ''} -> pseudo-absorbance, "
                        f"pseudo-absorbance = 1 - T'; " + scale.replace("\u2264", "<=")
                        .replace("\u2013", "-"))
                notes.append(f"{f.label}: {scale}; 1 \u2212 T from {np.nanmin(res):.3g} to "
                             f"{np.nanmax(res):.3g}")
                path = swap_name(f.path, "transmittance", "pseudoabsorbance", "pseudoabsorbance")
            else:
                res = 10.0 ** (-y)
                line = "Absorbance -> transmittance, T = 10^-A"
                notes.append(f"{f.label}: T {np.nanmin(res):.3g} \u2013 {np.nanmax(res):.3g}")
                path = swap_name(f.path, "absorbance", "transmittance", "transmittance")
            base, history = M.header_lines(f.path)
            stamp = f"{M.HISTORY} {line} ({M.stamp()})"
            header = base + history + [stamp if history else
                                       f"{stamp} on {os.path.basename(f.path)}"]
            out.append((f, t.x, {"I": res}, header, path))
        self.info = "\n".join(notes[:4]) + ("\n\u2026" if len(notes) > 4 else "")
        return out

    def is_percent(self, y):
        """Transmittance in %: chosen, or automatic when the median is above 2
        (the median, not the maximum: spikes can be large)."""
        i = self.percent.currentIndex()
        return i == 2 or (i == 0 and np.nanmedian(y) > 2)

    def draw_preview(self):
        """Two panels: the data (with the rescaled transmittance) and the result."""
        fig = self.figure
        fig.clear()
        ax, bx = fig.subplots(2, 1, sharex=True)
        unit = self.main.display_unit
        mode = self.direction.currentData()
        t2a = mode == self.T2A
        from_t = mode in (self.T2A, self.T2P)
        for f, x, ch, _h, _p in self.results:
            t = trace_of(f)
            y = np.asarray(t.ch["I"] if "I" in t.ch else next(iter(t.ch.values())), dtype=float)
            xu = from_mhz(x, unit)
            ax.plot(*thin(xu, y), color=f.color, linewidth=0.7, alpha=0.7, label=f.label)
            if t2a:
                ax.plot(*thin(xu, 10.0 ** (-ch["I"]) * (100 if self.is_percent(y) else 1)),
                        color="black", linewidth=0.7, label="rescaled")
            elif mode == self.T2P:
                ax.plot(*thin(xu, (1.0 - ch["I"]) * (100 if self.is_percent(y) else 1)),
                        color="black", linewidth=0.7, label="rescaled")
            bx.plot(*thin(xu, ch["I"]), color="black", linewidth=0.8)   # the result
        if mode == self.T2P and self.norm_range is not None:
            a, b = from_mhz(np.array(self.norm_range), unit)
            ax.axvspan(min(a, b), max(a, b), color="tab:green", alpha=0.12)
        if from_t:
            for v in (0, 1):
                ax.axhline(v, color="red", linestyle="--", linewidth=0.8)
        ax.set_ylabel("Transmittance" if from_t else "Absorbance", fontsize=9)
        bx.set_ylabel("Pseudo-absorbance (1 \u2212 T)" if mode == self.T2P else
                      "Absorbance" if t2a else "Transmittance", fontsize=9)
        bx.set_xlabel(UNIT_AXIS_LABEL[unit], fontsize=9)
        for a in (ax, bx):
            a.tick_params(labelsize=8)
            a.ticklabel_format(axis="x", useOffset=False, style="plain")
        bx.xaxis.set_major_locator(FittingLocator(8))
        if ax.get_lines() and len(ax.get_lines()) <= 8:
            ax.legend(fontsize=7, loc="best")
        self.canvas.draw_idle()


def peak_on_line(xd, yd, x_lo, x_hi, upward):
    """Index-free peak position of a plotted curve between x_lo and x_hi: the
    highest (upward) or lowest point, refined by a parabola through it and its
    neighbours. Returns (x, y) or None."""
    xd = np.asarray(xd, dtype=float)
    yd = np.asarray(yd, dtype=float)
    sel = np.where((xd >= min(x_lo, x_hi)) & (xd <= max(x_lo, x_hi)) & np.isfinite(yd))[0]
    if sel.size == 0:
        return None
    i = sel[np.argmax(yd[sel]) if upward else np.argmin(yd[sel])]
    x, y = xd[i], yd[i]
    if 0 < i < len(yd) - 1:
        y0, y1, y2 = yd[i - 1], yd[i], yd[i + 1]
        den = y0 - 2 * y1 + y2
        if den != 0 and np.isfinite(den):
            d = 0.5 * (y0 - y2) / den
            if abs(d) <= 1:
                x = x + d * (xd[i + 1] - xd[i - 1]) / 2
                y = y1 - 0.25 * (y0 - y2) * d
    return float(x), float(y)


WEAK_HITRAN = 1e-3      # HITRAN lines below this fraction of the strongest: listed last


class NumberItem(QtWidgets.QTableWidgetItem):
    """Table cell showing formatted text but sorted by its number."""

    def __init__(self, text, value):
        super().__init__(text)
        self.value = value

    def __lt__(self, other):
        if isinstance(other, NumberItem):
            return self.value < other.value
        return super().__lt__(other)


class IdentifyPanel(QtWidgets.QWidget):
    """Analyze > Identify peak (a tab of the left panel): the frequency of the
    clicked peak and the lines of an online database around it (Splatalogue
    for millimeter-wave spectra, HITRAN for FT-IR spectra). The plot stays the
    normal one: clicks on it pick the peaks."""

    DB = {"splatalogue": ("Splatalogue (MHz)", "MHz", 1.0),
          "hitran": ("HITRAN (cm-1)", "cm-1", 0.005)}

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.peak_mhz, self.file, self._job, self._cache = None, None, None, {}
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        g = QtWidgets.QGroupBox("Peak")
        gl = QtWidgets.QVBoxLayout(g)
        self.peak_label = QtWidgets.QLabel("Click on a peak in the plot.")
        self.peak_label.setWordWrap(True)
        self.peak_label.setTextInteractionFlags(qenum(Qt, "TextInteractionFlag",
                                                      "TextSelectableByMouse"))
        gl.addWidget(self.peak_label)
        lay.addWidget(g)
        g = QtWidgets.QGroupBox("Database")
        form = QtWidgets.QFormLayout(g)
        self.db = QtWidgets.QComboBox()
        for key, (label, _u, _w) in self.DB.items():
            self.db.addItem(label, key)
        self.db.setToolTip("Splatalogue: millimeter / submillimeter lines (CDMS, JPL, Lovas, "
                           "SLAIM...). HITRAN: infrared lines of atmospheric molecules.")
        self.db.currentIndexChanged.connect(self._db_changed)
        form.addRow("Database:", self.db)
        row = QtWidgets.QHBoxLayout()
        self.window = QtWidgets.QDoubleSpinBox()
        self.window.setDecimals(6)
        self.window.setRange(1e-6, 1e6)
        self.window.setKeyboardTracking(False)
        self.window.setToolTip("Lines between the peak frequency \u2212 and + this value")
        row.addWidget(self.window, 1)
        self.win_unit = QtWidgets.QLabel()
        row.addWidget(self.win_unit)
        form.addRow("Window \u00b1", row)
        row = QtWidgets.QHBoxLayout()
        self.b_search = QtWidgets.QPushButton("Search")
        self.b_search.clicked.connect(self.search)
        self.b_enlarge = QtWidgets.QPushButton("Enlarge \u00d72")
        self.b_enlarge.setToolTip("Search again with a window twice as large")
        self.b_enlarge.clicked.connect(self.enlarge)
        row.addWidget(self.b_search)
        row.addWidget(self.b_enlarge)
        form.addRow(row)
        lay.addWidget(g)
        g = QtWidgets.QGroupBox("Lines")
        gl = QtWidgets.QVBoxLayout(g)
        self.table = QtWidgets.QTableWidget(0, 0)
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(320)
        self.table.setEditTriggers(qenum(QtWidgets.QAbstractItemView, "EditTrigger",
                                         "NoEditTriggers"))
        self.table.setSelectionBehavior(qenum(QtWidgets.QAbstractItemView,
                                              "SelectionBehavior", "SelectRows"))
        gl.addWidget(self.table, 1)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        gl.addWidget(self.status)
        lay.addWidget(g, 1)
        self.b_close = QtWidgets.QPushButton("Close")
        self.b_close.setToolTip("Stop identifying peaks (Analyze \u203a Identify peak)")
        self.b_close.clicked.connect(lambda: self.main.set_identify_mode(False))
        lay.addWidget(self.b_close)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)
        self._db_changed()

    def _db_changed(self):
        _l, unit, default = self.DB[self.db.currentData()]
        self.window.blockSignals(True)
        self.window.setValue(default)
        self.window.blockSignals(False)
        self.win_unit.setText(unit)
        if self.peak_mhz is not None:
            self.search()

    def set_peak(self, f, x_mhz):
        """A new clicked peak: default database from the file type, then search."""
        self.file, self.peak_mhz = f, x_mhz
        cm = from_mhz(x_mhz, "cm-1")
        self.peak_label.setText(
            f"<b>{f.label}</b>: peak at <b>{x_mhz:.4f} MHz</b> = {x_mhz / 1000:.7f} GHz "
            f"= <b>{cm:.5f} cm<sup>-1</sup></b>")
        key = "hitran" if f.kind.startswith("ftir") else "splatalogue"
        if self.db.currentData() != key:
            self.db.setCurrentIndex(self.db.findData(key))     # searches
        else:
            self.window.setValue(self.DB[key][2])
            self.search()

    def center(self):
        return (self.peak_mhz if self.db.currentData() == "splatalogue"
                else from_mhz(self.peak_mhz, "cm-1"))

    def enlarge(self):
        self.window.setValue(self.window.value() * 2)
        self.search()

    def search(self):
        if self.peak_mhz is None:
            self.status.setText("Click on a peak in the plot first.")
            return
        db, c, w = self.db.currentData(), self.center(), self.window.value()
        key = (db, round(c, 7), round(w, 9))
        if key in self._cache:
            self._show(db, c, w, self._cache[key])
            return
        func = linedb.query_splatalogue if db == "splatalogue" else linedb.query_hitran
        job = {"key": key, "db": db, "c": c, "w": w, "result": None, "error": None,
               "done": False}

        def run():
            try:
                job["result"] = func(c - w, c + w)
            except linedb.LineDBError as e:
                job["error"] = str(e)
            except Exception as e:  # noqa: BLE001
                job["error"] = f"{type(e).__name__}: {e}"
            job["done"] = True
        self._job = job
        self.status.setText(f"Querying {self.db.currentText().split(' (')[0]}\u2026")
        self.b_search.setEnabled(False)
        threading.Thread(target=run, daemon=True).start()
        self._timer.start()

    def _poll(self):
        job = self._job
        if job is None or not job["done"]:
            return
        self._timer.stop()
        self.b_search.setEnabled(True)
        self._job = None
        if job["error"]:
            self.status.setText(f"\u26a0 {job['error']}")
            return
        self._cache[job["key"]] = job["result"]
        if (job["db"], job["c"], job["w"]) == (self.db.currentData(), self.center(),
                                               self.window.value()):
            self._show(job["db"], job["c"], job["w"], job["result"])

    def _show(self, db, c, w, rows):
        unit = self.DB[db][1]
        t = self.table
        t.setSortingEnabled(False)
        t.clear()
        if db == "splatalogue":
            heads = ["Species", "Name", "Frequency (MHz)", "\u0394 (MHz)", "Quantum numbers",
                     "E_low (K)", "S\u03bc\u00b2 (D\u00b2)", "log10 I (CDMS/JPL)", "Line list"]
            data = [[r["species"], r["name"], r["freq"], r["freq"] - c, r["qn"], r["elow_K"],
                     r["sijmu2"], r["log_int"], r["linelist"]] for r in rows]
            fmt = [None, None, "{:.4f}", "{:+.4f}", None, "{:.3f}", "{:.4g}", "{:.4f}", None]
        else:
            heads = ["Molecule", "Iso.", "\u03bd (cm-1)", "\u0394 (cm-1)", "S (cm/molecule)",
                     "E'' (cm-1)", "Upper (global)", "Lower (global)", "Upper (local)",
                     "Lower (local)"]
            data = [[r["molecule"], r["iso"], r["nu"], r["nu"] - c, r["S"], r["elow"],
                     r["v_up"], r["v_low"], r["q_up"], r["q_low"]] for r in rows]
            fmt = [None, "{:d}", "{:.6f}", "{:+.6f}", "{:.3e}", "{:.4f}", None, None, None,
                   None]
        weak = set()
        if db == "hitran":     # nearest first, but very weak lines (of other molecules) last
            smax = max((d[4] for d in data), default=0)
            data.sort(key=lambda d: (d[4] < WEAK_HITRAN * smax, abs(d[3])))
            weak = {i for i, d in enumerate(data) if d[4] < WEAK_HITRAN * smax}
            order = (f"nearest first; lines weaker than {100 * WEAK_HITRAN:g} % of the "
                     "strongest listed last, in gray")
        else:
            data.sort(key=lambda d: abs(d[3]))                 # nearest first
            order = "nearest first"
        t.setColumnCount(len(heads))
        t.setHorizontalHeaderLabels(heads)
        t.setRowCount(len(data))
        for i, d in enumerate(data):
            for j, v in enumerate(d):
                it = QtWidgets.QTableWidgetItem()
                if v is None:
                    it.setText("")
                elif fmt[j]:              # numbers: sorted as numbers, shown formatted
                    it = NumberItem(fmt[j].format(v), float(v))
                else:
                    it.setText(str(v))
                if i in weak:
                    it.setForeground(QtGui.QBrush(QtGui.QColor("gray")))
                t.setItem(i, j, it)
        t.resizeColumnsToContents()
        t.setSortingEnabled(True)
        name = self.DB[db][0].split(" (")[0]
        if data:
            self.status.setText(f"{len(data)} line(s) in {name} within \u00b1{w:g} {unit} "
                                f"({order}; click a header to sort).")
            return
        self.status.setText(f"No line in {name} within \u00b1{w:g} {unit}.")
        if QtWidgets.QMessageBox.question(
                self, "Identify peak", f"No line found in {name} within \u00b1{w:g} {unit}."
                f"\n\nSearch within \u00b1{2 * w:g} {unit}?") == \
                qenum(QtWidgets.QMessageBox, "StandardButton", "Yes"):
            self.enlarge()


class SingleFileDialog(ManipulateDialog):
    """Cut / straight line: the same operation on each selected file."""

    single_output = False

    def operation(self, trace, lo, hi):
        raise NotImplementedError

    def describe(self, lo, hi):
        raise NotImplementedError

    def compute(self):
        files = self.selected()
        if not files:
            raise ValueError("Select at least one file.")
        lo, hi = self.range_mhz()
        if lo == hi:
            raise ValueError("The minimum and maximum frequencies are equal.")
        return [self.file_result(f, *self.operation(trace_of(f), lo, hi), self.describe(lo, hi))
                for f in files]

    def draw_extra(self, ax):
        ax.axvspan(self.fmin.value(), self.fmax.value(), color="tab:blue", alpha=0.12)


class CutDialog(SingleFileDialog):
    prefix = "cut"

    def __init__(self, main):
        super().__init__(main, "Cut")
        self.add_range_controls()
        self.keep = QtWidgets.QRadioButton("Keep only this range")
        self.remove = QtWidgets.QRadioButton("Remove this range")
        self.keep.setChecked(True)
        self.keep.toggled.connect(lambda _v: self.update_preview())
        self.controls.addRow(self.keep)
        self.controls.addRow(self.remove)
        self._finish()

    def operation(self, trace, lo, hi):
        return M.cut(trace, lo, hi, keep_inside=self.keep.isChecked())

    def describe(self, lo, hi):
        return (f"Cut: {'kept' if self.keep.isChecked() else 'removed'} "
                f"{lo:.6f} - {hi:.6f} MHz")


class LineDialog(SingleFileDialog):
    prefix = "line"

    def __init__(self, main):
        super().__init__(main, "Straight line")
        self.add_range_controls()
        note = QtWidgets.QLabel("The points inside the window are replaced by a straight "
                                "line joining the points at its edges.")
        note.setWordWrap(True)
        self.controls.addRow(note)
        self.default_file(*range_to_mhz(self.fmin.value(), self.fmax.value(),
                                        self.main.display_unit))
        self._finish()

    def operation(self, trace, lo, hi):
        return M.straight_line(trace, lo, hi)

    def describe(self, lo, hi):
        return f"Straight line between {lo:.6f} and {hi:.6f} MHz"


def is_sorted_x(f):
    """The X values of the file are in increasing order (DFG scans often are not)."""
    x = np.asarray(f.freq, dtype=float)
    x = x[np.isfinite(x)]
    return x.size < 2 or bool(np.all(np.diff(x) >= 0) or np.all(np.diff(x) <= 0))


class SmoothDialog(ManipulateDialog):
    """Smooth each selected file over several points, or resample it with
    fewer points (in increasing frequency order). The result is a new file
    named after the operation (also when the file was already processed)."""

    prefix = "smooth"
    single_output = False

    def __init__(self, main):
        super().__init__(main, "Smooth / resample")
        self.mode = QtWidgets.QComboBox()
        self.mode.addItem("Smooth (keep all the points)", "smooth")
        self.mode.addItem("Resample (fewer points)", "resample")
        self.mode.setToolTip("Smooth: each point is replaced by the average around it. "
                             "Resample: each group of consecutive points becomes one point, "
                             "at their average frequency and intensity.")
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.controls.addRow("Operation:", self.mode)
        self.points = QtWidgets.QSpinBox()
        self.points.setRange(1, 100001)
        self.points.setValue(5)
        self.points.setSuffix(" points")
        self.points.setKeyboardTracking(False)
        self.points.valueChanged.connect(lambda _v: self.update_preview())
        self.points_label = QtWidgets.QLabel("Smooth over:")
        self.controls.addRow(self.points_label, self.points)
        self.method = QtWidgets.QComboBox()
        for key, text in M.SMOOTH_METHODS.items():
            self.method.addItem(text, key)
        self.method.currentIndexChanged.connect(lambda _i: self.update_preview())
        self.method_label = QtWidgets.QLabel("Method:")
        self.controls.addRow(self.method_label, self.method)
        note = QtWidgets.QLabel("The points are first put in increasing frequency order "
                                "(DFG scans are often not).")
        note.setWordWrap(True)
        note.setEnabled(False)
        self.controls.addRow(note)
        self.default_file(*range_to_mhz(*self.main.current_xlim(), self.main.display_unit))
        self._mode_changed(refresh=False)
        self._finish()

    def _mode_changed(self, _i=None, refresh=True):
        resample = self.mode.currentData() == "resample"
        self.prefix = "resample" if resample else "smooth"
        self.points_label.setText("Points per new point:" if resample else "Smooth over:")
        self.points.setSingleStep(1 if resample else 2)
        self.points.setToolTip(
            "Each group of this many consecutive points becomes one point (average frequency "
            "and intensity): this many times fewer points" if resample else
            "Number of consecutive points averaged around each point (odd: an even number is "
            "rounded up). 1: no smoothing (only the reordering).")
        for w in (self.method, self.method_label):
            w.setVisible(not resample)
        if refresh:
            self.update_preview()

    def file_result(self, f, x, ch, description):
        """Always a new file <name>_smooth / <name>_resample (its name tells what
        was done), with the history of the original."""
        base, history = M.header_lines(f.path)
        line = f"{M.HISTORY} {description} ({M.stamp()}) on {os.path.basename(f.path)}"
        stem, ext = os.path.splitext(os.path.basename(f.path))
        return (f, x, ch, base + history + [line],
                os.path.join(processed_dir(f.path), f"{stem}_{self.prefix}{ext or '.txt'}"))

    def compute(self):
        files = self.selected()
        if not files:
            raise ValueError("Select at least one file.")
        n = self.points.value()
        resample = self.mode.currentData() == "resample"
        out, sizes = [], []
        for f in files:
            moved = "" if is_sorted_x(f) else " (points reordered by increasing frequency)"
            if resample:
                x, ch = M.resample(trace_of(f), n)
                desc = f"Resampled: average of each {n} consecutive points{moved}"
                sizes.append(f"{f.freq.size} \u2192 {x.size} points")
            else:
                n += 1 - n % 2
                method = self.method.currentData()
                x, ch = M.smooth(trace_of(f), n, method)
                desc = (f"Smoothed: {M.SMOOTH_METHODS[method].split(' (')[0]} over {n} points"
                        f"{moved}" if n > 1 else "Reordered by increasing frequency")
            out.append(self.file_result(f, x, ch, desc))
        unsorted = [f.label for f in files if not is_sorted_x(f)]
        self.info = f"{len(files)} file(s)" + (": " + ", ".join(sizes) if sizes else "") + \
            (("; reordered by increasing frequency: " + ", ".join(unsorted)) if unsorted else "")
        return out


class SortDialog(ManipulateDialog):
    """Put the points of each selected file in increasing frequency order."""

    prefix = "sorted"
    single_output = False

    def __init__(self, main, files=None):
        super().__init__(main, "Reorder by increasing frequency")
        note = QtWidgets.QLabel("The points are written in increasing frequency order "
                                "(X and the plotted intensity).")
        note.setWordWrap(True)
        note.setEnabled(False)
        self.controls.addRow(note)
        wanted = files if files is not None else [f for f in self.candidates
                                                  if not is_sorted_x(f)]
        checked = qenum(Qt, "CheckState", "Checked")
        unchecked = qenum(Qt, "CheckState", "Unchecked")
        for row, f in enumerate(self.candidates):
            self.table.item(row, 0).setCheckState(checked if f in wanted else unchecked)
        self._finish()

    def compute(self):
        files = self.selected()
        if not files:
            raise ValueError("Select at least one file.")
        out = []
        for f in files:
            t = trace_of(f)
            out.append(self.file_result(f, t.x, t.ch, "Reordered by increasing frequency"))
        self.info = f"{len(files)} file(s)."
        return out


def main_series(f):
    """The one intensity of a file used by the calculator: the displayed one
    (first displayed intensity for AM/FM). Returns (y, unit, name)."""
    if f.kind == "amfm":
        c = next((c for c in f.channels_shown if c in f.available_channels()), "X1")
        return f.channel(c), f.quantity(c)[1], c
    return f.intensity, f.quantity()[1], ""


class CalculatorDialog(ManipulateDialog):
    """Expression of files (F1, F2...) and numbers applied to the Y values,
    e.g. F1 + 3 - F2 / 2. The result is one new file with one Y per X."""

    prefix = "calc"
    single_output = True
    KEYS = [["7", "8", "9", "\u00f7", "\u232b"],
            ["4", "5", "6", "\u00d7", "C"],
            ["1", "2", "3", "\u2212", "("],
            ["0", ".", "\u00d710\u207f", "+", ")"]]

    def __init__(self, main):
        super().__init__(main, "Calculator")
        self.used = []
        # files numbered F1, F2...: the main list first, then the Processed list
        main_files = [f for f in self.candidates if not f.processed]
        proc_files = [f for f in self.candidates if f.processed]
        self.keys = {f"F{i + 1}": f for i, f in enumerate(main_files + proc_files)}
        key_of = {id(f): k for k, f in self.keys.items()}
        # two tabs like the main window; double-click a file to insert it
        self.table.hide()
        tabs = QtWidgets.QTabWidget()
        for title, files in (("Files", main_files), ("Processed", proc_files)):
            t = QtWidgets.QTableWidget(len(files), 1)
            t.setHorizontalHeaderLabels(["Double-click a file to insert it"])
            t.horizontalHeader().setSectionResizeMode(
                0, qenum(QtWidgets.QHeaderView, "ResizeMode", "Stretch"))
            t.verticalHeader().setVisible(False)
            t.setTextElideMode(qenum(Qt, "TextElideMode", "ElideMiddle"))
            t.setEditTriggers(qenum(QtWidgets.QAbstractItemView, "EditTrigger", "NoEditTriggers"))
            for row, f in enumerate(files):
                name = main_series(f)[2]
                item = QtWidgets.QTableWidgetItem(
                    color_swatch(f.color, f.kind),
                    f"{key_of[id(f)]}   {f.label}" + (f"  ({name})" if name else ""))
                item.setToolTip(f.path)
                t.setItem(row, 0, item)
            t.cellDoubleClicked.connect(
                lambda r, _c, files=files: self.insert(key_of[id(files[r])]))
            tabs.addTab(t, f"{title} ({len(files)})")
        self._left.insertWidget(0, tabs, 1)

        calc = QtWidgets.QFrame()
        calc.setFrameShape(qenum(QtWidgets.QFrame, "Shape", "StyledPanel"))
        grid = QtWidgets.QGridLayout(calc)
        self.display = QtWidgets.QLineEdit()
        font = self.display.font()
        font.setPointSize(font.pointSize() + 5)
        self.display.setFont(font)
        self.display.setPlaceholderText("e.g.  F1 + 3 \u2212 F2 \u00f7 2")
        self.display.textChanged.connect(lambda _t: self.update_preview())
        grid.addWidget(self.display, 0, 0, 1, 5)
        for r, row in enumerate(self.KEYS):
            for c, key in enumerate(row):
                b = QtWidgets.QPushButton(key)
                b.setMinimumHeight(34)
                if c >= 3 or key in "()":
                    b.setStyleSheet("font-weight: bold;")
                b.clicked.connect(lambda _=False, k=key: self.key_pressed(k))
                grid.addWidget(b, r + 1, c)
        self.controls.addRow(calc)

        self.zero = QtWidgets.QComboBox()
        for key, text in M.ZERO_MODES.items():
            self.zero.addItem(text, key)
        self.zero.currentIndexChanged.connect(lambda _i: self.update_preview())
        self.zero_label = QtWidgets.QLabel("If dividing by zero:")
        self.controls.addRow(self.zero_label, self.zero)
        self.grid_label = QtWidgets.QLabel("The X points of these files do not match.")
        self.grid_label.setStyleSheet("color: #b9770e;")
        self.interp = QtWidgets.QCheckBox(
            "Interpolate onto the X points of the file with the most points (common range)")
        self.interp.setChecked(True)
        self.interp.toggled.connect(lambda _v: self.update_preview())
        self.controls.addRow(self.grid_label)
        self.controls.addRow(self.interp)
        self._finish()
        self.display.setFocus()

    def insert(self, text):
        self.display.insert(text)
        self.display.setFocus()

    def key_pressed(self, key):
        if key == "C":
            self.display.clear()
        elif key == "\u232b":
            self.display.backspace()
        elif key == "\u00d710\u207f":
            self.insert("e")
        elif key in ("+", "\u2212", "\u00d7", "\u00f7"):
            self.insert(f" {key} ")
        else:
            self.insert(key)
        self.display.setFocus()

    def selected(self):          # the files used in the expression
        return self.used

    def compute(self):
        expr = self.display.text().strip()
        self.used = []
        division = "/" in expr or "\u00f7" in expr
        for w in (self.zero, self.zero_label):
            w.setVisible(division)
        self.grid_label.hide()
        self.interp.hide()
        if not expr:
            raise ValueError("Type an expression with the keypad, e.g. F1 + 3 \u2212 F2 \u00f7 2 "
                             "(double-click a file above to insert its F number).")
        keys = M.expression_files(expr)
        unknown = [k for k in keys if k not in self.keys]
        if unknown:
            raise ValueError(f"No file {unknown[0]} (files F1 to F{len(self.keys)}).")
        self.used = [self.keys[k] for k in keys]
        series, units, names = {}, {}, {}
        for k in keys:
            f = self.keys[k]
            y, units[k], names[k] = main_series(f)
            t = M.Trace(f.label, f.freq_mhz, {"y": y})
            series[k] = (t.x, t.ch["y"])
        if len(keys) > 1:
            try:
                M.common_grid(series)
            except M.GridMismatch:
                self.grid_label.show()
                self.interp.show()
        try:
            x, y, unit, notes = M.evaluate(expr, series, units, self.zero.currentData(),
                                           interpolate=self.interp.isChecked())
        except M.GridMismatch:
            raise ValueError("The X points of the files do not match: tick "
                             "\u201cInterpolate\u201d to continue.") from None
        self.result_yunit = unit or ARB
        self.result_kind = None
        if len(keys) >= 2 and all(f.kind == "ftir_transmission" for f in self.used) \
                and any(op in expr for op in ("-", "\u2212", "/", "\u00f7")):
            self.result_kind = "ftir_transmittance"    # difference / ratio of transmissions
            self.result_yunit = None
            notes.append("transmission files combined: the result is a transmittance")
        H = M.HISTORY
        plain = expr.replace("\u2212", "-")     # "−" does not exist in the files' encoding
        lines = [f"{H} Calculator: Y = {plain} ({M.stamp()})"]
        for k in keys:
            f = self.keys[k]
            lines.append(f"{H}   {k} = {os.path.basename(f.path)}"
                         + (f" ({names[k]})" if names[k] else ""))
        lines += [f"{H}   {n}" for n in notes]
        first = self.used[0]
        base, _ = M.header_lines(first.path)
        header = base + lines + M.history_block([f.path for f in self.used])
        self.warning = bool(notes)
        self.info = "\n".join([f"Y = {expr}: {x.size} points, "
                               + (f"unit {self.result_yunit}" if self.result_yunit
                                  else "no unit (transmittance)")] + notes)
        return [(first, x, {"I": y}, header, self.output_path(self.used, x))]


class CorrectBaselinePanel(BaselinePanel):
    """Baseline tab: every loaded spectrum (gray files and catalogs excluded),
    starting with the selected file. Finish: <name>_corr in Processed (or the
    file itself when it is already a PlotSpectra result), via MainWindow.commit()."""

    single_output = False

    def __init__(self, main):
        super().__init__(main)
        self.main, self.file_of, self.results, self._hide = main, {}, [], []

    def items(self):
        files = [f for f in self.main.files if f.kind not in ("catalog", "peaks")
                 and f.freq.size and not (f.processed and not f.visible)]
        self.file_of, items = {}, []
        for i, f in enumerate(files):
            if f.kind == "amfm":     # every lock-in column, same settings
                ch, plot = dict(f.channels), preview_channel(f)
            else:
                ch, plot = {"I": main_series(f)[0]}, "I"
            t = M.Trace(f.label, f.freq_mhz, ch)
            key = str(i)
            self.file_of[key] = f
            items.append({"key": key, "label": f.label, "x": t.x, "ch": t.ch, "plot": plot,
                          "kind": f.kind, "unit": f.unit, "xs": from_mhz(t.x, f.unit)})
        return items

    def selected(self):
        return self._hide

    def mode_defaults(self, kind):
        d = DEFS.get(kind)
        return dict(d.get("baseline") or {}) if d else {}

    @staticmethod
    def describe(s):
        if s.get("method") == "slices":
            u = f" {s.get('unit')}" if s.get("unit") else ""
            src = s.get("profile2", "slices")
            text = (f"slices, profile #1 {s['width1']:g}{u}"
                    + (f", profile #2 {s['width2']:g}{u} from the "
                       + B_PROFILE2[src]
                       + (f" shifted by {s.get('env_shift', 0):g} x noise"
                          if src in ("min", "max") else "") if s["width2"] else "")
                    + ", result " + (s.get("custom", "") if s["mode"] == "custom" else
                                     B_RESULT_MODES[s["mode"]].replace(chr(0x2212), "-"))
                    + f", lines {s['lines']}, first guess percentile {s['percentile']:g} "
                    f"over x {s.get('coarse', 10):g} the width, "
                    f"rejection {s['k']:g} x noise, profile #1 widened +/- {s.get('widen', 0):g} x line width"
                    + (f", peak-finder lines masked +/- {s['fwhm_n']:g} FWHM"
                       if s["mask_lines"] else ""))
        elif s["straight"]:
            text = "straight line (first-last point)"
        else:
            text = (f"Savitzky-Golay window {s['window']}, poly {s['poly']}, "
                    f"outlier factor {s['outlier']:g}")
        if s.get("method") != "slices" and s.get("mode") == "ratio1":
            text += ", result original / baseline (transmittance I/I0)"
            anchors = [w for w, on in (("first", s["anchor_first"]), ("last", s["anchor_last"]))
                       if on]
            if anchors:
                text += ", anchored on the " + " and ".join(anchors) + " point"
        disc = []
        if s["n_first"]:
            disc.append(f"{s['n_first']} first")
        if s["n_last"]:
            disc.append(f"{s['n_last']} last")
        disc += [f"{lo:.6f}-{hi:.6f} MHz" for lo, hi in s["windows"]]
        jumps = s.get("jumps") or []
        return ("Baseline correction: " + text + (f"; discarded {', '.join(disc)}" if disc else "")
                + ("; separate baselines on each side of the jumps at "
                   + ", ".join(f"{j:.6f}" for j in jumps) + " MHz" if jumps else ""))

    def prepare(self):
        """Build the results from the decisions; False if there is nothing to save.
        A result original / baseline (I/I0) is a transmittance file."""
        self.results, self._hide = [], []
        self.result_kind = self.result_yunit = None
        for k, (x, ch, s) in self.corrected().items():
            f = self.file_of[k]
            if s.get("mode") in B_TRANSMITTANCE:
                self.result_kind = "ftir_transmittance"
            base, history = M.header_lines(f.path)
            line = f"{M.HISTORY} {self.describe(s)} ({M.stamp()})"
            if history:      # already a PlotSpectra result: edit it
                self.results.append((f, x, ch, base + history + [line], f.path))
            else:
                stem, ext = os.path.splitext(os.path.basename(f.path))
                path = os.path.join(processed_dir(f.path), f"{stem}_corr{ext or '.txt'}")
                self.results.append((f, x, ch, base + [f"{line} on {os.path.basename(f.path)}"],
                                     path))
                self._hide.append(f)
        return bool(self.results)


class SimulateCatalogPanel(SimulatePanel):
    """Simulate tab: the loaded catalogs; Add saves <catalog name>_trace_<options>
    in the Processed folder of the catalog and loads it (kind "simulation")."""

    single_output = False
    result_kind = "simulation"

    def __init__(self, main):
        super().__init__(main)
        self.main, self.file_of, self.results, self.result_sources = main, {}, [], []

    def catalogs(self):
        self.file_of, items = {}, []
        for i, f in enumerate(self.main.files):
            if f.kind == "catalog" and f.freq.size:
                t = M.Trace(f.label, f.freq_mhz, {"I": f.intensity})
                key = str(i)
                self.file_of[key] = f
                items.append({"key": key, "label": f.label, "x": t.x, "y": t.ch["I"]})
        return items

    def default_key(self):
        cur = self.main.current_file()
        return next((k for k, f in self.file_of.items() if f is cur), None)

    def default_range(self):
        if self.main._axes:
            return range_to_mhz(*self.main.current_xlim(), self.main.display_unit)
        return None

    def selected(self):        # the catalog stays displayed
        return []

    def prepare(self):
        sim, cat = self.sim, self.file_of.get(self.sim["key"]) if self.sim else None
        if sim is None or cat is None:
            return False
        p, which = sim["params"], self.trace_kind()
        y = catconv.trace(sim["x"], sim["absorbance"], which)
        keep = catconv.zero_run_edges(y)
        x, y = sim["x"][keep], y[keep]
        H = M.HISTORY
        tag = catconv.options_tag(p["mode"], p["f_min"], p["f_max"], p["step"], p["fwhm"],
                                  p["cutoff"], p["temperature"], p["molar_mass"], which)
        width = (f"Doppler, T = {p['temperature']:g} K, M = {p['molar_mass']:g} g/mol"
                 if p["mode"] == "doppler" else f"FWHM {p['fwhm']:g} MHz"
                 + (f" ({catconv.PRESETS[p['mode']]['label']})" if p["mode"] in catconv.PRESETS
                    else ""))
        header = [f"{H} {SIM_MARK} {os.path.basename(cat.path)} ({M.stamp()})",
                  f"{H}   {p['f_min']:g} - {p['f_max']:g} MHz, step {p['step']:g} MHz, {width}, "
                  f"cutoff {p['cutoff']:g}, {sim['lines']} lines",
                  f"{H} Simulated trace: {catconv.TRACES[which]}",
                  "# Frequency\tIntensity"]
        stem = os.path.splitext(os.path.basename(cat.path))[0]
        path = os.path.join(processed_dir(cat.path), f"{stem}_trace_{tag}.txt")
        self.results = [(cat, x, {"I": y}, header, path)]
        self.result_sources = [[cat]]
        self.result_view = (p["f_min"], p["f_max"])     # show the simulated window
        return True


class CalibrateRefPanel(CalibratePanel):
    """Calibrate tab: the file selected in the main list (and optionally the
    other displayed files) calibrated with reference lines; results
    <name>_cal in Processed (or in place for PlotSpectra results)."""

    single_output = False

    def __init__(self, main):
        super().__init__(main)
        self.main, self.results, self._hide, self.file = main, [], [], None
        self.gear_icon = make_icon("gear", self.palette().color(
            qenum(QtGui.QPalette, "ColorRole", "WindowText")))

    def spectrum(self):
        f = self.main.current_file()
        if f is None or f.kind in NOT_TRACES or not f.freq.size:
            return None
        self.file = f
        x = from_mhz(f.freq_mhz, "cm-1")
        y = np.asarray(main_series(f)[0], dtype=float)
        order = np.argsort(x, kind="stable")
        return {"key": f.path, "label": f.label, "x": x[order], "y": y[order]}

    def reference_folder(self):
        return REFERENCE_DIR

    def peak_lists(self):
        """Peak lists of the Files list (those of this spectrum first) and the
        ones saved next to the spectrum (Processed/<name>_peaks_*.txt)."""
        f = self.file
        if f is None:
            return []
        out, seen = [], set()
        loaded = sorted((g for g in self.main.files if g.kind == "peaks"),
                        key=lambda g: f not in g.sources)
        for g in loaded:
            out.append((g.label + (" (this spectrum)" if f in g.sources else ""), g.path))
            seen.add(g.path)
        d = processed_dir(f.path)
        stem = os.path.splitext(os.path.basename(f.path))[0] + "_peaks"
        if os.path.isdir(d):
            for name in sorted(os.listdir(d)):
                p = os.path.join(d, name)
                if name.startswith(stem) and p not in seen and os.path.isfile(p) \
                        and header_kind(p) == "peaks":
                    out.append((f"{name} (file)", p))
        return out

    def read_peak_list(self, path):
        g = next((h for h in self.main.files if h.path == path and h.kind == "peaks"), None)
        if g is None:
            g = DataFile(path, "peaks", default_unit(path, "peaks"))
            g.load()
        return from_mhz(g.freq_mhz, "cm-1"), np.asarray(g.intensity, dtype=float)

    def selected(self):
        return self._hide

    def prepare(self):
        fit = self.fit
        if fit is None or self.file is None:
            return False
        slope, intercept = fit["slope"], fit["intercept"]
        refs = [f"{label}" + (f" lines > {pct:g} % of the strongest" if pct is not None else "")
                + f" ({', '.join(used)})" for label, _f, _i, used, pct in self.references()[0]]
        info = [f"Calibration with references: f_cal = f (1 - slope) - intercept, "
                f"slope = {slope:.9e}, intercept = {intercept:.9e} cm-1",
                f"  references: {'; '.join(refs)}",
                (f"  peaks: {self.centre_text()}, " if self.source.currentData() else
                 f"  peaks: SNR >= {self.snr.value():g}, window {self.window.value()}, "
                 f"centres: {self.centre_text()}, ")
                + f"intensity {self.int_low.text()} - "
                f"{self.int_high.text()}, {self.f_low.text()} - {self.f_high.text()} cm-1",
                f"  fit: tolerance {self.tol.text()}, correction: "
                f"{K.CORRECTIONS.get(fit.get('model'), fit.get('model'))}, "
                f"outliers > {self.outlier.value():g} sigma (MAD) from the median: "
                f"{fit['rejected']} rejected, "
                f"{len(fit['final']['mp'])} matches kept, sigma {fit['sigma']:.3e} cm-1"]
        targets = [self.file]
        if self.apply_others.isChecked():
            targets += [g for g in self.main.files if g.visible and g is not self.file
                        and g.kind not in NOT_TRACES]
        self.results, self._hide = [], []
        for f in targets:
            t = trace_of(f)
            x = to_mhz(K.calib_freq(from_mhz(t.x, "cm-1"), slope, intercept), "cm-1")
            res = derived_result(f, x, t.ch, info if f is self.file else
                                 info + [f"  (calibration of {self.file.label})"], "cal")
            self.results.append(res)
            if res[4] != f.path:
                self._hide.append(f)
        if self.save_peaks.isChecked() and self.peaks is not None:
            stem = os.path.splitext(os.path.basename(self.file.path))[0]
            name = f"{stem}_peaks.txt" if stem.endswith("_cal") else f"{stem}_peaks_cal.txt"
            path = os.path.join(processed_dir(self.file.path), name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            px = K.calib_freq(self.peaks["x"], slope, intercept)
            with open(path, "w", encoding="iso8859-15") as fh:
                fh.write("".join(f"{a:9.6f} {b:6.3f}\n" for a, b in zip(px, self.peaks["y"])))
            self.main.statusBar().showMessage(f"Peak list saved: {path}", 6000)
        return True


class LineFitPanel(FitPanel):
    """Fit tab: line profile fits of the spectrum selected in the main list
    (in the plot unit); reloaded when another spectrum is selected."""

    single_output = False

    def __init__(self, main):
        super().__init__(main)
        self.main, self.results, self.file = main, [], None
        self.load_check = QtWidgets.QCheckBox()      # (host interface; nothing is written)

    def spectrum(self):
        f = self.main.current_file()
        if f is None or f.kind in NOT_TRACES or not f.freq.size:
            self.file = None
            return None
        self.file = f
        x = from_mhz(f.freq_mhz, self.main.display_unit)
        y = np.asarray(main_series(f)[0], dtype=float)
        order = np.argsort(x, kind="stable")
        ok = np.isfinite(x[order]) & np.isfinite(y[order])
        return {"key": f.path, "label": f.label, "x": x[order][ok], "y": y[order][ok],
                "yunit": main_series(f)[1]}

    def default_save_path(self):
        if self.file is None:
            return "fit_results.txt"
        stem = os.path.splitext(os.path.basename(self.file.path))[0]
        return os.path.join(processed_dir(self.file.path), f"{stem}_fit_{self.range_tag()}.txt")

    def default_fm(self):
        """DFG scans (and files made from them: reordered, smoothed...): no FM
        deviation in the header, 0.01 cm-1 to start."""
        def from_dfg(f, depth=0):
            return f.kind == "dfg" or (depth < 20 and any(from_dfg(g, depth + 1)
                                                           for g in f.sources))
        if self.file is not None and from_dfg(self.file):
            return (0.01, 2)
        return None

    def default_peaks_path(self):
        if self.file is None:
            return super().default_peaks_path()
        stem = os.path.splitext(os.path.basename(self.file.path))[0]
        return os.path.join(processed_dir(self.file.path),
                            f"{stem}_peaks_{self.range_tag()}.txt")

    def header_harmonic(self):
        """AM/FM files: 'Harmonic mode : 2F' (first lock-in, channels X1 Y1) or
        'Harmonic mode 2 : 1F' (second demodulation, X2 Y2) -> 2 or 1."""
        if self.file is None or self.file.kind != "amfm" or not os.path.isfile(self.file.path):
            return None
        try:
            header, _hist = M.header_lines(self.file.path)
        except (OSError, UnicodeDecodeError):
            return None
        channel = main_series(self.file)[2]
        second = channel.endswith("2")
        for ln in header:
            m = re.search(r"Harmonic\s*mode\s*(2)?\s*:\s*([12])\s*F", ln, re.IGNORECASE)
            if m and bool(m.group(1)) == second:
                return int(m.group(2))
        return None

    def header_fm_hz(self):
        """'FM Deviation (Hz) : 180,000E+3' (or kHz / MHz) in the file header."""
        if self.file is None or not os.path.isfile(self.file.path):
            return None
        try:
            header, _hist = M.header_lines(self.file.path)
        except (OSError, UnicodeDecodeError):
            return None
        scale = {"hz": 1.0, "khz": 1e3, "mhz": 1e6}
        for ln in header:
            m = re.search(r"FM\s*dev[a-z.]*\s*(?:\((k|M)?Hz\))?\s*[:=]\s*([-+0-9.,Ee]+)", ln,
                          re.IGNORECASE)
            if m:
                try:
                    v = float(m.group(2).replace(",", "."))
                except ValueError:
                    continue
                return abs(v) * scale[((m.group(1) or "") + "hz").lower()] or None
        return None

    def draw(self, keep_view=False, rescale=None):
        cur = self.main.current_file()
        if self.active and cur is not None and cur is not self.file \
                and cur.kind not in NOT_TRACES:
            self.open()                          # another spectrum selected: start again
            return
        super().draw(keep_view, rescale)


class CleanDuplicatesPanel(DuplicatesPanel):
    """Clean duplicates tab: the loaded spectra (catalogs excluded), gray files
    listed but unticked. Finish: combined traces written to Processed, the files
    they replace hidden, untouched files left as they are (via MainWindow.commit();
    joining the kept spectra is Concatenate)."""

    single_output = False

    def __init__(self, main):
        super().__init__(main)
        self.main, self.file_of, self.results, self._hide = main, {}, [], []

    def spectra_list(self):
        files = [f for f in self.main.files if f.kind not in ("catalog", "peaks")
                 and f.freq.size]
        all_amfm = bool(files) and all(f.kind == "amfm" for f in files)
        self.file_of, spectra = {}, []
        for i, f in enumerate(files):
            if all_amfm:     # all the lock-in columns are cleaned together
                ch, plot = dict(f.channels), preview_channel(f)
            else:            # mixed file types: the displayed intensity of each file
                ch, plot = {"I": main_series(f)[0]}, "I"
            t = M.Trace(f.label, f.freq_mhz, ch)
            gray = f.processed and not f.visible
            key = str(i)
            self.file_of[key] = f
            spectra.append({"key": key, "label": f.label, "x": t.x, "ch": t.ch, "plot": plot,
                            "checked": not gray, "gray": gray})
        return spectra

    def selected(self):
        return self._hide

    def prepare(self):
        """Build the results from the applied regions; False if nothing was applied."""
        H = M.HISTORY
        trims = [f"{H}   {self.name(k)} trimmed: {t[1] if t[0] else 0} first, "
                 f"{t[3] if t[2] else 0} last points" for k, t in self.trims.items()]
        self.results, self._hide, self.result_sources = [], [], []
        for i, info in sorted(self.applied.items()):
            out = info["outcome"]
            if out["combined"] is not None:
                group = [self.file_of[k] for k in info["group"]]
                f = self.file_of[(info["selected"] or info["group"])[0]]
                x, ch = out["combined"]
                lo, hi = range_from_mhz(x[0], x[-1], f.unit)
                ext = os.path.splitext(f.path)[1] or ".txt"
                path = os.path.join(processed_dir(f.path),
                                    M.result_name("combined", lo, hi,
                                                  [g.path for g in group], ext))
                header = (M.header_lines(f.path)[0]
                          + [f"{H} Clean duplicates, region {i + 1} ({M.stamp()}): "
                             + "; ".join(out["notes"])]
                          + [ln for ln in trims if any(self.name(k) in ln for k in info["group"])]
                          + M.history_block([g.path for g in group]))
                self.results.append((f, x, ch, header, path))
                self.result_sources.append(group)
        # files replaced by a combined trace or dropped in favour of another one
        self._hide = [self.file_of[k] for k in sorted(self.removed(), key=int)]
        if not self.results and not self._hide:
            self.status.setText("Nothing to save: no region has been applied.")
            return False
        return True


class RangeDialog(QtWidgets.QDialog):
    """Enter a min/max frequency, or choose to drag the range on the plot."""

    def __init__(self, unit, current, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select frequency range")
        self.use_mouse = False
        form = QtWidgets.QFormLayout(self)
        self.fmin = make_freq_spin(unit)
        self.fmax = make_freq_spin(unit)
        self.fmin.setValue(current[0])
        self.fmax.setValue(current[1])
        form.addRow(f"Minimum ({unit}):", self.fmin)
        form.addRow(f"Maximum ({unit}):", self.fmax)
        mouse_btn = QtWidgets.QPushButton("Select on the plot with the mouse…")
        mouse_btn.clicked.connect(self._mouse)
        form.addRow(mouse_btn)
        form.addRow(ok_cancel_buttons(self))

    def _mouse(self):
        self.use_mouse = True
        self.accept()

    def values(self):
        a, b = self.fmin.value(), self.fmax.value()
        return (min(a, b), max(a, b))


class SaveFigureDialog(QtWidgets.QDialog):
    """Options for the exported figure."""

    def __init__(self, opts, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Save figure")
        form = QtWidgets.QFormLayout(self)

        self.fmt = QtWidgets.QComboBox()
        self.fmt.addItems(["png", "pdf", "svg"])
        self.fmt.setCurrentText(opts["format"])
        form.addRow("Format:", self.fmt)

        self.size_unit = QtWidgets.QComboBox()
        self.size_unit.addItems(["in", "cm"])
        self.size_unit.setCurrentText(opts["size_unit"])
        self.width = QtWidgets.QDoubleSpinBox()
        self.height = QtWidgets.QDoubleSpinBox()
        for s in (self.width, self.height):
            s.setRange(0.5, 200)
            s.setDecimals(2)
            s.setSingleStep(0.5)
        self.width.setValue(opts["width"])
        self.height.setValue(opts["height"])
        size_row = QtWidgets.QHBoxLayout()
        size_row.addWidget(self.width)
        size_row.addWidget(QtWidgets.QLabel("×"))
        size_row.addWidget(self.height)
        size_row.addWidget(self.size_unit)
        form.addRow("Size (width × height):", size_row)
        self._last_unit = opts["size_unit"]
        self.size_unit.currentTextChanged.connect(self._convert_size)

        self.dpi = QtWidgets.QSpinBox()
        self.dpi.setRange(50, 2400)
        self.dpi.setSingleStep(50)
        self.dpi.setValue(opts["dpi"])
        form.addRow("Resolution (dpi):", self.dpi)

        self.transparent = QtWidgets.QCheckBox("Transparent background")
        self.transparent.setChecked(opts["transparent"])
        form.addRow(self.transparent)
        self.tight = QtWidgets.QCheckBox("Trim white margins (tight bounding box)")
        self.tight.setChecked(opts["tight"])
        form.addRow(self.tight)

        self.fmt.currentTextChanged.connect(lambda f: self.dpi.setEnabled(f == "png"))
        self.dpi.setEnabled(opts["format"] == "png")
        form.addRow(ok_cancel_buttons(self))

    def _convert_size(self, unit):
        k = 2.54 if unit == "cm" else 1 / 2.54
        if unit != self._last_unit:
            self.width.setValue(self.width.value() * k)
            self.height.setValue(self.height.value() * k)
        self._last_unit = unit

    def options(self):
        return {
            "format": self.fmt.currentText(),
            "width": self.width.value(),
            "height": self.height.value(),
            "size_unit": self.size_unit.currentText(),
            "dpi": self.dpi.value(),
            "transparent": self.transparent.isChecked(),
            "tight": self.tight.isChecked(),
        }


def make_freq_spin(unit):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(-1e16, 1e16)          # up to 10 PHz expressed in Hz
    s.setDecimals(UNIT_DECIMALS[unit])
    s.setKeyboardTracking(False)
    s.setMinimumWidth(130)
    return s


#############################################################################
""" MAIN WINDOW """


class MainWindow(QtWidgets.QMainWindow):

    def __init__(self):
        super().__init__()
        self.settings = QtCore.QSettings(APP_NAME, APP_NAME)
        # file modes: an installation used before keeps all the library modes
        apply_modes(MODES.load(existing_user=bool(self.settings.allKeys())))

        # plot state
        self.files = []
        self.display_unit = "MHz"
        self.stacked = False          # one panel per plotted intensity
        self.stack_by_type = False    # one panel per file type (spectra of a type overlapped)
        self.cat_below = False        # stacked plots: catalogs above (default) or below
        self.xrange_mhz = None          # None = full range of the plotted data
        self.ylabel = ""          # empty = automatic, from the file types
        self.auto_ylabel = ""
        self.linewidth = 1.0
        self.plot_style = "line"                  # line / scatter / both
        self.marker = DEFAULT_MARKER
        self.marker_size = DEFAULT_MARKER_SIZE
        self.marker_edge = DEFAULT_MARKER_EDGE    # line width of the markers
        self.normalize = False        # each curve / its maximum over the whole file
        self.norm_view = False        # each curve / its maximum in the displayed range
        self.shift_mode = False       # drag curves vertically on the plot
        self._drag = None
        self._current = None          # file shown in "Selected file"
        self._artist_files = {}       # plotted artist -> file (to pick curves)
        self._rendered_xrange = None
        self.font_size = 14.0
        self.export_opts = dict(DEFAULT_EXPORT)
        self.project_path = None

        self._rendering = False
        self._span_selectors = []
        self._axes = []
        self._assignments = []  # (axis, [(file, x, y), ...]) of the displayed figure

        self.setAcceptDrops(True)
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._build_central()
        self.statusBar()

        self._redraw_timer = QtCore.QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(30)
        self._redraw_timer.timeout.connect(self.redraw)

        geom = self.settings.value("geometry")
        if geom is not None:
            self.restoreGeometry(geom)
        else:
            self.resize(1300, 800)
        self._update_title()
        self._update_unit_widgets()
        self.redraw()

    # ------------------------------------------------------------- UI build
    def _build_actions(self):
        color = self.palette().color(qenum(QtGui.QPalette, "ColorRole", "WindowText"))

        def act(text, slot, shortcut=None, icon=None, tip=None):
            a = QAction(text, self)
            if icon:
                a.setIcon(make_icon(icon, color))
            if shortcut is not None:
                a.setShortcut(shortcut)
            if tip:
                a.setToolTip(tip)
                a.setStatusTip(tip)
            a.triggered.connect(slot)
            return a

        std = lambda name: qenum(QtGui.QKeySequence, "StandardKey", name)  # noqa: E731
        self.act_load = act("&Load spectra / catalogs…", self.load_files_dialog, std("Open"),
                            icon="open", tip="Load spectrum or catalog files")
        self.act_intensities = act("Select &intensities (AM/FM)…", self.select_intensities,
                                   QtGui.QKeySequence("Ctrl+I"),
                                   tip="Choose X, Y and/or R intensities of AM/FM spectra")
        self.act_modes = act("File &modes\u2026", self.edit_modes,
                             tip="The kinds of files offered and recognised: add modes from "
                                 "the library or define your own")
        self.act_convert = act("&Convert file units\u2026", self.convert_file, None,
                               tip="Save a copy of the selected file in another unit")
        self.act_save_file = act("Save &file as\u2026", self.save_file_as, None,
                                 tip="Save the selected file under another name")
        self.act_load_project = act("Load &project…", self.load_project_dialog,
                                    QtGui.QKeySequence("Ctrl+Shift+O"),
                                    tip="Load a project (.json)")
        self.act_save_project = act("&Save current project", self.save_project, std("Save"),
                                    icon="disk", tip="Save current project (.json)")
        self.act_save_project_as = act("Save project &as…", self.save_project_as,
                                       QtGui.QKeySequence("Ctrl+Shift+S"))
        self.act_save_fig = act("Save &figure…", self.save_figure,
                                QtGui.QKeySequence("Ctrl+E"), icon="camera",
                                tip="Save figure (png, pdf, svg)")
        self.act_quit = act("&Quit", self.close, std("Quit"))

        self.act_rescale = act("&Rescale plot", self.rescale, QtGui.QKeySequence("Ctrl+R"),
                               icon="rescale", tip="Rescale the plot to all plotted spectra")
        self.act_vscale = act("Rescale &vertically", self.rescale_vertical,
                              QtGui.QKeySequence("Ctrl+Shift+R"), icon="vscale",
                              tip="Fit the vertical scale to the displayed frequency range")
        self.act_range = act("Select ran&ge…", self.select_range_dialog,
                             QtGui.QKeySequence("Ctrl+G"), icon="range",
                             tip="Select minimum and maximum frequency")
        self.act_stack = act("S&tack / overlap", self.toggle_stack, QtGui.QKeySequence("Ctrl+T"),
                             icon="stack", tip="Toggle stacked / overlapped plots")
        self.act_stack.setCheckable(True)
        self.act_stack_type = act("Stack per t&ype", self.toggle_stack_type,
                                  QtGui.QKeySequence("Ctrl+Shift+T"), icon="stacktype",
                                  tip="Stack per file type (e.g. catalogs / AM/FM), files of "
                                      "the same type overlapped. Clicks: catalogs above "
                                      "\u2192 catalogs below \u2192 overlapped")
        self.act_stack_type.setCheckable(True)
        self.stacktype_icons = {False: make_icon("stacktype", color),
                                True: make_icon("stacktype_below", color)}
        self.act_cat_below = act("&Catalogs below the spectra", self.toggle_cat_below,
                                 tip="Stacked plots: catalog panel(s) below the spectra "
                                     "(default: above)")
        self.act_cat_below.setCheckable(True)
        self._icon_color = color
        self.tool = None             # Clean duplicates / Baseline tab currently shown
        self.act_norm_view = act("&Normalize in the current view", self.toggle_norm_view,
                                 QtGui.QKeySequence("Ctrl+N"), icon="normalize",
                                 tip="Each displayed curve from the bottom to the top of the "
                                     "window (min to max in the current view) / back to normal")
        self.act_norm_view.setCheckable(True)
        self.act_shift = act("S&hift curves vertically", self.toggle_shift_mode,
                             QtGui.QKeySequence("Ctrl+H"), icon="shift",
                             tip="Click a curve on the plot and drag it up or down")
        self.act_shift.setCheckable(True)
        self.act_reset_view = act("Reset &view", self.reset_view, QtGui.QKeySequence("Ctrl+0"),
                                  icon="reset",
                                  tip="Full range, no normalization, no vertical shifts")
        self.act_units = act("Next plot &unit", self.cycle_plot_unit, QtGui.QKeySequence("Ctrl+U"),
                             tip="Plot units: MHz \u2192 GHz \u2192 THz \u2192 cm-1 \u2192 \u00b5m "
                                 "\u2192 nm")
        self.act_average = act("&Average\u2026", lambda: self.manipulate(AverageDialog),
                               icon="average", tip="Average spectra (weighted or not)")
        self.act_smooth = act("&Smooth / resample\u2026", lambda: self.manipulate(SmoothDialog),
                              icon="smooth", tip="Smooth spectra over several points, or "
                              "resample them with fewer points")
        self.act_sort = act("&Reorder by increasing frequency\u2026",
                            lambda: self.manipulate(SortDialog),
                            tip="Put the points in increasing frequency order (DFG scans)")
        self.act_concat = act("&Concatenate\u2026", lambda: self.manipulate(ConcatenateDialog),
                              icon="concat", tip="Concatenate spectral portions")
        self.act_cut = act("C&ut\u2026", lambda: self.manipulate(CutDialog),
                           icon="cut", tip="Cut a frequency range")
        self.undo_stack, self.redo_stack = [], []
        self.act_undo = act("Undo", self.undo, std("Undo"), tip="Undo the last manipulation")
        self.act_redo = act("Redo", self.redo, std("Redo"), tip="Redo the last undone manipulation")
        self.act_base = act("&Baseline correction\u2026",
                            lambda: self.open_tool(self.base_panel), icon="baseline",
                            tip="Baseline correction")
        self.act_dupl = act("Clean &duplicates\u2026",
                            lambda: self.open_tool(self.dup_panel), icon="duplicates",
                            tip="Keep or average the spectra that overlap, region by region")
        self.act_cal_func = act("Calibrate using a &function\u2026", lambda: self.manipulate(FunctionCalDialog),
                                icon="calfunc",
                                tip="Calibrate the frequencies: add a constant or X' = f(x)")
        self.act_cal_ref = act("Calibrate using &reference(s)\u2026", lambda: self.open_tool(self.cal_panel),
                               icon="calref",
                               tip="Calibrate the frequencies with reference lines (peak finder, "
                                   "fit)")
        self.act_identify = act("&Identify peak\u2026", lambda on: self.set_identify_mode(on),
                                QtGui.QKeySequence("Ctrl+Shift+I"), icon="identify",
                                tip="Click on a peak: its frequency and the lines of "
                                    "Splatalogue (mm-wave) or HITRAN (FT-IR) around it")
        self.act_identify.setCheckable(True)
        self.act_fit = act("Line profile &fit\u2026", lambda: self.open_tool(self.fit_panel),
                           icon="fit", tip="Fit one or more line profiles (Gaussian, Lorentzian, "
                                           "Voigt, Blackman-Harris, Doppler doublets) on the "
                                           "selected spectrum")
        self.act_trans_abs = act("&Transmittance \u21c4 absorbance\u2026",
                                 lambda: self.manipulate(TransAbsDialog), icon="transabs",
                                 tip="Convert transmittance into absorbance (negative values "
                                     "removed first) or absorbance into transmittance")
        self.act_sim = act("Si&mulate catalog spectrum\u2026", lambda: self.open_tool(self.sim_panel),
                           icon="simulate",
                           tip="Spectrum simulated from a catalog (Gaussian / Doppler profiles)")
        self.act_calc = act("Ca&lculator\u2026", lambda: self.manipulate(CalculatorDialog),
                            icon="calc", tip="Add, subtract, multiply or divide the Y values "
                                             "by a number or by another file")
        self.act_line = act("&Straight line\u2026", lambda: self.manipulate(LineDialog),
                            icon="line", tip="Replace the points of a window by a straight line")
        self.style_icons = {st: make_icon(f"style_{st}", color) for st in PLOT_STYLES}
        self.act_style = act("Line / scatter / &both", self.cycle_plot_style,
                             QtGui.QKeySequence("Ctrl+L"), icon="style_line",
                             tip="Plot style: line \u2192 scatter \u2192 scatter + line")

    def _build_menus(self):
        mb = self.menuBar()
        m = mb.addMenu("&Files")
        m.addAction(self.act_load)
        m.addAction(self.act_intensities)
        m.addAction(self.act_convert)
        m.addAction(self.act_modes)
        self.ftir_menu = m.addMenu("FT-IR &type")
        self.ftir_menu.setToolTipsVisible(True)
        group = QtGui.QActionGroup(self) if hasattr(QtGui, "QActionGroup") \
            else QtWidgets.QActionGroup(self)
        self.ftir_actions = {}
        for k in FTIR_KINDS:
            a = QAction(FTIR_LABEL[k], self)
            a.setCheckable(True)
            a.triggered.connect(lambda _c=False, k=k: self.set_ftir_kind(k))
            group.addAction(a)
            self.ftir_menu.addAction(a)
            self.ftir_actions[k] = a
        self.ftir_menu.setEnabled(False)
        m.addAction(self.act_save_file)
        m.addSeparator()
        m.addAction(self.act_load_project)
        m.addAction(self.act_save_project)
        m.addAction(self.act_save_project_as)
        m.addSeparator()
        m.addAction(self.act_save_fig)
        m.addSeparator()
        m.addAction(self.act_quit)

        m = mb.addMenu("&Display")
        m.addAction(self.act_rescale)
        m.addAction(self.act_vscale)
        m.addAction(self.act_range)
        m.addAction(self.act_stack)
        m.addAction(self.act_stack_type)
        m.addAction(self.act_cat_below)
        m.addAction(self.act_style)
        m.addSeparator()
        m.addAction(self.act_norm_view)
        m.addAction(self.act_shift)
        m.addAction(self.act_reset_view)
        m.addSeparator()
        units = m.addMenu("Plot &units")
        group_cls = getattr(QtGui, "QActionGroup", None) or QtWidgets.QActionGroup
        group = group_cls(self)
        self.unit_actions = {}
        for u in PLOT_UNIT_CYCLE:
            a = QAction(u, self)
            a.setCheckable(True)
            a.triggered.connect(lambda _=False, u=u: self.unit_box.setCurrentText(u))
            group.addAction(a)
            units.addAction(a)
            self.unit_actions[u] = a
        units.addSeparator()
        units.addAction(self.act_units)

        m = mb.addMenu("&Manipulate")
        m.addAction(self.act_undo)
        m.addAction(self.act_redo)
        m.addSeparator()
        for a in (self.act_average, self.act_smooth, self.act_concat, self.act_cut,
                  self.act_line, self.act_sort):
            m.addAction(a)
        m.addSeparator()
        for a in (self.act_calc, self.act_dupl, self.act_base):
            m.addAction(a)
        m.addSeparator()
        m.addAction(self.act_sim)
        m.addSeparator()
        m.addAction(self.act_cal_func)
        m.addAction(self.act_cal_ref)
        m.addSeparator()
        m.addAction(self.act_trans_abs)
        self._update_undo_actions()

        m = mb.addMenu("&Analyze")
        m.addAction(self.act_identify)
        m.addAction(self.act_fit)

    def _build_toolbar(self):
        tb = self.addToolBar("Main")
        tb.setObjectName("main_toolbar")
        tb.setMovable(False)
        tb.setIconSize(QtCore.QSize(26, 26))
        tb.addAction(self.act_load)
        tb.addAction(self.act_save_project)
        tb.addAction(self.act_save_fig)
        tb.addWidget(self._gray_separator())
        tb.addAction(self.act_rescale)
        tb.addAction(self.act_vscale)
        tb.addAction(self.act_range)
        tb.addAction(self.act_stack)
        tb.addAction(self.act_stack_type)
        tb.addAction(self.act_style)
        tb.addAction(self.act_units)
        tb.addAction(self.act_norm_view)
        tb.addAction(self.act_shift)
        tb.addAction(self.act_reset_view)
        tb.addWidget(self._gray_separator())
        for a in (self.act_average, self.act_smooth, self.act_concat, self.act_cut, self.act_line):
            tb.addAction(a)
        tb.addWidget(self._gray_separator())
        for a in (self.act_calc, self.act_dupl, self.act_base):
            tb.addAction(a)
        tb.addWidget(self._gray_separator())
        tb.addAction(self.act_sim)
        tb.addWidget(self._gray_separator())
        tb.addAction(self.act_cal_func)
        tb.addAction(self.act_cal_ref)
        tb.addAction(self.act_trans_abs)
        tb.addWidget(self._gray_separator())
        tb.addAction(self.act_identify)
        tb.addAction(self.act_fit)

    @staticmethod
    def _gray_separator():
        holder = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(holder)
        lay.setContentsMargins(6, 3, 6, 3)
        line = QtWidgets.QFrame()
        line.setFixedWidth(1)
        line.setStyleSheet("background-color: #9a9a9a;")
        lay.addWidget(line)
        return holder

    def _build_central(self):
        splitter = QtWidgets.QSplitter(qenum(Qt, "Orientation", "Horizontal"))
        self.setCentralWidget(splitter)

        # ---------------- left panel: tabs, each one scrollable
        self.left_tabs = QtWidgets.QTabWidget()
        scrolls = []

        def add_tab(title):
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(qenum(Qt, "ScrollBarPolicy", "ScrollBarAlwaysOff"))
            page = QtWidgets.QWidget()
            scroll.setWidget(page)
            self.left_tabs.addTab(scroll, title)
            scrolls.append((scroll, page))
            return QtWidgets.QVBoxLayout(page)

        # tab 1: files
        lv = add_tab("Files")

        # files
        g = QtWidgets.QGroupBox("Files")
        gl = QtWidgets.QVBoxLayout(g)
        # "Files": the working files; "Processed": files hidden after a manipulation
        self.list_tabs = QtWidgets.QTabWidget()
        self.file_list = QtWidgets.QListWidget()
        self.proc_list = QtWidgets.QListWidget()
        for lst in (self.file_list, self.proc_list):
            lst.setMinimumHeight(140)
            lst.setTextElideMode(qenum(Qt, "TextElideMode", "ElideMiddle"))
            lst.setHorizontalScrollBarPolicy(qenum(Qt, "ScrollBarPolicy", "ScrollBarAlwaysOff"))
            lst.itemChanged.connect(self._on_item_changed)
            lst.currentRowChanged.connect(lambda r, lst=lst: self._on_row_changed(lst, r))
            lst.setContextMenuPolicy(qenum(Qt, "ContextMenuPolicy", "CustomContextMenu"))
            lst.customContextMenuRequested.connect(lambda pos, lst=lst: self._list_menu(lst, pos))
        self.file_list.setItemDelegate(
            OriginDelegate(self.file_list, make_icon("reset", self._icon_color)))
        self.proc_list.setItemDelegate(OriginDelegate(self.proc_list, QtGui.QIcon()))
        self.file_list.viewport().installEventFilter(self)
        self.list_tabs.addTab(self.file_list, "Files")
        self.list_tabs.addTab(self.proc_list, "Processed")
        self.list_tabs.setTabToolTip(1, "Files hidden after a manipulation "
                                        "(right-click: bring back to the main list)")
        self.list_tabs.currentChanged.connect(lambda _i: self._on_list_tab())
        gl.addWidget(self.list_tabs)
        row = QtWidgets.QHBoxLayout()
        for text, tip, slot in (("Load…", "Load files", self.load_files_dialog),
                                ("Remove", "Remove selected file", self.remove_selected),
                                ("▲", "Move up", lambda: self.move_selected(-1)),
                                ("▼", "Move down", lambda: self.move_selected(1))):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            if len(text) == 1:
                b.setFixedWidth(32)
            b.clicked.connect(slot)
            row.addWidget(b)
        gl.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        for text, tip, visible in (("Select all", "Display all files", True),
                                   ("Unselect all", "Hide all files", False)):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, v=visible: self.set_all_visible(v))
            row.addWidget(b)
        gl.addLayout(row)
        lv.addWidget(g)

        # selected file
        self.sel_group = QtWidgets.QGroupBox("Selected file")
        f = QtWidgets.QFormLayout(self.sel_group)
        self.sel_path = QtWidgets.QLabel()
        self.sel_path.setWordWrap(True)
        self.sel_path.setSizePolicy(qenum(QtWidgets.QSizePolicy, "Policy", "Ignored"),
                                    qenum(QtWidgets.QSizePolicy, "Policy", "Preferred"))
        self.sel_path.setTextInteractionFlags(qenum(Qt, "TextInteractionFlag", "TextSelectableByMouse"))
        # file name, and its full path only on demand (it takes a lot of room)
        file_row = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(file_row)
        hl.setContentsMargins(0, 0, 0, 0)
        self.sel_name = QtWidgets.QLabel()
        self.sel_name.setWordWrap(True)
        self.sel_name.setSizePolicy(qenum(QtWidgets.QSizePolicy, "Policy", "Ignored"),
                                    qenum(QtWidgets.QSizePolicy, "Policy", "Preferred"))
        self.sel_name.setTextInteractionFlags(qenum(Qt, "TextInteractionFlag",
                                                    "TextSelectableByMouse"))
        self.path_btn = QtWidgets.QToolButton()
        self.path_btn.setText("Path")
        self.path_btn.setCheckable(True)
        self.path_btn.setToolTip("Show / hide the full path")
        self.path_btn.toggled.connect(self.sel_path.setVisible)
        hl.addWidget(self.sel_name, 1)
        hl.addWidget(self.path_btn, 0, qenum(Qt, "AlignmentFlag", "AlignTop"))
        f.addRow("File:", file_row)
        f.addRow(self.sel_path)
        self.sel_path.setVisible(False)
        self.sel_label = QtWidgets.QLineEdit()
        self.sel_label.editingFinished.connect(self._on_sel_label)
        f.addRow("Label:", self.sel_label)
        self.sel_kind = QtWidgets.QComboBox()
        fill_kind_combo(self.sel_kind)
        self.sel_kind.currentIndexChanged.connect(self._on_sel_kind)
        f.addRow("Type:", self.sel_kind)
        self.sel_ftir = QtWidgets.QComboBox()
        for k in FTIR_KINDS:
            self.sel_ftir.addItem(FTIR_LABEL[k], k)
        self.sel_ftir.setToolTip("Quantity of the FT-IR spectrum (also in the Files menu)")
        self.sel_ftir.currentIndexChanged.connect(
            lambda i: self.set_ftir_kind(self.sel_ftir.itemData(i)))
        self.sel_ftir_label = QtWidgets.QLabel("FT-IR type:")
        f.addRow(self.sel_ftir_label, self.sel_ftir)
        self.sel_unit = QtWidgets.QComboBox()
        self.sel_unit.addItems([RAW_X] + UNITS)
        self.sel_unit.currentTextChanged.connect(self._on_sel_unit)
        unit_row = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(unit_row)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.addWidget(self.sel_unit, 1)
        convert_btn = QtWidgets.QPushButton("Convert\u2026")
        convert_btn.setToolTip("Save a copy of this file in another unit "
                               "(kHz, MHz, GHz, THz, cm-1, \u00b5m, nm)")
        convert_btn.clicked.connect(self.convert_file)
        hl.addWidget(convert_btn)
        f.addRow("File unit:", unit_row)
        self.sel_yunit = QtWidgets.QComboBox()
        self.sel_yunit.addItems(["auto"] + Y_UNITS)
        self.sel_yunit.setToolTip("Intensity unit; auto = from the file type or header")
        self.sel_yunit.currentTextChanged.connect(
            lambda u: self._set_sel_attr("yunit", None if u == "auto" else u))
        f.addRow("Y unit:", self.sel_yunit)
        self.sel_peaks = QtWidgets.QComboBox()
        for text, key in PEAK_STYLES:
            self.sel_peaks.addItem(text, key)
        self.sel_peaks.setToolTip(
            "Peak list: vertical lines at the centers over the whole height; sticks from 0 "
            "to the fitted amplitude (own scale, on the right); or sticks from the fitted "
            "baseline to the top of each peak (over the spectrum, same scale)")
        self.sel_peaks.currentIndexChanged.connect(
            lambda i: self._set_sel_attr("peak_style", self.sel_peaks.itemData(i)))
        self.sel_peaks_label = QtWidgets.QLabel("Show peaks as:")
        f.addRow(self.sel_peaks_label, self.sel_peaks)
        # DFG: which columns are plotted
        self.sel_xcol = QtWidgets.QComboBox()
        self.sel_ycol = QtWidgets.QComboBox()
        self.sel_xcol.setToolTip("Column plotted on the X axis (a frequency column is converted "
                                 "to the plot unit, other columns are plotted as they are)")
        self.sel_ycol.setToolTip("Column plotted on the Y axis")
        for box in (self.sel_xcol, self.sel_ycol):
            box.setMaxVisibleItems(20)
        self.sel_xcol.currentTextChanged.connect(self._on_sel_columns)
        self.sel_ycol.currentTextChanged.connect(self._on_sel_columns)
        self.sel_xcol_label = QtWidgets.QLabel("X column:")
        self.sel_ycol_label = QtWidgets.QLabel("Y column:")
        f.addRow(self.sel_xcol_label, self.sel_xcol)
        f.addRow(self.sel_ycol_label, self.sel_ycol)
        self.dfg_all_check = QtWidgets.QCheckBox("Same columns for all files")
        self.dfg_all_check.setToolTip("Use the same X and Y columns for every loaded file "
                                      "having these columns")
        self.dfg_all_check.toggled.connect(lambda on: on and self._on_sel_columns())
        f.addRow(self.dfg_all_check)
        # AM/FM intensities of the first demodulation as toggle buttons, then a
        # gear button opening the full dialog (second demodulation, angles)
        int_row = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(int_row)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(3)
        self.int_buttons = {}
        for c in ("X1", "Y1", "R1", "|R1|"):
            b = QtWidgets.QToolButton()
            b.setText(c.replace("1", ""))
            b.setCheckable(True)
            b.setMinimumWidth(34)
            b.setStyleSheet("QToolButton:checked { background-color: palette(highlight);"
                            " color: palette(highlighted-text); border-radius: 3px; }")
            b.setToolTip({"X1": "X projection", "Y1": "Y projection",
                          "R1": "R = X cos \u03b1 + Y sin \u03b1 (\u03b1 estimated from the data)",
                          "|R1|": "|R| = \u221a(X\u00b2 + Y\u00b2)"}[c])
            b.toggled.connect(lambda on, c=c: self._on_int_toggled(c, on))
            hl.addWidget(b)
            self.int_buttons[c] = b
        self.int_gear = QtWidgets.QToolButton()
        self.int_gear.setIcon(make_icon(
            "gear", self.palette().color(qenum(QtGui.QPalette, "ColorRole", "WindowText"))))
        self.int_gear.setToolTip("All intensities and angles\u2026 (Ctrl+I)")
        self.int_gear.clicked.connect(self.select_intensities)
        hl.addWidget(self.int_gear)
        hl.addStretch()
        f.addRow("Intensities:", int_row)
        self.int_row = int_row
        self.sel_color = QtWidgets.QPushButton()
        self.sel_color.clicked.connect(self._on_sel_color)
        f.addRow("Color:", self.sel_color)
        self.sel_scale = QtWidgets.QDoubleSpinBox()
        self.sel_scale.setRange(-1e9, 1e9)
        self.sel_scale.setDecimals(4)
        self.sel_scale.setSingleStep(0.1)
        self.sel_scale.setKeyboardTracking(False)
        self.sel_scale.valueChanged.connect(lambda v: self._set_sel_attr("scale", v))
        f.addRow("Scale factor:", self.sel_scale)
        self.sel_offset = QtWidgets.QDoubleSpinBox()
        self.sel_offset.setRange(-1e12, 1e12)
        self.sel_offset.setDecimals(4)
        self.sel_offset.setKeyboardTracking(False)
        self.sel_offset.valueChanged.connect(lambda v: self._set_sel_attr("offset", v))
        f.addRow("Vertical offset:", self.sel_offset)
        lv.addWidget(self.sel_group)
        self.sel_group.setEnabled(False)
        lv.addStretch()

        # tab 2: display parameters
        lv = add_tab("Display parameters")

        # plot parameters
        g = QtWidgets.QGroupBox("Plot")
        f = QtWidgets.QFormLayout(g)
        self.unit_box = QtWidgets.QComboBox()
        self.unit_box.addItems(UNITS)
        self.unit_box.setCurrentText(self.display_unit)
        self.unit_box.currentTextChanged.connect(self._on_display_unit)
        f.addRow("Display unit:", self.unit_box)
        self.ylabel_edit = QtWidgets.QLineEdit(self.ylabel)
        self.ylabel_edit.setClearButtonEnabled(True)
        self.ylabel_edit.setToolTip("Leave empty for the automatic label (depends on the file types)")
        self.ylabel_edit.editingFinished.connect(self._on_ylabel)
        self.ylabel_edit.textChanged.connect(lambda t: t or self._on_ylabel())  # clear button
        f.addRow("Y label:", self.ylabel_edit)
        self.lw_spin = QtWidgets.QDoubleSpinBox()
        self.lw_spin.setRange(0.1, 10)
        self.lw_spin.setSingleStep(0.25)
        self.lw_spin.setValue(self.linewidth)
        self.lw_spin.valueChanged.connect(lambda v: self._set_param("linewidth", v))
        f.addRow("Line width:", self.lw_spin)
        self.style_box = QtWidgets.QComboBox()
        for st in PLOT_STYLES:
            self.style_box.addItem(PLOT_STYLE_LABEL[st], st)
        self.style_box.currentIndexChanged.connect(
            lambda i: self.set_plot_style(self.style_box.itemData(i)))
        f.addRow("Plot style:", self.style_box)
        self.marker_box = QtWidgets.QComboBox()
        for name, code in MARKERS:
            self.marker_box.addItem(f"{name}  ({code})", code)
        self.marker_box.setCurrentIndex(self.marker_box.findData(self.marker))
        self.marker_box.currentIndexChanged.connect(
            lambda i: self._set_param("marker", self.marker_box.itemData(i)))
        f.addRow("Marker:", self.marker_box)
        self.ms_spin = QtWidgets.QDoubleSpinBox()
        self.ms_spin.setRange(0.5, 30)
        self.ms_spin.setSingleStep(0.5)
        self.ms_spin.setValue(self.marker_size)
        self.ms_spin.valueChanged.connect(lambda v: self._set_param("marker_size", v))
        f.addRow("Marker size:", self.ms_spin)
        self.me_spin = QtWidgets.QDoubleSpinBox()
        self.me_spin.setRange(0.0, 10)
        self.me_spin.setSingleStep(0.25)
        self.me_spin.setValue(self.marker_edge)
        self.me_spin.valueChanged.connect(lambda v: self._set_param("marker_edge", v))
        f.addRow("Marker line width:", self.me_spin)
        self._update_style_widgets()
        self.fs_spin = QtWidgets.QDoubleSpinBox()
        self.fs_spin.setRange(4, 48)
        self.fs_spin.setDecimals(1)
        self.fs_spin.setValue(self.font_size)
        self.fs_spin.valueChanged.connect(lambda v: self._set_param("font_size", v))
        f.addRow("Font size:", self.fs_spin)
        self.norm_check = QtWidgets.QCheckBox("Normalize to maximum intensity")
        self.norm_check.toggled.connect(lambda v: self._set_param("normalize", v))
        f.addRow(self.norm_check)
        self.norm_view_check = QtWidgets.QCheckBox("Normalize in the current view")
        self.norm_view_check.setToolTip("Each curve stretched over the window height: its "
                                        "minimum at the bottom, its maximum at the top, "
                                        "in the displayed range (updated after zooming)")
        self.norm_view_check.toggled.connect(lambda v: self.set_norm_view(v))
        f.addRow(self.norm_view_check)
        lv.addWidget(g)

        # frequency range
        g = QtWidgets.QGroupBox("Frequency range")
        f = QtWidgets.QFormLayout(g)
        self.xmin_spin = make_freq_spin(self.display_unit)
        self.xmax_spin = make_freq_spin(self.display_unit)
        self.xmin_spin.editingFinished.connect(self._on_range_edited)
        self.xmax_spin.editingFinished.connect(self._on_range_edited)
        self.xmin_label = QtWidgets.QLabel()
        self.xmax_label = QtWidgets.QLabel()
        f.addRow(self.xmin_label, self.xmin_spin)
        f.addRow(self.xmax_label, self.xmax_spin)
        b = QtWidgets.QPushButton("Rescale to all data")
        b.clicked.connect(self.rescale)
        f.addRow(b)
        lv.addWidget(g)
        self._update_range_labels()

        lv.addStretch()

        # tabs 3 and 4: tools working in the main plot
        self.dup_panel = CleanDuplicatesPanel(self)
        add_tab("Duplicates").addWidget(self.dup_panel)
        self.base_panel = CorrectBaselinePanel(self)
        add_tab("Baseline").addWidget(self.base_panel)
        self.sim_panel = SimulateCatalogPanel(self)
        add_tab("Simulate").addWidget(self.sim_panel)
        self.cal_panel = CalibrateRefPanel(self)
        add_tab("Calibrate").addWidget(self.cal_panel)
        self.tool_tabs = {2: self.dup_panel, 3: self.base_panel, 4: self.sim_panel,
                          5: self.cal_panel}
        self.fit_panel = LineFitPanel(self)
        add_tab("Fit").addWidget(self.fit_panel)
        self.tool_tabs[self.left_tabs.count() - 1] = self.fit_panel
        self.left_tabs.setTabToolTip(self.left_tabs.count() - 1, "Line profile fits")
        self.left_tabs.setTabVisible(self.left_tabs.count() - 1, False)
        self.fit_panel._files_sig = None
        self.identify_panel = IdentifyPanel(self)      # not a tool: the plot stays the normal one
        add_tab("Identify").addWidget(self.identify_panel)
        self.identify_tab = self.left_tabs.count() - 1
        self.left_tabs.setTabToolTip(self.identify_tab, "Identify peaks (Splatalogue, HITRAN)")
        self.left_tabs.setTabVisible(self.identify_tab, False)
        self.left_tabs.setTabToolTip(5, "Frequency calibration with reference lines")
        self.left_tabs.setTabToolTip(4, "Simulate a spectrum from a catalog")
        for i in self.tool_tabs:          # tool tabs appear only while the tool is used
            self.left_tabs.setTabVisible(i, False)
        for panel in self.tool_tabs.values():
            panel._files_sig = None
        self.left_tabs.setTabToolTip(2, "Clean duplicates")
        self.left_tabs.setTabToolTip(3, "Baseline correction")
        self.left_tabs.currentChanged.connect(self._on_tab_changed)
        for w in (self.sel_label, self.ylabel_edit):
            w.setMinimumWidth(80)
        self.left_tabs.setMinimumWidth(
            max(page.minimumSizeHint().width() for _, page in scrolls)
            + scrolls[0][0].verticalScrollBar().sizeHint().width() + 12)
        splitter.addWidget(self.left_tabs)

        # ---------------- right panel: the figure
        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)
        self.nav = PlotNavigationToolbar(self.canvas, right, home=self.home_view)
        self.canvas.mpl_connect("button_press_event", self._on_mouse_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.canvas.mpl_connect("button_release_event", self._on_mouse_release)
        rv.addWidget(self.canvas, 1)
        rv.addWidget(self.nav)
        # below the plots: the results of a tool tab (fit table), plots : results = 3 : 1
        self.plot_split = QtWidgets.QSplitter(qenum(Qt, "Orientation", "Vertical"))
        self.plot_split.addWidget(right)
        self.below_plot = QtWidgets.QWidget()
        self._below_layout = QtWidgets.QVBoxLayout(self.below_plot)
        self._below_layout.setContentsMargins(4, 0, 4, 4)
        self.plot_split.addWidget(self.below_plot)
        self.plot_split.setStretchFactor(0, 3)
        self.plot_split.setStretchFactor(1, 1)
        self.plot_split.setChildrenCollapsible(False)
        self.below_plot.hide()
        self._below_widget = None
        splitter.addWidget(self.plot_split)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 940])

        # Esc cancels a mouse range selection
        esc = QAction(self)
        esc.setShortcut(QtGui.QKeySequence("Esc"))
        esc.triggered.connect(self._cancel_span)
        self.addAction(esc)

    # ------------------------------------------------------------- helpers
    def schedule_redraw(self):
        self._redraw_timer.start()

    def _update_title(self):
        name = os.path.basename(self.project_path) if self.project_path else "untitled"
        self.setWindowTitle(f"{APP_NAME} — {name}")

    def _last_dir(self):
        return self.settings.value("last_dir", os.path.expanduser("~"))

    def _remember_dir(self, path):
        self.settings.setValue("last_dir", os.path.dirname(os.path.abspath(path)))

    def _next_color(self, pending=()):
        """First color not used by the loaded files nor by `pending` (files
        created but not added yet)."""
        used = {f.color for f in list(self.files) + list(pending)}
        for c in COLORS:
            if c not in used:
                return c
        return COLORS[(len(self.files) + len(pending)) % len(COLORS)]

    @staticmethod
    def _item_tooltip(f):
        tip = f"{KIND_LABEL[f.kind]} ({f.unit})"
        if f.kind == "amfm":
            tip += ": " + (", ".join(f.channels_shown) or "no intensity selected")
        if f.kind == "cpmmw" and getattr(f, "cp_info", None):
            tip += ": " + cpmmw_summary(f.cp_info)
        return f"{tip}\n{f.path}"

    def current_file(self):
        return self._current if self._current in self.files else None

    def _list_of(self, f):
        return self.proc_list if f.processed else self.file_list

    def _file_of_item(self, item):
        i = item.data(qenum(Qt, "ItemDataRole", "UserRole")) if item is not None else None
        return self.files[i] if isinstance(i, int) and 0 <= i < len(self.files) else None

    def _item_of(self, f):
        lst = self._list_of(f)
        for row in range(lst.count()):
            if self._file_of_item(lst.item(row)) is f:
                return lst.item(row)
        return None

    def _has_origin(self, f):
        return any(g in self.files for g in f.sources)

    def _refresh_list(self, select=None):
        """Rebuild the two lists. select: a file, an index in self.files, or None
        (keep the current file)."""
        if isinstance(select, int) and not isinstance(select, bool):
            select = self.files[max(0, min(select, len(self.files) - 1))] if self.files else None
        elif select is None:
            select = self.current_file()
        checked = qenum(Qt, "CheckState", "Checked")
        unchecked = qenum(Qt, "CheckState", "Unchecked")
        for lst in (self.file_list, self.proc_list):
            lst.blockSignals(True)
            lst.clear()
        for i, f in enumerate(self.files):
            item = QtWidgets.QListWidgetItem(color_swatch(f.color, f.kind), f.label)
            item.setFlags(item.flags() | qenum(Qt, "ItemFlag", "ItemIsUserCheckable"))
            item.setCheckState(checked if f.visible else unchecked)
            item.setToolTip(self._item_tooltip(f))
            item.setData(qenum(Qt, "ItemDataRole", "UserRole"), i)
            item.setData(ORIGIN_ROLE, self._has_origin(f) and not f.processed)
            self._color_item(item, f)
            self._list_of(f).addItem(item)
        for lst in (self.file_list, self.proc_list):
            lst.blockSignals(False)
        self.list_tabs.setTabText(1, f"Processed ({self.proc_list.count()})")
        if select not in self.files:
            select = next((f for f in self.files if not f.processed),
                          self.files[0] if self.files else None)
        self._select_file(select)

    def _select_file(self, f):
        """Make f the selected file (in its list) and show its settings."""
        self._current = f
        if f is not None:
            lst, item = self._list_of(f), self._item_of(f)
            if item is not None:
                lst.blockSignals(True)
                lst.setCurrentItem(item)
                lst.blockSignals(False)
            if self.list_tabs.currentWidget() is not lst:
                self.list_tabs.blockSignals(True)
                self.list_tabs.setCurrentWidget(lst)
                self.list_tabs.blockSignals(False)
        self._show_file_settings(f)

    def _on_row_changed(self, lst, row):
        f = self._file_of_item(lst.item(row)) if row >= 0 else None
        if f is not None:
            self._current = f
            self._show_file_settings(f)

    def _on_list_tab(self):
        lst = self.list_tabs.currentWidget()
        f = self._file_of_item(lst.currentItem()) or self._file_of_item(lst.item(0))
        if f is not None:
            self._select_file(f)

    # ---- Show / Restore original, Processed list
    def _origin_menu(self, f):
        menu = QtWidgets.QMenu(self)
        srcs = [g for g in f.sources if g in self.files]
        n = f" ({len(srcs)} files)" if len(srcs) > 1 else ""
        shown = all(g.visible for g in srcs)
        a = menu.addAction(("Hide original" if shown else "Show original") + n)
        a.setToolTip(", ".join(g.label for g in srcs))
        a.triggered.connect(lambda: self.show_original(f, not shown))
        menu.addAction("Restore original" + n).triggered.connect(
            lambda: self.restore_original(f))
        return menu

    def show_original(self, f, on=True):
        """Display (or hide) the file(s) f was produced from, next to it."""
        for g in f.sources:
            if g in self.files:
                g.visible = on
        self._refresh_list(select=f)
        self.redraw()

    def restore_original(self, f):
        """Put the original file(s) back in the main list; f goes to Processed."""
        srcs = [g for g in f.sources if g in self.files]
        for g in srcs:
            g.processed, g.visible = False, True
        f.processed, f.visible = True, False
        self._refresh_list(select=srcs[0] if srcs else None)
        self.redraw()
        self.statusBar().showMessage(f"Original restored; {f.label} moved to Processed", 5000)

    def bring_back(self, f):
        f.processed, f.visible = False, True
        self._refresh_list(select=f)
        self.redraw()

    def _list_menu(self, lst, pos):
        f = self._file_of_item(lst.itemAt(pos))
        if f is None:
            return
        self._select_file(f)
        if lst is self.proc_list:
            menu = QtWidgets.QMenu(self)
            menu.addAction("Bring back to the main list").triggered.connect(
                lambda: self.bring_back(f))
        elif self._has_origin(f):
            menu = self._origin_menu(f)
        else:
            return
        menu.exec(lst.viewport().mapToGlobal(pos))

    def eventFilter(self, obj, event):
        """Click on the icon on the right of a result file: Show / Restore original."""
        if (obj is self.file_list.viewport()
                and event.type() == qenum(QtCore.QEvent, "Type", "MouseButtonPress")
                and event.button() == qenum(Qt, "MouseButton", "LeftButton")):
            pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
            item = self.file_list.itemAt(pos)
            if item is not None and item.data(ORIGIN_ROLE):
                right = min(self.file_list.visualItemRect(item).right(),
                            self.file_list.viewport().width() - 1)
                if pos.x() >= right - OriginDelegate.ICON - 6:
                    f = self._file_of_item(item)
                    self._select_file(f)
                    self._origin_menu(f).exec(self.file_list.viewport().mapToGlobal(pos))
                    return True
        return super().eventFilter(obj, event)

    @staticmethod
    def _color_item(item, f):
        """Files hidden because they were processed (averaged, cut...): light gray name."""
        if f.processed and not f.visible:
            item.setForeground(QtGui.QBrush(QtGui.QColor("lightgray")))
        else:
            item.setData(qenum(Qt, "ItemDataRole", "ForegroundRole"), None)   # default color

    # ------------------------------------------------------------- list / selection
    def _on_item_changed(self, item):
        f = self._file_of_item(item)
        if f is not None:
            f.visible = item.checkState() == qenum(Qt, "CheckState", "Checked")
            lst = item.listWidget()
            lst.blockSignals(True)
            self._color_item(item, f)
            lst.blockSignals(False)
            # the "Selected file" settings follow the file whose box was just clicked
            if f is not self._current:
                self._select_file(f)
            self.schedule_redraw()

    def _show_file_settings(self, f):
        self.sel_group.setEnabled(f is not None)
        name = "" if f is None else f.label if len(f.label) <= 40 else f.label[:37] + "\u2026"
        self.sel_group.setTitle(f"Selected file: {name}" if name else "Selected file")
        widgets = (self.sel_label, self.sel_kind, self.sel_ftir, self.sel_unit, self.sel_yunit,
                   self.sel_scale, self.sel_offset)
        for w in widgets:
            w.blockSignals(True)
        is_amfm = f is not None and f.kind == "amfm"
        self.int_row.setEnabled(is_amfm)
        for c, b in self.int_buttons.items():
            b.blockSignals(True)
            b.setChecked(is_amfm and c in f.channels_shown)
            b.blockSignals(False)
        if f is None:
            self.sel_path.setText("")
            self.sel_name.setText("")
            self.sel_label.setText("")
            self.sel_color.setStyleSheet("")
        else:
            # zero-width spaces let the long path wrap after separators and underscores
            self.sel_path.setText(f.path.replace(os.sep, os.sep + "\u200b").replace("_", "_\u200b"))
            self.sel_path.setToolTip(f.path)
            self.sel_name.setText(os.path.basename(f.path).replace("_", "_\u200b"))
            self.sel_name.setToolTip(f.path)
            self.sel_label.setText(f.label)
            fill_kind_combo(self.sel_kind, extra=choice_kind(f.kind))
            self.sel_kind.blockSignals(True)
            self.sel_kind.setCurrentIndex(max(0, self.sel_kind.findData(choice_kind(f.kind))))
            self.sel_kind.blockSignals(False)
            self.sel_ftir.setCurrentIndex(max(0, self.sel_ftir.findData(f.kind)))
            self._show_sel_unit(f)
            self.sel_yunit.setCurrentText(f.yunit or "auto")
            self.sel_yunit.setEnabled(f.kind not in ("catalog", "peaks"))
        is_peaks = f is not None and f.kind == "peaks"
        self.sel_peaks.setVisible(is_peaks)
        self.sel_peaks_label.setVisible(is_peaks)
        if is_peaks:
            self.sel_peaks.blockSignals(True)
            self.sel_peaks.setCurrentIndex(max(0, self.sel_peaks.findData(f.peak_style)))
            self.sel_peaks.blockSignals(False)
        show_dfg = f is not None and bool(f.columns)
        for w in (self.sel_xcol, self.sel_ycol, self.sel_xcol_label, self.sel_ycol_label,
                  self.dfg_all_check):
            w.setVisible(show_dfg)
        for box, current in ((self.sel_xcol, f.xcol if show_dfg else None),
                             (self.sel_ycol, f.ycol if show_dfg else None)):
            box.blockSignals(True)
            box.clear()
            if show_dfg:
                for key, name, unit, _v in f.columns:
                    box.addItem(f"{name} ({unit})" if unit else name, key)
                box.setCurrentIndex(box.findData(current))
            box.blockSignals(False)
        if f is not None:
            self.sel_scale.setValue(f.scale)
            self.sel_offset.setValue(f.offset)
            self.sel_color.setStyleSheet(f"background-color: {f.color};")
            self.sel_color.setText(f.color)
        else:
            self.sel_color.setText("")
        for w in widgets:
            w.blockSignals(False)
        self._update_ftir_widgets(f)

    def _set_sel_attr(self, attr, value):
        f = self.current_file()
        if f is not None:
            setattr(f, attr, value)
            self.schedule_redraw()

    def _on_sel_label(self):
        f = self.current_file()
        if f is not None and self.sel_label.text() != f.label:
            f.label = self.sel_label.text()
            self._refresh_list(select=self.current_file())
            self.schedule_redraw()

    def _update_ftir_widgets(self, f=False):
        if not hasattr(self, "ftir_menu"):      # called before the menus exist
            return
        f = self.current_file() if f is False else f
        ftir = f is not None and f.kind in FTIR_KINDS
        self.sel_ftir.setVisible(ftir)
        self.sel_ftir_label.setVisible(ftir)
        self.ftir_menu.setEnabled(ftir)
        for k, a in self.ftir_actions.items():
            a.setChecked(ftir and f.kind == k)

    def set_ftir_kind(self, kind):
        """Transmission / transmittance / absorbance of the selected FT-IR file
        (same data, other quantity and axis label)."""
        f = self.current_file()
        if f is None or f.kind not in FTIR_KINDS or kind not in FTIR_KINDS:
            self._update_ftir_widgets()
            return
        if f.kind != kind:
            f.kind = kind
            self._refresh_list(select=f)
            self.schedule_redraw()
        self._update_ftir_widgets()

    def edit_modes(self, checked=None):
        dlg = ModesDialog(self)
        if dialog_accepted(dlg):
            apply_modes(dlg.cfg)
            self._show_file_settings(self.current_file())
            n = len(dlg.cfg["active"]) - len(MODES.ALWAYS)
            self.statusBar().showMessage(f"File modes saved: {n} mode(s) besides Spectrum.", 5000)

    def _on_sel_kind(self, idx):
        f = self.current_file()
        new = self.sel_kind.itemData(idx)
        if f is None or new is None or new == choice_kind(f.kind):
            return
        old, old_unit = f.kind, f.unit
        f.kind = ftir_kind(f.path) if new == "ftir" else new
        f.unit = f.given_unit = default_unit(f.path, f.kind)
        try:
            f.load()
        except Exception as e:  # noqa: BLE001
            f.kind, f.unit = old, old_unit
            f.given_unit = old_unit
            QtWidgets.QMessageBox.warning(self, "Read error",
                                          f"Cannot read {f.path} as {KIND_LABEL[new]}:\n{e}")
        self._refresh_list(select=self.current_file())
        self.schedule_redraw()

    def save_file_as(self, checked=None):
        """Save the selected file under another name; it then refers to the new file."""
        f = self.current_file()
        if f is None:
            QtWidgets.QMessageBox.information(self, "Save file as", "Select a file first.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save file as", f.path)
        if not path or os.path.abspath(path) == f.path:
            return
        try:
            shutil.copyfile(f.path, path)
        except OSError as e:
            QtWidgets.QMessageBox.critical(self, "Save file as", f"Cannot save:\n{e}")
            return
        old = os.path.basename(f.path)
        f.path = os.path.abspath(path)
        if f.label == old:
            f.label = os.path.basename(path)
        self._refresh_list(select=self.current_file())
        self.statusBar().showMessage(f"Saved as {f.path}", 5000)

    def convert_file(self):
        f = self.current_file()
        if f is None:
            QtWidgets.QMessageBox.information(self, "Convert file units", "Select a file first.")
            return
        if f.xraw:
            QtWidgets.QMessageBox.information(self, "Convert file units",
                                              "The X column of this file is not a frequency.")
            return
        dlg = ConvertDialog(f, self)
        if not dialog_accepted(dlg):
            return
        dst, out = dlg.target.currentText(), dlg.path.text().strip()
        if not out:
            return
        if os.path.abspath(out) == f.path:
            QtWidgets.QMessageBox.warning(self, "Convert file units",
                                          "Choose another name: the original file is kept.")
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            write_converted(f, dst, out)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Convert file units", f"Cannot convert:\n{e}")
            return
        self.statusBar().showMessage(f"Converted file saved to {out}", 5000)
        if dlg.load_new.isChecked():
            g = DataFile(out, f.kind, dst, color=self._next_color(), yunit=f.yunit,
                         channels_shown=f.channels_shown,
                         xcol=(f"{f.column(f.xcol)[1]}({dst})" if is_column_kind(f.kind)
                               else None),
                         ycol=f.ycol)
            try:
                g.load()
            except Exception as e:  # noqa: BLE001
                QtWidgets.QMessageBox.warning(self, "Convert file units",
                                              f"Saved, but cannot load it back:\n{e}")
                return
            self.files.append(g)
            self._refresh_list(select=len(self.files) - 1)
            self.redraw()

    def _on_sel_columns(self, _text=None):
        f = self.current_file()
        if f is None or not f.columns:
            return
        xcol, ycol = self.sel_xcol.currentData(), self.sel_ycol.currentData()
        if xcol is None or ycol is None:
            return
        x_changed = xcol != f.xcol
        targets = [f]
        if self.dfg_all_check.isChecked():
            targets += [g for g in self.files if g.columns and g is not f]
        for g in targets:   # files without one of these columns keep their own choice
            keys = [c[0] for c in g.columns]
            x_changed |= xcol in keys and xcol != g.xcol
            g.set_columns(xcol if xcol in keys else g.xcol, ycol if ycol in keys else g.ycol)
        self._show_sel_unit(f)
        if x_changed:              # a different X quantity: show its full range
            self.xrange_mhz = None
        self._refresh_list(select=self.current_file())
        self.redraw()

    def _show_sel_unit(self, f):
        """File unit: the frequency unit of X; a column without a unit in its
        header (e.g. "wn_mean") is plotted as raw values or given a unit."""
        self.sel_unit.blockSignals(True)
        self.sel_unit.setCurrentText(RAW_X if f.xraw else f.unit)
        self.sel_unit.setEnabled(not f.xraw or bool(f.columns))
        self.sel_unit.setToolTip(
            "The X column is not known as a frequency: plotted as it is. Choose its unit "
            "(e.g. cm-1) to use it as a frequency axis." if f.xraw else
            "Unit of the X values in the file (choose another one if it is wrong)")
        self.sel_unit.blockSignals(False)

    def _on_sel_unit(self, unit):
        f = self.current_file()
        if f is None:
            return
        if f.columns:                 # a column of a table: remembered for this column
            if unit == RAW_X:
                f.col_units.pop(f.xcol, None)
            else:
                f.col_units[f.xcol] = unit
            if unit != RAW_X:
                f.given_unit = unit
            f.set_columns(f.xcol, f.ycol)
            self.xrange_mhz = None
            self._show_sel_unit(f)
        elif unit != RAW_X:
            f.unit = unit
            f.given_unit = unit
        else:
            self._show_sel_unit(f)
            return
        self._refresh_list(select=self.current_file())
        self.schedule_redraw()

    def _on_sel_color(self):
        f = self.current_file()
        if f is None:
            return
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(f.color), self, "File color")
        if c.isValid():
            f.color = c.name()
            self._refresh_list(select=self.current_file())
            self.schedule_redraw()

    def _on_int_toggled(self, channel, on):
        f = self.current_file()
        if f is None or f.kind != "amfm":
            return
        shown = set(f.channels_shown)
        (shown.add if on else shown.discard)(channel)
        f.channels_shown = [c for c in AMFM_CHANNELS if c in shown]
        item = self._item_of(f)
        item.setToolTip(self._item_tooltip(f))
        if on and not f.visible:   # asking for an intensity of a hidden file shows it
            item.setCheckState(qenum(Qt, "CheckState", "Checked"))
            self.statusBar().showMessage(f"{f.label} is now displayed", 4000)
        self.schedule_redraw()

    def select_intensities(self):
        amfm = [g for g in self.files if g.kind == "amfm"]
        if not amfm:
            QtWidgets.QMessageBox.information(
                self, "Select intensities", "No AM/FM spectrum is loaded.")
            return
        f = self.current_file()
        if f is None or f.kind != "amfm":
            f = amfm[0]
        saved = [(g, list(g.channels_shown), list(g.angles)) for g in amfm]
        dlg = IntensitiesDialog(f, len(amfm), self)

        def apply():  # live preview: the plot follows the dialog
            for g, shown, angles in saved:  # undo "apply to all" if it was unticked
                g.channels_shown, g.angles = list(shown), list(angles)
            f.angles = dlg.angles(f.angles)
            targets = amfm if dlg.apply_all.isChecked() else [f]
            for g in targets:
                g.channels_shown = [c for c in dlg.channels() if c in g.available_channels()]
            self.schedule_redraw()

        dlg.changed.connect(apply)
        if not dialog_accepted(dlg):
            for g, shown, angles in saved:
                g.channels_shown, g.angles = shown, angles
        self._refresh_list(select=self.current_file())
        self.redraw()

    def set_all_visible(self, visible):
        processed = self.list_tabs.currentWidget() is self.proc_list   # the list shown
        for f in self.files:
            if f.processed == processed:
                f.visible = visible
        self._refresh_list(select=self.current_file())
        self.redraw()

    # ------------------------------------------------------------- tool tabs
    def _files_signature(self):
        return tuple(id(f) for f in self.files)

    def set_below_plot(self, widget):
        """Show `widget` (a tool's results) below the plots, 3 : 1, or nothing (None)."""
        if widget is self._below_widget:
            self.below_plot.setVisible(widget is not None)
            return
        if self._below_widget is not None:
            self._below_layout.removeWidget(self._below_widget)
            self._below_widget.hide()
        self._below_widget = widget
        if widget is None:
            self.below_plot.hide()
            return
        self._below_layout.addWidget(widget)
        widget.show()
        self.below_plot.show()
        h = sum(self.plot_split.sizes()) or self.plot_split.height()
        if h > 0:
            self.plot_split.setSizes([3 * h // 4, h - 3 * h // 4])

    def _open_panel(self, panel):
        panel.open()
        panel._files_sig = self._files_signature()

    def _on_tab_changed(self, index):
        panel = self.tool_tabs.get(index)
        if panel is not None:
            if self.shift_mode:
                self.act_shift.setChecked(False)
                self.toggle_shift_mode()
            self.tool = panel
            self.set_below_plot(getattr(panel, "below_plot", None))
            if not panel.active or panel._files_sig != self._files_signature():
                self._open_panel(panel)
            else:
                panel.draw()
        elif self.tool is not None:     # back to the normal plot (the tool keeps its state)
            self.tool = None
            self.set_below_plot(None)
            self.redraw()

    def open_tool(self, panel):
        if panel in (self.base_panel, self.cal_panel, self.fit_panel) and \
                not dependencies.installed("scipy"):
            QtWidgets.QMessageBox.warning(self, APP_NAME, dependencies.missing_message("scipy"))
            return
        if panel is self.sim_panel:
            if not any(f.kind == "catalog" for f in self.files):
                QtWidgets.QMessageBox.information(self, "Simulate", "Load a catalog first.")
                return
        elif panel in (self.cal_panel, self.fit_panel):
            f = self.current_file()
            if f is None or f.kind in NOT_TRACES:
                QtWidgets.QMessageBox.information(self, "Calibrate",
                                                  "Select the spectrum to calibrate in the "
                                                  "Files list first.")
                return
        elif not any(f.kind not in NOT_TRACES for f in self.files):
            QtWidgets.QMessageBox.information(self, "Manipulate", "Load spectra first.")
            return
        index = next(i for i, p in self.tool_tabs.items() if p is panel)
        self.left_tabs.setTabVisible(index, True)
        if self.left_tabs.currentIndex() == index:
            self._on_tab_changed(index)
        else:
            self.left_tabs.setCurrentIndex(index)

    def tool_finished(self, panel, commit):
        """Finish (commit=True) or Cancel of a tool tab."""
        if commit and not panel.prepare():
            return
        panel.close_tool()
        self.tool = None
        self.set_below_plot(None)
        self.left_tabs.blockSignals(True)
        self.left_tabs.setCurrentIndex(0)
        index = next(i for i, p in self.tool_tabs.items() if p is panel)
        self.left_tabs.setTabVisible(index, False)       # hidden again once done
        self.left_tabs.blockSignals(False)
        if commit:
            self.commit(panel)
        else:
            self.redraw()

    # host interface used by the tool panels
    def to_display(self, x):
        return from_mhz(x, self.display_unit)

    def from_display(self, x):
        return to_mhz(x, self.display_unit)

    def xlabel(self):
        return UNIT_AXIS_LABEL[self.display_unit]

    def current_key(self, panel):
        cur = self.current_file()
        return next((k for k, f in panel.file_of.items() if f is cur), None)

    def manipulate(self, dialog_cls):
        """Run a Manipulate dialog, then commit its results."""
        if not any(f.kind not in ("catalog", "peaks") for f in self.files):
            QtWidgets.QMessageBox.information(self, "Manipulate", "Load spectra first.")
            return
        dlg = dialog_cls(self)
        if dialog_accepted(dlg):
            self.commit(dlg)

    def commit(self, dlg):
        """Write the result file(s) of a dialog or tool, load them and hide the
        original files (one undoable action)."""
        if not (dlg.results or dlg.selected()) or (dlg.single_output and not dlg.results):
            return      # nothing produced (a one-result tool never only hides files)
        # after processing, show the full (zoomed out) plot, or the window of the result
        self.xrange_mhz = getattr(dlg, "result_view", None)
        results = list(dlg.results)
        if dlg.single_output:   # the user may have changed the name
            f, x, ch, header, _p = results[0]
            results[0] = (f, x, ch, header, dlg.path.text().strip())
        existing = [p for f, *_r, p in results if os.path.exists(p) and p != f.path]
        if existing and QtWidgets.QMessageBox.question(
                self, "Manipulate", "Overwrite?\n" + "\n".join(existing)) != \
                qenum(QtWidgets.QMessageBox, "StandardButton", "Yes"):
            return
        # undo record: file contents before / after, files added, files hidden
        record = {"name": dlg.windowTitle(), "disk": {}, "added": [], "hidden": []}

        def save():          # worker thread: no Qt here
            for *_r, path in results:
                record["disk"][path] = [read_bytes(path), None]
            for f, x, ch, header, path in results:
                names = [n for n in ("X1", "Y1", "X2", "Y2") if n in ch] \
                    if f.kind == "amfm" and "X1" in ch else ["I"]
                try:
                    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                    M.write_table(path, units_header(header, f, kind_of_result(f, ch, dlg)),
                                  from_mhz(x, f.unit), ch, names)
                except OSError as e:
                    raise OSError(f"Cannot save {path}:\n{e}") from None
                record["disk"][path][1] = read_bytes(path)
        n_points = sum(len(r[1]) for r in results)
        try:
            self.run_busy(f"Saving {len(results)} file(s), {n_points:,} points\u2026", save)
        except OSError as e:
            QtWidgets.QMessageBox.critical(self, "Manipulate", str(e))
            return
        new, edited = [], []
        sources_of = getattr(dlg, "result_sources", None)
        for i, (f, x, ch, header, path) in enumerate(results):
            srcs = (sources_of[i] if sources_of else
                    list(dlg.selected()) if dlg.single_output else [f])
            (edited if path == f.path else new).append((f, path, "X1" in ch, srcs))
        self.statusBar().showMessage("Saved " + ", ".join(
            os.path.basename(r[1]) for r in new + edited), 6000)
        errors = []
        result_yunit = getattr(dlg, "result_yunit", None)
        result_kind = getattr(dlg, "result_kind", None)
        for f, _path, _cols, _srcs in edited:   # edited in place: reload, keep its display settings
            if result_yunit:
                f.yunit = result_yunit
            if result_kind and f.kind != "amfm" and result_kind != "simulation":
                f.kind, f.yunit = result_kind, None      # e.g. a transmittance now
        errors += [e for _f, e in self.run_busy("Reloading the edited file(s)\u2026", self._load_all,
                                                [r[0] for r in edited]) if e]
        self.push_undo(record)
        if not dlg.load_check.isChecked():
            self._refresh_list(select=self.current_file())
            self.redraw()
            if errors:
                QtWidgets.QMessageBox.warning(self, "Manipulate", "\n".join(errors))
            return
        made = []
        for f, path, amfm_columns, srcs in new:
            kind = kind_of_result(f, {"X1": 1} if amfm_columns else {}, dlg)
            if getattr(dlg, "result_kind", None):
                yunit = None
            elif kind in ("amfm", "cpmmw") or kind.startswith("ftir"):
                yunit = f.yunit
            else:                 # spectra, DFG and calculator results: two columns
                u = main_series(f)[1]
                yunit = f.yunit or (u if u != ARB else None)
            g = DataFile(path, kind, f.unit, color=self._next_color(made),
                         yunit=result_yunit or yunit,
                         channels_shown=f.channels_shown if kind == "amfm" else None,
                         angles=f.angles if kind == "amfm" else None)
            g.sources = [h for h in srcs if h is not g]
            made.append(g)
        for g, err in self.run_busy("Loading the result(s)\u2026", self._load_all, made):
            if err:
                errors.append(err)
                continue
            self.files.append(g)
            record["added"].append(g)
        for f in dlg.selected():
            if f.path not in record["disk"] and f.visible:   # files edited in place stay shown
                record["hidden"].append(f)
                f.visible = False
                f.processed = True
        self._refresh_list(select=len(self.files) - 1 if new else self.current_file())
        self.redraw()
        if errors:
            QtWidgets.QMessageBox.warning(self, "Manipulate", "\n".join(errors))

    def keep_peak_list(self, panel):
        """Fit tab, Keep and close: write the fitted lines as a peak list next to
        the spectrum (Processed folder) and add it to the files (vertical lines);
        the spectrum stays as it is. False: not saved (the tab stays open)."""
        src = panel.file
        path = panel.default_peaks_path()
        if os.path.exists(path) and QtWidgets.QMessageBox.question(
                self, "Keep the peak list", f"Overwrite?\n{path}") != \
                qenum(QtWidgets.QMessageBox, "StandardButton", "Yes"):
            return False
        yunit = (panel.spec or {}).get("yunit")
        line = (f"{M.HISTORY} Units: x {panel.unit()}"
                + (f", y {yunit}" if yunit and yunit != ARB else "") + "; type: peaks")
        before = read_bytes(path)
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            panel.write_peak_list(path, [line])
        except (OSError, ValueError) as e:
            QtWidgets.QMessageBox.critical(self, "Keep the peak list", f"Cannot save {path}:\n{e}")
            return False
        record = {"name": "Keep peak list", "disk": {path: [before, read_bytes(path)]},
                  "added": [], "hidden": []}
        g = next((h for h in self.files if h.path == os.path.abspath(path)), None)
        if g is not None:                    # already in the list: read again
            g.unit = panel.unit()
            errors = [e for _f, e in self._load_all([g]) if e]
        else:
            g = DataFile(path, "peaks", panel.unit(), color=self._next_color(), yunit=None)
            g.label = f"{src.label} peaks" if src is not None else g.label
            g.sources = [src] if src is not None else []
            errors = [e for _f, e in self._load_all([g]) if e]
            if not errors:
                self.files.append(g)
                record["added"].append(g)
        self.push_undo(record)
        self._refresh_list(select=src if src in self.files else None)
        self.statusBar().showMessage(f"Peak list saved: {path}", 6000)
        if errors:
            QtWidgets.QMessageBox.warning(self, "Keep the peak list", "\n".join(errors))
        return True

    def run_busy(self, text, func, *args):
        """Run func(*args) in a worker thread so that the window keeps answering
        (no "not responding" from the system); a "please wait" window appears
        when it takes longer than 0.3 s. Returns its result or raises its error.
        func must not touch Qt widgets."""
        box = {"done": False, "result": None, "error": None}

        def work():
            try:
                box["result"] = func(*args)
            except BaseException as e:  # noqa: BLE001  (re-raised below)
                box["error"] = e
            finally:
                box["done"] = True
        th = threading.Thread(target=work, daemon=True)
        th.start()
        th.join(0.3)
        if not box["done"]:
            wait = QtWidgets.QProgressDialog(self)
            wait.setWindowTitle(APP_NAME)
            wait.setLabelText(text)
            wait.setRange(0, 0)                      # busy indicator
            wait.setCancelButton(None)
            wait.setMinimumDuration(0)
            wait.setWindowModality(qenum(Qt, "WindowModality", "WindowModal"))
            wait.show()
            QtWidgets.QApplication.setOverrideCursor(
                QtGui.QCursor(qenum(Qt, "CursorShape", "WaitCursor")))
            try:
                while not box["done"]:
                    QtWidgets.QApplication.processEvents()
                    th.join(0.03)
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
                wait.close()
                wait.deleteLater()
        if box["error"] is not None:
            raise box["error"]
        return box["result"]

    @staticmethod
    def _load_all(files):
        """Load DataFiles (worker thread): [(file, error message or None)]."""
        out = []
        for f in files:
            try:
                f.load()
                out.append((f, None))
            except Exception as e:  # noqa: BLE001
                out.append((f, f"{os.path.basename(f.path)}: {e}"))
        return out

    # ------------------------------------------------------------- undo / redo
    def push_undo(self, record):
        self.undo_stack.append(record)
        self.redo_stack.clear()
        self._update_undo_actions()

    def _update_undo_actions(self):
        for act, stack, word in ((self.act_undo, self.undo_stack, "Undo"),
                                 (self.act_redo, self.redo_stack, "Redo")):
            act.setEnabled(bool(stack))
            act.setText(f"{word} {stack[-1]['name']}" if stack else word)

    def _apply_record(self, record, undo):
        """Put files on disk and in the list back to the state before (undo) or
        after (redo) a manipulation."""
        errors = []
        for path, (before, after) in record["disk"].items():
            content = before if undo else after
            try:
                if content is None:
                    if os.path.exists(path):
                        os.remove(path)          # the action had created this file
                else:
                    with open(path, "wb") as fh:
                        fh.write(content)
            except OSError as e:
                errors.append(f"{path}: {e}")
        for g in record["added"]:
            if undo and g in self.files:
                self.files.remove(g)
            elif not undo and g not in self.files:
                self.files.append(g)
        for f in record["hidden"]:
            f.visible = undo
            f.processed = not undo
        for f in self.files:                     # files edited in place: reload
            if f.path in record["disk"] and os.path.exists(f.path):
                try:
                    f.load()
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{os.path.basename(f.path)}: {e}")
        self._refresh_list(select=self.current_file())
        self.redraw()
        self.statusBar().showMessage(f"{'Undone' if undo else 'Redone'}: {record['name']}", 4000)
        if errors:
            QtWidgets.QMessageBox.warning(self, "Undo" if undo else "Redo", "\n".join(errors))

    def undo(self, checked=None):
        if self.undo_stack:
            record = self.undo_stack.pop()
            self._apply_record(record, undo=True)
            self.redo_stack.append(record)
            self._update_undo_actions()

    def redo(self, checked=None):
        if self.redo_stack:
            record = self.redo_stack.pop()
            self._apply_record(record, undo=False)
            self.undo_stack.append(record)
            self._update_undo_actions()

    def remove_selected(self):
        f = self.current_file()
        if f is not None:
            i = self.files.index(f)
            del self.files[i]
            self._refresh_list(select=min(i, len(self.files) - 1) if self.files else None)
            self.schedule_redraw()

    def move_selected(self, step):
        """Move the selected file up / down within its list."""
        f = self.current_file()
        if f is None:
            return
        group = [g for g in self.files if g.processed == f.processed]
        j = group.index(f) + step
        if 0 <= j < len(group):
            a, b = self.files.index(f), self.files.index(group[j])
            self.files[a], self.files[b] = self.files[b], self.files[a]
            self._refresh_list(select=f)
            self.schedule_redraw()

    def keyPressEvent(self, event):
        if event.key() == qenum(Qt, "Key", "Key_Delete") and (
                self.file_list.hasFocus() or self.proc_list.hasFocus()):
            self.remove_selected()
        else:
            super().keyPressEvent(event)

    # ------------------------------------------------------------- plot params
    def _set_param(self, name, value):
        setattr(self, name, value)
        self.schedule_redraw()

    def _on_ylabel(self):
        self._set_param("ylabel", self.ylabel_edit.text())

    def cycle_plot_unit(self, checked=None):
        u = self.display_unit
        nxt = PLOT_UNIT_CYCLE[(PLOT_UNIT_CYCLE.index(u) + 1) % len(PLOT_UNIT_CYCLE)] \
            if u in PLOT_UNIT_CYCLE else PLOT_UNIT_CYCLE[0]
        self.unit_box.setCurrentText(nxt)

    def _update_unit_widgets(self):
        """Toolbar button shows the current plot unit; menu entry checked."""
        u = self.display_unit
        self.act_units.setIcon(make_text_icon(UNIT_ICON_TEXT.get(u, u), self._icon_color))
        nxt = PLOT_UNIT_CYCLE[(PLOT_UNIT_CYCLE.index(u) + 1) % len(PLOT_UNIT_CYCLE)] \
            if u in PLOT_UNIT_CYCLE else PLOT_UNIT_CYCLE[0]
        self.act_units.setToolTip(f"Plot unit: {u} (click for {nxt})")
        for name, a in self.unit_actions.items():
            a.setChecked(name == u)

    def _on_display_unit(self, unit):
        self.display_unit = unit
        if any(f.xraw for f in self.files if f.visible):
            self.xrange_mhz = None       # raw X values: their MHz equivalent changed
        self._update_unit_widgets()
        dec = UNIT_DECIMALS[unit]
        for s in (self.xmin_spin, self.xmax_spin):
            s.setDecimals(dec)
        self._update_range_labels()
        self.redraw()

    def _update_range_labels(self):
        shown = [f for f in self.files if f.visible and f.kind not in ("catalog", "peaks")
                 and f.freq.size]
        units = {f.column(f.xcol)[2] or "" for f in shown if f.xraw}
        unit = self.display_unit
        if shown and all(f.xraw for f in shown):     # e.g. temperature scans
            unit = units.pop() if len(units) == 1 else "X"
        self.xmin_label.setText(f"Minimum ({unit}):" if unit else "Minimum:")
        self.xmax_label.setText(f"Maximum ({unit}):" if unit else "Maximum:")

    def _set_range_spins(self, lo, hi):
        for s, v in ((self.xmin_spin, lo), (self.xmax_spin, hi)):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)

    def _on_range_edited(self):
        lo, hi = self.xmin_spin.value(), self.xmax_spin.value()
        if lo == hi:
            return
        new = range_to_mhz(lo, hi, self.display_unit)
        if self.xrange_mhz is None or not np.allclose(new, self.xrange_mhz):
            self.xrange_mhz = new
            self.schedule_redraw()

    def _on_xlim_changed(self, ax):
        """Keep the range fields in sync with zoom/pan from the navigation toolbar."""
        if self._rendering:
            return
        lo, hi = ax.get_xlim()
        self.xrange_mhz = range_to_mhz(lo, hi, self.display_unit)
        self._set_range_spins(min(lo, hi), max(lo, hi))

    # ------------------------------------------------------------- display actions
    def rescale(self):
        self.xrange_mhz = None
        self.redraw()

    def home_view(self):
        """Home button: the full spectral range (of the tool tab, when one is open)."""
        if self.tool is not None:
            try:
                self.tool.draw(rescale=True)
            except TypeError:                   # panels that always draw everything
                self.tool.draw()
            self.nav.push_current()     # (previous goes back to the zoomed view)
            self.canvas.draw_idle()
            return
        self.rescale()

    def rescale_vertical(self):
        """Fit each plot vertically to the data inside the displayed frequency range."""
        if not self._axes:
            return
        if self.norm_view:       # the normalization itself depends on the view
            self.redraw()
            return
        self.nav.push_current()  # so the toolbar's back arrow can undo it
        fit_ylim(self._assignments, *self.current_xlim())
        self.canvas.draw_idle()

    # ------------------------------------------------------------- normalization / shift
    def set_norm_view(self, on):
        self.norm_view = bool(on)
        for w in (self.act_norm_view, self.norm_view_check):
            w.blockSignals(True)
            w.setChecked(self.norm_view)
            w.blockSignals(False)
        self.statusBar().showMessage(
            "Normalized in the current view" if on else "Normal view", 3000)
        self.redraw()

    def toggle_norm_view(self, checked=None):
        self.set_norm_view(self.act_norm_view.isChecked())

    def reset_view(self, checked=None):
        """Full range, no normalization, no vertical shift."""
        self.xrange_mhz = None
        self.normalize = False
        for f in self.files:
            f.offset = 0.0
            f.norm_offset = 0.0
        self.norm_check.blockSignals(True)
        self.norm_check.setChecked(False)
        self.norm_check.blockSignals(False)
        self._show_file_settings(self.current_file())   # offset field
        self.set_norm_view(False)
        self.statusBar().showMessage("View reset", 3000)

    def toggle_shift_mode(self, checked=None):
        self.shift_mode = self.act_shift.isChecked()
        if self.shift_mode:
            if self.nav.mode:          # leave zoom/pan so the clicks reach the curves
                (self.nav.zoom if "zoom" in str(self.nav.mode) else self.nav.pan)()
            self.canvas.setCursor(QtGui.QCursor(qenum(Qt, "CursorShape", "SizeVerCursor")))
            self.statusBar().showMessage("Shift: click a curve and drag it up or down "
                                         "(click the icon again to stop)")
        else:
            self.canvas.unsetCursor()
            self.statusBar().clearMessage()

    def set_identify_mode(self, on):
        """Analyze > Identify peak: clicks on the plot pick a peak."""
        self.identify_mode = bool(on)
        if self.act_identify.isChecked() != self.identify_mode:
            self.act_identify.blockSignals(True)
            self.act_identify.setChecked(self.identify_mode)
            self.act_identify.blockSignals(False)
        if on:
            if self.shift_mode:
                self.act_shift.trigger()          # one click mode at a time
            if self.nav.mode:                     # leave zoom / pan
                (self.nav.zoom if "zoom" in str(self.nav.mode) else self.nav.pan)()
            self.left_tabs.setTabVisible(self.identify_tab, True)
            self.left_tabs.setCurrentIndex(self.identify_tab)    # back to the normal plot
            self.canvas.setCursor(QtGui.QCursor(qenum(Qt, "CursorShape", "CrossCursor")))
            self.statusBar().showMessage("Identify peak: click on a peak in the plot.", 8000)
        else:
            self.canvas.unsetCursor()
            self._clear_peak_marker()
            if self.left_tabs.currentIndex() == self.identify_tab:
                self.left_tabs.setCurrentIndex(0)
            self.left_tabs.setTabVisible(self.identify_tab, False)
            self.canvas.draw_idle()

    def _clear_peak_marker(self):
        for a in getattr(self, "_peak_marker", []):
            try:
                a.remove()
            except (ValueError, NotImplementedError, AttributeError):
                pass
        self._peak_marker = []

    def pick_peak(self, event):
        """The peak nearest to the click: on each spectrum curve of the clicked
        axes, the highest (or lowest, for a dip) point within +/- 8 pixels;
        the curve nearest to the click wins."""
        ax = event.inaxes
        if ax is None:
            return None
        inv = ax.transData.inverted()
        x_lo, x_hi = (inv.transform((event.x - 8, event.y))[0],
                      inv.transform((event.x + 8, event.y))[0])
        w_lo, w_hi = (inv.transform((event.x - 60, event.y))[0],
                      inv.transform((event.x + 60, event.y))[0])
        best = None
        for artist, f in self._artist_files.items():
            if artist.axes is not ax or f.kind == "catalog" or not hasattr(artist, "get_xdata"):
                continue
            xd, yd = np.asarray(artist.get_xdata(), float), np.asarray(artist.get_ydata(), float)
            around = (xd >= min(w_lo, w_hi)) & (xd <= max(w_lo, w_hi))
            if not around.any():
                continue
            upward = event.ydata >= np.nanmedian(yd[around])   # peak or dip
            pk = peak_on_line(xd, yd, x_lo, x_hi, upward)
            if pk is None:
                continue
            dist = abs(ax.transData.transform(pk)[1] - event.y)
            if best is None or dist < best[0]:
                best = (dist, f, pk, ax)
        return best

    def _identify_click(self, event):
        best = self.pick_peak(event)
        if best is None:
            self.statusBar().showMessage("No spectrum point near the click.", 5000)
            return
        _d, f, (x, y), ax = best
        if f.xraw:
            self.statusBar().showMessage("The X axis of this file is not a frequency.", 5000)
            return
        self._clear_peak_marker()
        self._peak_marker = [ax.axvline(x, color="red", linewidth=0.8, linestyle="--"),
                             ax.plot([x], [y], "v" if y >= event.ydata else "^",
                                     color="red", markersize=8)[0]]
        self.canvas.draw_idle()
        x_mhz = float(to_mhz(np.array([x]), self.display_unit)[0])
        if f in self.files:
            self._select_file(f)
        self.identify_panel.set_peak(f, x_mhz)
        self.left_tabs.setCurrentIndex(self.identify_tab)

    def _on_mouse_press(self, event):
        if getattr(self, "identify_mode", False) and event.button == 1 and self.tool is None:
            self._press = (event.x, event.y)        # a click without moving picks (on release),
            return                                  # also with the zoom / pan tool on
        if self.tool is not None or not self.shift_mode or event.button != 1 or self.nav.mode:
            return
        for artist, f in reversed(list(self._artist_files.items())):   # topmost first
            if artist.contains(event)[0]:
                ax = artist.axes
                y0 = ax.transData.inverted().transform((event.x, event.y))[1]
                orig = (artist.get_ydata().copy() if hasattr(artist, "get_ydata")
                        else [seg.copy() for seg in artist.get_segments()])
                self._drag = {"artist": artist, "file": f, "ax": ax, "y0": y0,
                              "orig": orig, "dy": 0.0}
                if f in self.files:
                    self._select_file(f)
                self.statusBar().showMessage(f"Shifting {f.label}")
                return

    def _on_mouse_move(self, event):
        d = self._drag
        if d is None or event.x is None:
            return
        y = d["ax"].transData.inverted().transform((event.x, event.y))[1]
        d["dy"] = y - d["y0"]
        a = d["artist"]
        if hasattr(a, "set_ydata"):
            a.set_ydata(d["orig"] + d["dy"])
        else:
            a.set_segments([seg + [0, d["dy"]] for seg in d["orig"]])
        self.canvas.draw_idle()

    def _on_mouse_release(self, event):
        if self.tool is not None:
            return
        press, self._press = getattr(self, "_press", None), None
        if getattr(self, "identify_mode", False) and press is not None and event.button == 1:
            if event.x is not None and abs(event.x - press[0]) < 4 \
                    and abs(event.y - press[1]) < 4:
                self._identify_click(event)
            return
        d, self._drag = self._drag, None
        if d is not None:
            f = d["file"]
            if self.normalize or self.norm_view:
                f.norm_offset += d["dy"]
            else:
                f.offset += d["dy"]
            ylims = [ax.get_ylim() for ax in self._axes]    # keep the vertical scale
            self._show_file_settings(self.current_file())
            self.redraw()
            if len(ylims) == len(self._axes):
                for ax, lim in zip(self._axes, ylims):
                    ax.set_ylim(lim)
                self.canvas.draw_idle()
            self.statusBar().showMessage(
                f"{f.label}: shift {f.norm_offset:.4g} (normalized view)"
                if self.normalize or self.norm_view else
                f"{f.label}: vertical offset {f.offset:.4g}", 4000)
            return
        # normalized in the view: normalize again after a zoom or a pan
        if self.norm_view and self.xrange_mhz != self._rendered_xrange:
            self.schedule_redraw()

    def _set_stack_mode(self, stacked, by_type):
        self.stacked, self.stack_by_type = stacked, by_type
        for a, v in ((self.act_stack, stacked), (self.act_stack_type, by_type)):
            a.blockSignals(True)
            a.setChecked(v)
            a.blockSignals(False)
        mode = "stacked" if stacked else "stacked per type" if by_type else "overlapped"
        self.statusBar().showMessage(f"Plots {mode}", 3000)
        self.redraw()

    def set_plot_style(self, style):
        self.plot_style = style
        self._update_style_widgets()
        self.statusBar().showMessage(f"Plot style: {PLOT_STYLE_LABEL[style]}", 3000)
        self.schedule_redraw()

    def cycle_plot_style(self, checked=None):
        i = PLOT_STYLES.index(self.plot_style)
        self.set_plot_style(PLOT_STYLES[(i + 1) % len(PLOT_STYLES)])

    def _update_style_widgets(self):
        """Keep the combo box, the toolbar icon and the marker settings in sync."""
        self.style_box.blockSignals(True)
        self.style_box.setCurrentIndex(self.style_box.findData(self.plot_style))
        self.style_box.blockSignals(False)
        self.act_style.setIcon(self.style_icons[self.plot_style])
        nxt = PLOT_STYLES[(PLOT_STYLES.index(self.plot_style) + 1) % len(PLOT_STYLES)]
        self.act_style.setToolTip(f"Plot style: {PLOT_STYLE_LABEL[self.plot_style]} "
                                  f"(click for {PLOT_STYLE_LABEL[nxt].lower()})")
        markers = self.plot_style != "line"
        for w in (self.marker_box, self.ms_spin, self.me_spin):
            w.setEnabled(markers)

    def toggle_stack(self, checked=None):
        self._set_stack_mode(self.act_stack.isChecked(), False)

    def toggle_stack_type(self, checked=None):
        """Clicks cycle: stacked per type with the catalogs above -> below -> overlapped."""
        if not self.stack_by_type:
            by_type, self.cat_below = True, False
        elif not self.cat_below:
            by_type, self.cat_below = True, True
        else:
            by_type, self.cat_below = False, False
        self._update_cat_widgets()
        self._set_stack_mode(False, by_type)
        if by_type:
            self.statusBar().showMessage("Stacked per type, catalogs "
                                         + ("below" if self.cat_below else "above"), 3000)

    def toggle_cat_below(self, checked=None):
        self.cat_below = self.act_cat_below.isChecked()
        self._update_cat_widgets()
        self.redraw()

    def _update_cat_widgets(self):
        self.act_stack_type.setIcon(self.stacktype_icons[self.cat_below])
        self.act_cat_below.blockSignals(True)
        self.act_cat_below.setChecked(self.cat_below)
        self.act_cat_below.blockSignals(False)

    def select_range_dialog(self):
        lo, hi = self.current_xlim()
        dlg = RangeDialog(self.display_unit, (lo, hi), self)
        if not dialog_accepted(dlg):
            return
        if dlg.use_mouse:
            self._start_span()
            return
        a, b = dlg.values()
        if a == b:
            return
        self.xrange_mhz = range_to_mhz(a, b, self.display_unit)
        self.redraw()

    def current_xlim(self):
        if self._axes:
            lo, hi = self._axes[0].get_xlim()
            return min(lo, hi), max(lo, hi)
        return 0.0, 1.0

    def _start_span(self):
        if not self._axes:
            return
        self._cancel_span()
        if self.nav.mode:          # leave zoom/pan mode so the drag reaches us
            (self.nav.zoom if "zoom" in str(self.nav.mode) else self.nav.pan)()

        def onselect(a, b):
            self._cancel_span()
            if a != b:
                self.xrange_mhz = range_to_mhz(a, b, self.display_unit)
                self.redraw()

        for ax in self._axes:
            self._span_selectors.append(SpanSelector(
                ax, onselect, "horizontal", useblit=True, interactive=False,
                props=dict(alpha=0.25, facecolor="tab:blue")))
        self.statusBar().showMessage("Drag on the plot to select the frequency range (Esc to cancel)")

    def _cancel_span(self):
        for s in self._span_selectors:
            s.set_active(False)
            s.disconnect_events()
        if self._span_selectors:
            self.statusBar().clearMessage()
            self.canvas.draw_idle()
        self._span_selectors = []

    # ------------------------------------------------------------- drawing
    def redraw(self):
        self._redraw_timer.stop()
        if self.tool is not None:       # a tool tab is shown: it draws the plot
            if self.tool._files_sig != self._files_signature():
                self._open_panel(self.tool)
                self.tool.status.setText("The loaded files changed: the tool was restarted.")
            else:
                self.tool.draw()
            return
        self._cancel_span()
        old_axes = list(self.figure.axes)
        old_space = getattr(self, "_nav_space", None)
        stack = getattr(self.nav, "_nav_stack", None)    # (fig.clear() empties it)
        saved = ([dict(e) for e in stack._elements], stack._pos) \
            if stack is not None and hasattr(stack, "_elements") else None
        self._rendering = True
        try:
            self._axes, self._assignments = self.render(self.figure)
        finally:
            self._rendering = False
        self._nav_space = (self.display_unit, len(self.figure.axes))
        self._carry_nav_history(old_axes, old_space == self._nav_space, saved)
        if self._axes:
            self._axes[0].callbacks.connect("xlim_changed", self._on_xlim_changed)
            self._set_range_spins(*self.current_xlim())
        self._update_range_labels()
        self._rendered_xrange = self.xrange_mhz
        self.canvas.draw_idle()

    def _carry_nav_history(self, old_axes, same_space, saved):
        """The plot was drawn again (new axes; fig.clear() also empties the
        toolbar's history): the views stored for previous / next are put back
        on the new axes when the layout and the unit are the same, otherwise
        forgotten (they would act on axes that are no longer shown)."""
        stack = getattr(self.nav, "_nav_stack", None)
        new_axes = list(self.figure.axes)
        if stack is None or not saved or not saved[0]:
            return
        if not same_space or len(old_axes) != len(new_axes):
            self.nav.update()
            return
        where = {old: new for old, new in zip(old_axes, new_axes)}
        try:
            elements = []
            for views in saved[0]:
                moved = {}
                for ax, (view, _pos) in views.items():
                    nax = where.get(ax)
                    if nax is not None:
                        moved[nax] = (view, (nax.get_position(True).frozen(),
                                             nax.get_position().frozen()))
                if moved:
                    elements.append(weakref.WeakKeyDictionary(moved))
            if len(elements) != len(saved[0]):
                self.nav.update()
                return
            stack._elements[:] = elements
            stack._pos = saved[1]
            self.nav.set_history_buttons()
        except (AttributeError, TypeError, ValueError):
            self.nav.update()

    def render(self, fig):
        """Draw the current state into `fig`.

        Returns (axes, assignments): the data axes and, for each axis, the plotted
        (file, x, y) series used to fit its vertical scale.
        """
        with mpl.rc_context({"font.size": self.font_size}):
            return self._render(fig)

    def _render(self, fig):
        fig.clear()
        dunit = self.display_unit
        DataFile.raw_unit = dunit         # non-frequency X columns: values as they are
        for f in self.files:
            if f.xraw:
                f.unit = dunit
        visible = [f for f in self.files if f.visible and f.freq.size]
        if not visible:
            fig.set_layout_engine(None)
            ax = fig.add_subplot()
            ax.set_axis_off()
            ax.text(0.5, 0.5, "Files › Load spectra / catalogs…  (or drop files here)",
                    ha="center", va="center", color="0.5", transform=ax.transAxes)
            return [], []

        # peak lists: vertical lines over the whole height of the plot (no y scale)
        peak_lists = [f for f in visible if f.kind == "peaks"]
        raw = []  # (file, channel name, index of the channel in the file, x, y, (quantity, unit))
        for f in visible:
            if f.kind == "peaks":
                continue
            x = from_mhz(f.freq_mhz, dunit)
            for j, (name, y) in enumerate(f.series()):
                raw.append((f, name, j, x, y, f.quantity(name)))

        # y label of the spectra (catalogs have their own axis): same quantity and
        # unit -> that label; voltages -> converted to the smallest unit. Stacked
        # per type: one label (and conversion) per type, otherwise one for all.
        def group(f):
            return f.kind if self.stack_by_type else "all"

        groups = {}
        for r in raw:
            if r[0].kind != "catalog":
                groups.setdefault(group(r[0]), []).append(r[5])
        norm = self.normalize or self.norm_view
        info = {g: ("Normalized intensity", {}, True) if norm else common_axis(q)
                for g, q in groups.items()}
        auto_label, factors, shared = info.get("all", ("", {}, True))
        if self.stack_by_type:
            auto_label = "per file type"
        self.auto_ylabel = auto_label
        ylabel = self.ylabel or auto_label

        # catalogs: intensities in 10^(3n) units chosen from the largest intensity
        # of the catalog files, e.g. "Catalog intensity / 10^-6 nm^2 MHz"
        cats = [r[0] for r in raw if r[0].kind == "catalog"]
        cat_label, cat_factor = KIND_QUANTITY["catalog"][0], 1.0
        if cats and not norm:
            mx = max(np.nanmax(np.abs(c.intensity)) for c in cats)
            e = 3 * int(np.floor(np.log10(mx) / 3)) if mx > 0 else 0
            cat_factor = 10.0 ** -e
            units = {CATALOG_UNIT.get(os.path.splitext(c.path)[1].lower()) for c in cats}
            unit = units.pop() if len(units) == 1 else None
            scale = f"10$^{{{e}}}$" if e else ""
            if scale or unit:
                cat_label += " / " + " ".join(t for t in (scale, unit) if t)

        if self.xrange_mhz is not None:
            xlim = range_from_mhz(*self.xrange_mhz, dunit)
        elif raw:
            xlim = (min(np.nanmin(r[3]) for r in raw), max(np.nanmax(r[3]) for r in raw))
        elif peak_lists:
            xs = [from_mhz(f.freq_mhz, dunit) for f in peak_lists]
            lo, hi = min(np.nanmin(v) for v in xs), max(np.nanmax(v) for v in xs)
            pad = 0.05 * (hi - lo) if hi > lo else 0.5
            xlim = (lo - pad, hi + pad)
        else:
            xlim = (0.0, 1.0)
        if xlim[0] == xlim[1]:
            xlim = (xlim[0] - 0.5, xlim[1] + 0.5)

        data = []  # (file, channel name, index of the channel in the file, x, y, own label)
        for f, name, j, x, y, (q, u) in raw:
            if self.norm_view:
                # each curve fills the window: its minimum in the displayed range
                # -> 0 (bottom), its maximum -> 1 (top); the axis adds 5 % margins
                inside = (x >= min(xlim)) & (x <= max(xlim))
                ref = y[inside] if np.any(inside) else y
                lo, hi = np.nanmin(ref), np.nanmax(ref)
                if f.kind == "catalog":   # sticks start at 0: keep 0 at the bottom
                    lo = min(lo, 0.0)
                y = (y - lo) / (hi - lo) if hi > lo else y - lo
            elif norm:
                m = np.nanmax(np.abs(y))
                if m > 0:
                    y = y / m
            elif f.kind == "catalog":
                y = y * cat_factor
            else:
                y = y * info[group(f)][1].get(u, 1.0)
            label = cat_label if f.kind == "catalog" else axis_label(q, u)
            # normal view: scale factor and offset (data units); normalized views:
            # only the shift made while normalized (normalized units)
            f._plot_base = f.norm_offset if norm else f.offset
            y = y + f.norm_offset if norm else y * f.scale + f.offset
            data.append((f, name, j, x, y, label))
        if not data and not peak_lists:
            fig.set_layout_engine(None)
            ax = fig.add_subplot()
            ax.set_axis_off()
            ax.text(0.5, 0.5, "No intensity selected (Files \u203a Select intensities\u2026)",
                    ha="center", va="center", color="0.5", transform=ax.transAxes)
            return [], []

        artists = {}

        def draw(ax, f, name, j, x, y, _label=None):
            label = f"{f.label} {name}" if name else f.label
            if f.kind == "catalog":
                a = ax.vlines(x, f._plot_base, y, colors=f.color, linewidth=self.linewidth,
                              label=label)
            else:
                # several intensities of one AM/FM file: same color, other line styles
                ls = "-" if self.stacked else LINESTYLES[j % len(LINESTYLES)]
                a, = ax.plot(x, y, color=f.color, linewidth=self.linewidth, label=label,
                             linestyle="none" if self.plot_style == "scatter" else ls,
                             marker=None if self.plot_style == "line" else self.marker,
                             markersize=self.marker_size, markeredgewidth=self.marker_edge)
                a.set_pickradius(6)
            artists[a] = f

        def series(items):  # what fit_ylim needs
            return [(d[0], d[3], d[4]) for d in items]

        assignments = []  # (axis, [(f, x, y), ...])
        if (self.stacked or self.stack_by_type) and data:
            def cat_like(f):    # catalogs and the traces simulated from them
                return f.kind in ("catalog", "simulation")

            if self.stack_by_type:   # one panel per file type, in the order of the list
                gkey = lambda f: "catalog" if cat_like(f) else f.kind   # noqa: E731
                kinds = list(dict.fromkeys(gkey(d[0]) for d in data))
                panels = [sorted([d for d in data if gkey(d[0]) == kd],
                                 key=lambda d: d[0].kind != "catalog") for kd in kinds]
            else:
                panels = [[d] for d in data]
            # catalog panel(s) above the spectra (default) or below (stable order)
            panels.sort(key=lambda items: 1 if not cat_like(items[0][0])
                        else (2 if self.cat_below else 0))
            fig.set_layout_engine("constrained", h_pad=0, hspace=0)
            axes = list(fig.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0])
            twins = []
            for ax, items in zip(axes, panels):
                cats = [d for d in items if d[0].kind == "catalog"]
                sims = [d for d in items if d[0].kind == "simulation"]
                if cats and sims:      # same panel: simulation on its own axis, on the left
                    tw = ax.twinx()
                    tw.yaxis.tick_left()
                    tw.yaxis.set_label_position("left")
                    for d in cats:
                        draw(ax, *d)
                    for d in sims:
                        draw(tw, *d)
                    assignments.append((ax, series(cats)))
                    assignments.append((tw, series(sims)))
                    tw.set_ylabel(sims[0][5])
                    twins.append(tw)
                    continue
                for d in items:
                    draw(ax, *d)
                assignments.append((ax, series(items)))
                d = items[0]
                if self.stacked and d[1] and len(d[0].channels_shown) > 1:  # AM/FM channels
                    ax.text(0.005, 0.95, d[1], transform=ax.transAxes, ha="left", va="top",
                            color=d[0].color)
            n = len(axes)
            for i, ax in enumerate(axes):
                if i > 0:
                    ax.spines["top"].set_visible(False)
                if i < n - 1:
                    ax.spines["bottom"].set_visible(False)
                    ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
                ax.yaxis.set_major_locator(MaxNLocator(nbins="auto", prune="both"))
            # catalogs: their own scale on the right; spectra: one shared label on
            # the left when comparable, otherwise each panel has its own label
            firsts = [items[0] for items in panels]
            spectra_axes = [ax for ax, d in zip(axes, firsts) if not cat_like(d[0])]
            for ax, d in zip(axes, firsts):
                if d[0].kind == "catalog":
                    ax.yaxis.tick_right()
                    ax.yaxis.set_label_position("right")
                    ax.set_ylabel(d[5])
                elif d[0].kind == "simulation":
                    ax.set_ylabel(d[5])
                elif self.stack_by_type:
                    ax.set_ylabel(self.ylabel or info[d[0].kind][0])
                elif not (shared or self.ylabel):
                    ax.set_ylabel(d[5])
            if not self.stack_by_type and (shared or self.ylabel) and spectra_axes:
                if len(spectra_axes) > 1:
                    fig.supylabel(ylabel)
                else:
                    spectra_axes[0].set_ylabel(ylabel)
        else:
            twins = []
            fig.set_layout_engine("constrained")
            ax = fig.add_subplot()
            axes = [ax]
            spectra = [d for d in data if d[0].kind != "catalog"]
            catalogs = [d for d in data if d[0].kind == "catalog"]
            cax = ax
            if spectra and catalogs:
                cax = ax.twinx()   # catalogs on a secondary axis, on the right
                cax.set_ylabel(cat_label)
                axes.append(cax)
            for d in spectra:
                draw(ax, *d)
            for d in catalogs:
                draw(cax, *d)
            assignments.append((ax, series(spectra if spectra else catalogs)))
            if cax is not ax:
                assignments.append((cax, series(catalogs)))
            ax.set_ylabel(ylabel if spectra else cat_label)

        # peak lists on every panel of spectra (dashed lines at the centers)
        panels_of_peaks = axes if (self.stacked or self.stack_by_type) and data else axes[:1]
        amp_ax, amp_vals, amp_units = None, [], set()
        stick_spans = []           # (axis, x, base, top) of baseline-to-peak sticks
        for f in peak_lists:
            x = from_mhz(f.freq_mhz, dunit)
            style = f.peak_style if f.peak_amp.size == x.size else "lines"
            if style == "baseline" and norm:      # (no baseline in the normalized views)
                style = "lines"
            if style == "amplitude":       # own scale: on the right, over the spectra
                if amp_ax is None:
                    amp_ax = axes[0].twinx() if data else axes[0]
                    if data:
                        twins.append(amp_ax)
                amp = f.peak_amp * f.scale
                a = amp_ax.vlines(x, 0, amp, colors=f.color, linewidth=self.linewidth,
                                  label=f.label)
                artists[a] = f
                amp_vals.append(amp)
                amp_units.add(f.quantity()[1])
                continue
            for k, ax in enumerate(panels_of_peaks):
                label = f.label if k == 0 else "_nolegend_"
                if style == "baseline":    # fitted baseline -> top of the peak, data scale
                    top = f.peak_height * f.scale + f.offset
                    base = (f.peak_height - f.peak_amp) * f.scale + f.offset
                    a = ax.vlines(x, base, top, colors=f.color, linewidth=self.linewidth,
                                  label=label)
                    stick_spans.append((ax, x, base, top))
                else:
                    a = ax.vlines(x, 0, 1, transform=ax.get_xaxis_transform(), colors=f.color,
                                  linewidth=0.8 * self.linewidth, linestyles="--", label=label)
                artists[a] = f
        if amp_ax is not None:
            v = np.concatenate(amp_vals)
            lo, hi = min(0.0, float(np.nanmin(v))), max(0.0, float(np.nanmax(v)))
            pad = 0.05 * (hi - lo) if hi > lo else 1.0
            amp_ax.set_ylim(lo - pad, hi + pad)
            unit = amp_units.pop() if len(amp_units) == 1 else None
            amp_ax.set_ylabel(axis_label("Peak amplitude", unit))
        if not data and amp_ax is not axes[0]:     # only peak lists: their own y range
            ys = [np.r_[(f.peak_height - f.peak_amp) * f.scale + f.offset,
                        f.peak_height * f.scale + f.offset]
                  for f in peak_lists if f.peak_style == "baseline" and not norm
                  and f.peak_amp.size == f.freq.size]
            if ys:
                v = np.concatenate(ys)
                lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
                pad = 0.05 * (hi - lo) if hi > lo else 1.0
                axes[0].set_ylim(lo - pad, hi + pad)
                axes[0].set_ylabel(axis_label(*peak_lists[0].quantity()))
            else:
                axes[0].set_ylim(0, 1)
                axes[0].set_yticks([])
                axes[0].set_ylabel("")
        axes[0].set_xlim(*xlim)
        stacked = (self.stacked or self.stack_by_type) and bool(data)
        xlabel_ax = axes[-1 if stacked else 0]
        axes = axes + twins
        for ax in axes:   # plain frequencies, never "+1.4e5" offsets or scientific notation
            ax.ticklabel_format(axis="x", useOffset=False, style="plain")
            ax.xaxis.set_major_locator(FittingLocator(self.font_size))
            ax.fmt_xdata = lambda v: f"{v:.10g}"   # cursor readout: 141110.25, not 1.41e+05
        raw = {f.xlabel() for f in visible if f.kind != "catalog" and f.xraw}
        freq = any(not f.xraw for f in visible)
        xlabel_ax.set_xlabel(raw.pop() if len(raw) == 1 and not freq else
                             " / ".join(sorted(raw)) if raw and not freq else
                             UNIT_AXIS_LABEL[self.display_unit])

        if fig is self.figure:
            self._artist_files = artists
        for ax, x, base, top in stick_spans:   # the whole sticks in view (a fit can be
            for k, (bx, items) in enumerate(assignments):   # deeper than the points)
                if bx is ax and data:
                    assignments[k] = (bx, items + [(None, x, base), (None, x, top)])
        fit_ylim(assignments, *xlim)
        for ax in axes:
            if not ax.get_ylabel().startswith(KIND_QUANTITY["catalog"][0]):  # already scaled
                exponent_in_label(ax)
        if fig is self.figure:
            self.ylabel_edit.setPlaceholderText(f"automatic: {auto_label}")
        return axes, assignments

    # ------------------------------------------------------------- loading files
    def load_files_dialog(self):
        filters = ";;".join([
            "All supported files (" + " ".join("*" + e for e in sorted(SPECTRUM_EXT | CATALOG_EXT)) + ")",
            "Spectra (" + " ".join("*" + e for e in sorted(SPECTRUM_EXT)) + ")",
            "Catalogs (" + " ".join("*" + e for e in sorted(CATALOG_EXT)) + ")",
            "All files (*)",
        ])
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Load spectra or catalogs", self._last_dir(), filters)
        if paths:
            self._remember_dir(paths[0])
            self.load_files(paths)

    def load_files(self, paths):
        dlg = LoadOptionsDialog(paths, self)
        if not dialog_accepted(dlg):
            return
        errors = []
        first_new = len(self.files)
        todo = []
        for path, kind, unit in dlg.results():
            todo.append(DataFile(path, kind, unit, color=self._next_color(todo)))
        for f, err in self.run_busy(f"Reading {len(todo)} file(s)\u2026", self._load_all, todo):
            if err:
                errors.append(err)
                continue
            self.files.append(f)
        self._refresh_list(select=first_new)
        units = {f.unit for f in self.files}
        if first_new == 0 and len(units) == 1:   # empty session: show the files' own unit
            self.unit_box.setCurrentText(units.pop())
        self.xrange_mhz = None
        self.redraw()
        if errors:
            QtWidgets.QMessageBox.warning(self, "Some files could not be read", "\n".join(errors))
        self.propose_sorting(self.files[first_new:])

    def propose_sorting(self, files):
        """DFG scans whose points are not in increasing frequency order: offer
        to reorder them (Manipulate › Reorder by increasing frequency)."""
        unsorted = [f for f in files if f.kind == "dfg" and f.freq.size and not is_sorted_x(f)]
        if not unsorted:
            return
        names = "\n".join(f.label for f in unsorted[:12]) + \
            (f"\n\u2026 and {len(unsorted) - 12} more" if len(unsorted) > 12 else "")
        answer = QtWidgets.QMessageBox.question(
            self, "Reorder DFG scans",
            f"{len(unsorted)} DFG scan(s) are not in increasing frequency order:\n\n{names}"
            f"\n\nReorder them? (The reordered files are saved in the {PROCESSED_DIR} "
            "subfolder; the originals are kept.)")
        if answer == qenum(QtWidgets.QMessageBox, "StandardButton", "Yes"):
            dlg = SortDialog(self, unsorted)
            if dialog_accepted(dlg):
                self.commit(dlg)

    # ------------------------------------------------------------- projects
    def project_dict(self):
        pdir = os.path.dirname(self.project_path) if self.project_path else None
        return {
            "app": APP_NAME,
            "version": PROJECT_VERSION,
            "display_unit": self.display_unit,
            "stacked": self.stacked,
            "stack_by_type": self.stack_by_type,
            "cat_below": self.cat_below,
            "xrange_mhz": list(self.xrange_mhz) if self.xrange_mhz else None,
            "ylabel": self.ylabel,
            "linewidth": self.linewidth,
            "plot_style": self.plot_style,
            "marker": self.marker,
            "marker_size": self.marker_size,
            "marker_edge": self.marker_edge,
            "font_size": self.font_size,
            "normalize": self.normalize,
            "norm_view": self.norm_view,
            "export": self.export_opts,
            "files": [f.to_dict(pdir) for f in self.files],
        }

    def save_project(self):
        if self.project_path is None:
            return self.save_project_as()
        try:
            with open(self.project_path, "w", encoding="utf-8") as fh:
                json.dump(self.project_dict(), fh, indent=2)
        except OSError as e:
            QtWidgets.QMessageBox.critical(self, "Save project", f"Cannot save project:\n{e}")
            return False
        self._update_title()
        self.statusBar().showMessage(f"Project saved to {self.project_path}", 4000)
        return True

    def save_project_as(self):
        start = self.project_path or os.path.join(self._last_dir(), "project.json")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save project", start, "Project files (*.json)")
        if not path:
            return False
        if not path.lower().endswith(".json"):
            path += ".json"
        self._remember_dir(path)
        self.project_path = os.path.abspath(path)
        return self.save_project()

    def load_project_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load project", self._last_dir(), "Project files (*.json);;All files (*)")
        if path:
            self._remember_dir(path)
            self.load_project(path)

    def load_project(self, path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError) as e:
            QtWidgets.QMessageBox.critical(self, "Load project", f"Cannot read project:\n{e}")
            return
        pdir = os.path.dirname(os.path.abspath(path))
        files, errors = [], []
        for fd in d.get("files", []):
            candidates = [fd.get("path", "")]
            if fd.get("rel_path"):
                candidates.append(os.path.join(pdir, fd["rel_path"]))
            fpath = next((c for c in candidates if c and os.path.isfile(c)), None)
            if fpath is None:
                errors.append(f"{fd.get('path')}: file not found")
                continue
            f = DataFile(fpath, fd.get("kind", "spectrum"), fd.get("unit", "MHz"),
                         label=fd.get("label"), color=fd.get("color"),
                         visible=fd.get("visible", True), scale=fd.get("scale", 1.0),
                         offset=fd.get("offset", 0.0),
                         channels_shown=fd.get("channels_shown"), angles=fd.get("angles"),
                         yunit=fd.get("yunit"), xcol=fd.get("xcol"), ycol=fd.get("ycol"))
            f.processed = fd.get("processed", False)
            f.col_units = dict(fd.get("col_units", {}))
            f.norm_offset = fd.get("norm_offset", 0.0)
            f.peak_style = fd.get("peak_style", "lines")
            f._source_paths = fd.get("sources", [])
            try:
                f.load()
            except Exception as e:  # noqa: BLE001
                errors.append(f"{fpath}: {e}")
                continue
            files.append(f)

        by_path = {f.path: f for f in files}
        for f in files:
            f.sources = [by_path[q] for q in getattr(f, "_source_paths", []) if q in by_path]
        self.files = files
        self.project_path = os.path.abspath(path)
        self.display_unit = d.get("display_unit", "MHz")
        self.stacked = d.get("stacked", False)
        self.stack_by_type = d.get("stack_by_type", False) and not self.stacked
        self.cat_below = d.get("cat_below", False)
        self._update_cat_widgets()
        xr = d.get("xrange_mhz")
        self.xrange_mhz = tuple(xr) if xr else None
        self.ylabel = d.get("ylabel", "")
        self.linewidth = d.get("linewidth", 1.0)
        self.plot_style = d.get("plot_style", "line")
        self.marker = d.get("marker", DEFAULT_MARKER)
        self.marker_size = d.get("marker_size", DEFAULT_MARKER_SIZE)
        self.marker_edge = d.get("marker_edge", DEFAULT_MARKER_EDGE)
        self.font_size = d.get("font_size", 14.0)
        self.normalize = d.get("normalize", False)
        self.norm_view = d.get("norm_view", False)
        self.export_opts = {**DEFAULT_EXPORT, **d.get("export", {})}

        # push the state into the widgets without triggering redraws
        for w, setter, val in ((self.unit_box, "setCurrentText", self.display_unit),
                               (self.ylabel_edit, "setText", self.ylabel),
                               (self.lw_spin, "setValue", self.linewidth),
                               (self.ms_spin, "setValue", self.marker_size),
                               (self.me_spin, "setValue", self.marker_edge),
                               (self.fs_spin, "setValue", self.font_size),
                               (self.norm_check, "setChecked", self.normalize),
                               (self.norm_view_check, "setChecked", self.norm_view),
                               (self.act_norm_view, "setChecked", self.norm_view),
                               (self.act_stack, "setChecked", self.stacked),
                               (self.act_stack_type, "setChecked", self.stack_by_type)):
            w.blockSignals(True)
            getattr(w, setter)(val)
            w.blockSignals(False)
        self.marker_box.blockSignals(True)
        self.marker_box.setCurrentIndex(max(0, self.marker_box.findData(self.marker)))
        self.marker_box.blockSignals(False)
        self._update_style_widgets()
        self._update_unit_widgets()
        for s in (self.xmin_spin, self.xmax_spin):
            s.setDecimals(UNIT_DECIMALS[self.display_unit])
        self._update_range_labels()
        self._refresh_list(select=0)
        self._update_title()
        self.redraw()
        if errors:
            QtWidgets.QMessageBox.warning(self, "Some files could not be loaded", "\n".join(errors))

    # ------------------------------------------------------------- figure export
    def save_figure(self):
        dlg = SaveFigureDialog(self.export_opts, self)
        if not dialog_accepted(dlg):
            return
        opts = dlg.options()
        self.export_opts = opts
        fmt = opts["format"]
        base = os.path.splitext(self.project_path)[0] if self.project_path else \
            os.path.join(self._last_dir(), "plotSpectra")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save figure", f"{base}.{fmt}", f"{fmt.upper()} files (*.{fmt})")
        if not path:
            return
        if not path.lower().endswith("." + fmt):
            path += "." + fmt
        self._remember_dir(path)

        k = 1 / 2.54 if opts["size_unit"] == "cm" else 1.0
        fig = Figure(figsize=(opts["width"] * k, opts["height"] * k))
        self._rendering = True
        try:
            self.render(fig)
            fig.savefig(path, format=fmt, dpi=opts["dpi"], transparent=opts["transparent"],
                        bbox_inches="tight" if opts["tight"] else None)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Save figure", f"Cannot save figure:\n{e}")
            return
        finally:
            self._rendering = False
        self.statusBar().showMessage(f"Figure saved to {path}", 4000)

    # ------------------------------------------------------------- drag & drop
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        paths = [p for p in paths if os.path.isfile(p)]
        if not paths:
            return
        event.acceptProposedAction()
        projects = [p for p in paths if p.lower().endswith(".json")]
        if projects:
            self.load_project(projects[0])
        else:
            self.load_files(paths)

    def closeEvent(self, event):
        self.settings.setValue("geometry", self.saveGeometry())
        super().closeEvent(event)


#############################################################################
""" MAIN """


def use_point_decimals():
    """Numbers shown with a decimal point (0.05, not 0,05) whatever the
    regional settings of the computer: Qt widgets follow the system locale
    otherwise (French, German...: comma)."""
    c = QtCore.QLocale.c()
    c.setNumberOptions(qenum(QtCore.QLocale, "NumberOption", "OmitGroupSeparator")
                       | qenum(QtCore.QLocale, "NumberOption", "RejectGroupSeparator"))
    QtCore.QLocale.setDefault(c)


def install_error_handler():
    """Errors in the window (a bug in a button, a file that cannot be
    handled...) are shown in a message instead of closing the program (PyQt
    aborts on errors it is not told how to handle); the full report is also
    written in the terminal."""
    import traceback
    busy = [False]

    def handler(etype, value, tb):
        text = "".join(traceback.format_exception(etype, value, tb))
        sys.stderr.write(text)
        if busy[0] or QtWidgets.QApplication.instance() is None:
            return
        busy[0] = True
        try:
            box = QtWidgets.QMessageBox(qenum(QtWidgets.QMessageBox, "Icon", "Critical"),
                                        APP_NAME,
                                        f"An error occurred: {etype.__name__}: {value}\n\n"
                                        "PlotSpectra keeps running; the last action may not "
                                        "be complete. Please report the details below.")
            box.setDetailedText(text)
            box.exec()
        finally:
            busy[0] = False
    sys.excepthook = handler


def main():
    # harmless Qt Wayland messages about the keyboard focus of text fields
    QtCore.QLoggingCategory.setFilterRules("qt.qpa.wayland.textinput=false")
    if QtCore.qVersion().startswith("5"):
        QtWidgets.QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QtWidgets.QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QtWidgets.QApplication(sys.argv)
    use_point_decimals()
    install_error_handler()
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(make_app_icon())
    if hasattr(app, "setDesktopFileName"):       # Wayland app id = the desktop entry
        app.setDesktopFileName(DESKTOP_ID)
    install_desktop_entry()
    app.setOrganizationName(APP_NAME)
    win = MainWindow()
    win.show()

    args = [a for a in sys.argv[1:] if os.path.isfile(a)]
    projects = [a for a in args if a.lower().endswith(".json")]
    if projects:
        win.load_project(projects[0])
    elif args:
        QtCore.QTimer.singleShot(0, lambda: win.load_files(args))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
