#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
File modes of PlotSpectra (no GUI): which kinds of files the program offers
and recognises.

- "Spectrum" (any table, X and Y columns chosen by the user) is always there,
  as are catalogs and simulated traces.
- The library holds ready-made modes: built-in readers (AM/FM lock-in scans,
  CP-MMW, DFG, FT-IR), switched on or off, and definitions (TOPO).
- Users add their own modes: definitions saved in modes.json (in the config
  folder of PlotSpectra), which can be edited by hand, backed up or shared.

A definition (JSON):
    {"key": "topo", "name": "TOPO", "description": "...",
     "detect": {"first_lines": "TOPO scan", "regex": false,
                "extensions": [".csv"], "columns": ["wn_mean"]},
     "x": {"column": "wn_mean", "unit": "cm-1"},
     "y": {"column": "fine_in_1_mean", "unit": "V"},
     "units": [["^(target_)?wn(_mean)?$", "cm-1"], ["^fine_in_\\d+_(mean|std)$", "V"]]}
A file belongs to the mode when every criterion given in "detect" holds: a
text in its first lines (or a regular expression), its extension, columns
present. All its columns are read; X and Y are the defaults; "units" gives the
unit of columns whose header has none (a frequency / wavelength unit: the
column can be the X axis in that unit); "baseline" (optional): the defaults of
the baseline correction (method, width1, width2, mode, lines, percentile, k,
widen, mask_lines, coarse, window).
"""

import copy
import json
import os
import re
import sys

CONFIG_NAME = "modes.json"
DETECT_LINES = 20                      # first lines searched for the detection text
ALWAYS = ("spectrum",)                 # (+ catalogs and simulated traces)
BUILTIN = {                            # library modes with their own reader
    "amfm": ("AM/FM spectrum", "Lock-in scans (X, Y of one or two demodulations, "
                               "\"##\" header with the lock-in settings)"),
    "cpmmw": ("CP-MMW", "Chirped-pulse spectra (BlackChirp .fft exports)"),
    "dfg": ("DFG", "DFG scans (\"# time(s) wavenumber(cm^-1) diff(...)\" header): all "
                   "columns, intensities in µV, reordering by frequency proposed"),
    "ftir": ("FT-IR", "FT-IR spectra in cm-1 (transmission, transmittance or absorbance; "
                      "Bruker .dpt exports)"),
}
LIBRARY_DEFINITIONS = [
    {"key": "topo", "name": "TOPO",
     "description": "TOPO scans (\"# TOPO scan\" header, CSV with column names): "
                    "wn_mean (cm-1) vs fine_in_1_mean (V)",
     "detect": {"first_lines": "TOPO scan", "regex": False, "extensions": [], "columns": []},
     "x": {"column": "wn_mean", "unit": "cm-1"},
     "y": {"column": "fine_in_1_mean", "unit": "V"},
     "units": [["^(target_)?wn(_mean)?$", "cm-1"], ["^fine_in_\\d+_(mean|std)$", "V"]],
     # defaults of the baseline correction for these files
     "baseline": {"method": "slices", "width1": 0.01, "mode": "minus1plus1", "lines": "down",
                  "percentile": 50.0, "k": 10.0, "coarse": 10.0, "widen": 1.0,
                  "mask_lines": False}},
]
LIBRARY_ORDER = ["amfm", "cpmmw", "dfg", "topo", "ftir"]
RESERVED = set(ALWAYS) | set(BUILTIN) | {"catalog", "simulation", "peaks",
                                          "ftir_transmission", "ftir_transmittance",
                                          "ftir_absorbance"}


def config_dir():
    """Folder of the PlotSpectra configuration ($PLOTSPECTRA_CONFIG if set)."""
    env = os.environ.get("PLOTSPECTRA_CONFIG")
    if env:
        return env
    if sys.platform.startswith("win"):
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Application Support")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return os.path.join(base, "PlotSpectra")


def config_path():
    return os.path.join(config_dir(), CONFIG_NAME)


def load(existing_user=False):
    """{"active": [keys], "custom": [definitions]}. Without a config file: only
    Spectrum for a new user; every library mode for an existing installation
    (the modes it had before), and the file is written."""
    path = config_path()
    try:
        with open(path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        cfg.setdefault("active", list(ALWAYS))
        cfg.setdefault("custom", [])
        cfg["custom"] = [d for d in (_clean(d) for d in cfg["custom"]) if d]
        return cfg
    except (OSError, ValueError):
        pass
    cfg = {"active": list(ALWAYS) + (list(LIBRARY_ORDER) if existing_user else []),
           "custom": []}
    try:
        save(cfg)
    except OSError:
        pass
    return cfg


def save(cfg):
    os.makedirs(config_dir(), exist_ok=True)
    tmp = config_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, config_path())


def definitions(cfg):
    """{key: definition} of the library definitions and the user's ones."""
    out = {d["key"]: copy.deepcopy(d) for d in LIBRARY_DEFINITIONS}
    for d in cfg.get("custom", []):
        out[d["key"]] = d
    return out


def all_modes(cfg):
    """[(key, name, origin, description)] of every mode that can be switched on:
    origin "built-in reader", "library" or "yours"."""
    out = []
    lib = {d["key"]: d for d in LIBRARY_DEFINITIONS}
    for key in LIBRARY_ORDER:
        if key in BUILTIN:
            out.append((key, BUILTIN[key][0], "built-in reader", BUILTIN[key][1]))
        elif key in lib:
            out.append((key, lib[key]["name"], "library", lib[key].get("description", "")))
    for d in cfg.get("custom", []):
        out.append((d["key"], d["name"], "yours", d.get("description", "")))
    return out


def make_key(name, taken):
    """A key from a mode name (lower case letters, digits, _), not taken."""
    base = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_") or "mode"
    if base in RESERVED:
        base += "_mode"
    key, n = base, 2
    while key in taken or key in RESERVED:
        key, n = f"{base}_{n}", n + 1
    return key


def _clean(d):
    """A definition with every field (None if unusable)."""
    try:
        d = copy.deepcopy(d)
        if not d.get("key") or not d.get("name"):
            return None
        det = d.setdefault("detect", {})
        det.setdefault("first_lines", "")
        det.setdefault("regex", False)
        det["extensions"] = [e if e.startswith(".") else "." + e
                             for e in (x.strip().lower() for x in det.get("extensions", []))
                             if e]
        det["columns"] = [c.strip() for c in det.get("columns", []) if c.strip()]
        d.setdefault("x", {}).setdefault("column", "")
        d["x"].setdefault("unit", "")
        d.setdefault("y", {}).setdefault("column", "")
        d["y"].setdefault("unit", "")
        d["units"] = [[p, u] for p, u in d.get("units", []) if p and u]
        d.setdefault("description", "")
        return d
    except (AttributeError, TypeError, ValueError):
        return None


def validate(d):
    """The cleaned definition; ValueError with a readable message if unusable."""
    d = _clean(d)
    if d is None:
        raise ValueError("A mode needs a name.")
    det = d["detect"]
    if not (det["first_lines"] or det["extensions"] or det["columns"]):
        raise ValueError("Give at least one way to recognise the files: a text of their "
                         "first lines, an extension or column names.")
    if det["regex"] and det["first_lines"]:
        try:
            re.compile(det["first_lines"])
        except re.error as e:
            raise ValueError(f"Detection: not a valid regular expression ({e}).") from None
    for pattern, _unit in d["units"]:
        try:
            re.compile(pattern)
        except re.error as e:
            raise ValueError(f"Column units: {pattern!r} is not a valid regular expression "
                             f"({e}).") from None
    return d


def matches(d, path, first_lines, column_keys):
    """The file (its first lines, the keys of its columns) belongs to the mode."""
    det = d["detect"]
    if det["extensions"] and os.path.splitext(path)[1].lower() not in det["extensions"]:
        return False
    if det["first_lines"]:
        text = "\n".join(first_lines[:DETECT_LINES])
        if det["regex"]:
            if not re.search(det["first_lines"], text, re.IGNORECASE | re.MULTILINE):
                return False
        elif det["first_lines"].lower() not in text.lower():
            return False
    if det["columns"]:
        keys = {k.strip().lower() for k in column_keys}
        if not all(c.lower() in keys for c in det["columns"]):
            return False
    return True


def column_unit(d, key):
    """Unit of a column (by its header key) from the rules of the mode, or None."""
    for col, unit in ((d["x"]["column"], d["x"]["unit"]), (d["y"]["column"], d["y"]["unit"])):
        if col and unit and key == col:
            return unit
    for pattern, unit in d["units"]:
        try:
            if re.search(pattern, key, re.IGNORECASE):
                return unit
        except re.error:
            continue
    return None
