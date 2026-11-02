#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Online line databases for PlotSpectra (no GUI, standard library only):

- Splatalogue (https://splatalogue.online): millimeter / submillimeter lines
  of CDMS, JPL, Lovas/NIST, SLAIM... queried with the JSON request of the
  Splatalogue web site (the one astroquery uses), frequencies in MHz;
- HITRAN (https://hitran.org/lbl/api): line-by-line parameters of all the
  HITRAN molecules (160-character .par records), wavenumbers in cm-1. No
  account is needed for this API.

Works on any computer with an internet connection (proxies set in the usual
environment variables are used). Errors are raised as LineDBError with a
readable message.
"""

import html
import http.client
import json
import re
import socket
import urllib.error
import urllib.request

SPLATALOGUE_URL = "https://splatalogue.online/splata-slap/advanceded/false"
HITRAN_URL = "https://hitran.org/lbl/api"
TIMEOUT = 30
USER_AGENT = "PlotSpectra"
HITRAN_ISO_IDS = range(1, 301)      # all global isotopologue ids (unknown ids are ignored)
MAX_SPLAT_LINES = 1000

# request of the Splatalogue web site (all line lists, no filter)
SPLAT_REQUEST = {
    "searchSpecies": "", "speciesSelectBox": [], "dataVersion": "v3.0",
    "userInputFrequenciesFrom": [], "userInputFrequenciesTo": [],
    "userInputFrequenciesUnit": "GHz", "frequencyRedshift": 0, "energyFrom": 0,
    "energyTo": 0, "energyRangeType": "el_cm-1", "lineIntensity": "None",
    "lineIntensityLowerLimit": 0, "excludeAtmosSpecies": False,
    "excludePotentialInterstellarSpecies": False,
    "excludeProbableInterstellarSpecies": False, "excludeKnownASTSpecies": False,
    "showOnlyAstronomicallyObservedTransitions": False,
    "showOnlyNRAORecommendedFrequencies": False, "lineListDisplayJPL": True,
    "lineListDisplayCDMS": True, "lineListDisplayLovasNIST": True,
    "lineListDisplaySLAIM": True, "lineListDisplayToyaMA": True,
    "lineListDisplayOSU": True, "lineListDisplayRecombination": True,
    "lineListDisplayTopModel": True, "lineListDisplayRFI": True,
    "lineStrengthDisplayCDMSJPL": True, "lineStrengthDisplaySijMu2": False,
    "lineStrengthDisplaySij": False, "lineStrengthDisplayAij": False,
    "lineStrengthDisplayLovasAST": True, "energyLevelOne": True,
    "energyLevelTwo": False, "energyLevelThree": False, "energyLevelFour": False,
    "displayObservedTransitions": False, "displayG358MaserTransitions": False,
    "displayObservationReference": False, "displayObservationSource": False,
    "displayTelescopeLovasNIST": False, "frequencyErrorLimit": False,
    "displayHFSIntensity": False, "displayUnresolvedQuantumNumbers": False,
    "displayUpperStateDegeneracy": False, "displayMoleculeTag": False,
    "displayQuantumNumberCode": False, "displayLabRef": False,
    "displayOrderedFrequencyOnly": False, "displayNRAORecommendedFrequencies": False,
    "displayUniqueSpeciesTag": False, "displayUniqueLineIDNumber": False,
    "exportType": "current", "exportDelimiter": "tab",
    "exportLimit": MAX_SPLAT_LINES, "exportStart": 1, "exportStop": MAX_SPLAT_LINES}

# HITRAN molecule numbers
HITRAN_MOLECULES = {
    1: "H2O", 2: "CO2", 3: "O3", 4: "N2O", 5: "CO", 6: "CH4", 7: "O2", 8: "NO", 9: "SO2",
    10: "NO2", 11: "NH3", 12: "HNO3", 13: "OH", 14: "HF", 15: "HCl", 16: "HBr", 17: "HI",
    18: "ClO", 19: "OCS", 20: "H2CO", 21: "HOCl", 22: "N2", 23: "HCN", 24: "CH3Cl",
    25: "H2O2", 26: "C2H2", 27: "C2H6", 28: "PH3", 29: "COF2", 30: "SF6", 31: "H2S",
    32: "HCOOH", 33: "HO2", 34: "O", 35: "ClONO2", 36: "NO+", 37: "HOBr", 38: "C2H4",
    39: "CH3OH", 40: "CH3Br", 41: "CH3CN", 42: "CF4", 43: "C4H2", 44: "HC3N", 45: "H2",
    46: "CS", 47: "SO3", 48: "C2N2", 49: "COCl2", 50: "SO", 51: "CH3F", 52: "GeH4",
    53: "CS2", 54: "CH3I", 55: "NF3", 56: "C3H4", 57: "CH3"}


class LineDBError(Exception):
    pass


def _fetch(request):
    """Body of an HTTP(S) answer. HITRAN announces a few bytes more than it
    sends: the data received is complete, so a short read is accepted."""
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as r:
            try:
                return r.read()
            except http.client.IncompleteRead as e:
                return e.partial
    except urllib.error.HTTPError as e:
        raise LineDBError(f"{request.full_url.split('?')[0]} answered HTTP {e.code} "
                          f"({e.reason})") from None
    except urllib.error.URLError as e:
        reason = e.reason
        if "CERTIFICATE" in str(reason).upper():
            raise LineDBError("The secure connection failed (SSL certificates). On macOS, "
                              "run 'Install Certificates.command' in the Python folder.") \
                from None
        raise LineDBError(f"Cannot reach {request.host} ({reason}). Check the internet "
                          "connection (or proxy).") from None
    except (socket.timeout, TimeoutError):
        raise LineDBError(f"{request.host} did not answer within {TIMEOUT} s.") from None


def plain(text):
    """Splatalogue names are HTML: "CH<sub>3</sub>OH <font>v=0</font>" -> "CH3OH v=0"."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", str(text or "")))).strip()


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def query_splatalogue(fmin_mhz, fmax_mhz):
    """Lines between fmin and fmax (MHz): list of dicts species, name,
    freq (MHz, measured if known, else calculated), qn, linelist, elow_K,
    sijmu2, log_int."""
    req = dict(SPLAT_REQUEST)
    req["userInputFrequenciesFrom"] = [f"{fmin_mhz / 1000:.9f}"]
    req["userInputFrequenciesTo"] = [f"{fmax_mhz / 1000:.9f}"]
    payload = {"body": json.dumps(req), "headers": {"normalizedNames": {}, "lazyUpdate": None}}
    request = urllib.request.Request(SPLATALOGUE_URL, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json",
                                              "User-Agent": USER_AGENT}, method="POST")
    try:
        rows = json.loads(_fetch(request).decode("utf-8", "replace"))
    except ValueError:
        raise LineDBError("Splatalogue sent an unreadable answer.") from None
    out = []
    for r in rows if isinstance(rows, list) else []:
        if r.get("species_id") is None:
            continue
        f = _float(r.get("measFreq")) or _float(r.get("orderedfreq"))
        if f is None:
            continue
        out.append({"species": plain(r.get("name")), "name": plain(r.get("chemical_name")),
                    "freq": f, "qn": plain(r.get("resolved_QNs")),
                    "linelist": plain(r.get("linelist")),
                    "elow_K": _float(r.get("lower_state_energy_K")),
                    "sijmu2": _float(r.get("sijmu2")),
                    "log_int": _float(r.get("intintensity"))})
    return out


ISO_CHARS = "1234567890ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def parse_par_line(line):
    """One HITRAN 160-character record -> dict (None if unreadable)."""
    try:
        mol = int(line[0:2])
        iso_c = line[2]
        iso = ISO_CHARS.index(iso_c) + 1 if iso_c in ISO_CHARS else None
        return {"molecule": HITRAN_MOLECULES.get(mol, f"molecule {mol}"), "mol_id": mol,
                "iso": iso, "nu": float(line[3:15]), "S": float(line[15:25]),
                "A": _float(line[25:35]), "elow": _float(line[45:55]),
                "v_up": line[67:82].strip(), "v_low": line[82:97].strip(),
                "q_up": line[97:112].strip(), "q_low": line[112:127].strip()}
    except (ValueError, IndexError):
        return None


def query_hitran(numin, numax):
    """HITRAN lines between numin and numax (cm-1), all molecules and
    isotopologues: list of dicts (see parse_par_line)."""
    ids = ",".join(str(i) for i in HITRAN_ISO_IDS)
    url = f"{HITRAN_URL}?iso_ids_list={ids}&numin={numin:.6f}&numax={numax:.6f}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    text = _fetch(request).decode("ascii", "replace")
    out = []
    for line in text.splitlines():
        if len(line) >= 100:
            rec = parse_par_line(line)
            if rec is not None and numin <= rec["nu"] <= numax:
                out.append(rec)
    return out
