# PlotSpectra

A Qt application to display, process and calibrate spectra and line catalogs.
It runs on Windows, Linux and macOS, with PyQt6, PySide6, PyQt5 or PySide2.

## Installation

```bash
pip install git+https://github.com/MartinDrumel/plotspectra.git
```

Then start it with:

```bash
plotspectra
```

You can also give files or a saved project on the command line:
`plotspectra scan1.txt scan2.txt` or `plotspectra project.json`.

Without installing, from a copy of this folder:

```bash
pip install numpy "matplotlib>=3.6" scipy pandas pyarrow PyQt6
python plotSpectraGUI.py
```

When started this way, PlotSpectra first checks the packages it needs; if some
are missing it lists them with the `pip install` command and offers to install
them (in the terminal, or in a small window when started by a double click).
You can also run the check alone with `python dependencies.py`.

PyQt6 is installed by default. If you already use PyQt5 or PySide (for example
with Anaconda), install with `pip install --no-deps …` and keep your own Qt.

## What it does

- **Files**: spectra (Hz to THz, cm⁻¹, µm, nm), AM/FM lock-in scans (X, Y, R),
  CP-MMW chirped-pulse spectra (BlackChirp `.fft` exports), DFG scans, FT-IR
  spectra (transmission, transmittance or absorbance, including Bruker `.dpt`
  exports), multi-column tables (X and Y columns chosen in the GUI), line
  catalogs (`.cat`, `.mrg`, HITRAN `.par`).
- **Display**: overlap or stack, stack per file type, normalization, units,
  zoom on a range; figures saved as PNG/PDF; projects saved as JSON.
- **Manipulate**: average, smooth (moving average or Savitzky-Golay) or
  resample with fewer points, concatenate, cut, straight line, reorder by
  increasing frequency (proposed when DFG scans are loaded), calculator
  (files on different grids are interpolated onto the one with the most
  points), duplicate cleaning, baseline correction, simulation of a catalog
  spectrum, frequency calibration (with a function, or against reference lines:
  peak finder, matching, linear fit with outlier rejection), transmittance to
  absorbance (−log10, negative values removed first by a scaling around 1),
  to pseudo-absorbance (1 − T) and back. Every action can be undone; results
  are written in a `Processed` subfolder next to the original files.
- **Baseline correction**: Savitzky-Golay (submm spectra) or, for large
  spectra such as FT-IR, robust slices in the spectrum unit: profile #1 follows
  the baseline and the fringes with the lines left out, an optional profile #2
  (smoothed slices, or local minima / maxima) keeps the contour of unresolved
  bands; result original − #1, original − #1 + 1, original − #1 + #2, any
  formula of them, or original / baseline (transmittance I/I0, for AM or FT-IR
  spectra: the result is saved as a transmittance file).
- **Analyze**: identify a peak by clicking on it: its frequency and the lines
  around it from Splatalogue (millimeter-wave spectra) or HITRAN (FT-IR), queried
  online (an internet connection is needed; no account). Line profile fit:
  Gaussian, Lorentzian, Voigt, Blackman-Harris or Doppler doublets, as normal,
  first or second derivative traces; frequency modulation: none (pure profile
  derivative), FM deviation fixed (read from the file header or typed) or
  fitted; Gaussian width optionally fixed to the Doppler width (mass and
  temperature of the molecule); all lines in the same direction (close
  doublets). Click on the peaks to fit them (each line can be removed from the
  table); results below the plots, with the SNR of each line (amplitude over
  the standard deviation of the residuals in a noise window, shown as a blue box
  and adjustable); baseline none, constant, linear or cubic spline; results, fit trace, residuals
  and individual lines saved in `Processed/`. DFG intensities default to µV.

## Calibration references

Your own line lists can be added from the calibration panel ("Add reference
files…"): HITRAN `.par` files, or text files with the wavenumber (cm-1) as
first number of each line; they are remembered between sessions.

The reference line lists are in `CalibrationReferences/`. Files are named
`<molecule>_<source>_<range>` (e.g. `h2o_Matsushima_FIR.txt`,
`CO2_HITRAN_800-4400.par`) and grouped by molecule in the Calibrate tab.

`SO2_HITRAN_0-650_allIso.par` is too large for this repository. Download HITRAN
lists from <https://hitran.org/lbl/> (".par" 160-character format) and put them
in the folder. To use a folder elsewhere, set the environment variable
`PLOTSPECTRA_REFERENCES` to its path.

## Files

| File | Content |
| --- | --- |
| `plotSpectraGUI.py` | the application |
| `manipulations.py`, `duplicates.py`, `baseline.py`, `catconv.py`, `calibration.py` | processing (no GUI) |
| `*Panel.py` | the tool tabs (duplicates, baseline, simulation, calibration) |
| `functionsPlots.py`, `plotSpectra.py` | the original reading functions and command-line plotting script |
