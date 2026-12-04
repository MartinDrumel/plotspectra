<img src="logo/plotspectra.svg" alt="PlotSpectra logo" width="96" align="right">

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
  CP-MMW chirped-pulse spectra (BlackChirp `.fft` exports), DFG scans, TOPO scans, FT-IR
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
  doublets). Click on the peaks to fit them (a right click on a peak, or the
  table, removes it); zooming keeps the peaks and the fit (Reset clears them),
  a new fit covering the view and every peak; results below the plots, with the SNR of each line (amplitude over
  the standard deviation of the residuals in a noise window, shown as a blue box
  and adjustable); baseline none, constant, linear or cubic spline; results, fit trace, residuals
  and individual lines saved in `Processed/`. DFG intensities default to µV.
  **Keep and close** saves the fitted lines as a peak list
  (`Processed/<spectrum>_peaks_<range>.txt`: center, height, amplitude, widths,
  SNR), added to the Files list as a *Peak list*; the spectrum is not replaced.
  A peak list is shown (selected file, "Show peaks as") as dashed vertical
  lines at the centers, sticks from 0 to the fitted amplitude (own scale, on
  the right), or sticks from the fitted baseline to the top of each peak (over
  the spectrum).
- **Calibrate**: the peaks come from the peak finder or from a peak list of the
  Fit tab; the centres of the peaks found are the highest point, a parabola, or a
  line profile fit (Gaussian, Lorentzian, Voigt: changing the profile fits the
  same peaks again, the rms of the residuals of each profile shown).

## File modes

Files › File modes… chooses the kinds of files offered when loading and
recognised automatically. Spectrum (any table: all its columns, X and Y chosen
in the file settings), catalogs and simulated traces are always there. The
library adds AM/FM lock-in scans, CP-MMW, DFG, TOPO and FT-IR; your own modes
say how a file is recognised (a text of its first lines, its extension, column
names), which columns are plotted and their units. The quickest way: load a
new kind of file as Spectrum, choose X, Y and their units, then
"From the selected file…". Modes are saved in `modes.json` in the PlotSpectra
config folder (e.g. `~/.config/PlotSpectra` on Linux), which can be shared.

## Calibration references

Your own line lists can be added from the calibration panel ("Add reference
files…"): HITRAN `.par` files, or text files with the wavenumber (cm-1) as
first number of each line; they are remembered between sessions.

The reference line lists are in `CalibrationReferences/`. Files are named
`<molecule>_<source>_<range>` (e.g. `h2o_Matsushima_FIR.txt`,
`CO2_HITRAN_800-4400.par`) and grouped by molecule in the Calibrate tab.

HITRAN line lists are not distributed with PlotSpectra. Download the ones you
need from <https://hitran.org/lbl/> (free registration; ".par" 160-character
format), name them as above (e.g. `CH4_HITRAN_2900-3100.par`) and add them with
"Add reference files…", or put them in the folder. Please cite HITRAN when you
use them (I.E. Gordon et al., "The HITRAN2020 molecular spectroscopic database",
J. Quant. Spectrosc. Radiat. Transf. 277, 107949 (2022)). To use a folder
elsewhere, set the environment variable `PLOTSPECTRA_REFERENCES` to its path.

## Files

| File | Content |
| --- | --- |
| `plotSpectraGUI.py` | the application |
| `manipulations.py`, `duplicates.py`, `baseline.py`, `catconv.py`, `calibration.py` | processing (no GUI) |
| `*Panel.py` | the tool tabs (duplicates, baseline, simulation, calibration) |
| `functionsPlots.py`, `plotSpectra.py` | the original reading functions and command-line plotting script |

## License

PlotSpectra is free software, distributed under the GNU General Public License
v3 or later (see `LICENSE`). Copyright (C) Marie-Aline Martin, CNRS / Université Paris-Saclay.
