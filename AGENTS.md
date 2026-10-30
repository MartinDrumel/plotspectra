# PlotSpectra

## Entrypoint

- `plotSpectra.py` — reads every file in `Spectra/`, normalises to max intensity, overlays all spectra in one plot, then shows interactively and saves `plotSpectra.pdf`.

## Data

- Place tab-separated `frequency(MHz)  intensity(mV)` text files in `Spectra/`.
- The parser (`functionsPlots.py:read_spectrum`) skips header/comment lines (lines containing `#`, `!`, `survey`, `frequency`, `dr`, etc.), handles both whitespace and comma delimiters, and returns numpy arrays.
- `.cat`, `.par`, `.mrg` files have separate reader functions in `functionsPlots.py`.

## Dependencies

- Python 3.6+, `numpy`, `matplotlib` (qt5agg backend).
- No `requirements.txt` or `setup.py` — install manually.
- Hardcoded shebang `#!/home/marie/anaconda3/bin/python3.6` in both `.py` files — not portable on other machines.
