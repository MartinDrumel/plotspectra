#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Check the Python packages PlotSpectra needs before importing them, and offer
to install the missing ones with pip. Standard library only, so that it runs
even when numpy, matplotlib or Qt are missing.

- required (the program cannot start without them): numpy, matplotlib >= 3.6,
  one Qt binding (PyQt6, PySide6, PyQt5 or PySide2);
- for some functions only: scipy (baseline correction, calibration with
  references), pandas (faster loading and saving of large files).

The question is asked in the terminal when there is one, otherwise in a small
window (tkinter), e.g. when the program is started by a double click.
"""

import importlib
import importlib.util
import subprocess
import sys

QT_BINDINGS = ("PyQt6", "PySide6", "PyQt5", "PySide2")
MIN_MATPLOTLIB = (3, 6)
# module name -> (pip package, what it is used for)
OPTIONAL = {"scipy": ("scipy", "baseline correction and calibration with references"),
            "pandas": ("pandas", "faster loading and saving of large files"),
            "pyarrow": ("pyarrow", "fast saving of large files (millions of points)")}


def installed(module):
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _matplotlib_too_old():
    try:
        from importlib.metadata import version
        parts = version("matplotlib").split(".")[:2]
        return tuple(int("".join(c for c in p if c.isdigit()) or 0) for p in parts) < MIN_MATPLOTLIB
    except Exception:  # noqa: BLE001  (unknown version: let it try)
        return False


def missing_packages():
    """(required, optional): lists of (pip package, reason)."""
    required = []
    if not installed("numpy"):
        required.append(("numpy", "calculations"))
    if not installed("matplotlib"):
        required.append(("matplotlib", "plots"))
    elif _matplotlib_too_old():
        required.append(("matplotlib>=3.6", "plots (version 3.6 or newer)"))
    if not any(installed(b) for b in QT_BINDINGS):
        required.append(("PyQt6", "the window (Qt)"))
    optional = [(pkg, why) for mod, (pkg, why) in OPTIONAL.items() if not installed(mod)]
    return required, optional


def pip_command(packages):
    return [sys.executable, "-m", "pip", "install", "--upgrade"] + list(packages)


def command_text(packages):
    quoted = [f'"{p}"' if any(c in p for c in "<>=") else p for p in packages]
    return f"{sys.executable} -m pip install --upgrade " + " ".join(quoted)


def missing_message(module):
    """Text shown when a function needs a package that is not installed."""
    pkg, why = OPTIONAL.get(module, (module, ""))
    return (f"The Python package '{pkg}' is needed for {why or 'this function'}, "
            f"but it is not installed.\n\nInstall it with:\n\n    {command_text([pkg])}\n\n"
            f"then restart PlotSpectra.")


def _describe(required, optional):
    lines = []
    if required:
        lines.append("PlotSpectra cannot start: these Python packages are missing:")
        lines += [f"  - {p}  ({why})" for p, why in required]
    if optional:
        lines.append("These packages are recommended but missing:" if required
                     else "PlotSpectra can start, but these Python packages are missing:")
        lines += [f"  - {p}  ({why})" for p, why in optional]
    return "\n".join(lines)


def _ask_terminal(text, packages):
    print(text + "\n\nThey can be installed with:\n    " + command_text(packages) + "\n")
    try:
        return input("Install them now? [y/N] ").strip().lower() in ("y", "yes", "o", "oui")
    except EOFError:
        return False


def _ask_window(text, packages):
    """True/False from a small Tk window, None when no window can be shown."""
    try:
        import tkinter
        from tkinter import messagebox
        root = tkinter.Tk()
        root.withdraw()
        answer = messagebox.askyesno(
            "PlotSpectra", text + "\n\nInstall them now with pip?\n\n" + command_text(packages))
        root.destroy()
        return answer
    except Exception:  # noqa: BLE001  (no tkinter or no display)
        return None


def _tell_window(title, text):
    try:
        import tkinter
        from tkinter import messagebox
        root = tkinter.Tk()
        root.withdraw()
        messagebox.showinfo(title, text)
        root.destroy()
    except Exception:  # noqa: BLE001
        pass


def check(ask=True):
    """Check the packages; offer to install the missing ones. Returns when the
    program can start, exits when a required package is still missing."""
    required, optional = missing_packages()
    if not required and not optional:
        return
    packages = [p for p, _ in required + optional]
    text = _describe(required, optional)
    terminal = sys.stdin is not None and sys.stdin.isatty() and \
        sys.stdout is not None and sys.stdout.isatty()
    answer, shown = None, False
    if ask:
        if terminal:
            answer, shown = _ask_terminal(text, packages), True
        else:
            answer = _ask_window(text, packages)
            shown = answer is not None
    if answer:
        print("Running: " + command_text(packages), flush=True)
        try:
            subprocess.check_call(pip_command(packages))
        except (OSError, subprocess.CalledProcessError) as e:
            msg = (f"The installation failed ({e}).\nInstall the packages yourself with:\n"
                   f"    {command_text(packages)}")
            print(msg, file=sys.stderr)
            if not terminal:
                _tell_window("PlotSpectra", msg)
        importlib.invalidate_caches()
        required, optional = missing_packages()
        shown = False
    if required:
        names = ", ".join(p for p, _ in required)
        msg = (f"PlotSpectra cannot start without: {names}." if shown else
               _describe(required, optional) + "\n\nInstall them with:\n    "
               + command_text([p for p, _ in required + optional]))
        if not terminal and answer is not None:
            _tell_window("PlotSpectra cannot start", msg)
        sys.exit(msg)
    if optional:
        print("PlotSpectra starts without: " + ", ".join(f"{p} ({why})" for p, why in optional)
              + "\nInstall later with:  " + command_text([p for p, _ in optional]),
              file=sys.stderr)

if __name__ == "__main__":
    check()
    print("All the packages needed by PlotSpectra are installed.")
