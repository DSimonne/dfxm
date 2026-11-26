"""Readers for electrochemistry logs recorded next to DFXM experiments."""

import datetime

import numpy as np


def read_pstrace_csv(path):
    """
    Read a PalmSens PSTrace CSV export (UTF-16, curves side by side).

    Each technique gives four curves (aux input, cell potential, current,
    WE potential), each as a (time, value) column pair.

    :param path: CSV file exported by PSTrace
    :return: list of dicts, one per technique run, with ``start``
        (datetime, PSTrace clock), ``note``, ``time`` (s), ``current``
        (uA), ``potential`` (V, measured WE potential) and ``charge``
        (C, integral of the current)
    """
    with open(path, encoding="utf-16") as f:
        lines = f.read().splitlines()
    notes = lines[2].split(",")[::2]
    starts = lines[4].split(",")[1::2]
    columns = []
    for line in lines[6:]:
        if not line.strip():
            continue
        columns.append([_to_float(x) for x in line.split(",")])
    width = max(len(c) for c in columns)
    table = np.full((len(columns), width), np.nan)
    for i, values in enumerate(columns):
        table[i, : len(values)] = values
    runs = []
    for run in range(width // 8):
        first = 8 * run
        time = table[:, first + 4]
        current = table[:, first + 5]
        valid = np.isfinite(time) & np.isfinite(current)
        potential = table[:, first + 7][valid]
        start = datetime.datetime.fromisoformat(starts[4 * run].strip())
        runs.append(
            {
                "start": start,
                "note": notes[4 * run].strip(),
                "time": time[valid],
                "current": current[valid],
                "potential": potential,
                "charge": float(
                    np.trapezoid(current[valid], time[valid]) * 1e-6
                ),
            }
        )
    return runs


def _to_float(text):
    """Float or NaN."""
    try:
        return float(text)
    except ValueError:
        return np.nan
