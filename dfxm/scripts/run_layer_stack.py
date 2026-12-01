"""
Moments of a DFXM layer series (line beam, one BLISS dataset per layer).

Each layer ``<prefix>_<i>`` is one ``DFXMSeries`` (its scans are rocking
scans, repeated or stepped in ``outer_motor``); the per-layer maps are
stacked into ``maps/<name>`` of shape (layer, row, column), with the
layer motor value in ``layer_positions``.

Usage: python run_layer_stack.py <master> <output.h5> <prefix>
       <first_layer> <last_layer> <outer_motor> <layer_motor>
       <y0> <y1> <scan_regex_suffix> [shift_rates_json]
``scan_regex_suffix`` follows ``<prefix>_<i>``, e.g. ``_(?:(\\d{4})_)?1\\.1$``
or ``_(\\d+)\\.1$``. ``shift_rates_json`` (optional), e.g.
``'{"outer": [-3000, 0]}'``: image motion in full-resolution px per motor
unit, removed in every layer (``DFXMSeries`` ``shift_rates``).
"""

import json
import re
import sys
import time

import h5py
import numpy as np

from dfxm.moments import DFXMSeries


def main():
    """Loop over the layers and write one stacked file."""
    (
        master_file,
        output,
        prefix,
        first,
        last,
        outer_motor,
        layer_motor,
        y0,
        y1,
        suffix,
    ) = sys.argv[1:11]
    shift_rates = json.loads(sys.argv[11]) if len(sys.argv) > 11 else None
    stacks = {}
    positions = []
    layers = []
    for layer in range(int(first), int(last) + 1):
        start = time.time()
        series = f"{prefix}_{layer}"
        try:
            dataset = DFXMSeries(
                master_file,
                series,
                outer_motor=outer_motor,
                roi=(int(y0), int(y1), 0, None),
                scan_pattern=re.escape(series) + suffix,
                shift_rates=shift_rates,
            )
        except ValueError as error:
            print(f"{series}: {error}", flush=True)
            continue
        dataset.estimate_background()
        dataset.accumulate_moments()
        with h5py.File(master_file, "r") as f:
            name = dataset.scans[0][1]
            value = f[name]["instrument/positioners"][layer_motor][()]
        positions.append(float(np.atleast_1d(value)[0]))
        layers.append(layer)
        for key, value in dataset.maps.items():
            stacks.setdefault(key, []).append(value)
        print(
            f"{series}: {len(dataset.scans)} scans, "
            f"{len(dataset.skipped)} skipped, {time.time() - start:.0f} s",
            flush=True,
        )
    with h5py.File(output, "w") as f:
        f.attrs["master_file"] = master_file
        f.attrs["prefix"] = prefix
        f.attrs["outer_motor"] = outer_motor
        f.attrs["layer_motor"] = layer_motor
        f.attrs["rows"] = (int(y0), int(y1))
        f.attrs["shift_rates"] = json.dumps(shift_rates or {})
        f["layer_positions"] = np.array(positions)
        f["layers"] = np.array(layers)
        for key, value in stacks.items():
            f.create_dataset(
                f"maps/{key}", data=np.stack(value), compression="gzip"
            )
    print(f"saved {output}", flush=True)


if __name__ == "__main__":
    main()
