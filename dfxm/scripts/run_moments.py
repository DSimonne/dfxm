"""
Compute per-pixel DFXM moments for several series (run on a nice node).

Usage: python run_moments.py <master_file> <outdir> <outer_motor>
       <binning> <series> [<series> ...]
"""

import os
import sys
import time

from dfxm.moments import DFXMSeries


def main():
    """Loop over the series given on the command line."""
    master_file, outdir, outer_motor, binning, *series_list = sys.argv[1:]
    os.makedirs(outdir, exist_ok=True)
    for series in series_list:
        start = time.time()
        dataset = DFXMSeries(
            master_file,
            series,
            outer_motor=outer_motor,
            binning=int(binning),
        )
        print(f"{series}: {len(dataset.scans)} scans", flush=True)
        for name, reason in dataset.skipped:
            print(f"  skipped {name}: {reason}", flush=True)
        dataset.estimate_background()
        dataset.accumulate_moments()
        path = os.path.join(outdir, f"{series}_bin{binning}.h5")
        dataset.save(path)
        print(f"  saved {path} in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
