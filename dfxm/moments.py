"""
Headless per-pixel moment analysis of DFXM rocking series (ID03 BLISS).

A *series* is a set of BLISS scans named ``<series>_<j>.1`` in one
sample master file: each scan is a rocking ``fscan`` of the inner motor
(``mu``) at one value of the outer motor (``chi`` for a mosaicity scan,
``obpitch`` = 2theta for a strain scan). Frames are streamed one at a
time, so a 2048 x 2048 x 1800-frame series needs ~1-2 GB instead of
loading the whole stack as darfix does in memory.

Moments are intensity-weighted over the background-subtracted,
thresholded counts, as in darfix (Garriga Ferrer et al. 2023,
J. Synchrotron Rad. 30, 527).
"""

import datetime
import re

import h5py
import hdf5plugin  # noqa: F401  (registers the bitshuffle/LZ4 filter)
import numpy as np


class DFXMSeries:
    r"""
    One DFXM rocking series (mosaicity or strain) read from BLISS files.

    :param master_file: BLISS sample master file (``ma6283_<sample>.h5``)
    :param series: scan-name prefix, e.g. ``Fe_22440003_mosa_proj_2x``
    :param outer_motor: positioner stepped between scans (``chi`` or
        ``obpitch``)
    :param inner_motor: motor rocked inside each fscan (``mu``)
    :param detector: detector dataset in ``measurement``
    :param binning: square pixel binning applied on the fly (1 = none)
    :param roi: optional detector ROI ``(y0, y1, x0, x1)`` before binning
    :param scan_pattern: regex for the scan names of the series, with one
        optional group giving the scan order (a scan whose group did not
        match counts as 1); default ``<series>_(\d+)\.1$``. Example for
        BLISS datasets whose scans are ``<series>_1.1``,
        ``<series>_0002_1.1``, ...: ``<series>_(?:(\d{4})_)?1\.1$``
    """

    def __init__(
        self,
        master_file,
        series,
        outer_motor="chi",
        inner_motor="mu",
        detector="pco_ff",
        binning=1,
        roi=None,
        scan_pattern=None,
    ):
        self.master_file = master_file
        self.scan_pattern = scan_pattern
        self.series = series
        self.outer_motor = outer_motor
        self.inner_motor = inner_motor
        self.detector = detector
        self.binning = binning
        self.roi = roi
        self.scans = self._find_scans()
        self.background = None
        self.background_noise = None
        self.maps = {}

    def _find_scans(self):
        """
        List ``(index, scan_name, outer_value)`` sorted by index.

        Keeps only complete rocking scans: the detector dataset exists and
        has the most common frame count of the series; for a mosaicity
        series (outer motor not ``obpitch``) also the most common 2theta.
        Rejected scans are listed in ``self.skipped``.
        """
        if self.scan_pattern is None:
            text = re.escape(self.series) + r"_(\d+)\.1$"
        else:
            text = self.scan_pattern
        pattern = re.compile(text)
        candidates = []
        self.skipped = []
        with h5py.File(self.master_file, "r") as f:
            for name in f:
                match = pattern.match(name)
                if match is None:
                    continue
                entry = f[name]
                has_data = (
                    "measurement" in entry
                    and self.detector in entry["measurement"]
                )
                if not has_data:
                    self.skipped.append((name, "no detector data"))
                    continue
                positioners = entry["instrument/positioners"]
                outer = np.atleast_1d(positioners[self.outer_motor][()])
                two_theta = np.atleast_1d(positioners["obpitch"][()])
                n_frames = entry["measurement"][self.detector].shape[0]
                candidates.append(
                    (
                        int(match.group(1) or 1),
                        name,
                        float(outer[0]),
                        n_frames,
                        round(float(two_theta[0]), 4),
                    )
                )
        if not candidates:
            raise ValueError(f"No scan matches {self.series}_<j>.1")
        frame_counts = [c[3] for c in candidates]
        nominal_frames = max(set(frame_counts), key=frame_counts.count)
        two_thetas = [c[4] for c in candidates]
        nominal_two_theta = max(set(two_thetas), key=two_thetas.count)
        scans = []
        for number, name, outer, n_frames, two_theta in sorted(candidates):
            if n_frames != nominal_frames:
                self.skipped.append((name, f"{n_frames} frames"))
                continue
            off_two_theta = two_theta != nominal_two_theta
            if self.outer_motor != "obpitch" and off_two_theta:
                self.skipped.append((name, f"obpitch {two_theta}"))
                continue
            scans.append((number, name, outer))
        return scans

    def time_window(self):
        """First start and last end time (datetimes) of the scans used."""
        starts = []
        ends = []
        with h5py.File(self.master_file, "r") as f:
            for _, name, _ in self.scans:
                for key, values in [
                    ("start_time", starts),
                    ("end_time", ends),
                ]:
                    stamp = f[name][key][()].decode()[:19]
                    values.append(datetime.datetime.fromisoformat(stamp))
        return min(starts), max(ends)

    @property
    def outer_values(self):
        """Outer-motor value of each scan (deg)."""
        return np.array([scan[2] for scan in self.scans])

    def _prepare(self, frame):
        """Crop and bin one raw frame, returned as float32."""
        frame = np.asarray(frame, dtype=np.float32)
        if self.roi is not None:
            y0, y1, x0, x1 = self.roi
            frame = frame[y0:y1, x0:x1]
        b = self.binning
        if b > 1:
            ny = frame.shape[0] // b * b
            nx = frame.shape[1] // b * b
            frame = frame[:ny, :nx].reshape(ny // b, b, nx // b, b)
            frame = frame.mean(axis=(1, 3))
        return frame

    def iter_frames(self, frame_indices=None):
        """
        Yield ``(scan_number, outer, inner, frame)`` for every frame.

        :param frame_indices: callable ``n_frames -> indices`` to read a
            subset of each scan (default all frames)
        """
        with h5py.File(self.master_file, "r") as f:
            for number, name, outer in self.scans:
                measurement = f[name]["measurement"]
                inner = measurement[self.inner_motor][()]
                data = measurement[self.detector]
                n_frames = min(len(inner), data.shape[0])
                if frame_indices is None:
                    indices = range(n_frames)
                else:
                    indices = frame_indices(n_frames)
                for i in indices:
                    frame = self._prepare(data[i])
                    yield number, outer, float(inner[i]), frame

    def subset(self, keep):
        """
        Copy of the series restricted to some of its scans.

        Used to split repeated scans into independent halves (noise floor
        of the moments) or to drop scans.

        :param keep: indices into ``self.scans`` (e.g. ``slice(0, None, 2)``)
        :return: new ``DFXMSeries`` with the same settings
        """
        import copy

        other = copy.copy(self)
        other.scans = list(np.asarray(self.scans, dtype=object)[keep])
        other.scans = [tuple(scan) for scan in other.scans]
        other.background = None
        other.background_noise = None
        other.peak_counts = None
        other.maps = {}
        return other

    def binned_stack(self, threshold_sigma=5.0):
        """
        Thresholded, background-subtracted counts as one array.

        Shape (outer steps, frames per scan, rows, columns): the full
        rocking curve of every pixel, for per-pixel peak analysis. Use a
        binning and an ROI that keep it in memory.

        :param threshold_sigma: noise threshold (per-pixel background
            spread)
        :return: float32 array
        """
        if self.background is None:
            self.estimate_background()
        threshold = threshold_sigma * np.maximum(self.background_noise, 1)
        n_frames = None
        frames = []
        for _, _, _, frame in self.iter_frames():
            counts = frame - self.background
            counts[counts < threshold] = 0
            frames.append(counts.astype(np.float32))
        n_outer = len(self.scans)
        n_frames = len(frames) // n_outer
        stack = np.stack(frames[: n_outer * n_frames])
        return stack.reshape(n_outer, n_frames, *stack.shape[1:])

    def estimate_background(
        self,
        n_edge=3,
    ):
        """
        Per-pixel background from the rocking-curve tails.

        Takes the first and last ``n_edge`` frames of every scan (off the
        Bragg condition for a well-centred rocking range) and stores the
        per-pixel median in ``self.background`` and the robust spread
        (1.4826 x MAD) in ``self.background_noise``.

        :param n_edge: frames taken at each end of every scan
        """

        def edges(n_frames):
            first = list(range(n_edge))
            last = list(range(n_frames - n_edge, n_frames))
            return first + last

        stack = np.stack(
            [frame for *_, frame in self.iter_frames(frame_indices=edges)]
        )
        self.background = np.median(stack, axis=0)
        deviation = np.abs(stack - self.background)
        self.background_noise = 1.4826 * np.median(deviation, axis=0)
        self.n_background_frames = stack.shape[0]
        return self.background

    def find_peak_counts(self):
        """
        First pass: per-pixel maximum of the background-subtracted counts.

        Stored in ``self.peak_counts``; used by the relative threshold.
        """
        if self.background is None:
            self.estimate_background()
        peak = np.zeros(self.background.shape, dtype=np.float32)
        for *_, frame in self.iter_frames():
            np.maximum(peak, frame - self.background, out=peak)
        self.peak_counts = peak
        return peak

    def accumulate_moments(
        self,
        threshold_sigma=5.0,
        relative_threshold=0.02,
        saturation=65535,
    ):
        """
        Stream all frames and compute per-pixel moments along both motors.

        Counts are ``I = frame - background``, set to 0 below
        ``max(threshold_sigma * noise, relative_threshold * peak)`` where
        ``noise`` is the per-pixel background spread and ``peak`` the
        pixel's maximum count (first pass, ``find_peak_counts``). The
        relative cut removes isolated noise frames far from the Bragg
        peak, which otherwise dominate skewness, kurtosis and FWHM.
        Motor values are centred on the series medians before the sums
        (float64 cancellation in the 4th moment). Results go to
        ``self.maps`` (deg for positions and widths) and
        ``self.distribution`` (grain-integrated counts per frame).

        :param threshold_sigma: noise threshold in units of the per-pixel
            background spread
        :param relative_threshold: fraction of the pixel's peak counts
            below which counts are ignored (0 = no relative cut, one pass)
        :param saturation: raw count value flagged as saturated
        """
        if self.background is None:
            self.estimate_background()
        noise = np.maximum(self.background_noise, 1)
        threshold = threshold_sigma * noise
        if relative_threshold > 0:
            if getattr(self, "peak_counts", None) is None:
                self.find_peak_counts()
            relative = relative_threshold * self.peak_counts
            threshold = np.maximum(threshold, relative)
        self.thresholds = {
            "threshold_sigma": threshold_sigma,
            "relative_threshold": relative_threshold,
        }
        shape = self.background.shape
        # reference values (deg) subtracted before the power sums
        self.inner_reference = self._inner_median()
        self.outer_reference = float(np.median(self.outer_values))
        # running sums: weight, first..fourth raw moments, cross term
        acc = {
            key: np.zeros(shape, dtype=np.float64)
            for key in [
                "s0", "a1", "a2", "a3", "a4",
                "b1", "b2", "b3", "b4", "ab",
            ]
        }  # fmt: skip
        peak_value = np.zeros(shape, dtype=np.float32)
        n_saturated = np.zeros(shape, dtype=np.int32)
        records = []
        for number, outer, inner, frame in self.iter_frames():
            n_saturated += frame >= saturation
            counts = frame - self.background
            counts[counts < threshold] = 0
            np.maximum(peak_value, counts, out=peak_value)
            weights = counts.astype(np.float64)
            acc["s0"] += weights
            inner_centred = inner - self.inner_reference
            outer_centred = outer - self.outer_reference
            for k in range(1, 5):
                acc[f"a{k}"] += weights * inner_centred**k
                acc[f"b{k}"] += weights * outer_centred**k
            acc["ab"] += weights * inner_centred * outer_centred
            records.append((number, outer, inner, float(counts.sum())))
        self.distribution = np.array(records)
        self.maps = self._moments_to_maps(acc)
        self.maps["peak_counts"] = peak_value
        self.maps["n_saturated"] = n_saturated
        return self.maps

    def _inner_median(self):
        """Median inner-motor value over all scans (deg)."""
        values = []
        with h5py.File(self.master_file, "r") as f:
            for _, name, _ in self.scans:
                measurement = f[name]["measurement"]
                values.append(measurement[self.inner_motor][()])
        return float(np.median(np.concatenate(values)))

    @staticmethod
    def _central(raw, weight):
        """Mean, std, skewness, excess kurtosis from raw moment sums."""
        with np.errstate(invalid="ignore", divide="ignore"):
            m1 = raw[0] / weight
            m2 = raw[1] / weight
            m3 = raw[2] / weight
            m4 = raw[3] / weight
            var = np.clip(m2 - m1**2, 0, None)
            mu3 = m3 - 3 * m1 * m2 + 2 * m1**3
            mu4 = m4 - 4 * m1 * m3 + 6 * m1**2 * m2 - 3 * m1**4
            std = np.sqrt(var)
            skew = mu3 / std**3
            kurt = mu4 / var**2 - 3
        return m1, std, skew, kurt

    def _moments_to_maps(self, acc):
        """Convert the running sums into named per-pixel maps."""
        weight = np.where(acc["s0"] > 0, acc["s0"], np.nan)
        maps = {"intensity": acc["s0"].astype(np.float32)}
        sigma_to_fwhm = 2 * np.sqrt(2 * np.log(2))
        for letter, motor in [("a", self.inner_motor), ("b", "outer")]:
            raw = [acc[f"{letter}{k}"] for k in range(1, 5)]
            mean, std, skew, kurt = self._central(raw, weight)
            name = motor if letter == "a" else self.outer_motor
            if letter == "a":
                reference = self.inner_reference
            else:
                reference = self.outer_reference
            maps[f"com_{name}"] = (mean + reference).astype(np.float32)
            maps[f"fwhm_{name}"] = (sigma_to_fwhm * std).astype(np.float32)
            maps[f"skew_{name}"] = skew.astype(np.float32)
            maps[f"kurt_{name}"] = kurt.astype(np.float32)
        with np.errstate(invalid="ignore"):
            mean_a = acc["a1"] / weight
            mean_b = acc["b1"] / weight
            cov = acc["ab"] / weight - mean_a * mean_b
        maps["cov_inner_outer"] = cov.astype(np.float32)
        return maps

    def save(self, path):
        """Write maps, background and the per-frame distribution to HDF5."""
        with h5py.File(path, "w") as f:
            f.attrs["series"] = self.series
            f.attrs["master_file"] = self.master_file
            f.attrs["outer_motor"] = self.outer_motor
            f.attrs["inner_motor"] = self.inner_motor
            f.attrs["binning"] = self.binning
            for key, value in self.thresholds.items():
                f.attrs[key] = value
            f.attrs["n_background_frames"] = self.n_background_frames
            f.attrs["skipped_scans"] = [
                f"{name}: {reason}" for name, reason in self.skipped
            ]
            f.attrs["roi"] = (
                np.array(self.roi) if self.roi is not None else np.array([])
            )
            for name, value in self.maps.items():
                f.create_dataset(
                    f"maps/{name}", data=value, compression="gzip"
                )
            f.create_dataset("background/median", data=self.background)
            f.create_dataset("background/noise", data=self.background_noise)
            f.create_dataset("distribution", data=self.distribution)
            f["distribution"].attrs["columns"] = "scan,outer,inner,counts"
            f.create_dataset("outer_values", data=self.outer_values)


def load_maps(path):
    """Read the maps and the per-frame distribution written by ``save``."""
    with h5py.File(path, "r") as f:
        maps = {name: f["maps"][name][()] for name in f["maps"]}
        distribution = f["distribution"][()]
        attrs = dict(f.attrs)
    return maps, distribution, attrs


def axial_strain_from_two_theta(
    two_theta,
    two_theta_reference,
):
    """
    Axial strain along Q from the scattering angle (Bragg's law).

    ``eps = d / d_ref - 1 = sin(theta_ref) / sin(theta) - 1``

    :param two_theta: per-pixel 2theta (deg)
    :param two_theta_reference: reference 2theta (deg)
    """
    theta = np.deg2rad(np.asarray(two_theta) / 2)
    theta_reference = np.deg2rad(two_theta_reference / 2)
    return np.sin(theta_reference) / np.sin(theta) - 1
