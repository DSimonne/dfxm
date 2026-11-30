"""
Grain statistics from DFXM moment maps (masks, widths, spreads, strain).

Work on the files written by ``dfxm.moments.DFXMSeries.save``.
"""

import numpy as np
from skimage.filters import threshold_otsu

from dfxm.moments import axial_strain_from_two_theta, load_maps

SIGMA_TO_FWHM = 2 * np.sqrt(2 * np.log(2))


def grain_mask(
    maps,
    magnification,
):
    """
    Grain mask for one dataset, chosen from that dataset's own data.

    2x: the grain edge is inside the field, so Otsu on log10 intensity
    (bimodal histogram: grain vs background). 10x: the field is inside
    the grain, so keep pixels above 10 % of the median intensity (drops
    only the dead/shadowed pixels).

    :param maps: dict from ``load_maps``
    :param magnification: ``"2x"`` or ``"10x"``
    :return: boolean mask, threshold used (counts)
    """
    intensity = maps["intensity"]
    positive = intensity[intensity > 0]
    if magnification == "2x":
        threshold = 10 ** threshold_otsu(np.log10(positive))
    else:
        threshold = 0.1 * np.median(positive)
    mask = intensity > threshold
    mask &= np.isfinite(maps["fwhm_mu"])
    return mask, threshold


def distribution_2d(distribution):
    """
    Grain-integrated intensity on the (outer, inner) grid.

    :param distribution: array (frames, 4) = scan, outer, inner, counts
    :return: outer values (n), inner values (m, mean over scans),
        intensity (n, m)
    """
    outer_values = np.unique(distribution[:, 1])
    n_outer = len(outer_values)
    counts = distribution[:, 3].reshape(n_outer, -1)
    inner_values = distribution[:, 2].reshape(n_outer, -1).mean(axis=0)
    return outer_values, inner_values, counts


def weighted_fwhm(values, weights):
    """FWHM (2.355 sigma) of a weighted 1D distribution."""
    centre = np.sum(values * weights) / np.sum(weights)
    variance = np.sum((values - centre) ** 2 * weights) / np.sum(weights)
    return SIGMA_TO_FWHM * np.sqrt(variance)


def interquartile(values):
    """75th - 25th percentile, ignoring NaN."""
    upper, lower = np.nanpercentile(values, [75, 25])
    return upper - lower


def mosaicity_summary(path, magnification):
    """
    Grain statistics of one mosaicity series.

    :param path: moments file written by ``DFXMSeries.save``
    :param magnification: ``"2x"`` or ``"10x"``
    :return: dict of statistics (deg), maps, mask, distribution grid
    """
    maps, distribution, _attrs = load_maps(path)
    mask, threshold = grain_mask(maps, magnification)
    chi, mu, counts = distribution_2d(distribution)
    summary = {
        "mask_fraction": mask.mean(),
        "threshold": threshold,
        "local_fwhm_mu": np.nanmedian(maps["fwhm_mu"][mask]),
        "local_fwhm_chi": np.nanmedian(maps["fwhm_chi"][mask]),
        "spread_mu": interquartile(maps["com_mu"][mask]),
        "spread_chi": interquartile(maps["com_chi"][mask]),
        "global_fwhm_mu": weighted_fwhm(mu, counts.sum(axis=0)),
        "global_fwhm_chi": weighted_fwhm(chi, counts.sum(axis=1)),
        "chi_edge_fraction": max(counts.sum(1)[[0, -1]]) / counts.sum(1).max(),
        "n_scans": len(chi),
    }
    return summary, maps, mask, (chi, mu, counts)


def strain_summary(path, magnification):
    """
    Relative axial strain of one strain (obpitch) series.

    The reference 2theta is the grain median of the same dataset:
    absolute 2theta is not comparable between remounts (sample height,
    obpitch zero), so only the strain distribution inside the grain is
    used.

    :param path: moments file of an obpitch series
    :param magnification: ``"2x"`` or ``"10x"``
    """
    maps, distribution, _attrs = load_maps(path)
    mask, _threshold = grain_mask(maps, magnification)
    two_theta = maps["com_obpitch"]
    reference = np.nanmedian(two_theta[mask])
    strain = axial_strain_from_two_theta(two_theta, reference)
    two_theta_values, _, counts = distribution_2d(distribution)
    summary = {
        "two_theta_reference": reference,
        "strain_iqr": interquartile(strain[mask]),
        "strain_p5_p95": np.subtract(*np.nanpercentile(strain[mask], [95, 5])),
        "local_fwhm_two_theta": np.nanmedian(maps["fwhm_obpitch"][mask]),
        "global_fwhm_two_theta": weighted_fwhm(
            two_theta_values, counts.sum(axis=1)
        ),
        "two_theta_edge_fraction": max(counts.sum(1)[[0, -1]])
        / counts.sum(1).max(),
        "mask_fraction": mask.mean(),
    }
    return summary, maps, mask, strain


def kernel_average_misorientation(tilt, mask):
    """
    Mean absolute tilt difference to the valid 3 x 3 neighbours.

    Pal et al. 2025 (ChemRxiv 10.26434/chemrxiv-2025-xs83h, Eq. E2, PDF
    p. 16); pixels with fewer than 2 valid neighbours are NaN.

    :param tilt: per-pixel tilt map (deg), e.g. COM of mu
    :param mask: boolean map of valid pixels
    :return: KAM map (deg)
    """
    total = np.zeros(tilt.shape)
    count = np.zeros(tilt.shape)
    valid = mask & np.isfinite(tilt)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            shifted = np.roll(tilt, (dy, dx), axis=(0, 1))
            shifted_valid = np.roll(valid, (dy, dx), axis=(0, 1))
            pair = valid & shifted_valid
            total[pair] += np.abs(tilt - shifted)[pair]
            count[pair] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        kam = total / count
    return np.where(count >= 2, kam, np.nan)


def gnd_density_from_kam(kam_deg, burgers_m, step_m):
    """
    GND density estimate rho = 2 KAM / (b s) (Pal et al. 2025, Eq. E3).

    A lower bound (statistically stored dislocations give no net
    curvature) that depends on the step ``s`` and on the tilt noise:
    compare conditions only at the same step and noise level.

    :param kam_deg: kernel average misorientation (deg)
    :param burgers_m: Burgers vector length (m)
    :param step_m: pixel step of the tilt map (m)
    :return: density (m^-2)
    """
    return 2 * np.deg2rad(kam_deg) / (burgers_m * step_m)


def directional_misorientation(
    tilt_a,
    mask,
    tilt_b=None,
):
    """
    Absolute misorientation between nearest neighbours, along the rows
    (axis 0) and along the columns (axis 1) separately.

    With two tilt maps the misorientation is sqrt(da^2 + db^2). Keeping
    the two image directions apart matters when they have different
    sample-frame steps (oblique projections: a reflection box beam
    stretches the rows by 1 / sin(theta) on the surface).

    :param tilt_a: first tilt map (deg), e.g. COM of mu
    :param mask: valid pixels
    :param tilt_b: optional second tilt map (deg), e.g. COM of chi
    :return: (values along axis 0, values along axis 1), 1D arrays (deg)
    """
    result = []
    for axis in (0, 1):
        da = np.diff(tilt_a, axis=axis)
        both = np.logical_and(
            np.take(mask, range(mask.shape[axis] - 1), axis=axis),
            np.take(mask, range(1, mask.shape[axis]), axis=axis),
        )
        if tilt_b is not None:
            db = np.diff(tilt_b, axis=axis)
            value = np.sqrt(da**2 + db**2)
        else:
            value = np.abs(da)
        value = value[both]
        result.append(value[np.isfinite(value)])
    return tuple(result)


def autocorrelation_length(
    image,
    mask,
    level=1 / np.e,
):
    """
    Distance (pixels) at which the autocorrelation of a map, inside the
    mask, falls below ``level`` along the rows and along the columns.

    The map minus its masked mean is set to 0 outside the mask; the
    autocorrelation (FFT, zero padded) is normalised by the overlap of
    the mask with itself.

    :param image: map (e.g. a tilt COM)
    :param mask: valid pixels
    :param level: fraction of the zero-lag value
    :return: (length along axis 0, length along axis 1) in pixels
    """
    values = np.where(mask & np.isfinite(image), image, np.nan)
    values = np.nan_to_num(values - np.nanmean(values))
    weights = (mask & np.isfinite(image)).astype(float)
    shape = [2 * n for n in values.shape]
    spectrum = np.fft.rfft2(values, shape)
    overlap = np.fft.irfft2(np.abs(np.fft.rfft2(weights, shape)) ** 2, shape)
    correlation = np.fft.irfft2(np.abs(spectrum) ** 2, shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = correlation / np.where(overlap > 0.5, overlap, np.nan)
    correlation = correlation / correlation[0, 0]
    lengths = []
    for axis in (0, 1):
        profile = correlation[:, 0] if axis == 0 else correlation[0, :]
        half = profile[: values.shape[axis]]
        below = np.nonzero(half < level)[0]
        lengths.append(float(below[0]) if below.size else np.nan)
    return tuple(lengths)
