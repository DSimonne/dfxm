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
