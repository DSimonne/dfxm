"""
Grain statistics from DFXM moment maps (masks, widths, spreads, strain).

Work on the files written by ``dfxm.moments.DFXMSeries.save``.
"""

import numpy as np
from scipy import ndimage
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
    (bimodal histogram: grain vs background), then the largest connected
    region only (other diffracting objects in the field and isolated
    hot pixels are not the grain). 10x: the field is inside the grain,
    so keep pixels above 10 % of the median intensity (drops only the
    dead/shadowed pixels).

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
    if magnification == "2x" and mask.any():
        labels, _ = ndimage.label(mask)
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == np.argmax(sizes)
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


def count_rocking_peaks(
    stack,
    mask,
    min_fraction=0.2,
    min_distance=2,
    smooth=1.0,
    border=True,
):
    """
    Number of separate maxima in each pixel's 2D rocking curve.

    For every masked pixel, the (outer, inner) intensity is smoothed by a
    Gaussian of ``smooth`` steps and its local maxima above
    ``min_fraction`` of the pixel maximum, at least ``min_distance`` steps
    apart, are counted. Two or more peaks in one pixel mean two
    diffracting volumes with different orientations along the beam path
    (e.g. subgrains seen in projection), which a single COM and FWHM
    merge into one broad curve. A maximum on the first or last step of
    either motor is usually a curve cut by the scan range, not a second
    orientation: ``border=False`` does not count it.

    :param stack: (outer, inner, rows, columns) from ``binned_stack``
    :param mask: (rows, columns) pixels to analyse
    :param min_fraction: smallest peak height relative to the maximum
    :param min_distance: smallest separation between peaks (steps)
    :param smooth: Gaussian sigma in steps (0: none)
    :param border: count maxima on the border of the angular window
    :return: number of peaks (rows, columns; 0 outside the mask), and the
        separation of the two strongest peaks in steps (NaN if one peak)
    """
    from scipy.ndimage import gaussian_filter
    from skimage.feature import peak_local_max

    rows, columns = mask.shape
    n_peaks = np.zeros((rows, columns), dtype=np.int16)
    separation = np.full((rows, columns), np.nan, dtype=np.float32)
    for row, column in zip(*np.nonzero(mask)):
        curve = stack[:, :, row, column]
        if smooth > 0:
            curve = gaussian_filter(curve, smooth)
        top = curve.max()
        if top <= 0:
            continue
        peaks = peak_local_max(
            curve,
            min_distance=min_distance,
            threshold_abs=min_fraction * top,
            exclude_border=False,
        )
        if not border:
            n_outer, n_inner = curve.shape
            inside = (
                (peaks[:, 0] > 0)
                & (peaks[:, 0] < n_outer - 1)
                & (peaks[:, 1] > 0)
                & (peaks[:, 1] < n_inner - 1)
            )
            peaks = peaks[inside]
        n_peaks[row, column] = len(peaks)
        if len(peaks) >= 2:
            heights = curve[peaks[:, 0], peaks[:, 1]]
            first, second = peaks[np.argsort(heights)[::-1][:2]]
            separation[row, column] = np.hypot(*(first - second))
    return n_peaks, separation


def orientation_clusters(
    tilt_a,
    tilt_b,
    mask,
    max_clusters=8,
    max_points=20000,
    seed=0,
):
    """
    Sub-domains in orientation space: Gaussian mixtures on the per-pixel
    (tilt_a, tilt_b) COM pairs, number of components chosen by the
    Bayesian information criterion (as darfix's sub-domain clustering
    groups COM pairs, with k chosen from the data instead of by hand).

    :param tilt_a: first tilt map (deg)
    :param tilt_b: second tilt map (deg)
    :param mask: valid pixels
    :param max_clusters: largest number of components tried
    :param max_points: pixels used for the fits (random subset)
    :param seed: random seed
    :return: dict with ``labels`` (rows, columns; -1 outside), ``k``,
        ``bic`` (per k), component ``means`` (deg) and pixel ``fractions``
    """
    from sklearn.mixture import GaussianMixture

    valid = mask & np.isfinite(tilt_a) & np.isfinite(tilt_b)
    points = np.c_[tilt_a[valid], tilt_b[valid]]
    rng = np.random.default_rng(seed)
    fit_points = points
    if len(points) > max_points:
        fit_points = points[rng.choice(len(points), max_points, replace=False)]
    models = []
    for k in range(1, max_clusters + 1):
        model = GaussianMixture(k, covariance_type="full", random_state=seed)
        models.append(model.fit(fit_points))
    bic = np.array([model.bic(fit_points) for model in models])
    best = models[int(np.argmin(bic))]
    labels = np.full(mask.shape, -1, dtype=np.int16)
    labels[valid] = best.predict(points)
    fractions = np.bincount(labels[valid], minlength=best.n_components)
    return {
        "labels": labels,
        "k": best.n_components,
        "bic": bic,
        "means": best.means_,
        "fractions": fractions / fractions.sum(),
    }


def register_on_features(
    intensity_reference,
    intensity_moving,
    crop,
    high_pass=30,
):
    """
    Shift that registers two intensity maps on their internal features.

    Log intensity minus a Gaussian-smoothed copy (removes the beam
    footprint and smooth vignetting), normalised, inside ``crop``; phase
    cross-correlation. The correlation coefficient after the shift says
    whether the registration is meaningful (between remounts the internal
    contrast can change too much: coefficients ~0.2 are not).

    :param intensity_reference: integrated intensity map of the reference
    :param intensity_moving: map to register onto the reference
    :param crop: (y0, y1, x0, x1) inside both grains
    :param high_pass: Gaussian sigma of the removed background (pixels)
    :return: shift (dy, dx) to apply to the moving map, correlation
        coefficient after and before the shift
    """
    from scipy.ndimage import gaussian_filter
    from skimage.registration import phase_cross_correlation

    def prepare(image):
        log = np.log10(np.clip(image, 0, None) + 1)
        detail = log - gaussian_filter(log, high_pass)
        y0, y1, x0, x1 = crop
        detail = detail[y0:y1, x0:x1]
        return (detail - detail.mean()) / detail.std()

    reference = prepare(intensity_reference)
    moving = prepare(intensity_moving)
    shift, _, _ = phase_cross_correlation(
        reference, moving, upsample_factor=4, normalization=None
    )
    rolled = np.roll(moving, tuple(np.round(shift).astype(int)), axis=(0, 1))
    border = slice(50, -50)
    after = np.corrcoef(
        reference[border, border].ravel(), rolled[border, border].ravel()
    )[0, 1]
    before = np.corrcoef(reference.ravel(), moving.ravel())[0, 1]
    return shift, float(after), float(before)


def repeat_noise(maps_a, maps_b, mask, key, smooth=20):
    """
    Noise of a moment map from two repeated measurements.

    The difference of the two maps (median removed) is split into a
    smooth part (Gaussian, ``smooth`` pixels: drift, range effects) and a
    pixel-scale residual. Returns the IQR of the smooth part and the
    per-map pixel noise sigma = IQR(residual) / 1.349 / sqrt(2), taken
    at least 2 x ``smooth`` pixels inside the mask (edge effects).

    :param maps_a: moment maps of the first measurement
    :param maps_b: moment maps of the repeat
    :param mask: pixels valid in both
    :param key: map name
    :param smooth: Gaussian sigma of the smooth part (pixels)
    :return: dict with ``smooth_iqr``, ``pixel_sigma``, ``median_offset``
    """
    from scipy.ndimage import binary_erosion, gaussian_filter

    difference = np.where(mask, maps_a[key] - maps_b[key], np.nan)
    offset = np.nanmedian(difference)
    difference = difference - offset
    weight = gaussian_filter(mask.astype(float), smooth)
    smooth_part = gaussian_filter(np.nan_to_num(difference), smooth)
    smooth_part = smooth_part / np.maximum(weight, 1e-3)
    # pixel statistics away from the mask edge (smoothing edge effects)
    core = binary_erosion(mask, iterations=2 * smooth)
    if not core.any():
        core = mask
    residual = np.where(core, difference - smooth_part, np.nan)
    return {
        "smooth_iqr": float(
            interquartile(np.where(mask, smooth_part, np.nan))
        ),
        "pixel_sigma": float(interquartile(residual) / 1.349 / np.sqrt(2)),
        "median_offset": float(offset),
    }
