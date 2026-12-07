"""Checks of the grain statistics and the geometric 2theta term."""

import numpy as np

from dfxm.grain import (
    gnd_density_from_kam,
    interquartile,
    kernel_average_misorientation,
    weighted_fwhm,
)
from dfxm.report import geometric_two_theta_slope


def test_weighted_fwhm_of_gaussian():
    """FWHM of a sampled Gaussian distribution."""
    values = np.linspace(-1, 1, 2001)
    sigma = 0.1
    weights = np.exp(-0.5 * (values / sigma) ** 2)
    expected = 2 * np.sqrt(2 * np.log(2)) * sigma
    np.testing.assert_allclose(weighted_fwhm(values, weights), expected)


def test_interquartile_ignores_nan():
    """IQR of 0..100 with NaN."""
    values = np.append(np.arange(101.0), np.nan)
    np.testing.assert_allclose(interquartile(values), 50)


def test_geometric_slope_small_angle():
    """pixel / d1 in degrees (45 nm at 343.6 mm: 7.54e-6 deg)."""
    slope = geometric_two_theta_slope(45.193e-9, 343.601e-3)
    np.testing.assert_allclose(slope, 7.536e-6, rtol=1e-3)


def test_kam_of_linear_gradient():
    """A tilt gradient g per pixel along x gives KAM = 6 g / 8 inside."""
    gradient = 1e-3
    tilt = np.tile(np.arange(20) * gradient, (20, 1))
    mask = np.ones(tilt.shape, dtype=bool)
    mask[:, [0, -1]] = False
    mask[[0, -1], :] = False
    kam = kernel_average_misorientation(tilt, mask)
    np.testing.assert_allclose(kam[5, 5], 6 * gradient / 8)
    rho = gnd_density_from_kam(kam[5, 5], 2.48e-10, 1e-6)
    assert rho > 0


def test_column_projection_ignores_vertical_shift():
    """A row shift of the signal does not change the column moment."""
    from dfxm.layers import column_projection

    intensity = np.zeros((1, 10, 3))
    intensity[0, 2:4] = 1.0
    shifted = np.roll(intensity, 4, axis=1)
    com = np.full(intensity.shape, 5.0)
    first = column_projection({"intensity": intensity, "c": com}, "c")
    second = column_projection({"intensity": shifted, "c": com}, "c")
    np.testing.assert_allclose(first, second)


def test_sample_axes_foreshortening():
    """One row is pixel / tan(2 theta) along the beam."""
    from dfxm.layers import sample_axes

    _, along, _ = sample_axes((2, 3, 4), [0.0, 0.01], 1.0, 45.0, 0)
    np.testing.assert_allclose(along, [0.0, 1.0, 2.0])


def test_front_points_recover_a_plane():
    """A tilt step across the plane z = 0.5 along + 10 is recovered."""
    from dfxm.layers import fit_plane, front_points

    z = np.linspace(-49.5, 50.5, 21)
    along = np.linspace(-20, 20, 24)
    transverse = np.linspace(0, 90, 192)
    zz, aa, _ = np.meshgrid(z, along, transverse, indexing="ij")
    stack = np.where(zz > 0.5 * aa + 10, 1.0, -1.0)
    points = front_points(
        stack, (z, along, transverse), row_block=1, column_block=16, level=0.0
    )
    normal, rms = fit_plane(points)
    expected = np.array([-0.5, 0.0, 1.0]) / np.sqrt(1.25)
    np.testing.assert_allclose(np.abs(normal @ expected), 1, atol=1e-3)
    assert rms < 3


def test_directional_misorientation_and_autocorrelation():
    """A gradient along the columns only; a known correlation length."""
    from dfxm.grain import autocorrelation_length, directional_misorientation

    tilt = np.tile(np.arange(30) * 0.01, (20, 1))
    mask = np.ones(tilt.shape, dtype=bool)
    along_rows, along_columns = directional_misorientation(tilt, mask)
    np.testing.assert_allclose(along_rows, 0)
    np.testing.assert_allclose(along_columns, 0.01)
    rng = np.random.default_rng(1)
    noise = rng.normal(size=(128, 128))
    rows, columns = autocorrelation_length(noise, np.ones_like(noise, bool))
    assert rows <= 2 and columns <= 2


def test_count_rocking_peaks_two_subgrains():
    """A pixel with two separated Gaussian peaks counts 2, one counts 1."""
    from dfxm.grain import count_rocking_peaks

    outer, inner = np.meshgrid(np.arange(20), np.arange(30), indexing="ij")
    single = np.exp(-((outer - 10) ** 2 + (inner - 15) ** 2) / 8)
    double = single + 0.7 * np.exp(
        -((outer - 10) ** 2 + (inner - 25) ** 2) / 8
    )
    stack = np.zeros((20, 30, 1, 2))
    stack[:, :, 0, 0] = single
    stack[:, :, 0, 1] = double
    n_peaks, separation = count_rocking_peaks(stack, np.ones((1, 2), bool))
    assert list(n_peaks[0]) == [1, 2]
    np.testing.assert_allclose(separation[0, 1], 10, atol=1)


def test_count_rocking_peaks_border():
    """A second maximum cut by the scan range counts only with border=True."""
    from dfxm.grain import count_rocking_peaks

    outer, inner = np.meshgrid(np.arange(20), np.arange(30), indexing="ij")
    curve = np.exp(-((outer - 10) ** 2 + (inner - 12) ** 2) / 8)
    curve = curve + 0.9 * np.exp(-((outer - 20) ** 2 + (inner - 12) ** 2) / 8)
    stack = curve[:, :, None, None]
    mask = np.ones((1, 1), bool)
    assert count_rocking_peaks(stack, mask)[0][0, 0] == 2
    assert count_rocking_peaks(stack, mask, border=False)[0][0, 0] == 1


def test_orientation_clusters_finds_two_domains():
    """Two well separated orientation populations give k = 2."""
    from dfxm.grain import orientation_clusters

    rng = np.random.default_rng(1)
    a = np.r_[rng.normal(0, 0.01, 500), rng.normal(0.2, 0.01, 500)]
    b = np.r_[rng.normal(0, 0.01, 500), rng.normal(0.1, 0.01, 500)]
    result = orientation_clusters(
        a.reshape(20, 50), b.reshape(20, 50), np.ones((20, 50), bool)
    )
    assert result["k"] == 2
    np.testing.assert_allclose(sorted(result["fractions"]), [0.5, 0.5])


def test_register_on_features_recovers_shift():
    """A textured image shifted by (5, -7) is registered back."""
    from dfxm.grain import register_on_features

    rng = np.random.default_rng(3)
    base = np.exp(rng.normal(0, 1, (300, 300)))
    moved = np.roll(base, (5, -7), axis=(0, 1))
    shift, after, _ = register_on_features(base, moved, (20, 280, 20, 280))
    np.testing.assert_allclose(shift, [-5, 7], atol=0.5)
    assert after > 0.9


def test_repeat_noise_separates_smooth_and_pixel():
    """Pixel noise sigma 0.01 plus a smooth ramp: both recovered."""
    from dfxm.grain import repeat_noise

    rng = np.random.default_rng(4)
    shape = (200, 200)
    ramp = np.linspace(0, 1, 200)[None, :] * np.ones(shape)
    a = {"m": rng.normal(0, 0.01, shape) + ramp}
    b = {"m": rng.normal(0, 0.01, shape)}
    result = repeat_noise(a, b, np.ones(shape, bool), "m")
    np.testing.assert_allclose(result["pixel_sigma"], 0.01, rtol=0.15)
    assert result["smooth_iqr"] > 0.3


def test_grain_mask_keeps_largest_region_2x():
    """A second bright object in a 2x field is not part of the grain."""
    from dfxm.grain import grain_mask

    intensity = np.full((100, 100), 10.0)
    intensity[20:70, 20:80] = 1e4
    intensity[90:95, 60:95] = 1e4
    maps = {"intensity": intensity, "fwhm_mu": np.ones_like(intensity)}
    mask, _ = grain_mask(maps, "2x")
    assert mask[40, 40] and not mask[92, 70]
