"""Checks of the grain statistics and the geometric 2theta term."""

import numpy as np

from dfxm.grain import interquartile, weighted_fwhm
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
