"""Synthetic check of DFXMSeries: known per-pixel Gaussian peaks."""

import h5py
import numpy as np

from dfxm.moments import DFXMSeries, axial_strain_from_two_theta


def _write_series(path, chi_values, mu_values, centre_mu, sigma):
    """Fake BLISS master file with one fscan of mu per chi value."""
    rng = np.random.default_rng(0)
    ny, nx = centre_mu.shape
    with h5py.File(path, "w") as f:
        for j, chi in enumerate(chi_values, start=1):
            entry = f.create_group(f"fake_mosa_{j}.1")
            positioners = entry.create_group("instrument/positioners")
            positioners["chi"] = chi
            positioners["obpitch"] = 18.0
            measurement = entry.create_group("measurement")
            measurement["mu"] = mu_values
            chi_weight = np.exp(-0.5 * (chi / sigma) ** 2)
            frames = []
            for mu in mu_values:
                peak = np.exp(-0.5 * ((mu - centre_mu) / sigma) ** 2)
                signal = 2000 * chi_weight * peak
                frames.append(rng.poisson(100 + signal, size=(ny, nx)))
            measurement["pco_ff"] = np.array(frames, dtype=np.uint16)
        # an aborted scan that must be skipped
        aborted = f.create_group(f"fake_mosa_{len(chi_values) + 1}.1")
        aborted.create_group("instrument/positioners")["chi"] = 9.0


def test_moments_recover_gaussian(tmp_path):
    """COM and FWHM of a Gaussian rocking curve per pixel."""
    sigma = 0.05  # deg
    chi_values = np.linspace(-0.3, 0.3, 25)
    mu_values = np.linspace(8.7, 9.3, 61)
    centre_mu = np.full((8, 8), 9.0)
    centre_mu[:, 4:] = 9.05
    path = str(tmp_path / "fake.h5")
    _write_series(path, chi_values, mu_values, centre_mu, sigma)
    series = DFXMSeries(path, "fake_mosa", outer_motor="chi")
    assert len(series.scans) == 25
    assert len(series.skipped) == 1
    maps = series.accumulate_moments()
    fwhm = 2 * np.sqrt(2 * np.log(2)) * sigma
    np.testing.assert_allclose(maps["com_mu"], centre_mu, atol=2e-3)
    np.testing.assert_allclose(maps["com_chi"], 0, atol=2e-3)
    np.testing.assert_allclose(maps["fwhm_mu"], fwhm, rtol=0.1)
    np.testing.assert_allclose(maps["fwhm_chi"], fwhm, rtol=0.1)
    assert np.all(np.abs(maps["kurt_mu"]) < 1)


def test_axial_strain_sign():
    """A larger 2theta means a smaller d spacing (compressive strain)."""
    assert axial_strain_from_two_theta(18.6, 18.5) < 0
    np.testing.assert_allclose(axial_strain_from_two_theta(18.5, 18.5), 0)
