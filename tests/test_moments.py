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


def _write_moving_series(path, chi_values, mu_values, rate_px_per_deg):
    """Textured grain whose image moves along x with chi."""
    rng = np.random.default_rng(5)
    ny, nx = 64, 128
    texture = np.exp(rng.normal(0, 1, (ny, nx + 200)))
    with h5py.File(path, "w") as f:
        for j, chi in enumerate(chi_values, start=1):
            entry = f.create_group(f"move_{j}.1")
            positioners = entry.create_group("instrument/positioners")
            positioners["chi"] = chi
            positioners["obpitch"] = 18.0
            measurement = entry.create_group("measurement")
            measurement["mu"] = mu_values
            offset = round(
                rate_px_per_deg * (chi - chi_values[len(chi_values) // 2])
            )
            image = texture[:, 100 - offset : 100 - offset + nx]
            chi_weight = np.exp(-0.5 * (chi / 0.05) ** 2)
            frames = []
            for mu in mu_values:
                peak = np.exp(-0.5 * ((mu - 9.0) / 0.05) ** 2)
                frames.append(
                    rng.poisson(100 + 200 * image * chi_weight * peak)
                )
            measurement["pco_ff"] = np.array(frames, dtype=np.uint16)


def test_outer_shift_measured_and_corrected(tmp_path):
    """A known image motion with chi is measured and removed."""
    chi_values = np.linspace(-0.12, 0.12, 13)
    mu_values = np.linspace(8.8, 9.2, 21)
    rate = 150.0  # px per degree, along x
    path = str(tmp_path / "move.h5")
    _write_moving_series(path, chi_values, mu_values, rate)
    series = DFXMSeries(path, "move", outer_motor="chi")
    measured = series.measure_outer_shifts(
        binning=1, high_pass=3, frame_step=1, border=5
    )
    np.testing.assert_allclose(measured["rate"][1], rate, rtol=0.15)
    assert abs(measured["rate"][0]) < 0.15 * rate
    corrected = DFXMSeries(
        path, "move", outer_motor="chi", shift_rates={"outer": (0, rate)}
    )
    maps = corrected.accumulate_moments()
    raw = DFXMSeries(path, "move", outer_motor="chi").accumulate_moments()
    # without correction each pixel mixes positions: chi COM varies across x
    inner = (slice(10, -10), slice(30, -30))
    assert np.nanstd(maps["com_chi"][inner]) < np.nanstd(raw["com_chi"][inner])


def test_visible_outer_range_truncation():
    """A fast-moving image: edge columns see only part of the outer scan."""
    from dfxm.moments import untruncated_outer, visible_outer_range

    outer = np.linspace(-0.1, 0.1, 21)
    low, high = visible_outer_range(outer, (0, 1000.0), (4, 200))
    # middle column sees +-0.1 deg (+-100 px), edge columns only one side
    assert low[0, 100] == outer[0] and high[0, 99] == outer[-1]
    assert low[0, 0] >= -1e-9  # column 0 is only seen at positive offsets
    assert high[0, -1] <= 1e-9
    com = np.zeros((4, 200))
    fwhm = np.full((4, 200), 0.03)
    keep = untruncated_outer(com, fwhm, low, high, margin=0.01)
    assert keep[0, 100] and not keep[0, 0] and not keep[0, -1]
