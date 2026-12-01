"""
Figures for DFXM charging/condition series built on dfxm.moments files.

Each function takes moment files and labels (one per condition) and
writes one PNG; nothing experiment-specific is hard coded.
"""

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ks_2samp

from dfxm.grain import (
    autocorrelation_length,
    directional_misorientation,
    distribution_2d,
    gnd_density_from_kam,
    grain_mask,
    interquartile,
    kernel_average_misorientation,
    mosaicity_summary,
    register_on_features,
)
from dfxm.layers import (
    column_projection,
    line_row_profile,
    load_stack,
    sample_axes,
)
from dfxm.moments import axial_strain_from_two_theta, load_maps


def _masked(image, mask):
    """Image with NaN outside the mask."""
    return np.where(mask, image, np.nan)


def _extent(shape, pixel_size_um):
    """imshow extent in um for a detector image."""
    ny, nx = shape
    return [0, nx * pixel_size_um, 0, ny * pixel_size_um]


def mosaicity_maps(
    paths,
    labels,
    magnification,
    pixel_size_um,
    output,
    tilt_range=0.08,
    fwhm_range=(0.03, 0.25),
):
    """
    Rows = conditions; columns = intensity + mask, tilts relative to the
    grain median (mu, chi) and local mu FWHM.

    :param paths: moment files (mosaicity series)
    :param labels: one label per file
    :param magnification: ``"2x"`` or ``"10x"`` (mask rule)
    :param pixel_size_um: effective pixel size in the sample (um)
    :param output: PNG path
    :param tilt_range: colour limit of the tilt maps (deg)
    :param fwhm_range: colour limits of the FWHM map (deg)
    """
    n = len(paths)
    fig, axes = plt.subplots(n, 4, figsize=(15, 3.3 * n), squeeze=False)
    titles = [
        "intensity (log) + mask",
        r"$\Delta\mu$ (deg)",
        r"$\Delta\chi$ (deg)",
        r"local FWHM $\mu$ (deg)",
    ]
    for row, (path, label) in enumerate(zip(paths, labels)):
        maps, _, _ = load_maps(path)
        mask, _ = grain_mask(maps, magnification)
        extent = _extent(mask.shape, pixel_size_um)
        tilt_mu = maps["com_mu"] - np.nanmedian(maps["com_mu"][mask])
        tilt_chi = maps["com_chi"] - np.nanmedian(maps["com_chi"][mask])
        ax = axes[row]
        ax[0].imshow(
            np.log10(maps["intensity"] + 1),
            origin="lower",
            cmap="gray",
            extent=extent,
        )
        ax[0].contour(
            mask,
            [0.5],
            colors="r",
            linewidths=0.6,
            extent=extent,
        )
        panels = [
            (tilt_mu, "coolwarm", -tilt_range, tilt_range),
            (tilt_chi, "coolwarm", -tilt_range, tilt_range),
            (maps["fwhm_mu"], "viridis", *fwhm_range),
        ]
        for col, (image, cmap, vmin, vmax) in enumerate(panels, start=1):
            shown = ax[col].imshow(
                _masked(image, mask),
                origin="lower",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                extent=extent,
            )
            fig.colorbar(shown, ax=ax[col], shrink=0.8)
        ax[0].set_ylabel(f"{label}\ny (um)")
        for col in range(4):
            if row == 0:
                ax[col].set_title(titles[col])
            if row == n - 1:
                ax[col].set_xlabel("x (um)")
    fig.tight_layout()
    fig.savefig(output, dpi=80)
    plt.close(fig)


def orientation_distributions(paths, labels, output, half_range=0.45):
    """
    Grain-integrated (chi, mu) intensity per condition, centred on its
    own centre of mass (absolute angles change at every remount).

    :param paths: moment files (mosaicity series)
    :param labels: one label per file
    :param output: PNG path
    :param half_range: plotted half range around the COM (deg)
    """
    n = len(paths)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.6), squeeze=False)
    for ax, path, label in zip(axes[0], paths, labels):
        _, distribution, _ = load_maps(path)
        chi, mu, counts = distribution_2d(distribution)
        chi_centre = np.sum(chi * counts.sum(1)) / counts.sum()
        mu_centre = np.sum(mu * counts.sum(0)) / counts.sum()
        ax.pcolormesh(
            mu - mu_centre,
            chi - chi_centre,
            counts / counts.max(),
            shading="nearest",
            cmap="magma",
        )
        ax.set_xlim(-half_range, half_range)
        ax.set_ylim(-half_range, half_range)
        ax.set_aspect("equal")
        ax.set_title(label)
        ax.set_xlabel(r"$\mu$ - COM (deg)")
    axes[0][0].set_ylabel(r"$\chi$ - COM (deg)")
    fig.tight_layout()
    fig.savefig(output, dpi=90)
    plt.close(fig)


def width_trend(series, output):
    """
    Local width, spread of tilts and grain-integrated width per condition.

    :param series: dict ``name -> (paths, labels, magnification)``
    :param output: PNG path
    :return: dict ``name -> list of summaries``
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    summaries = {}
    styles = {"2x": "o-", "10x": "s--"}
    for name, (paths, labels, magnification) in series.items():
        rows = [mosaicity_summary(p, magnification)[0] for p in paths]
        summaries[name] = rows
        x = np.arange(len(rows))
        for ax, motor in zip(axes, ["mu", "chi"]):
            style = styles[magnification]
            for key, colour, text in [
                (f"local_fwhm_{motor}", "tab:blue", "local FWHM"),
                (f"spread_{motor}", "tab:orange", "IQR of tilt"),
                (f"global_fwhm_{motor}", "tab:green", "grain FWHM"),
            ]:
                ax.plot(
                    x,
                    [r[key] for r in rows],
                    style,
                    color=colour,
                    label=f"{text} ({magnification})",
                )
            ax.set_xticks(x, labels)
    for ax, motor in zip(axes, [r"$\mu$", r"$\chi$"]):
        ax.set_ylabel(f"{motor} (deg)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output, dpi=90)
    plt.close(fig)
    return summaries


def geometric_two_theta_slope(pixel_size_m, sample_objective_m):
    """
    2theta change per detector row from the imaging geometry (deg/pixel).

    A sample point at height h in the field reaches the objective centre
    at an angle h / d1 from the optical axis, so the 2theta accepted for
    that pixel shifts by pixel / d1 per row.

    :param pixel_size_m: effective pixel size in the sample (m)
    :param sample_objective_m: sample-objective distance d1 along the
        diffracted beam (m)
    """
    return np.rad2deg(pixel_size_m / sample_objective_m)


def strain_maps(
    rows,
    output,
    strain_range=4e-4,
):
    """
    Relative axial strain per condition, raw and after removing the
    geometric 2theta term (computed, not fitted).

    :param rows: list of ``(path, label, magnification, pixel_size_m,
        sample_objective_m)``
    :param output: PNG path
    :param strain_range: colour limit of the strain maps
    :return: list of dicts with the strain statistics per condition
    """
    n = len(rows)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 6.6), squeeze=False)
    statistics = []
    for col, (path, label, magnification, pixel, d1) in enumerate(rows):
        maps, _, _ = load_maps(path)
        two_theta = maps["com_obpitch"]
        mask, _ = grain_mask(maps, magnification)
        mask &= np.isfinite(two_theta)  # blanked (truncated) pixels
        row_index = np.indices(two_theta.shape)[0]
        slope = geometric_two_theta_slope(pixel, d1)
        centre_row = np.median(row_index[mask])
        corrected = two_theta - slope * (row_index - centre_row)
        raw_strain = axial_strain_from_two_theta(
            two_theta, np.nanmedian(two_theta[mask])
        )
        strain = axial_strain_from_two_theta(
            corrected, np.nanmedian(corrected[mask])
        )
        fit_rows, fit_cols = np.nonzero(mask)
        design = np.c_[fit_rows, fit_cols, np.ones(fit_rows.size)]
        fitted, *_ = np.linalg.lstsq(design, two_theta[mask], rcond=None)
        statistics.append(
            {
                "label": label,
                "two_theta_reference": float(np.nanmedian(two_theta[mask])),
                "raw_iqr": float(interquartile(raw_strain[mask])),
                "corrected_iqr": float(interquartile(strain[mask])),
                "fitted_slope": float(fitted[0]),
                "geometric_slope": float(slope),
                "local_fwhm_two_theta": float(
                    np.nanmedian(maps["fwhm_obpitch"][mask])
                ),
            }
        )
        extent = _extent(mask.shape, pixel * 1e6)
        for row, image in enumerate([raw_strain, strain]):
            limit = strain_range * (2 if row == 0 else 1)
            shown = axes[row][col].imshow(
                _masked(image * 1e4, mask),
                origin="lower",
                cmap="coolwarm",
                vmin=-limit * 1e4,
                vmax=limit * 1e4,
                extent=extent,
            )
            fig.colorbar(shown, ax=axes[row][col], shrink=0.8)
        axes[0][col].set_title(label)
        axes[1][col].set_xlabel("x (um)")
    axes[0][0].set_ylabel("raw  $\\epsilon$ x 1e4\ny (um)")
    axes[1][0].set_ylabel("geometry removed\n$\\epsilon$ x 1e4, y (um)")
    fig.tight_layout()
    fig.savefig(output, dpi=80)
    plt.close(fig)
    return statistics


def compare_with_darfix(path, darfix_grain_plot, output):
    """
    Side by side: streamed moments vs a darfix GrainPlot.h5 (mu COM,
    chi COM, mu FWHM) on the same grain mask.

    :param path: moment file of the same mosaicity series
    :param darfix_grain_plot: darfix ``GrainPlot.h5``
    :param output: PNG path
    :return: dict of grain medians (deg) for both
    """
    maps, _, _ = load_maps(path)
    mask, _ = grain_mask(maps, "2x")
    with h5py.File(darfix_grain_plot, "r") as f:
        entry = f["entry"]
        darfix = {
            "com_mu": entry["mu/Center of mass/Center of mass"][()],
            "com_chi": entry["chi/Center of mass/Center of mass"][()],
            "fwhm_mu": entry["mu/FWHM/FWHM"][()],
        }
        n_chi_darfix = entry["Orientation distribution/key/data"].shape[0]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    medians = {"n_chi_darfix": n_chi_darfix}
    for col, key in enumerate(["com_mu", "com_chi", "fwhm_mu"]):
        mine = _masked(maps[key], mask)
        theirs = _masked(darfix[key], mask)
        limits = np.nanpercentile(mine, [2, 98])
        if key == "fwhm_mu":
            limits = [0, np.nanpercentile(theirs, 98)]
        for row, image in enumerate([mine, theirs]):
            shown = axes[row][col].imshow(
                image,
                origin="lower",
                cmap="viridis",
                vmin=limits[0],
                vmax=limits[1],
            )
            fig.colorbar(shown, ax=axes[row][col], shrink=0.8)
        axes[0][col].set_title(key.replace("_", " "))
        medians[key] = (float(np.nanmedian(mine)), float(np.nanmedian(theirs)))
    axes[0][0].set_ylabel("streamed moments\n(this work)")
    axes[1][0].set_ylabel("darfix 2.3")
    fig.tight_layout()
    fig.savefig(output, dpi=80)
    plt.close(fig)
    return medians


def _binned_mean(image, factor):
    """Mean over factor x factor blocks (NaN ignored)."""
    if factor == 1:
        return image
    ny = image.shape[0] // factor * factor
    nx = image.shape[1] // factor * factor
    blocks = image[:ny, :nx].reshape(
        ny // factor, factor, nx // factor, factor
    )
    with np.errstate(invalid="ignore"):
        return np.nanmean(blocks, axis=(1, 3))


def curvature_and_gnd(
    paths,
    labels,
    magnification,
    pixel_m,
    binning,
    burgers_m,
    output,
):
    """
    Tilt gradients (mu along rows, chi along columns, median profiles) and
    the KAM-based GND estimate per condition, as one figure.

    The gradients include an imaging-geometry term (a pixel off the
    optical axis sees the objective at another angle) that is the same
    for every condition measured with the same geometry: compare the
    gradients between conditions, not their absolute values.

    :param paths: moment files (mosaicity series)
    :param labels: one label per file
    :param magnification: ``"2x"`` or ``"10x"`` (mask rule)
    :param pixel_m: effective pixel size (m)
    :param binning: block size for the KAM step (pixels)
    :param burgers_m: Burgers vector length (m)
    :param output: PNG path
    :return: list of dicts (gradients in rad/m, KAM in deg, rho in m^-2)
    """
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for path, label in zip(paths, labels):
        maps, _, _ = load_maps(path)
        mask, _ = grain_mask(maps, magnification)
        tilt_mu = np.where(mask, maps["com_mu"], np.nan)
        tilt_chi = np.where(mask, maps["com_chi"], np.nan)
        position = np.arange(mask.shape[0]) * pixel_m
        with np.errstate(invalid="ignore"):
            profile_mu = np.nanmedian(tilt_mu, axis=1)
            profile_chi = np.nanmedian(tilt_chi, axis=0)
        # keep rows/columns where the grain covers >= 25 % of the maximum
        for profile, count in (
            (profile_mu, mask.sum(axis=1)),
            (profile_chi, mask.sum(axis=0)),
        ):
            profile[count < 0.25 * count.max()] = np.nan
        gradients = []
        for profile in (profile_mu, profile_chi):
            valid = np.isfinite(profile)
            slope = np.polyfit(position[valid], profile[valid], 1)[0]
            gradients.append(np.deg2rad(slope))
        binned_mask = _binned_mean(mask.astype(float), binning) > 0.99
        kam = kernel_average_misorientation(
            _binned_mean(tilt_mu, binning), binned_mask
        )
        kam_median = float(np.nanmedian(kam[binned_mask]))
        rho = gnd_density_from_kam(kam_median, burgers_m, pixel_m * binning)
        rows.append(
            {
                "label": label,
                "dmu_drow": float(gradients[0]),
                "dchi_dcolumn": float(gradients[1]),
                "kam_mu": kam_median,
                "rho_gnd": float(rho),
                "step_m": pixel_m * binning,
            }
        )
        centred_mu = profile_mu - np.nanmedian(profile_mu)
        centred_chi = profile_chi - np.nanmedian(profile_chi)
        axes[0].plot(position * 1e6, centred_mu, label=label)
        axes[1].plot(position * 1e6, centred_chi, label=label)
    x = np.arange(len(rows))
    axes[2].bar(x, [r["rho_gnd"] for r in rows], color="tab:purple")
    axes[2].set_xticks(x, [r["label"] for r in rows])
    axes[2].set_ylabel(
        f"GND estimate (m$^{{-2}}$), step {rows[0]['step_m'] * 1e6:.2f} um"
    )
    axes[0].set_xlabel("y (um)")
    axes[0].set_ylabel(r"median $\Delta\mu$ along y (deg)")
    axes[1].set_xlabel("x (um)")
    axes[1].set_ylabel(r"median $\Delta\chi$ along x (deg)")
    axes[0].legend(fontsize=8)
    for ax in axes[:2]:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=90)
    plt.close(fig)
    return rows


def width_vs_spread(groups, output):
    """
    Local rocking width vs spread of tilts, one point per dataset.

    Separates local disorder (high local width) from long-range rotation
    (high spread, unchanged local width).

    :param groups: dict ``name -> (paths, labels, magnification, marker)``
    :param output: PNG path
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    for name, (paths, labels, magnification, marker) in groups.items():
        points = [mosaicity_summary(p, magnification)[0] for p in paths]
        x = [p["spread_mu"] for p in points]
        y = [p["local_fwhm_mu"] for p in points]
        ax.plot(x, y, marker, label=name, ms=8)
        for xi, yi, label in zip(x, y, labels):
            ax.annotate(
                label,
                (xi, yi),
                fontsize=7,
                xytext=(4, 3),
                textcoords="offset points",
            )
    ax.set_xlabel(r"spread of $\mu$ tilt in the field (IQR, deg)")
    ax.set_ylabel(r"local $\mu$ FWHM (median, deg)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=100)
    plt.close(fig)


def layer_sections(
    stack_path,
    pixel_um,
    output,
    band_half_width=15,
    tilt_range=0.15,
    fwhm_range=(0.02, 0.25),
    strain_pixel_m=None,
    sample_objective_m=None,
):
    """
    Sections (layer motor vs detector column) of a layer stack, taken as
    the median over the rows of the line image around its brightest row.

    Panels: log intensity, then either mu tilt and mu FWHM (mosaicity
    stack) or axial strain (strain stack, ``strain_pixel_m`` given, with
    the geometric 2theta term pixel/d1 per row removed).

    :param stack_path: file written by ``scripts/run_layer_stack.py``
    :param pixel_um: effective pixel size along the columns (um)
    :param output: PNG path
    :param band_half_width: rows kept on each side of the brightest row
    :param tilt_range: colour limit of the tilt section (deg)
    :param fwhm_range: colour limits of the FWHM section (deg)
    :param strain_pixel_m: pixel size (m) for the geometric 2theta term;
        None for a mosaicity stack
    :param sample_objective_m: sample-objective distance d1 (m)
    :return: dict of section statistics
    """
    with h5py.File(stack_path, "r") as f:
        positions = f["layer_positions"][()] * 1e3
        intensity = f["maps/intensity"][()]
        peak = f["maps/peak_counts"][()]
        strain_stack = strain_pixel_m is not None
        if strain_stack:
            centre = f["maps/com_obpitch"][()]
        else:
            centre = f["maps/com_mu"][()]
            width = f["maps/fwhm_mu"][()]
    row_profile = intensity.sum(axis=(0, 2))
    brightest = int(np.argmax(row_profile))
    band = slice(brightest - band_half_width, brightest + band_half_width)
    mask = peak > np.percentile(peak, 50)
    extent = [
        0,
        intensity.shape[2] * pixel_um,
        positions.min(),
        positions.max(),
    ]

    def section(stack):
        with np.errstate(invalid="ignore"):
            return np.nanmedian(np.where(mask, stack, np.nan)[:, band], axis=1)

    panels = [(np.log10(intensity[:, band].sum(axis=1) + 1), "gray", None)]
    statistics = {"brightest_row": brightest}
    if strain_stack:
        rows = np.arange(intensity.shape[1])[None, :, None]
        slope = geometric_two_theta_slope(strain_pixel_m, sample_objective_m)
        corrected = centre - slope * (rows - brightest)
        two_theta = section(corrected)
        strain = axial_strain_from_two_theta(
            two_theta, np.nanmedian(two_theta)
        )
        statistics["strain_iqr"] = float(interquartile(strain))
        panels.append((strain * 1e4, "coolwarm", (-3, 3)))
        titles = ["log intensity", r"axial strain $\times 10^4$"]
    else:
        tilt = section(centre)
        tilt = tilt - np.nanmedian(tilt)
        statistics["tilt_iqr"] = float(interquartile(tilt))
        statistics["fwhm_median"] = float(np.nanmedian(section(width)))
        panels.append((tilt, "coolwarm", (-tilt_range, tilt_range)))
        panels.append((section(width), "viridis", fwhm_range))
        titles = [
            "log intensity",
            r"$\Delta\mu$ (deg)",
            r"FWHM $\mu$ (deg)",
        ]
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(12, 2.6 * len(panels)), squeeze=False
    )
    for ax, (image, cmap, limits), title in zip(axes[:, 0], panels, titles):
        kwargs = (
            {} if limits is None else {"vmin": limits[0], "vmax": limits[1]}
        )
        shown = ax.imshow(
            image,
            aspect="auto",
            origin="lower",
            cmap=cmap,
            extent=extent,
            **kwargs,
        )
        fig.colorbar(shown, ax=ax, shrink=0.9)
        ax.set_title(title)
        ax.set_ylabel("layer motor (um)")
    axes[-1, 0].set_xlabel("x (um)")
    fig.tight_layout()
    fig.savefig(output, dpi=80)
    plt.close(fig)
    return statistics


def layer_volume_slices(
    stack_path,
    pixel_um,
    two_theta_deg,
    output,
    layers=None,
    along_beam_limit=None,
    tilt_range=0.1,
    fwhm_range=(0.02, 0.15),
    peak_percentile=40,
):
    """
    Slices of a transmission layer stack in sample coordinates: for a few
    layers, tilt and width maps (transverse vs along the beam, rows scaled
    by pixel / tan(2 theta), see ``dfxm.layers``).

    :param stack_path: file written by ``scripts/run_layer_stack.py``
    :param pixel_um: effective pixel size (um)
    :param two_theta_deg: scattering angle (deg)
    :param output: PNG path
    :param layers: layer indices to show (default three, evenly spaced)
    :param along_beam_limit: half range shown along the beam (um)
    :param tilt_range: colour limit of the tilt maps (deg)
    :param fwhm_range: colour limits of the width maps (deg)
    :param peak_percentile: pixels below this percentile of the peak
        counts are masked
    :return: dict with the along-beam extent of the line (um, 5 % level)
    """

    maps, positions, _ = load_stack(
        stack_path, ["intensity", "com_mu", "fwhm_mu", "peak_counts"]
    )
    profile = line_row_profile(maps)
    centre = int(np.argmax(profile))
    z, along, transverse = sample_axes(
        maps["intensity"].shape,
        positions,
        pixel_um,
        two_theta_deg,
        centre_row=centre,
    )
    lit = np.nonzero(profile > 0.05 * profile.max())[0]
    mask = maps["peak_counts"] > np.percentile(
        maps["peak_counts"], peak_percentile
    )
    tilt = np.where(mask, maps["com_mu"], np.nan)
    tilt = tilt - np.nanmedian(tilt)
    width = np.where(mask, maps["fwhm_mu"], np.nan)
    if layers is None:
        layers = np.linspace(0, len(z) - 1, 5).astype(int)[1:4]
    extent = [transverse[0], transverse[-1], along[0], along[-1]]
    fig, axes = plt.subplots(
        2, len(layers), figsize=(5 * len(layers), 7), squeeze=False
    )
    for col, layer in enumerate(layers):
        for row, (image, cmap, limits, label) in enumerate(
            [
                (tilt, "coolwarm", (-tilt_range, tilt_range), r"$\Delta\mu$"),
                (width, "viridis", fwhm_range, r"FWHM $\mu$"),
            ]
        ):
            ax = axes[row][col]
            shown = ax.imshow(
                image[layer],
                origin="lower",
                aspect="auto",
                cmap=cmap,
                vmin=limits[0],
                vmax=limits[1],
                extent=extent,
            )
            fig.colorbar(shown, ax=ax, shrink=0.8, label="deg")
            ax.set_title(f"{label}, z = {z[layer]:.0f} um")
            ax.set_xlabel("transverse (um)")
            ax.set_ylabel("along the beam (um)")
            if along_beam_limit is not None:
                ax.set_ylim(-along_beam_limit, along_beam_limit)
    fig.tight_layout()
    fig.savefig(output, dpi=80)
    plt.close(fig)
    return {"along_beam_extent_um": float(along[lit[-1]] - along[lit[0]])}


def layer_projection(
    stack_path,
    pixel_um,
    output,
    strain_range=2e-4,
    tilt_range=0.05,
):
    """
    Maps averaged along the beam (layer vs transverse), from the
    row-summed moments (``dfxm.layers.column_projection``): a rigid
    vertical motion of the line image between scans cancels. Strain
    panel only for a 2theta stack.

    :param stack_path: file written by ``scripts/run_layer_stack.py``
    :param pixel_um: effective pixel size (um)
    :param output: PNG path
    :param strain_range: colour limit of the strain map
    :param tilt_range: colour limit of the tilt map (deg)
    :return: dict of statistics (strain IQR, tilt step p90 - p10)
    """

    with h5py.File(stack_path, "r") as f:
        has_strain = "com_obpitch" in f["maps"]
    keys = ["intensity", "com_mu"] + (["com_obpitch"] if has_strain else [])
    maps, positions, _ = load_stack(stack_path, keys)
    z = (positions - positions.mean()) * 1e3
    summed = np.nan_to_num(maps["intensity"]).sum(axis=1)
    valid = summed > 0.2 * np.median(summed[summed > 0])
    tilt = np.where(valid, column_projection(maps, "com_mu"), np.nan)
    tilt = tilt - np.nanmedian(tilt)
    low, high = np.nanpercentile(tilt, [10, 90])
    statistics = {"tilt_step_p90_p10": float(high - low)}
    panels = [
        (np.log10(summed + 1), "gray", None, "log intensity"),
        (tilt, "coolwarm", (-tilt_range, tilt_range), r"$\Delta\mu$ (deg)"),
    ]
    if has_strain:
        two_theta = np.where(
            valid, column_projection(maps, "com_obpitch"), np.nan
        )
        strain = axial_strain_from_two_theta(
            two_theta, np.nanmedian(two_theta)
        )
        statistics["strain_iqr"] = float(interquartile(strain))
        panels.append(
            (
                strain * 1e4,
                "coolwarm",
                (-strain_range * 1e4, strain_range * 1e4),
                r"axial strain $\times 10^4$",
            )
        )
    extent = [0, summed.shape[1] * pixel_um, z[0], z[-1]]
    fig, axes = plt.subplots(
        1, len(panels), figsize=(6 * len(panels), 4), squeeze=False
    )
    for ax, (image, cmap, limits, title) in zip(axes[0], panels):
        kwargs = (
            {} if limits is None else {"vmin": limits[0], "vmax": limits[1]}
        )
        shown = ax.imshow(
            image,
            origin="lower",
            aspect="auto",
            cmap=cmap,
            extent=extent,
            **kwargs,
        )
        fig.colorbar(shown, ax=ax, shrink=0.9)
        ax.set_title(title + ", averaged along the beam")
        ax.set_xlabel("transverse (um)")
        ax.set_ylabel("z (um)")
    fig.tight_layout()
    fig.savefig(output, dpi=80)
    plt.close(fig)
    return statistics


def state_statistics(
    paths,
    labels,
    magnification,
    pixel_um,
    row_stretch,
    output,
    binning=4,
):
    """
    Compare conditions statistically when fields are not registered
    (after Zelenika et al., arXiv:2406.08468): distributions of the local
    mu FWHM and of the neighbour misorientation per um (both tilts),
    autocorrelation lengths of the mu tilt, KS distances to the first
    condition.

    :param paths: moment files (mosaicity series), first = reference
    :param labels: one label per file
    :param magnification: ``"2x"`` or ``"10x"`` (mask rule)
    :param pixel_um: effective pixel size (um)
    :param row_stretch: sample length of one row / one column (e.g.
        1 / sin(theta) for a symmetric reflection box beam)
    :param output: PNG path
    :param binning: block size before the misorientation (pixels)
    :return: list of dicts of statistics per condition
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    rows = []
    reference = None
    for path, label in zip(paths, labels):
        maps, _, _ = load_maps(path)
        mask, _ = grain_mask(maps, magnification)
        width = maps["fwhm_mu"][mask]
        width = width[np.isfinite(width)]
        binned_mask = _binned_mean(mask.astype(float), binning) > 0.99
        tilt_mu = _binned_mean(np.where(mask, maps["com_mu"], np.nan), binning)
        tilt_chi = _binned_mean(
            np.where(mask, maps["com_chi"], np.nan), binning
        )
        along_rows, along_columns = directional_misorientation(
            tilt_mu, binned_mask, tilt_chi
        )
        step = pixel_um * binning
        per_um = along_columns / step * 1e3  # mdeg per um, columns
        length_rows, length_columns = autocorrelation_length(
            tilt_mu, binned_mask
        )
        row = {
            "label": label,
            "fwhm_median": float(np.median(width)),
            "fwhm_iqr": float(interquartile(width)),
            "misorientation_columns_mdeg_per_um": float(np.median(per_um)),
            "misorientation_rows_mdeg_per_um": float(
                np.median(along_rows) / (step * row_stretch) * 1e3
            ),
            "acf_rows_um": float(length_rows * step * row_stretch),
            "acf_columns_um": float(length_columns * step),
        }
        if reference is None:
            reference = (width, per_um)
        else:
            row["ks_fwhm"] = float(ks_2samp(reference[0], width).statistic)
            row["ks_misorientation"] = float(
                ks_2samp(reference[1], per_um).statistic
            )
        rows.append(row)
        bins = np.logspace(-2, 0, 60)
        axes[0].hist(
            width, bins=bins, histtype="step", density=True, label=label
        )
        axes[1].hist(
            per_um,
            bins=np.logspace(-1, 1.5, 60),
            histtype="step",
            density=True,
            label=label,
        )
    for ax, title in zip(
        axes[:2],
        [r"local FWHM $\mu$ (deg)", "neighbour misorientation (mdeg/um)"],
    ):
        ax.set_xscale("log")
        ax.set_xlabel(title)
        ax.legend(fontsize=8)
    x = np.arange(len(rows))
    axes[2].bar(x - 0.2, [r["acf_rows_um"] for r in rows], 0.4, label="rows")
    axes[2].bar(
        x + 0.2, [r["acf_columns_um"] for r in rows], 0.4, label="columns"
    )
    axes[2].set_xticks(x, [r["label"] for r in rows])
    axes[2].set_ylabel("tilt autocorrelation length (um, sample)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=90)
    plt.close(fig)
    return rows


def registered_changes(
    path_before,
    path_after,
    magnification,
    pixel_um,
    crop,
    output,
    tilt_range=0.06,
    width_range=0.08,
):
    """
    Pixel-by-pixel changes between two states measured without a remount.

    Registers the second state on internal features
    (``grain.register_on_features``), then maps the change of the tilts
    (median removed: a rigid rotation of the whole crystal is not
    local) and of the local widths.

    :param path_before: moment file of the first state
    :param path_after: moment file of the second state
    :param magnification: ``"2x"`` or ``"10x"`` (mask rule)
    :param pixel_um: effective pixel size (um)
    :param crop: (y0, y1, x0, x1) used for the registration
    :param output: PNG path
    :param tilt_range: colour limit of the tilt changes (deg)
    :param width_range: colour limit of the width changes (deg)
    :return: dict: shift, correlation after/before, rigid rotation
        (median changes), spread of the local changes
    """
    from scipy.ndimage import shift as shift_image

    before, _, _ = load_maps(path_before)
    after, _, _ = load_maps(path_after)
    mask_before, _ = grain_mask(before, magnification)
    mask_after, _ = grain_mask(after, magnification)
    shift, correlation, correlation_before = register_on_features(
        before["intensity"], after["intensity"], crop
    )

    def moved(image, order=1):
        return shift_image(
            np.nan_to_num(image), shift, order=order, mode="constant"
        )

    both = mask_before & (moved(mask_after.astype(float), 0) > 0.5)
    result = {
        "shift": [float(s) for s in shift],
        "correlation": correlation,
        "correlation_unshifted": correlation_before,
        "common_fraction": float(both.sum() / mask_before.sum()),
    }
    panels = []
    for key in ["com_mu", "com_chi", "fwhm_mu", "fwhm_chi"]:
        change = moved(np.where(mask_after, after[key], 0)) - before[key]
        change = np.where(both, change, np.nan)
        median = float(np.nanmedian(change))
        if key.startswith("com"):
            change = change - median
            result[f"rigid_{key}"] = median
        else:
            result[f"median_{key}"] = median
        result[f"iqr_{key}"] = float(interquartile(change))
        panels.append((key, change))
    extent = _extent(both.shape, pixel_um)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    titles = {
        "com_mu": r"$\Delta\mu$ (rigid part removed)",
        "com_chi": r"$\Delta\chi$ (rigid part removed)",
        "fwhm_mu": r"$\Delta$ FWHM $\mu$",
        "fwhm_chi": r"$\Delta$ FWHM $\chi$",
    }
    for ax, (key, change) in zip(axes, panels):
        limit = tilt_range if key.startswith("com") else width_range
        cmap = "coolwarm" if key.startswith("com") else "PuOr_r"
        shown = ax.imshow(
            change,
            origin="lower",
            cmap=cmap,
            vmin=-limit,
            vmax=limit,
            extent=extent,
        )
        fig.colorbar(shown, ax=ax, shrink=0.8, label="deg")
        ax.set_title(titles[key])
        ax.set_xlabel("x (um)")
    axes[0].set_ylabel("y (um)")
    fig.tight_layout()
    fig.savefig(output, dpi=80)
    plt.close(fig)
    return result


def peak_count_maps(peak_paths, moment_paths, labels, output, binning=4):
    """
    Pixels whose rocking curve holds several peaks, per state, next to
    the local width (binned like the peak counts).

    :param peak_paths: files with ``n_peaks``, ``separation_steps``,
        ``mask`` (from ``grain.count_rocking_peaks`` on a binned stack)
    :param moment_paths: moment files of the same states (full resolution)
    :param labels: one label per state
    :param output: PNG path
    :param binning: binning of the peak counts
    :return: list of dicts: multi-peak fraction, broad fraction (FWHM mu
        > 0.1 deg), multi-peak fraction among broad and narrow pixels,
        median separation (steps)
    """
    rows = []
    n = len(peak_paths)
    fig, axes = plt.subplots(2, n, figsize=(4.6 * n, 8), squeeze=False)
    for col, (peaks, moments, label) in enumerate(
        zip(peak_paths, moment_paths, labels)
    ):
        with h5py.File(peaks, "r") as f:
            n_peaks = f["n_peaks"][()]
            separation = f["separation_steps"][()]
            mask = f["mask"][()]
        maps, _, _ = load_maps(moments)
        width = _binned_mean(maps["fwhm_mu"], binning)
        width = width[: mask.shape[0], : mask.shape[1]]
        multi = mask & (n_peaks >= 2)
        broad = mask & (width > 0.1)
        narrow = mask & ~broad
        rows.append(
            {
                "label": label,
                "multi_fraction": float(multi.sum() / mask.sum()),
                "broad_fraction": float(broad.sum() / mask.sum()),
                "multi_given_broad": float(
                    (multi & broad).sum() / max(broad.sum(), 1)
                ),
                "multi_given_narrow": float(
                    (multi & narrow).sum() / max(narrow.sum(), 1)
                ),
                "median_separation_steps": float(
                    np.nanmedian(separation[multi])
                ),
            }
        )
        axes[0][col].imshow(
            np.where(mask, np.minimum(n_peaks, 3), np.nan),
            origin="lower",
            cmap="viridis",
            vmin=1,
            vmax=3,
            interpolation="nearest",
        )
        axes[0][col].set_title(f"{label}: peaks per pixel (1, 2, 3+)")
        shown = axes[1][col].imshow(
            np.where(mask, width, np.nan),
            origin="lower",
            vmin=0.03,
            vmax=0.25,
        )
        fig.colorbar(shown, ax=axes[1][col], shrink=0.8, label="deg")
        axes[1][col].set_title("local FWHM $\\mu$")
    fig.tight_layout()
    fig.savefig(output, dpi=80)
    plt.close(fig)
    return rows
