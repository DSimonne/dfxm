"""
Line-beam (section topography) layer stacks in transmission.

Works on the stacks written by ``scripts/run_layer_stack.py``: maps of
shape (layer, row, column). In transmission with a horizontal line
beam, each layer is a horizontal plane of the sample at the layer motor
position; inside a layer image, a detector column is the transverse
direction (one pixel) and a detector row is the direction along the
beam, foreshortened by the oblique view: one row = pixel / tan(2 theta)
along the beam (Poulsen et al., J. Appl. Cryst. 54, 1555 (2021), gauge
volume "spanned by (p, p/tan(2 theta))", p. 1568, Fig. 8). Which end of
the line is upstream is not known from the image alone.
"""

import h5py
import numpy as np


def load_stack(path, keys=None):
    """
    Read a layer stack.

    :param path: file written by ``run_layer_stack.py``
    :param keys: map names to read (default all)
    :return: dict of maps (layer, row, column), layer positions (mm),
        file attributes
    """
    with h5py.File(path, "r") as f:
        names = list(f["maps"]) if keys is None else keys
        maps = {name: f["maps"][name][()] for name in names}
        positions = f["layer_positions"][()]
        attrs = dict(f.attrs)
    return maps, positions, attrs


def sample_axes(
    shape,
    positions_mm,
    pixel_um,
    two_theta_deg,
    centre_row=None,
):
    """
    Sample coordinates (um) of a stack's layer, row and column axes.

    :param shape: (layers, rows, columns)
    :param positions_mm: layer motor positions (mm)
    :param pixel_um: effective pixel size (um)
    :param two_theta_deg: scattering angle (deg)
    :param centre_row: row set to 0 along the beam (default the middle)
    :return: z (layers), along-beam (rows), transverse (columns), in um
    """
    _, n_rows, n_columns = shape
    if centre_row is None:
        centre_row = n_rows / 2
    z = (np.asarray(positions_mm) - np.mean(positions_mm)) * 1e3
    along_beam = (
        (np.arange(n_rows) - centre_row)
        * pixel_um
        / np.tan(np.deg2rad(two_theta_deg))
    )
    transverse = np.arange(n_columns) * pixel_um
    return z, along_beam, transverse


def column_projection(maps, key, weight="intensity"):
    """
    Intensity-weighted mean of a moment map over the rows of each layer.

    Moments add linearly, so this equals the moment of the row-summed
    signal: a rigid vertical shift of the line image between the scans
    of a series (e.g. while obpitch moves) cancels.

    :param maps: dict of stacked maps
    :param key: map to project, e.g. ``com_obpitch`` or ``com_mu``
    :param weight: weight map (default the integrated intensity)
    :return: array (layer, column)
    """
    weights = np.nan_to_num(maps[weight])
    values = np.nan_to_num(maps[key])
    with np.errstate(invalid="ignore", divide="ignore"):
        return (weights * values).sum(axis=1) / weights.sum(axis=1)


def line_row_profile(maps, weight="intensity"):
    """Summed intensity per row over all layers and columns."""
    return np.nan_to_num(maps[weight]).sum(axis=(0, 2))


def line_position_vs_outer(
    master_file,
    series,
    outer_motor="obpitch",
    rows=None,
    level=0.2,
):
    """
    Position of the line image on the detector for each scan of a series.

    Sums each scan's frames (rows ``rows`` only), subtracts the median and
    returns the intensity-weighted row and the rows where the row profile
    crosses ``level`` of its maximum. A rigid shift of both edges with the
    outer motor means the image moves on the detector (pixels do not
    follow one sample point through the scan).

    :param master_file: BLISS sample master file
    :param series: series name (scans ``<series>_<j>.1``)
    :param outer_motor: positioner stepped between scans
    :param rows: detector rows ``(y0, y1)`` to read (default all)
    :param level: fraction of the profile maximum defining the edges
    :return: array (scans, 5): outer value, weighted row, first and last
        row above ``level``, summed counts
    """
    from dfxm.moments import DFXMSeries

    series_data = DFXMSeries(
        master_file,
        series,
        outer_motor=outer_motor,
        roi=None if rows is None else (rows[0], rows[1], 0, None),
    )
    offset = 0 if rows is None else rows[0]
    sums = {}
    for number, outer, _, frame in series_data.iter_frames():
        if number not in sums:
            sums[number] = [outer, np.zeros_like(frame)]
        sums[number][1] += frame
    result = []
    for number in sorted(sums):
        outer, image = sums[number]
        profile = (image - np.median(image)).sum(axis=1)
        positive = np.clip(profile, 0, None)
        centre = (np.arange(len(profile)) * positive).sum() / positive.sum()
        above = np.nonzero(profile > level * profile.max())[0]
        result.append(
            [
                outer,
                centre + offset,
                above[0] + offset,
                above[-1] + offset,
                positive.sum(),
            ]
        )
    return np.array(result)


def front_points(
    stack,
    axes,
    row_block=12,
    column_block=96,
    level=None,
):
    """
    3D points where a map crosses a level along the layer axis.

    For each block of rows and columns, the block median of the map is
    followed through the layers; a single crossing of ``level`` (default
    the map median) gives one point, linearly interpolated in z.

    :param stack: map (layer, row, column), NaN outside the sample
    :param axes: (z, along-beam, transverse) from ``sample_axes`` (um)
    :param row_block: rows per block
    :param column_block: columns per block
    :param level: crossing level (default the median of the map)
    :return: array (points, 3): along-beam, transverse, z (um)
    """
    z, along, transverse = axes
    if level is None:
        level = np.nanmedian(stack)
    points = []
    for row in range(0, stack.shape[1] - row_block + 1, row_block):
        for col in range(0, stack.shape[2] - column_block + 1, column_block):
            block = stack[:, row : row + row_block, col : col + column_block]
            with np.errstate(all="ignore"):
                profile = np.nanmedian(block, axis=(1, 2)) - level
            valid = np.isfinite(profile)
            if valid.sum() < 3:
                continue
            values = profile[valid]
            heights = z[valid]
            crossings = np.nonzero(np.diff(np.sign(values)) != 0)[0]
            if len(crossings) != 1:
                continue
            i = crossings[0]
            fraction = values[i] / (values[i] - values[i + 1])
            height = heights[i] + (heights[i + 1] - heights[i]) * fraction
            points.append(
                (
                    along[row + row_block // 2],
                    transverse[col + column_block // 2],
                    height,
                )
            )
    return np.array(points).reshape(-1, 3)


def fit_plane(points):
    """
    Least-squares plane z = a * along + b * transverse + c.

    :param points: array (n, 3) from ``front_points``
    :return: unit normal (along, transverse, z), rms residual of z (um)
    """
    design = np.c_[points[:, 0], points[:, 1], np.ones(len(points))]
    coef, *_ = np.linalg.lstsq(design, points[:, 2], rcond=None)
    rms = float(np.std(points[:, 2] - design @ coef))
    normal = np.array([-coef[0], -coef[1], 1.0])
    return normal / np.linalg.norm(normal), rms
