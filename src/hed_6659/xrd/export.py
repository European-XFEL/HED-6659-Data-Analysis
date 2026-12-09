"""Write offline products from loaded VAREX measurements."""

import csv
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from extra_data import open_run
from filelock import FileLock
from matplotlib.figure import Figure
from PIL import Image

from .result import XRDResult
from .shock_fraction import estimate_shock_fraction, plot_shock_fraction
from .varex import XRDProcessor

log = logging.getLogger(__name__)


def _bin_edges(centers):
    """Edges of the uniformly spaced pyFAI bins."""
    half_width = (centers[1] - centers[0]) / 2
    return np.append(centers - half_width, centers[-1] + half_width)


def plot_cake(result: XRDResult) -> Figure:
    """Plot the numerical cake and lineout of a fully projected train."""
    cake, lineout = result.cake, result.lineout
    q_edges = _bin_edges(cake.radial)
    azimuth_edges = _bin_edges(cake.azimuthal)
    fig = Figure(figsize=(18, 12), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=(3, 1))
    image = top.imshow(
        cake.intensity,
        extent=(q_edges[0], q_edges[-1], azimuth_edges[0], azimuth_edges[-1]),
        origin="lower",
        aspect="auto",
        vmin=0,
        vmax=max(float(lineout.intensity.max()), 0),
    )
    fig.colorbar(image, ax=[top, bottom], label="Dark-subtracted intensity [counts]")
    # Trim uncovered bins using the actual contributions, including measured zeros.
    rows = np.flatnonzero(cake.count.any(axis=1))
    cols = np.flatnonzero(cake.count.any(axis=0))
    if rows.size and cols.size:
        top.set_ylim(azimuth_edges[rows[0]], azimuth_edges[rows[-1] + 1])
        top.set_xlim(q_edges[cols[0]], q_edges[cols[-1] + 1])
    top.set_ylabel("Azimuthal angle [degrees]")
    bottom.plot(lineout.radial, lineout.intensity)
    bottom.set_xlabel(r"Scattering vector, $q$ [$\AA^{-1}$]")
    bottom.set_ylabel("Azimuthally averaged\nintensity [counts]")
    for axis in (top, bottom):
        axis.grid(linestyle="--", linewidth=0.5, alpha=0.5)
    fig.suptitle(
        f"p{result.proposal:06}, r{result.run_number:04}, {result.kind}, "
        f"trainId: {result.train_id}, Sample: {result.sample}"
    )
    return fig


def _write_h5(result, path):
    with h5py.File(path, "w") as store:
        for key in ("proposal", "run_number", "train_id", "kind", "sample"):
            store.attrs[key] = getattr(result, key)
        for name, panel in result.panels.items():
            group = store.create_group(f"panels/{name}")
            group.attrs["status"] = panel.status
            group.create_dataset(
                "dark_train_ids", data=panel.dark_train_ids, dtype="uint64"
            )
        if result.projected is None:
            return

        for name, product, coords, fields in (
            ("lineout", result.lineout, ("q",), ("intensity", "sigma", "count")),
            ("cake", result.cake, ("azimuth", "q"), ("intensity", "count")),
        ):
            group = store.create_group(name)
            group["q"] = product.radial
            group["q"].attrs["units"] = "Å⁻¹"
            if "azimuth" in coords:
                group["azimuth"] = product.azimuthal
                group["azimuth"].attrs["units"] = "degree"
            for coord in coords:
                group[coord].make_scale(coord)
            for field in fields:
                dataset = group.create_dataset(
                    field, data=getattr(product, field), compression="lzf"
                )
                dataset.attrs["units"] = "pixels" if field == "count" else "counts"
                for axis, coord in enumerate(coords):
                    dataset.dims[axis].attach_scale(group[coord])
                    dataset.dims[axis].label = coord


def _write_products(result, directory):
    """Write available products and identify obsolete files for this train."""
    suffix = f"tid_{result.train_id}_{result.kind}"
    absent = set()
    for name, panel in result.panels.items():
        filename = f"VAREX_{name.removeprefix('VAREX')}_{suffix}.tiff"
        if panel.image is None:
            log.info("%s on train %s: %s", name, result.train_id, panel.status)
            absent.add(filename)
        else:
            Image.fromarray(panel.image).save(directory / filename)

    with (directory / "VAREX.poni").open("w") as stream:
        result.poni.write(stream)
    _write_h5(result, directory / f"VAREX_{suffix}.h5")
    image = f"VAREX_{suffix}.tiff"
    lineout = f"azimuthal_integration_{suffix}.txt"
    cake = f"cake_{suffix}.png"
    if result.projected is None:
        return absent | {image, lineout, cake}
    # Floating-point TIFF represents both measured zeros and gaps in coverage.
    Image.fromarray(result.projected).save(directory / image)
    np.savetxt(
        directory / lineout,
        np.column_stack(
            (result.lineout.radial, result.lineout.intensity, result.lineout.sigma)
        ),
        fmt="%.6e",
        delimiter=", ",
        comments="",
        header=f"sample ID: {result.sample}\n"
        "q [1/Å], Azimuthally-Averaged Intensity [counts], Azimuthal Sigma [counts]",
    )
    plot_cake(result).savefig(directory / cake, dpi=200)
    return absent


def _publish(staged, output, absent):
    for path in staged.iterdir():
        path.replace(output / path.name)
    for name in absent:
        (output / name).unlink(missing_ok=True)


def write_xrd_result(result: XRDResult, output):
    """Export a computed train, including a numerical cake and panel provenance."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (
        FileLock(output / ".varex.lock", mode=0o666),
        TemporaryDirectory(dir=output) as temp,
    ):
        staged = Path(temp)
        absent = _write_products(result, staged)
        _publish(staged, output, absent)


def _fit_pair(preshot_id, preshot, shot_id, shot, directory):
    if preshot is None or shot is None:
        log.info("No preshot/shot lineout pair for shot %s", shot_id)
        return None
    if not np.array_equal(preshot.radial, shot.radial):
        log.warning("Different q grids for preshot %s and shot %s", preshot_id, shot_id)
        return None
    try:
        fraction = estimate_shock_fraction(preshot.intensity, shot.intensity)
    except ValueError as exc:
        log.warning(
            "Skipping fit for preshot %s and shot %s: %s", preshot_id, shot_id, exc
        )
        return None
    figure = plot_shock_fraction(
        shot.radial,
        preshot.intensity,
        shot.intensity,
        fraction,
        preshot_id,
        shot_id,
    )
    figure.savefig(directory / f"shock_fraction_tid_{shot_id}.png", dpi=160)
    return fraction


def _write_run(processor, directory):
    absent = set()
    preshot_id = preshot = None
    with (directory / "shock_fraction.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("preshot_train_id", "shot_train_id", "shock_fraction"))
        for train_id in processor.trains:
            result = processor.analyze_train(train_id)
            absent.update(_write_products(result, directory))
            if result.kind == "preshot":
                preshot_id, preshot = train_id, result.lineout
            else:
                fraction = _fit_pair(
                    preshot_id, preshot, train_id, result.lineout, directory
                )
                if fraction is None:
                    absent.add(f"shock_fraction_tid_{train_id}.png")
                else:
                    writer.writerow((preshot_id, train_id, fraction))
            del result  # Retain only the preceding lineout when reading the next train.
    return absent


def save_xrd_run(proposal, run, *, output, poni, source, target):
    """Analyze the two-panel geometry and publish products in a run-specific directory.

    Use the source and target HEXRD calibrations to project onto the detector
    described by the PONI file. A missing panel produces a partial train result.
    Calibration, analysis and export errors propagate to the caller.
    """
    from .projection import Projection

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (
        FileLock(output / ".varex.lock", mode=0o666),
        TemporaryDirectory(dir=output) as temp,
    ):
        staged = Path(temp)
        with open_run(proposal, run, data="raw", aliases=None) as data:
            processor = XRDProcessor(
                data, poni=poni, projection=Projection(source, target)
            )
            absent = _write_run(processor, staged)
        _publish(staged, output, absent)
