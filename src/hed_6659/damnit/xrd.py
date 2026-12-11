"""DAMNIT cells for two-panel VAREX diffraction measurements."""

# DAMNIT interprets dependency annotations as literal names.
# ruff: noqa: F821

import json
from pathlib import Path

import numpy as np
import xarray as xr
from damnit_ctx import Cell, Group, Variable

from ..xrd.panel import VAREX_SOURCES, shot_trains
from ..xrd.shock_fraction import PreshotFit
from ..xrd.varex import XRDProcessor, geometry_inputs


def _processor(run, calibration_file):
    return XRDProcessor(run, **geometry_inputs(calibration_file))


def _image(pixels, coords):
    return xr.DataArray(
        pixels,
        dims=("y", "x"),
        name="intensity",
        coords=coords,
        attrs={"units": "counts"},
    )


def _lineout(product, coords):
    return xr.Dataset(
        {
            "intensity": ("q", product.intensity, {"units": "counts"}),
            "count": ("q", product.count, {"units": "pixels"}),
            "sigma": ("q", product.sigma, {"units": "counts"}),
        },
        coords={**coords, "q": ("q", product.radial, {"units": "Å⁻¹"})},
    )


def _cake(product, coords):
    dims = ("azimuth", "q")
    return xr.DataArray(
        product.intensity,
        name="intensity",
        dims=dims,
        attrs={"units": "counts"},
        coords={
            **coords,
            "q": ("q", product.radial, {"units": "Å⁻¹"}),
            "azimuth": ("azimuth", product.azimuthal, {"units": "degree"}),
            # DAMNIT compresses data variables automatically, but this coverage
            # coordinate is another full-size cake.
            "count": xr.Variable(
                dims,
                product.count,
                attrs={"units": "pixels"},
                encoding={"zlib": True, "complevel": 1, "shuffle": True},
            ),
        },
    )


def _fit_curves(fit, shot):
    scaled = fit.fraction * fit.preshot.intensity
    return xr.Dataset(
        {
            "scaled_preshot": ("q", scaled, {"units": "counts"}),
            "difference": ("q", shot.intensity - scaled, {"units": "counts"}),
        },
        coords={"q": ("q", shot.radial, {"units": "Å⁻¹"})},
        attrs={
            "preshot_train_id": fit.preshot_id,
            "shot_train_id": fit.shot_id,
            "shock_fraction": fit.fraction,
        },
    )


def _exposure_coords(result):
    return {
        "exposure": f"{result.kind} (tid={result.train_id})",
        "train_id": result.train_id,
        "kind": result.kind,
        "sample": result.sample,
    }


def _stack_exposures(products):
    return xr.concat(products, "exposure", coords="all", join="exact")


def _projection_cell(images):
    cell = Cell(images)
    shots = np.flatnonzero(images.kind.values == "shot")
    preshots = np.flatnonzero(images.kind.values == "preshot")
    for index in (*shots, *preshots[::-1]):
        pixels = images.isel(exposure=index).values
        valid = np.isfinite(pixels)
        rows = np.flatnonzero(valid.any(axis=1))
        if rows.size:
            columns = np.flatnonzero(valid.any(axis=0))
            cropped = pixels[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
            # Set the PNG summary directly to keep the 3D data selectable.
            cell.summary_value = Cell(cropped).get_summary()
            break
    return cell


def _lineout_cell(curves):
    from .xrd_plots import lineout_preview

    shots = np.flatnonzero(curves.kind.values == "shot")
    curve = curves.intensity.isel(exposure=shots[0] if shots.size else 0)
    curves.attrs["summary_train_id"] = curve.train_id.item()
    return Cell(
        curves,
        summary_value=np.stack((curve.q.values, curve.values)),
        preview=lineout_preview(curves),
    )


class VAREXCells:
    """Build the example DAMNIT context's XRD cells from ordered Metro results.

    Publish the latest preshot as it arrives, then the shot and its reference.
    Keep the latest usable preshot projection and lineout until the shot;
    offline processing can expand those cells to include all run exposures.
    """

    def __init__(self):
        self._run = None
        self._last_train = None
        self._preshot = None
        self._shot_seen = False
        self._preshot_images = set()

    def update(self, result, fit):
        """Return qualified variable names and their updated values."""
        run = (result.proposal, result.run_number)
        if run != self._run:
            self._run = run
            self._last_train = None
            self._preshot = None
            self._shot_seen = False
            self._preshot_images.clear()
        if self._shot_seen or (
            self._last_train is not None and result.train_id <= self._last_train
        ):
            return {}
        self._last_train = result.train_id
        self._shot_seen = result.kind == "shot"
        coords = _exposure_coords(result)
        cells = {
            f"{name.lower()}_{result.kind}": _image(panel.image, coords)
            for name, panel in result.panels.items()
            if panel.image is not None
        }
        if result.cake is not None:
            cells[f"cake_{result.kind}"] = _cake(result.cake, coords)

        if result.kind == "preshot":
            available_images = set(cells)
            for name in self._preshot_images - available_images:
                # An explicit summary clears previously submitted image data.
                cells[name] = Cell(None, summary_value="Unavailable")
            self._preshot_images = available_images

        if result.projected is not None:
            projection = _image(result.projected, coords)
            curve = _lineout(result.lineout, coords)
            if self._shot_seen and self._preshot is not None:
                preshot_image, preshot_curve = self._preshot
                projections = _stack_exposures([preshot_image, projection])
                curves = _stack_exposures([preshot_curve, curve])
            else:
                projections = _stack_exposures([projection])
                curves = _stack_exposures([curve])
                if not self._shot_seen:
                    self._preshot = (projection, curve)
            if fit is not None:
                cells["shock_fraction"] = fit.fraction
                curves = curves.merge(
                    _fit_curves(fit, result.lineout),
                    join="exact",
                    combine_attrs="no_conflicts",
                )
            cells["lineout"] = _lineout_cell(curves)
            cells["projection"] = _projection_cell(projections)

        if self._shot_seen:
            self._preshot = None
        return {f"varex.{name}": cell for name, cell in cells.items()}


def _image_trains(trains):
    """IDs for the single-shot columns and the preshot used for that shot."""
    shots = [tid for tid, kind in trains.items() if kind == "shot"]
    if len(shots) > 1:
        raise ValueError(
            f"VAREX DAMNIT columns expect at most one shot per run, found {shots}"
        )
    shot_id = shots[0] if shots else None
    preshot_id = max(
        (
            tid
            for tid, kind in trains.items()
            if kind == "preshot" and (shot_id is None or tid < shot_id)
        ),
        default=None,
    )
    return {shot_id, preshot_id}


def _dataset_metadata(result, calibration_file):
    panels = list(VAREX_SOURCES)
    dark_ids = [result.panels[name].dark_train_ids for name in panels]
    dark_counts = [len(ids) for ids in dark_ids]
    dark_trains = np.zeros((len(panels), max(dark_counts)), dtype=np.uint64)
    for row, ids in zip(dark_trains, dark_ids):
        row[: len(ids)] = ids
    attrs = {
        "proposal": result.proposal,
        "run_number": result.run_number,
        "calibration_file": str(calibration_file),
    }
    if result.poni is not None:
        attrs["poni"] = json.dumps(result.poni.as_dict())
    return xr.Dataset(
        {
            "dark_train_id": (
                ("panel", "dark_frame"),
                dark_trains,
                {"long_name": "Dark train IDs used in the mean, padded with zero"},
            ),
            "dark_frame_count": ("panel", dark_counts),
        },
        coords={
            "panel": panels,
            "detector_source": ("panel", [VAREX_SOURCES[name] for name in panels]),
        },
        attrs=attrs,
    )


def _run_dataset(metadata, exposures, statuses, panel_images, cakes, cells):
    metadata = metadata.assign_coords(
        exposure=[coords["exposure"] for coords in exposures],
        **{
            name: ("exposure", [coords[name] for coords in exposures])
            for name in ("train_id", "kind", "sample")
        },
    )
    metadata["panel_status"] = ("exposure", "panel"), statuses
    products = []
    for name, images in panel_images.items():
        if images:
            products.append(
                xr.concat(images, "exposure", coords="all", join="exact")
                .rename({"y": f"{name}_y", "x": f"{name}_x"})
                .rename(f"{name}_image")
            )
    if cakes:
        products.append(
            xr.concat(cakes, "exposure", coords="all", join="exact")
            .to_dataset(name="cake_intensity")
            .reset_coords("count")
            .rename({"q": "cake_q", "count": "cake_count"})
        )
    if "projection" in cells:
        products.append(
            cells["projection"]
            .rename({"y": "projection_y", "x": "projection_x"})
            .rename("projected_image")
        )
        products.append(
            cells["lineout"].rename(
                {
                    "intensity": "lineout_intensity",
                    "count": "lineout_count",
                    "sigma": "lineout_sigma",
                }
            )
        )
    # The exposure metadata provide the full index, including partial exposures.
    products = [product.drop_vars(["train_id", "kind", "sample"]) for product in products]
    dataset = xr.merge(
        [metadata, *products],
        join="left",
        combine_attrs="no_conflicts",
    )
    if "shock_fraction" in cells:
        dataset.attrs.pop("shock_fraction")
        dataset["shock_fraction"] = cells["shock_fraction"]
    return dataset


def _collect(processor, calibration_file):
    image_trains = _image_trains(processor.trains)
    cells = {}
    curves, projections = [], []
    exposures, statuses, cakes = [], [], []
    panel_images = {name.lower(): [] for name in VAREX_SOURCES}
    metadata = None
    pairing = PreshotFit()
    fitted = None
    for train_id in processor.trains:
        result = processor.analyze_train(train_id)
        kind = result.kind
        coords = _exposure_coords(result)
        if metadata is None:
            metadata = _dataset_metadata(result, calibration_file)
        exposures.append(coords)
        statuses.append([result.panels[name].status for name in VAREX_SOURCES])
        for panel_name, panel in result.panels.items():
            if panel.image is not None:
                name = panel_name.lower()
                image = _image(panel.image, coords)
                panel_images[name].append(image)
                if train_id in image_trains:
                    cells[f"{name}_{kind}"] = image
        if result.cake is not None:
            cake = _cake(result.cake, coords)
            cakes.append(cake)
            if train_id in image_trains:
                cells[f"cake_{kind}"] = cake

        if result.projected is not None:
            projections.append(_image(result.projected, coords))
            curves.append(_lineout(result.lineout, coords))

        fit = pairing.update(train_id, kind, result.lineout)
        if fit is not None:
            cells["shock_fraction"] = fit.fraction
            fitted = _fit_curves(fit, result.lineout)
        del result  # Release pyFAI working arrays before the next projection.

    if curves:
        lineout = _stack_exposures(curves)
        if fitted is not None:
            lineout = lineout.merge(fitted, join="exact", combine_attrs="no_conflicts")
        cells["lineout"] = lineout
        cells["projection"] = _stack_exposures(projections)
    if metadata is not None:
        cells["dataset"] = _run_dataset(
            metadata, exposures, statuses, panel_images, cakes, cells
        )
    return cells


@Group(tags=("XRD", "VAREX"))
class VAREX:
    """Two-panel diffraction using the worker's [VAREX] calibration TOML.

    Each run has at most one shot. The separate image columns use its latest
    preceding preshot, or the latest preshot in a preshot-only run. The lineout
    and projected image retain all available exposures with their physical IDs.
    """

    calibration_file: str | Path

    def __post_init__(self):
        if self.title is None:
            self.title = "XRD"

    @Variable(data="raw", transient=True)
    def analysis(self, run):
        if not run.instrument_sources.intersection(
            VAREX_SOURCES.values()
        ) or not shot_trains(run):
            return {}
        return _collect(_processor(run, self.calibration_file), self.calibration_file)

    @Variable(title="Dataset")
    def dataset(self, run, analysis: "self#analysis"):
        """All available XRD products and provenance for the run."""
        return analysis.get("dataset")

    @Variable(title="VAREX1/preshot")
    def varex1_preshot(self, run, analysis: "self#analysis"):
        return analysis.get("varex1_preshot")

    @Variable(title="VAREX1/shot")
    def varex1_shot(self, run, analysis: "self#analysis"):
        return analysis.get("varex1_shot")

    @Variable(title="VAREX2/preshot")
    def varex2_preshot(self, run, analysis: "self#analysis"):
        return analysis.get("varex2_preshot")

    @Variable(title="VAREX2/shot")
    def varex2_shot(self, run, analysis: "self#analysis"):
        return analysis.get("varex2_shot")

    @Variable(title="cake/preshot")
    def cake_preshot(self, run, analysis: "self#analysis"):
        return analysis.get("cake_preshot")

    @Variable(title="cake/shot")
    def cake_shot(self, run, analysis: "self#analysis"):
        return analysis.get("cake_shot")

    @Variable(title="Projection")
    def projection(self, run, analysis: "self#analysis"):
        images = analysis.get("projection")
        if images is not None:
            return _projection_cell(images)

    @Variable(title="lineout")
    def lineout(self, run, analysis: "self#analysis"):
        curves = analysis.get("lineout")
        if curves is not None:
            return _lineout_cell(curves)

    @Variable(title="Shock fraction")
    def shock_fraction(self, run, analysis: "self#analysis"):
        return analysis.get("shock_fraction")
