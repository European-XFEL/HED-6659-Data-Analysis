"""DAMNIT cells for two-panel VAREX diffraction measurements."""

# DAMNIT interprets dependency annotations as literal names.
# ruff: noqa: F821

import json
from pathlib import Path

import numpy as np
import xarray as xr
from damnit_ctx import Group, Variable

from dipole_analysis.damnit import xrd as xrd_cells
from dipole_analysis.xrd.panel import VAREX_SOURCES, shot_trains
from dipole_analysis.xrd.shock_fraction import PreshotFit
from dipole_analysis.xrd.varex import XRDProcessor, geometry_inputs


def _processor(run, calibration_file):
    return XRDProcessor(run, **geometry_inputs(calibration_file))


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
    products = [
        product.drop_vars(["train_id", "kind", "sample"]) for product in products
    ]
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
        coords = xrd_cells.exposure_coords(result)
        if metadata is None:
            metadata = _dataset_metadata(result, calibration_file)
        exposures.append(coords)
        statuses.append([result.panels[name].status for name in VAREX_SOURCES])
        for panel_name, panel in result.panels.items():
            if panel.image is not None:
                name = panel_name.lower()
                image = xrd_cells.image(panel.image, coords)
                panel_images[name].append(image)
                if train_id in image_trains:
                    cells[f"{name}_{kind}"] = image
        if result.cake is not None:
            cake = xrd_cells.cake(result.cake, coords)
            cakes.append(cake)
            if train_id in image_trains:
                cells[f"cake_{kind}"] = cake

        if result.projected is not None:
            projections.append(xrd_cells.image(result.projected, coords))
            curves.append(xrd_cells.lineout(result.lineout, coords))

        fit = pairing.update(train_id, kind, result.lineout)
        if fit is not None:
            cells["shock_fraction"] = fit.fraction
            fitted = xrd_cells.fit_curves(fit, result.lineout)
        del result  # Release pyFAI working arrays before the next projection.

    if curves:
        lineout = xrd_cells.stack_exposures(curves)
        if fitted is not None:
            lineout = lineout.merge(fitted, join="exact", combine_attrs="no_conflicts")
        cells["lineout"] = lineout
        cells["projection"] = xrd_cells.stack_exposures(projections)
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
            return xrd_cells.projection_cell(images)

    @Variable(title="lineout")
    def lineout(self, run, analysis: "self#analysis"):
        curves = analysis.get("lineout")
        if curves is not None:
            return xrd_cells.lineout_cell(curves)

    @Variable(title="Shock fraction")
    def shock_fraction(self, run, analysis: "self#analysis"):
        return analysis.get("shock_fraction")
