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


def _fit_dataset(fit, shot):
    scaled = fit.fraction * fit.preshot.intensity
    return xr.Dataset(
        {
            "shock_fraction": fit.fraction,
            "shot": ("q", shot.intensity, {"units": "counts"}),
            "preshot": ("q", fit.preshot.intensity, {"units": "counts"}),
            "scaled_preshot": ("q", scaled, {"units": "counts"}),
            "difference": ("q", shot.intensity - scaled, {"units": "counts"}),
        },
        coords={"q": ("q", shot.radial, {"units": "Å⁻¹"})},
        attrs={"preshot_train_id": fit.preshot_id, "shot_train_id": fit.shot_id},
    )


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


def _collect(processor):
    image_trains = _image_trains(processor.trains)
    selection = []
    cells = {"selection": selection}
    curves, projections = [], []
    pairing = PreshotFit()
    for train_id in processor.trains:
        result = processor.analyze_train(train_id)
        kind = result.kind
        coords = {
            "exposure": f"{kind} (tid={train_id})",
            "train_id": train_id,
            "kind": kind,
            "sample": result.sample,
        }
        selection.append(
            {
                **coords,
                "panels": {
                    name: {
                        "status": panel.status,
                        "dark_train_ids": panel.dark_train_ids,
                    }
                    for name, panel in result.panels.items()
                },
            }
        )
        if train_id in image_trains:
            for name, panel in result.panels.items():
                if panel.image is not None:
                    cells[f"{name.lower()}_{kind}"] = _image(panel.image, coords)
            if result.cake is not None:
                cells[f"cake_{kind}"] = _cake(result.cake, coords)

        if result.projected is not None:
            projections.append(_image(result.projected, coords))
            curves.append(_lineout(result.lineout, coords))

        fit = pairing.update(train_id, kind, result.lineout)
        if fit is not None:
            cells["shock_fraction"] = _fit_dataset(fit, result.lineout)
        del result  # Release pyFAI working arrays before the next projection.

    if curves:
        cells["lineout"] = xr.concat(curves, "exposure", coords="all", join="exact")
        cells["projection"] = xr.concat(
            projections, "exposure", coords="all", join="exact"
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

    @Variable(data="raw", transient=True)
    def analysis(self, run):
        if not run.instrument_sources.intersection(
            VAREX_SOURCES.values()
        ) or not shot_trains(run):
            return {"selection": []}
        return _collect(_processor(run, self.calibration_file))

    @Variable(title="Frame selection")
    def selection(self, run, analysis: "self#analysis"):
        trains = analysis["selection"]
        summary = "1 train" if len(trains) == 1 else f"{len(trains)} trains"
        return Cell(json.dumps(trains), summary_value=summary)

    @Variable(title="VAREX 1 preshot")
    def varex1_preshot(self, run, analysis: "self#analysis"):
        return analysis.get("varex1_preshot")

    @Variable(title="VAREX 1 shot")
    def varex1_shot(self, run, analysis: "self#analysis"):
        return analysis.get("varex1_shot")

    @Variable(title="VAREX 2 preshot")
    def varex2_preshot(self, run, analysis: "self#analysis"):
        return analysis.get("varex2_preshot")

    @Variable(title="VAREX 2 shot")
    def varex2_shot(self, run, analysis: "self#analysis"):
        return analysis.get("varex2_shot")

    @Variable(title="Cake preshot")
    def cake_preshot(self, run, analysis: "self#analysis"):
        return analysis.get("cake_preshot")

    @Variable(title="Cake shot")
    def cake_shot(self, run, analysis: "self#analysis"):
        return analysis.get("cake_shot")

    @Variable(title="Projected image")
    def projection(self, run, analysis: "self#analysis"):
        return analysis.get("projection")

    @Variable(title="Azimuthal lineout")
    def lineout(self, run, analysis: "self#analysis"):
        curves = analysis.get("lineout")
        if curves is None:
            return None
        from .xrd_plots import lineout_preview

        shots = np.flatnonzero(curves.kind.values == "shot")
        curve = curves.intensity.isel(exposure=shots[0] if shots.size else 0)
        curves.attrs["summary_train_id"] = curve.train_id.item()
        return Cell(
            curves,
            summary_value=np.stack((curve.q.values, curve.values)),
            preview=lineout_preview(curves),
        )

    @Variable(title="Shock fraction")
    def shock_fraction(self, run, analysis: "self#analysis"):
        fit = analysis.get("shock_fraction")
        if fit is None:
            return None
        from .xrd_plots import shock_fraction_preview

        return Cell(
            fit,
            summary_value=fit.shock_fraction.item(),
            preview=shock_fraction_preview(fit),
        )
