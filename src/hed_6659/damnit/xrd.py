"""DAMNIT cells for two-panel VAREX diffraction measurements."""

# DAMNIT interprets dependency annotations as literal names.
# ruff: noqa: F821

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import toml
import xarray as xr
from damnit_ctx import Cell, Group, Variable

from ..xrd.panel import VAREX_SOURCES, shot_trains
from ..xrd.shock_fraction import PreshotFit
from ..xrd.varex import XRDProcessor


def _processor(run, calibration_file):
    from ..xrd.projection import Projection

    path = Path(calibration_file)
    config = toml.load(path)["VAREX"]
    projection = Projection(
        path.parent / config["calibration"], path.parent / config["projection"]
    )
    return XRDProcessor(run, poni=path.parent / config["poni"], projection=projection)


def _image(pixels):
    return xr.DataArray(
        pixels, dims=("y", "x"), name="intensity", attrs={"units": "counts"}
    )


def _integration(product, cake=False):
    coords = {"q": ("q", product.radial, {"units": "Å⁻¹"})}
    if cake:
        coords["azimuth"] = ("azimuth", product.azimuthal, {"units": "degree"})
    dims = ("azimuth", "q") if cake else ("q",)
    data = {
        "intensity": (dims, product.intensity, {"units": "counts"}),
        "count": (dims, product.count, {"units": "pixels"}),
    }
    if not cake:
        data["sigma"] = (dims, product.sigma, {"units": "counts"})
    return xr.Dataset(data, coords=coords)


def _train_products(result):
    for name, panel in result.panels.items():
        if panel.image is not None:
            yield f"panel{name.removeprefix('VAREX')}", _image(panel.image)
    if result.projected is not None:
        yield "projection", _image(result.projected)
        yield "lineout", _integration(result.lineout)
        yield "cake", _integration(result.cake, cake=True)


def _collect(processor):
    selection = []
    fits = []
    products = defaultdict(list)
    pairing = PreshotFit()
    for train_id in processor.trains:
        result = processor.analyze_train(train_id)
        selection.append(
            {
                "train_id": train_id,
                "kind": result.kind,
                "sample": result.sample,
                "panels": {
                    name: {
                        "status": panel.status,
                        "dark_train_ids": panel.dark_train_ids,
                    }
                    for name, panel in result.panels.items()
                },
            }
        )
        fit = pairing.update(train_id, result.kind, result.lineout)
        if fit is not None:
            fits.append((fit.shot_id, fit.preshot_id, fit.fraction))
        for name, product in _train_products(result):
            products[name].append(
                product.expand_dims(trainId=[train_id]).assign_coords(
                    kind=("trainId", [result.kind]),
                    sample=("trainId", [result.sample]),
                )
            )
        del result  # Release the pyFAI working arrays before the next projection.

    cells = {"selection": selection}
    for name in list(products):
        frames = products.pop(name)
        cells[name] = (
            frames[0]
            if len(frames) == 1
            else xr.concat(frames, "trainId", join="exact")
        )
    if fits:
        shots, preshots, fractions = zip(*fits)
        cells["shock_fraction"] = xr.DataArray(
            list(fractions),
            dims="trainId",
            name="shock_fraction",
            coords={
                "trainId": list(shots),
                "preshot_train_id": ("trainId", list(preshots)),
            },
        )
    return cells


@Group(tags=("XRD", "VAREX"))
class VAREX:
    """Two-panel diffraction using the worker's [VAREX] calibration TOML.

    Each cell uses the physical train IDs for which that product is available.
    Selection includes every triggered train and the darks used for each panel.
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
        return Cell(json.dumps(trains), summary_value=f"{len(trains)} trains")

    @Variable(title="Panel 1")
    def panel1(self, run, analysis: "self#analysis"):
        return analysis.get("panel1")

    @Variable(title="Panel 2")
    def panel2(self, run, analysis: "self#analysis"):
        return analysis.get("panel2")

    @Variable(title="Projected image")
    def projection(self, run, analysis: "self#analysis"):
        return analysis.get("projection")

    @Variable(title="Azimuthal lineout")
    def lineout(self, run, analysis: "self#analysis"):
        curves = analysis.get("lineout")
        if curves is None:
            return None
        shots = np.flatnonzero(curves.kind.values == "shot")
        curve = curves.intensity.isel(trainId=shots[0] if shots.size else 0)
        curves.attrs["summary_train_id"] = curve.trainId.item()
        return Cell(curves, summary_value=np.stack((curve.q.values, curve.values)))

    @Variable(title="Cake")
    def cake(self, run, analysis: "self#analysis"):
        return analysis.get("cake")

    @Variable(title="Shock fraction")
    def shock_fraction(self, run, analysis: "self#analysis"):
        values = analysis.get("shock_fraction")
        if values is not None:
            return Cell(values, summary_value=values.values[0])
