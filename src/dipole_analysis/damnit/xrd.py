"""Format diffraction results for DAMNIT images, curves and summaries."""

import numpy as np
import xarray as xr
from damnit_ctx import Cell


def image(pixels, coords):
    return xr.DataArray(
        pixels,
        dims=("y", "x"),
        name="intensity",
        coords=coords,
        attrs={"units": "counts"},
    )


def lineout(product, coords):
    return xr.Dataset(
        {
            "intensity": ("q", product.intensity, {"units": "counts"}),
            "count": ("q", product.count, {"units": "pixels"}),
            "sigma": ("q", product.sigma, {"units": "counts"}),
        },
        coords={**coords, "q": ("q", product.radial, {"units": "Å⁻¹"})},
    )


def cake(product, coords):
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


def fit_curves(fit, shot):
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


def exposure_coords(result):
    return {
        "exposure": f"{result.kind} (tid={result.train_id})",
        "train_id": result.train_id,
        "kind": result.kind,
        "sample": result.sample,
    }


def stack_exposures(products):
    return xr.concat(products, "exposure", coords="all", join="exact")


def projection_cell(images):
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


def lineout_cell(curves):
    from .xrd_plots import lineout_preview

    shots = np.flatnonzero(curves.kind.values == "shot")
    curve = curves.intensity.isel(exposure=shots[0] if shots.size else 0)
    curves.attrs["summary_train_id"] = curve.train_id.item()
    return Cell(
        curves,
        summary_value=np.stack((curve.q.values, curve.values)),
        preview=lineout_preview(curves),
    )
