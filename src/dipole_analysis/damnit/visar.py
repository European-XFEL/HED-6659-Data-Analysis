"""Build calibrated DAMNIT streak camera images, annotations and thumbnails."""

import json

import numpy as np
import xarray as xr
from damnit_ctx import Cell
from extra_data.exceptions import PropertyNameError

from ..visar.devices import KEPLER_CAMERAS
from ..visar.image import _nonzero_slices

_FEL_COLOR = "#E76AFF"


def crop_kepler_frames(frames):
    """Keep the shared nonzero extent in corrected row and column coordinates."""
    images = frames.image
    row, column = images.dims[-2:]
    rows, columns = _nonzero_slices(images.any("trainId").values)
    roi = {
        "roi_row_start": rows.start,
        "roi_row_stop": rows.stop,
        "roi_column_start": columns.start,
        "roi_column_stop": columns.stop,
    }
    cropped = frames.isel({row: rows, column: columns}).assign_attrs(roi)
    cropped["image"] = cropped.image.assign_attrs(roi)
    return cropped


def frame_image(frame, *, steps=(1, 1), suffix=""):
    axes = {}
    for axis, pixel_axis, size, step in zip(
        ("Space", "Time"), ("row", "column"), frame.image.shape, steps
    ):
        calibrated = frame[f"{axis.lower()}_axis"]
        if np.isfinite(calibrated.values).all():
            dim = axis + suffix
            axes[dim] = xr.Variable(dim, calibrated.values[::step], calibrated.attrs)
        else:
            start = frame.image.attrs.get(f"roi_{pixel_axis}_start", 0)
            dim = f"camera_{pixel_axis}{suffix}"
            axes[dim] = xr.Variable(
                dim,
                np.arange(start, start + size, step),
                {
                    "units": "pixel",
                    "long_name": f"Camera {pixel_axis}",
                },
            )
    return xr.DataArray(
        frame.image.data[:: steps[0], :: steps[1]],
        dims=tuple(axes),
        coords=axes,
        attrs=frame.image.attrs,
        name="Intensity",
    )


def with_trigger_ids(shots):
    selection = json.loads(shots.attrs["frame_selection"])
    if selection["method"] in {"ordered_frames", "offset_windows"}:
        triggers_by_frame = {
            frame: trigger for trigger, frame in selection["shot_frames"]
        }
        recorded_ids = shots.trainId.values.tolist()
        trigger_ids = [triggers_by_frame[frame] for frame in recorded_ids]
        shots = shots.assign_coords(
            trigger_train_id=("trainId", np.asarray(trigger_ids, dtype=np.uint64)),
            train_id_offset=(
                "trainId",
                [frame - trigger for frame, trigger in zip(recorded_ids, trigger_ids)],
            ),
        )
    return shots


def _annotate_shot(image, quantities):
    from xmarks import annotate

    y, x = image.dims
    marks = annotate(image)
    fel = quantities.fel.item()
    breakout = quantities.breakout.item()
    has_fel = np.isfinite(fel)
    text = []
    if image[x].attrs["units"] == "ns":
        if has_fel:
            marks.rule(
                x,
                fel,
                id="fel",
                label=f"FEL {fel:.3f} ns",
                stroke_color=_FEL_COLOR,
                stroke_width=2,
            )
        if np.isfinite(breakout):
            marks.rule(
                x,
                breakout,
                id="breakout",
                label=f"Breakout {breakout:.3f} ns",
                label_style={"offset": [4, -22]} if has_fel else None,
                stroke_color="#FFEA4D",
                stroke_dash="dashdot",
                stroke_width=2,
            )
            if has_fel:
                text.append(
                    ("breakout_delta", f"Δt (FEL − breakout) {fel - breakout:+.3f} ns")
                )

    for name, title, default_unit in (
        ("dipole_energy", "DiPOLE energy", "J"),
        ("dipole_delay", "DiPOLE delay", "ns"),
        ("sweep_delay", "Sweep delay", "ns"),
    ):
        quantity = quantities[name]
        value = quantity.item()
        if np.isfinite(value):
            unit = quantity.attrs.get("units") or default_unit
            text.append((name, f"{title} {value:.6g} {unit}"))

    corner = (image[x].min().item(), image[y].min().item())
    for line, (name, label) in enumerate(text):
        marks.text(
            (x, y),
            corner,
            label,
            id=name,
            label_style={"color": "#FFFFFF", "offset": [8, 8 + 16 * line]},
        )


def shot_image(frame, quantities, *, separate_axes=False):
    recorded_id = frame.trainId.item()
    image = frame_image(frame, suffix=f"_{recorded_id}" if separate_axes else "")
    if separate_axes:
        # Scalar coordinates would conflict when xarray combines the shots.
        for name in ("trigger_train_id", "train_id_offset"):
            if name in frame.coords:
                image.attrs[name] = frame[name].item()
    else:
        image.attrs.update(frame.attrs)
        image = image.assign_coords(
            {name: coord for name, coord in frame.coords.items() if not coord.dims}
        )
    image.attrs["recorded_train_id"] = recorded_id
    _annotate_shot(image, quantities)
    return image


def shot_cell(image, fel):
    """Use a FEL-marked thumbnail for the table and keep the calibrated image."""
    cell = Cell(image)
    time = image[image.dims[1]]
    if not time.size or time.attrs["units"] != "ns" or not np.isfinite(fel):
        return cell

    times = time.values
    columns = np.arange(times.size)
    if times[0] > times[-1]:
        times = times[::-1]
        columns = columns[::-1]
    if not times[0] <= fel <= times[-1] or np.any(np.diff(times) <= 0):
        return cell
    column = np.interp(fel, times, columns)

    from matplotlib.figure import Figure

    # Match DAMNIT's image thumbnail layout and contrast.
    figure = Figure(figsize=(1, 1), dpi=300)
    ax = figure.add_axes((0, 0, 1, 1))
    pixels = image.fillna(0)
    vmin, vmax = np.nanquantile(pixels, [0.01, 0.99])
    raster = pixels.plot.imshow(
        ax=ax, vmin=vmin, vmax=vmax, add_colorbar=False, add_labels=False
    )
    # imshow renders equal-width columns even for a nonlinear sweep calibration.
    left, right, _, _ = raster.get_extent()
    ax.axvline(left + (right - left) * (column + 0.5) / time.size, color=_FEL_COLOR)
    ax.set_axis_off()
    cell.summary_value = Cell(figure).get_summary()
    return cell


def multishot_cell(images, first_fel, *, attrs=None):
    """Show the first shot without masking the Dataset's shot selector."""
    cell = Cell(xr.Dataset(images, attrs=attrs))
    first = next(iter(images.values()))
    cell.summary_value = shot_cell(first, first_fel).get_summary()
    return cell


def quantity_cell(values):
    """Use the first finite shot for the table, or a reference if needed."""
    is_shot = values.type.values == "shot"
    data = np.concatenate((values.values[is_shot], values.values[~is_shot]))
    finite = data[np.isfinite(data)]
    if finite.size:
        return Cell(values, summary_value=finite[0])


def frames(analysis):
    frames = analysis.frame_data()
    if analysis.name in KEPLER_CAMERAS and frames.sizes["trainId"]:
        return crop_kepler_frames(frames)
    return frames


def shot(frames, analysis):
    """Return annotated images with calibrated axes at native pixel spacing.

    A single shot is a DataArray. For multiple shots, the Dataset holds one
    annotated image per recorded ID so each keeps its own axes and marks.
    """
    shots = frames.isel(trainId=frames.type == "shot")
    count = shots.sizes["trainId"]
    if not count:
        return None
    shots = with_trigger_ids(shots)
    measured = {
        "fel": analysis.fel_delay(),
        "dipole_energy": analysis.dipole.energy(),
        "dipole_delay": analysis.dipole.delay(),
        "sweep_delay": analysis.sweep_delay(),
    }
    breakout = _shot_shocks(analysis)
    if breakout is not None:
        measured["breakout"] = breakout.isel({"Shock time": 0}, drop=True)
    shot_ids = shots.trainId.values
    quantities = xr.Dataset(
        {
            name: values.reset_coords(drop=True).reindex(trainId=shot_ids)
            for name, values in measured.items()
        }
    )
    if breakout is None:
        quantities["breakout"] = np.nan

    if count == 1:
        measured_shot = quantities.isel(trainId=0)
        image = shot_image(shots.isel(trainId=0), measured_shot)
        return shot_cell(image, measured_shot.fel.item())
    images = {
        f"shot_{train_id}": shot_image(
            shots.sel(trainId=train_id),
            quantities.sel(trainId=train_id),
            separate_axes=True,
        )
        for train_id in shot_ids
    }
    return multishot_cell(images, quantities.fel[0].item(), attrs=shots.attrs)


def reference(frames):
    """Corrected reference with calibrated time and space axes."""
    references = frames.isel(trainId=frames.type == "reference")
    if references.sizes["trainId"]:
        frame = references.isel(trainId=0)
        steps = tuple((size + 511) // 512 for size in frame.image.shape)
        return Cell(references, preview=frame_image(frame, steps=steps))


def sweep_time(analysis):
    if analysis.dataset.sizes["trainId"]:
        analysis.sweep_time()
        return analysis.dataset["Sweep time"]


def sweep_delay(analysis):
    """Calibrated delays with the first finite shot as the table value."""
    if analysis.dataset.sizes["trainId"]:
        values = analysis.sweep_delay()
        return quantity_cell(
            values.assign_attrs(units=values.attrs.get("units") or "ns")
        )


def sensitivity(analysis):
    """Sensitivity with the first finite shot as the table value."""
    if analysis.name != "SOP" and analysis.dataset.sizes["trainId"]:
        try:
            values = analysis.sensitivity()
        except PropertyNameError:
            return None
        return quantity_cell(values)


def _shot_shocks(analysis):
    if analysis.name == "SOP" or not analysis.dataset.sizes["trainId"]:
        return None
    values = analysis.shocks()
    if values.sizes["Shock time"]:
        return values.isel(trainId=values.type == "shot")


def shocks(analysis):
    """Store all shot shocks and summarize the first available breakout."""
    values = _shot_shocks(analysis)
    if values is not None:
        first_shocks = values.isel({"Shock time": 0}).values
        finite = first_shocks[np.isfinite(first_shocks)]
        if finite.size:
            return Cell(values, summary_value=finite[0])
