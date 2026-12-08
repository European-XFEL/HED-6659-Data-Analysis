"""DAMNIT variables for calibrated streak-camera data."""

# DAMNIT interprets the dependency annotations as literal names.
# ruff: noqa: F821

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import xarray as xr
from damnit_ctx import Cell, Group, Variable
from extra_data.exceptions import PropertyNameError, SourceNameError

from hed_6659.visar import VISAR, VISAR_DEVICES, OffsetWindow


def _frame_preview(frame):
    # DAMNIT stores the preview separately, so limit it to a display-sized image.
    image = frame.image.values
    step_y, step_x = ((size + 511) // 512 for size in image.shape)
    axes = {}
    for axis, pixel_axis, size, step in (
        ("Space", "camera_row", image.shape[0], step_y),
        ("Time", "camera_column", image.shape[1], step_x),
    ):
        calibrated = frame[f"{axis.lower()}_axis"]
        if np.isfinite(calibrated.values).all():
            axes[axis] = xr.Variable(axis, calibrated.values[::step], calibrated.attrs)
        else:
            axes[pixel_axis] = xr.Variable(
                pixel_axis,
                np.arange(0, size, step),
                {
                    "units": "pixel",
                    "long_name": pixel_axis.replace("_", " ").capitalize(),
                },
            )
    return xr.DataArray(
        image[::step_y, ::step_x], dims=tuple(axes), coords=axes, name="Intensity"
    )


def _frame_cell(frames, kind):
    selected = frames.isel(trainId=frames.type == kind)
    if not selected.sizes["trainId"]:
        return None

    selection = json.loads(selected.attrs["frame_selection"])
    if kind == "shot" and selection["method"] in {"ordered_frames", "offset_windows"}:
        triggers_by_frame = {
            frame: trigger for trigger, frame in selection["shot_frames"]
        }
        recorded_ids = selected.trainId.values.tolist()
        trigger_ids = [triggers_by_frame[frame] for frame in recorded_ids]
        selected = selected.assign_coords(
            trigger_train_id=("trainId", np.asarray(trigger_ids, dtype=np.uint64)),
            train_id_offset=(
                "trainId",
                [frame - trigger for frame, trigger in zip(recorded_ids, trigger_ids)],
            ),
        )

    return Cell(selected, preview=_frame_preview(selected.isel(trainId=0)))


def _quantity_cell(values):
    """Use the first finite shot for the table, or a reference if needed."""
    is_shot = values.type.values == "shot"
    data = np.concatenate((values.values[is_shot], values.values[~is_shot]))
    finite = data[np.isfinite(data)]
    if finite.size:
        return Cell(values, summary_value=finite[0])


@Group(tags=("VISAR",))
class VISARGroup:
    """One streak camera with an explicit calibration TOML and optional offsets.

    Offset mappings are passed through to :func:`hed_6659.visar.VISAR`. The
    ``trainId`` coordinate on stored arrays contains the recorded camera ID.
    For shots linked to a physical trigger, ``train_id_offset`` is the
    recorded camera ID minus ``trigger_train_id``.
    """

    camera: str
    calibration_file: str | Path
    camera_windows: Mapping[str, Iterable[OffsetWindow]] | None = None
    dipole_windows: Mapping[str, Iterable[OffsetWindow]] | None = None

    def __post_init__(self):
        if self.camera not in VISAR_DEVICES:
            raise ValueError(f"Unknown streak camera {self.camera!r}")

    @Variable(transient=True)
    def analysis(self, run):
        detector = VISAR_DEVICES[self.camera]["detector"]
        if detector[0] not in run.instrument_sources:
            return None
        try:
            run[detector]
        except (SourceNameError, PropertyNameError):
            return None
        return VISAR(
            run,
            self.camera,
            config_file=self.calibration_file,
            camera_windows=self.camera_windows,
            dipole_windows=self.dipole_windows,
        )

    @Variable(transient=True)
    def frames(self, run, analysis: "self#analysis"):
        return analysis.frame_data()

    @Variable(title="Frame selection")
    def selection(self, run, analysis: "self#analysis"):
        """Show the selection method and retain per-trigger match diagnostics."""
        data = analysis.dataset.attrs["frame_selection"]
        return Cell(data, summary_value=json.loads(data)["method"].replace("_", " "))

    @Variable(title="Shot")
    def shot(self, run, frames: "self#frames"):
        """Corrected shot frames with calibrated time and space axes."""
        return _frame_cell(frames, "shot")

    @Variable(title="Reference")
    def reference(self, run, frames: "self#frames"):
        """Corrected reference with calibrated time and space axes."""
        return _frame_cell(frames, "reference")

    @Variable(title="Sweep time")
    def sweep_time(self, run, analysis: "self#analysis"):
        if analysis.dataset.sizes["trainId"]:
            analysis.sweep_time()
            return analysis.dataset["Sweep time"]

    @Variable(title="Sweep delay", units="ns")
    def sweep_delay(self, run, analysis: "self#analysis"):
        """Calibrated delays with the first finite shot as the table value."""
        if analysis.dataset.sizes["trainId"]:
            values = analysis.sweep_delay()
            return _quantity_cell(
                values.assign_attrs(units=values.attrs.get("units") or "ns")
            )

    @Variable(title="Sensitivity")
    def sensitivity(self, run, analysis: "self#analysis"):
        """Sensitivity with the first finite shot as the table value."""
        if self.camera != "SOP" and analysis.dataset.sizes["trainId"]:
            try:
                values = analysis.sensitivity()
            except PropertyNameError:
                return None
            return _quantity_cell(values)

    def _shot_shocks(self, analysis):
        if self.camera == "SOP" or not analysis.dataset.sizes["trainId"]:
            return None
        values = analysis.shocks()
        if values.sizes["Shock time"]:
            return values.isel(trainId=values.type == "shot")

    @Variable(title="Shock times", units="ns")
    def shocks(self, run, analysis: "self#analysis"):
        values = self._shot_shocks(analysis)
        if values is not None:
            count = np.count_nonzero(np.isfinite(values.values))
            return Cell(values, summary_value=f"{count} confirmed")

    @Variable(title="Breakout time", units="ns")
    def breakout_time(self, run, analysis: "self#analysis"):
        """First confirmed shock time for each shot, in nanoseconds."""
        values = self._shot_shocks(analysis)
        if values is not None:
            return _quantity_cell(values.isel({"Shock time": 0}, drop=True))
