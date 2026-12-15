"""DAMNIT variables for calibrated streak-camera data."""

# DAMNIT interprets the dependency annotations as literal names.
# ruff: noqa: F821

import logging
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import xarray as xr
from damnit_ctx import Cell, Group, Variable
from extra_data.exceptions import PropertyNameError, SourceNameError

from dipole_analysis.damnit import visar as visar_cells
from dipole_analysis.visar import VISAR as build_visar
from dipole_analysis.visar import VISAR_DEVICES, OffsetWindow
from dipole_analysis.visar.devices import KEPLER_CAMERAS

log = logging.getLogger(__name__)


@Group(tags=("VISAR",))
class VISAR:
    """One streak camera with an explicit calibration TOML and optional offsets.

    Offset mappings are passed through to :func:`dipole_analysis.visar.VISAR`. The
    recorded train ID identifies each camera frame. For shots linked to a
    physical trigger, ``train_id_offset`` is the recorded ID minus
    ``trigger_train_id``.

    KEPLER exports share a crop that retains the nonzero pixels across the
    run's selected frames. The ``roi_row_start``, ``roi_row_stop``,
    ``roi_column_start`` and ``roi_column_stop`` attributes give zero-based,
    half-open bounds in the full corrected image.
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
        analysis = build_visar(
            run,
            self.camera,
            config_file=self.calibration_file,
            camera_windows=self.camera_windows,
            dipole_windows=self.dipole_windows,
        )
        log.info(
            "%s frame selection: %s",
            self.camera,
            analysis.dataset.attrs["frame_selection"],
        )
        return analysis

    @Variable(transient=True)
    def frames(self, run, analysis: "self#analysis"):
        frames = analysis.frame_data()
        if self.camera in KEPLER_CAMERAS and frames.sizes["trainId"]:
            return visar_cells.crop_kepler_frames(frames)
        return frames

    @Variable(title="Shot")
    def shot(self, run, frames: "self#frames", analysis: "self#analysis"):
        """Return annotated images with calibrated axes at native pixel spacing.

        A single shot is a DataArray. For multiple shots, the Dataset holds one
        annotated image per recorded ID so each keeps its own axes and marks.
        """
        shots = frames.isel(trainId=frames.type == "shot")
        count = shots.sizes["trainId"]
        if not count:
            return None
        shots = visar_cells.with_trigger_ids(shots)
        measured = {
            "fel": analysis.fel_delay(),
            "dipole_energy": analysis.dipole.energy(),
            "dipole_delay": analysis.dipole.delay(),
            "sweep_delay": analysis.sweep_delay(),
        }
        breakout = self._shot_shocks(analysis)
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
            image = visar_cells.shot_image(shots.isel(trainId=0), measured_shot)
            return visar_cells.shot_cell(image, measured_shot.fel.item())
        images = {
            f"shot_{train_id}": visar_cells.shot_image(
                shots.sel(trainId=train_id),
                quantities.sel(trainId=train_id),
                separate_axes=True,
            )
            for train_id in shot_ids
        }
        return visar_cells.multishot_cell(
            images, quantities.fel[0].item(), attrs=shots.attrs
        )

    @Variable(title="Reference")
    def reference(self, run, frames: "self#frames"):
        """Corrected reference with calibrated time and space axes."""
        references = frames.isel(trainId=frames.type == "reference")
        if references.sizes["trainId"]:
            frame = references.isel(trainId=0)
            steps = tuple((size + 511) // 512 for size in frame.image.shape)
            return Cell(references, preview=visar_cells.frame_image(frame, steps=steps))

    @Variable(title="Sweep/time")
    def sweep_time(self, run, analysis: "self#analysis"):
        if analysis.dataset.sizes["trainId"]:
            analysis.sweep_time()
            return analysis.dataset["Sweep time"]

    @Variable(title="Sweep/delay", units="ns")
    def sweep_delay(self, run, analysis: "self#analysis"):
        """Calibrated delays with the first finite shot as the table value."""
        if analysis.dataset.sizes["trainId"]:
            values = analysis.sweep_delay()
            return visar_cells.quantity_cell(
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
            return visar_cells.quantity_cell(values)

    def _shot_shocks(self, analysis):
        if self.camera == "SOP" or not analysis.dataset.sizes["trainId"]:
            return None
        values = analysis.shocks()
        if values.sizes["Shock time"]:
            return values.isel(trainId=values.type == "shot")

    @Variable(title="Shock times", units="ns")
    def shocks(self, run, analysis: "self#analysis"):
        """Store all shot shocks and summarize the first available breakout."""
        values = self._shot_shocks(analysis)
        if values is not None:
            first_shocks = values.isel({"Shock time": 0}).values
            finite = first_shocks[np.isfinite(first_shocks)]
            if finite.size:
                return Cell(values, summary_value=finite[0])
