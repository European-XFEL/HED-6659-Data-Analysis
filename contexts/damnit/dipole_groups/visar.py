"""DAMNIT variables for calibrated streak-camera data."""

# DAMNIT interprets the dependency annotations as literal names.
# ruff: noqa: F821

import logging
from collections.abc import Iterable, Mapping
from pathlib import Path

from damnit_ctx import Group, Variable
from extra_data.exceptions import PropertyNameError, SourceNameError

from dipole_analysis.damnit import visar as visar_cells
from dipole_analysis.visar import VISAR as build_visar
from dipole_analysis.visar import VISAR_DEVICES, OffsetWindow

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
        return visar_cells.frames(analysis)

    @Variable(title="Shot")
    def shot(self, run, frames: "self#frames", analysis: "self#analysis"):
        """Return annotated images with calibrated axes at native pixel spacing.

        A single shot is a DataArray. For multiple shots, the Dataset holds one
        annotated image per recorded ID so each keeps its own axes and marks.
        """
        return visar_cells.shot(frames, analysis)

    @Variable(title="Reference")
    def reference(self, run, frames: "self#frames"):
        """Corrected reference with calibrated time and space axes."""
        return visar_cells.reference(frames)

    @Variable(title="Sweep/time")
    def sweep_time(self, run, analysis: "self#analysis"):
        return visar_cells.sweep_time(analysis)

    @Variable(title="Sweep/delay", units="ns")
    def sweep_delay(self, run, analysis: "self#analysis"):
        """Calibrated delays with the first finite shot as the table value."""
        return visar_cells.sweep_delay(analysis)

    @Variable(title="Sensitivity")
    def sensitivity(self, run, analysis: "self#analysis"):
        """Sensitivity with the first finite shot as the table value."""
        return visar_cells.sensitivity(analysis)

    @Variable(title="Shock times", units="ns")
    def shocks(self, run, analysis: "self#analysis"):
        """Store all shot shocks and summarize the first available breakout."""
        return visar_cells.shocks(analysis)
