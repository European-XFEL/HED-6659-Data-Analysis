"""In-memory data products from one streak camera."""

from dataclasses import dataclass

import xarray as xr


@dataclass(frozen=True, eq=False)
class VISARResult:
    """A camera's corrected measurements, calibration and aligned DiPOLE data.

    `data` contains the corrected frames, physical axes, camera quantities
    and frame-selection provenance. `calibration` contains the calibration
    for the selected sweep. `dipole` contains energy, delay and the default
    power trace on the same recorded frame IDs as `data`.

    Results returned by `camera.analyze()` are loaded and can be used after
    the run is closed. Their arrays may share memory with the camera cache.
    Use a dataset's `copy(deep=True)` before editing its values in place.
    """

    camera_name: str
    data: xr.Dataset
    calibration: xr.Dataset
    dipole: xr.Dataset
