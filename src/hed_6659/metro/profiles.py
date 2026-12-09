"""Live DiPOLE scope profiles at their recorded acquisition train IDs."""

# Metro resolves these annotations as Karabo property paths.
# ruff: noqa: F821

import numpy as np
import xarray as xr
from metropc.context import View, ViewGroup

from ..visar.profile_window import select_profile_waveform, validate_profile_time_window


class ProfileScope(ViewGroup):
    """Display each arriving scope capture with its native time axis.

    Source and unit paths follow the channel published by PROFILES_515/1030.
    A recorded train ID is not a laser trigger ID. These train-local views
    make no physical-shot association from timing control values.
    """

    def __init__(self, wavelength_nm, *, channel=1, window_ns=None, crop=True):
        if wavelength_nm not in (515, 1030):
            raise ValueError("Profile wavelength must be 515 or 1030 nm")
        if not 1 <= channel <= (4 if wavelength_nm == 515 else 8):
            raise ValueError(f"Unknown profile channel {channel} at {wavelength_nm} nm")
        if window_ns is not None and not crop:
            raise ValueError("A fixed profile window requires crop=True")
        self.window_ns = (
            None if window_ns is None else validate_profile_time_window(window_ns)
        )
        self.crop = crop
        device = f"HED_DIPOLE/SCOPE/PROFILES_{wavelength_nm}"
        super().__init__(
            prefix=f"DiPOLE/{wavelength_nm}nm/CH{channel}/",
            source=f"{device}:ch{channel}.output",
            unit=f"{device}.ch{channel}.timeUnit",
        )

    @View.Vector(name="{prefix}profile")
    def profile(
        self,
        signal: "{source}[data.corrected]",
        time: "{source}[data.timeAxis]",
        tag: "{source}[data.trainId]",
        count: "{source}[data.nr_points]",
        unit: "{unit}",
        tid: "internal#train_id",
    ):
        signal, time = np.asarray(signal), np.asarray(time)
        if (
            int(tag) != tid
            or signal.shape != (int(count),)
            or time.shape != signal.shape
        ):
            return None
        if isinstance(unit, bytes):
            unit = unit.decode()
        if not isinstance(unit, str) or not unit.strip():
            return None
        waveform = xr.DataArray(
            signal,
            dims="time",
            coords={"time": ("time", time, {"units": unit})},
            name="Signal",
            attrs={"recorded_train_id": int(tid), "time_units": unit},
        )
        selected = select_profile_waveform(
            waveform, crop=self.crop, window_ns=self.window_ns
        )
        # Metro transports dimension names but drops coordinate attributes.
        return selected.rename(time=f"Time [{unit}]")

    @View.Scalar(name="{prefix}recordedTrainId")
    def recorded_id(waveform: "{prefix}profile"):
        return waveform.attrs["recorded_train_id"]
