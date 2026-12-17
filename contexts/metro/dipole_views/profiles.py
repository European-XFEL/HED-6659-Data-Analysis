"""DiPOLE scope profiles associated with physical shots in Metro."""

# Metro resolves these annotations as Karabo property paths.
# ruff: noqa: F821

import numpy as np
import xarray as xr
from metropc.context import View, ViewGroup


class ProfileScope(ViewGroup):
    """Display matched scope captures with their native time axis.

    Pass these groups to `streak_views` for association in the ordered reducer.
    The windows describe the recorded ID minus the physical DiPOLE trigger ID.
    """

    def __init__(self, wavelength_nm, *, channel=1, window_ns=None, crop=True):
        if wavelength_nm not in (515, 1030):
            raise ValueError("Profile wavelength must be 515 or 1030 nm")
        if not 1 <= channel <= (4 if wavelength_nm == 515 else 8):
            raise ValueError(f"Unknown profile channel {channel} at {wavelength_nm} nm")
        if window_ns is not None and not crop:
            raise ValueError("A fixed profile window requires crop=True")
        if window_ns is not None:
            bounds = np.asarray(window_ns)
            if bounds.shape != (2,) or bounds.dtype.kind not in "iuf":
                raise ValueError(
                    "A profile time window requires two numeric bounds in ns"
                )
            if not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
                raise ValueError(
                    "A profile time window requires finite bounds with start < stop"
                )
            window_ns = tuple(map(float, bounds))
        self.window_ns = window_ns
        self.crop = crop
        self.scope = f"DiPOLE/{wavelength_nm}nm/CH{channel}"
        if wavelength_nm == 515 and channel == 1:
            # The laser pulse appears in the next 1 Hz capture after the trigger.
            self.offsets = (10, 10)
        elif wavelength_nm == 515:
            self.offsets = (0, 1)
        else:
            self.offsets = (1, 1)
        device = f"HED_DIPOLE/SCOPE/PROFILES_{wavelength_nm}"
        super().__init__(
            prefix=f"{self.scope}/",
            source=f"{device}:ch{channel}.output",
            unit=f"{device}.ch{channel}.timeUnit",
        )

    @View.Compute(name="{prefix}waveform", hidden=True)
    def waveform(
        self,
        signal: "{source}[data.corrected]",
        time: "{source}[data.timeAxis]",
        tag: "{source}[data.trainId]",
        count: "{source}[data.nr_points]",
        unit: "{unit}",
        tid: "internal#train_id",
    ):
        from dipole_analysis.visar.profile_window import select_profile_waveform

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

    @View.Vector_Reduce(name="{prefix}profile")
    def profile(self, result: "VISAR/association"):
        shot = result["profile_shots"].get(self.scope)
        if shot is not None and self.scope in shot.frames:
            match = shot.matches[self.scope]
            return shot.frames[self.scope].payload.assign_attrs(
                trigger_train_id=shot.trigger_id,
                train_id_offset=match.offset,
            )

    @View.Scalar_Reduce(name="{prefix}recordedTrainId")
    def recorded_id(waveform: "{prefix}profile"):
        return waveform.attrs["recorded_train_id"]

    @View.Scalar_Reduce(name="{prefix}matchStatus")
    def match_status(self, result: "VISAR/association"):
        shot = result["profile_shots"].get(self.scope)
        if shot is not None:
            match = shot.matches[self.scope]
            if match.recorded_id is None:
                return f"Trigger {shot.trigger_id} · {match.status}"
            return (
                f"Trigger {shot.trigger_id} · recorded {match.recorded_id} "
                f"({match.offset:+d} trains)"
            )
