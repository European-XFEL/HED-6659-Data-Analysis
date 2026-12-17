"""Accumulate Metro DiPOLE results in the DAMNIT context's run-level cells."""

import numpy as np
import xarray as xr
from damnit.context import Cell

from dipole_analysis.damnit.dipole import profile_cell_from_matches, scalar_cell
from dipole_analysis.visar import DipoleProfile

_PROFILE_SCOPES = {"DiPOLE/515nm/CH1": 515, "DiPOLE/1030nm/CH1": 1030}


class DipoleDamnitData:
    """Build changed DiPOLE cells on the serial publishing worker."""

    def __init__(self):
        self.run_id = None
        self.triggers = {}
        self.profiles = {}

    def update(
        self, run_id, *, trigger_id=None, energy=None, delay=None, profile_shots=None
    ):
        """Return cumulative cells for the trigger or scope observations supplied."""
        if run_id is None or run_id <= 0:
            return {}
        if self.run_id != run_id:
            self.run_id = run_id
            self.triggers.clear()
            self.profiles.clear()

        cells = {}
        if trigger_id is not None:
            previous_energy, previous_delay = self.triggers.get(
                trigger_id, (np.nan, np.nan)
            )
            self.triggers[trigger_id] = (
                previous_energy if energy is None else energy,
                previous_delay if delay is None else delay,
            )
            train_ids = np.asarray(sorted(self.triggers), dtype=np.uint64)
            coords = {"trainId": train_ids}
            cells["dipole_analysis.triggers"] = Cell(
                xr.DataArray(
                    train_ids, dims="trainId", coords=coords, name="trigger_train_id"
                ),
                summary_value=train_ids.size,
            )
            for index, (name, units) in enumerate((("energy", "J"), ("delay", "ns"))):
                readout = xr.DataArray(
                    [self.triggers[tid][index] for tid in train_ids],
                    dims="trainId",
                    coords=coords,
                    attrs={"units": units},
                )
                cells[f"dipole_analysis.{name}"] = scalar_cell(readout)

        for scope, shot in (profile_shots or {}).items():
            wavelength = _PROFILE_SCOPES.get(scope)
            if wavelength is None or shot.run_id != run_id:
                continue
            match = shot.matches[scope]
            frame = shot.frames.get(scope)
            waveform = None
            if frame is not None:
                native = frame.payload
                waveform = native.rename({native.dims[-1]: "time"}).assign_coords(
                    time=(
                        "time",
                        native.coords[native.dims[-1]].values,
                        {"units": native.attrs["time_units"]},
                    )
                )
            profiles = self.profiles.setdefault(wavelength, {})
            profiles[shot.trigger_id] = DipoleProfile(match, waveform)
            cell = profile_cell_from_matches(
                [profiles[tid] for tid in sorted(profiles)], wavelength, 1
            )
            if cell is not None:
                cells[f"dipole_analysis.profile_{wavelength}"] = cell
        return cells
