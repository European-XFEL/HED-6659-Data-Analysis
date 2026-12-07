import json

import numpy as np
import pytest
import xarray as xr
from extra_data.exceptions import PropertyNameError, SourceNameError

from hed_6659.visar import DIPOLE, VISAR, OffsetWindow, visar

TRIGGER_SOURCE = "HED_PLAYGROUND/MDL/MASTER_TIMER_DIPOLE"
TRIGGER_KEY = (TRIGGER_SOURCE, "sequenceStart")
ENERGY_KEY = ("APP_DIPOLE/MDL/DIPOLE_DIAGNOSTIC", "energy2W")
DELAY_KEY = ("APP_DIPOLE/MDL/DIPOLE_TIMING", "actualPosition")


class RecordedKey:
    def __init__(self, train_ids, values, units=None):
        self.data = xr.DataArray(
            np.asarray(values),
            dims="trainId",
            coords={"trainId": np.asarray(train_ids, np.uint64)},
        )
        self.units = units

    def train_id_coordinates(self):
        return self.data.trainId.values

    def xarray(self):
        return self.data.copy()

    def ndarray(self):
        return self.data.values

    def __getitem__(self, trains):
        data = self.data.isel(trainId=self.data.trainId.isin(trains.value))
        return RecordedKey(data.trainId.values, data.values, self.units)


class RecordedRun:
    def __init__(self, keys, camera_controls=()):
        self.keys = keys
        self.camera_controls = camera_controls
        self.control_sources = {TRIGGER_SOURCE, ENERGY_KEY[0], DELAY_KEY[0]}
        self.train_ids = sorted(
            {tid for key in keys.values() for tid in key.train_id_coordinates()}
        )

    def __getitem__(self, key):
        if key in self.keys:
            return self.keys[key]
        if key in self.camera_controls:
            return {}
        if isinstance(key, tuple) and key[0] in self.control_sources:
            raise PropertyNameError(key[1], key[0])
        raise SourceNameError(key[0] if isinstance(key, tuple) else key)

    def select_trains(self, trains):
        return RecordedRun(
            {key: data[trains] for key, data in self.keys.items()}, self.camera_controls
        )

    def run_metadata(self):
        return {"proposalNumber": 6659, "runNumber": 383}


@pytest.fixture
def recorded_run(monkeypatch):
    monkeypatch.setattr(visar, "ppu_trigger", lambda run: [])

    def make(triggers, *, energy=None, delay=None, cameras=None):
        keys = {TRIGGER_KEY: RecordedKey(triggers, triggers)}
        if energy is not None:
            keys[ENERGY_KEY] = RecordedKey(*zip(*energy), units="J")
        if delay is not None:
            keys[DELAY_KEY] = RecordedKey(*zip(*delay), units="ns")
        controls = set()
        for name, frames in (cameras or {}).items():
            device = visar.VISAR_DEVICES[name]
            keys[device["detector"]] = RecordedKey(frames, frames)
            controls.update(device[key] for key in ("arm", "trigger", "ctrl"))
        return RecordedRun(keys, controls)

    return make


@pytest.mark.parametrize(
    ("energy_offset", "delay_offset"),
    [(0, 0), (1, -1)],
)
def test_camera_scalars_follow_the_trigger_with_independent_offsets(
    recorded_run, energy_offset, delay_offset
):
    run = recorded_run(
        [100, 120],
        energy=[(80, 800), (98, 980), (100 + energy_offset, 25), (103, 1030)],
        delay=[
            (80, 8),
            (90, 9),
            (98, 98),
            (100 + delay_offset, 4),
            (103, 103),
            (120 + delay_offset, 6),
            (123, 123),
        ],
        cameras={"KEPLER1": [80, 103, 123], "VISAR_1w": [90, 98]},
    )
    camera_windows = {
        "KEPLER1": [OffsetWindow(3, 3)],
        "VISAR_1w": [OffsetWindow(-2, -2)],
    }
    options = {}
    if energy_offset or delay_offset:
        options["dipole_windows"] = {
            "dipole_energy": [OffsetWindow(energy_offset, energy_offset)],
            "dipole_delay": [OffsetWindow(delay_offset, delay_offset)],
        }

    for name, frames, energy, delay in [
        ("KEPLER1", [80, 103, 123], [np.nan, 25, np.nan], [8, 4, 6]),
        ("VISAR_1w", [90, 98], [np.nan, 25], [9, 4]),
    ]:
        dipole = VISAR(run, name, camera_windows=camera_windows, **options).dipole
        for scalar, units, expected in [
            (dipole.energy(), "J", energy),
            (dipole.delay(), "ns", delay),
        ]:
            assert scalar.trainId.values.tolist() == frames
            assert scalar.attrs["units"] == units
            np.testing.assert_allclose(scalar.values, expected)

        assert association_matches(dipole.delay())[1] == {
            "trigger_id": 120,
            "candidate_ids": [120 + delay_offset],
            "status": "matched",
            "recorded_id": 120 + delay_offset,
            "offset": delay_offset,
        }


def association_matches(scalar):
    return json.loads(scalar.attrs["train_id_association"])["matches"]


def test_unresolved_scalars_include_triggers_with_no_camera_frame(recorded_run):
    run = recorded_run(
        [100, 102, 120, 140],
        energy=[(103, 25), (121, 30)],
        delay=[(101, 3), (103, 4), (141, 5), (141, 6)],
        cameras={"KEPLER1": [110, 130, 150]},
    )
    dipole_windows = {
        "dipole_energy": [OffsetWindow(1, 3)],
        "dipole_delay": [OffsetWindow(1, 1)],
    }
    camera = VISAR(
        run,
        camera_windows={"KEPLER1": [OffsetWindow(10, 10)]},
        dipole_windows=dipole_windows,
    )
    standalone = DIPOLE(None, run, dipole_windows=dipole_windows)

    assert camera.shot_frames == {100: 110, 120: 130, 140: 150}
    for scalar, camera_values, standalone_values, statuses, candidates in [
        (
            "energy",
            [np.nan, 30, np.nan],
            [np.nan, np.nan, 30, np.nan],
            ["ambiguous", "ambiguous", "matched", "missing"],
            [[103], [103], [121], []],
        ),
        (
            "delay",
            [3, np.nan, np.nan],
            [3, 4, np.nan, np.nan],
            ["matched", "matched", "missing", "ambiguous"],
            [[101], [103], [], [141, 141]],
        ),
    ]:
        standalone_data = getattr(standalone, scalar)()
        camera_data = getattr(camera.dipole, scalar)()
        assert standalone_data.trainId.values.tolist() == [100, 102, 120, 140]
        np.testing.assert_allclose(camera_data.values, camera_values)
        np.testing.assert_allclose(standalone_data.values, standalone_values)
        matches = association_matches(standalone_data)
        assert association_matches(camera_data) == matches
        assert [match["trigger_id"] for match in matches] == [100, 102, 120, 140]
        assert [match["status"] for match in matches] == statuses
        assert [match["candidate_ids"] for match in matches] == candidates


def test_scalar_diagnostics_round_trip_to_hdf5(recorded_run, monkeypatch, tmp_path):
    run = recorded_run([100], energy=[(101, 22)], delay=[(100, 4)])
    monkeypatch.setattr(visar, "open_run", lambda *args: run)
    dipole = DIPOLE(None, run, dipole_windows={"dipole_energy": [OffsetWindow(1, 1)]})
    path = tmp_path / "run.h5"

    dipole.to_h5(path, "DiPOLE")

    with xr.open_dataset(path, group="DiPOLE", engine="h5netcdf") as saved:
        assert saved.Energy.item() == 22
        assert saved.Delay.item() == 4
        assert saved.Energy.attrs["units"] == "J"
        assert saved.Delay.attrs["units"] == "ns"
        assert association_matches(saved.Energy)[0]["recorded_id"] == 101
        assert association_matches(saved.Delay)[0]["recorded_id"] == 100


def test_shutter_selected_shots_read_scalars_at_the_recorded_frame(
    recorded_run, monkeypatch
):
    run = recorded_run(
        [],
        energy=[(80, 10), (100, 25), (101, 200)],
        delay=[(80, 8), (100, 4), (101, 90)],
        cameras={"KEPLER1": [80, 100]},
    )
    run.control_sources.remove(TRIGGER_SOURCE)
    monkeypatch.setattr(run, "run_metadata", lambda: {"proposalNumber": 9316})
    monkeypatch.setattr(visar, "dipole_ppu_open", lambda run: xr.DataArray([100]))

    camera = VISAR(
        run,
        dipole_windows={
            "dipole_energy": [OffsetWindow(1, 1)],
            "dipole_delay": [OffsetWindow(1, 1)],
        },
    )

    assert camera.shot_frames == {100: 100}
    np.testing.assert_allclose(camera.dipole.energy(), [np.nan, 25])
    np.testing.assert_allclose(camera.dipole.delay(), [8, 4])
    diagnostics = json.loads(camera.dipole.energy().attrs["train_id_association"])
    assert diagnostics["shot_method"] == "shutter"
    assert diagnostics["matches"] == []
