import json
from collections import Counter
from dataclasses import asdict

import h5py
import numpy as np
import pytest
import xarray as xr

damnit_context = pytest.importorskip("damnit.context")
if not hasattr(damnit_context, "Group"):
    pytest.skip("DAMNIT with Group support is required", allow_module_level=True)

from hed_6659.damnit import dipole as dipole_group
from hed_6659.damnit import visar as visar_group
from hed_6659.visar import VISAR_DEVICES, OffsetWindow
from hed_6659.visar.association import TrainIdMatch
from hed_6659.visar.profiles import DipoleProfile


def _context(code):
    context = damnit_context.ContextFile.from_str(code)
    context.check()
    return context


def _values(results, name):
    return results.cells[name].data


class _CameraRun:
    def __init__(self, number, *camera_names):
        self.number = number
        self.detectors = {VISAR_DEVICES[name]["detector"] for name in camera_names}
        self.instrument_sources = {source for source, _ in self.detectors}

    def __getitem__(self, key):
        assert key in self.detectors
        return object()


class _Camera:
    def __init__(self, run, name, offset):
        size = 3
        reference = 90
        trigger_ids = [100, 120]
        shot_ids = [trigger + offset for trigger in trigger_ids]
        frame_ids = np.array([reference, *shot_ids], dtype=np.uint64)
        matches = [
            TrainIdMatch(trigger, (frame,), "matched", frame, offset)
            for trigger, frame in zip(trigger_ids, shot_ids)
        ]
        matches.insert(1, TrainIdMatch(110, (), "missing"))
        selection = {
            "method": "offset_windows",
            "windows": [],
            "matches": [asdict(match) for match in matches],
            "shot_frames": list(zip(trigger_ids, shot_ids)),
        }
        self.name = name
        self.shot_frames = dict(zip(trigger_ids, shot_ids))
        self.dataset = xr.Dataset(
            data_vars={
                "image": (
                    ("trainId", "dim_0", "dim_1"),
                    np.arange(size * 6).reshape(size, 2, 3) + run.number,
                ),
            },
            coords={
                "trainId": frame_ids,
                "type": ("trainId", ["reference", "shot", "shot"]),
                "time_axis": (
                    ("trainId", "dim_1"),
                    [[0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [2.0, 3.0, 4.0]],
                    {"units": "ns"},
                ),
                "space_axis": (
                    ("trainId", "dim_0"),
                    [[-1.0, 1.0]] * size,
                    {"units": "um"},
                ),
            },
            attrs={"frame_selection": json.dumps(selection)},
        )

    def frame_data(self):
        return self.dataset[["image"]]

    def _per_frame(self, values, units):
        return xr.DataArray(
            values,
            dims="trainId",
            coords=self.dataset.trainId.coords,
            attrs={"units": units},
        )

    def sweep_time(self):
        self.dataset["Sweep time"] = xr.DataArray(20, attrs={"units": "ns"})
        return 20

    def sweep_delay(self):
        return self._per_frame([2.0, 3.0, 4.0], "ns")

    def sensitivity(self):
        return self._per_frame([2.0, 2.0, 2.0], "km/s")

    def shocks(self):
        return xr.DataArray(
            [[np.nan, np.nan], [3.5, 5.0], [np.nan, np.nan]],
            dims=("trainId", "Shock time"),
            coords=self.dataset.trainId.coords,
            attrs={"units": "ns"},
        )


def test_visar_context_separates_instances_and_keeps_native_frame_ids(
    monkeypatch, tmp_path
):
    built = Counter()

    def build_camera(run, name, config_file, *, camera_windows, dipole_windows):
        built[run.number, name] += 1
        offset = 3 if name == "KEPLER1" else -2
        assert config_file == f"{name}.toml"
        assert camera_windows == {name: [OffsetWindow(offset, offset)]}
        return _Camera(run, name, offset)

    monkeypatch.setattr(visar_group, "VISAR", build_camera)
    ctx = _context("""
from hed_6659.damnit import VISARGroup
from hed_6659.visar import OffsetWindow

first = VISARGroup(
    camera="KEPLER1", calibration_file="KEPLER1.toml",
    camera_windows={"KEPLER1": [OffsetWindow(3, 3)]},
)
second = VISARGroup(
    camera="VISAR_1w", calibration_file="VISAR_1w.toml",
    camera_windows={"VISAR_1w": [OffsetWindow(-2, -2)]},
)
""")
    public = (
        "shot",
        "reference",
        "selection",
        "sweep_time",
        "sweep_delay",
        "sensitivity",
        "shocks",
        "breakout_time",
    )
    assert set(ctx.vars_to_dict()) == {
        f"{instance}.{var}" for instance in ("first", "second") for var in public
    }

    results = ctx.execute(_CameraRun(1, "KEPLER1", "VISAR_1w"), 1, 6659, {})
    assert not results.errors
    assert built == {(1, "KEPLER1"): 1, (1, "VISAR_1w"): 1}
    shot = _values(results, "first.shot")
    assert shot.trainId.values.tolist() == [103, 123]
    assert shot.trigger_train_id.values.tolist() == [100, 120]
    assert shot.train_id_offset.values.tolist() == [3, 3]
    assert shot.image.time_axis.attrs["units"] == "ns"
    assert shot.image.space_axis.attrs["units"] == "um"
    assert _values(results, "second.shot").trainId.values.tolist() == [98, 118]
    assert _values(results, "first.reference").trainId.values.tolist() == [90]
    assert _values(results, "first.sweep_time").item() == 20
    np.testing.assert_allclose(_values(results, "first.sweep_delay"), [2.0, 3.0, 4.0])
    assert results.cells["first.sweep_delay"].get_summary() == 3.0
    selection = json.loads(_values(results, "first.selection"))
    assert selection["matches"][1]["trigger_id"] == 110
    assert selection["matches"][1]["status"] == "missing"
    shocks = _values(results, "first.shocks")
    assert shocks.trainId.values.tolist() == [103, 123]
    np.testing.assert_allclose(shocks, [[3.5, 5.0], [np.nan, np.nan]])
    np.testing.assert_allclose(_values(results, "first.breakout_time"), [3.5, np.nan])

    fragment = results.save(tmp_path, 6659, 1)
    with xr.open_dataset(
        fragment, group="first.shot", engine="h5netcdf", decode_timedelta=False
    ) as stored:
        xr.testing.assert_equal(stored, shot)
        assert stored.image.time_axis.dims == ("trainId", "dim_1")
        assert stored.image.space_axis.dims == ("trainId", "dim_0")
    with xr.open_dataarray(
        fragment, group=".preview/first.shot", engine="h5netcdf"
    ) as preview:
        assert preview.dims == ("Space", "Time")
        assert preview.Time.attrs["units"] == "ns"
        assert preview.Space.attrs["units"] == "um"
        np.testing.assert_array_equal(preview.Time, [1.0, 2.0, 3.0])

    filtered = ctx.filter(variables=["first.shot"])
    later = filtered.execute(_CameraRun(2, "KEPLER1"), 2, 6659, {})
    assert not later.errors
    assert built == {(1, "KEPLER1"): 1, (1, "VISAR_1w"): 1, (2, "KEPLER1"): 1}
    assert _values(later, "first.shot").image.values[0, 0, 0] == 8


def test_visar_context_skips_an_absent_camera(monkeypatch, tmp_path):
    def build_camera(*args, **kwargs):
        pytest.fail("A run without the detector should not build its VISAR analysis")

    monkeypatch.setattr(visar_group, "VISAR", build_camera)
    ctx = _context("""
from hed_6659.damnit import VISARGroup

camera = VISARGroup(camera="SOP", calibration_file="unused.toml")
""")
    results = ctx.execute(_CameraRun(1), 1, 6659, {})
    assert set(results.cells) == {"start_time"}
    fragment = results.save(tmp_path, 6659, 1)
    with h5py.File(fragment) as stored:
        assert not any(name.startswith("camera.") for name in stored)


def _profile(trigger, recorded_id, time, signal, time_unit, signal_unit):
    waveform = xr.DataArray(
        signal,
        dims="time",
        coords={"time": xr.Variable("time", time, attrs={"units": time_unit})},
        attrs={"units": signal_unit},
    )
    match = TrainIdMatch(
        trigger, (recorded_id,), "matched", recorded_id, recorded_id - trigger
    )
    return DipoleProfile(match, waveform)


class _LaserRun:
    def __init__(self, *triggers):
        self.triggers = np.array(triggers, dtype=np.uint64)


class _Laser:
    def __init__(self, triggers, profile_calls):
        self.dataset = xr.Dataset(coords={"trainId": triggers})
        self.profile_calls = profile_calls

    def _scalar(self, values, units):
        return xr.DataArray(
            values,
            dims="trainId",
            coords=self.dataset.coords,
            attrs={"units": units, "train_id_association": "association metadata"},
        )

    def energy(self):
        return self._scalar([8.0, np.nan, np.nan, 12.0], "J")

    def delay(self):
        return self._scalar([1.0, np.nan, 3.0, 4.0], "ns")

    def trace(self):
        return xr.DataArray(
            [[1.0, 2.0], [np.nan, np.nan], [np.nan, np.nan], [3.0, 4.0]],
            dims=("trainId", "time"),
            coords=self.dataset.coords,
            attrs={"units": "GW"},
        )

    def profiles(self, wavelength_nm, channel, *, train_id_offset):
        self.profile_calls.append((wavelength_nm, channel, train_id_offset))
        if wavelength_nm == 1030:
            return [
                DipoleProfile(TrainIdMatch(trigger, (), "missing"), None)
                for trigger in self.dataset.trainId.values.tolist()
            ]
        return [
            _profile(100, 101, [0.0, 0.1], [1.0, 2.0], "ns", "V"),
            DipoleProfile(TrainIdMatch(120, (), "missing"), None),
            DipoleProfile(TrainIdMatch(140, (141, 142), "ambiguous"), None),
            _profile(160, 162, [-2.0, 0.0, 5.0], [3.0, 4.0, 7.0], "us", "mV"),
        ]


@pytest.fixture
def laser_context(monkeypatch):
    instances = []
    profile_calls = []

    def build_laser(camera, run, *, dipole_windows):
        assert camera is None
        instances.append(dipole_windows)
        return _Laser(run.triggers, profile_calls)

    monkeypatch.setattr(dipole_group, "DIPOLE", build_laser)
    context = _context("""
from hed_6659.damnit import DiPOLEGroup
from hed_6659.visar import OffsetWindow

laser = DiPOLEGroup(
    dipole_windows={"dipole_energy": [OffsetWindow(-1, -1)]},
    profile_515_channel=2, profile_515_train_id_offset=OffsetWindow(1, 2),
    profile_1030_channel=8, profile_1030_train_id_offset=1,
)
""")
    return context, instances, profile_calls


def test_dipole_context_serializes_unequal_native_profiles(laser_context, tmp_path):
    ctx, instances, profile_calls = laser_context
    assert set(ctx.vars_to_dict()) == {
        "laser.triggers",
        "laser.energy",
        "laser.delay",
        "laser.power",
        "laser.profile_515",
        "laser.profile_1030",
    }
    results = ctx.execute(_LaserRun(100, 120, 140, 160), 12, 6659, {})
    assert not results.errors
    assert instances == [{"dipole_energy": [OffsetWindow(-1, -1)]}]
    assert Counter(profile_calls) == {(515, 2, OffsetWindow(1, 2)): 1, (1030, 8, 1): 1}

    energy = _values(results, "laser.energy")
    assert energy.trainId.values.tolist() == [100, 120, 140, 160]
    assert energy.attrs["units"] == "J"
    assert energy.attrs["train_id_association"] == "association metadata"
    np.testing.assert_allclose(energy, [8.0, np.nan, np.nan, 12.0])
    assert _values(results, "laser.triggers").values.tolist() == [100, 120, 140, 160]
    np.testing.assert_allclose(_values(results, "laser.delay"), [1.0, np.nan, 3.0, 4.0])
    assert _values(results, "laser.power").trainId.values.tolist() == [
        100,
        120,
        140,
        160,
    ]
    assert _values(results, "laser.power").attrs["units"] == "GW"

    fragment = results.save(tmp_path, 6659, 12)
    with xr.open_dataset(
        fragment, group="laser.profile_515", engine="h5netcdf"
    ) as profile:
        assert profile.trainId.values.tolist() == [100, 120, 140, 160]
        assert profile.status.values.tolist() == [
            "matched",
            "missing",
            "ambiguous",
            "matched",
        ]
        assert profile.matched_trigger_id.values.tolist() == [100, 160]
        assert profile.recorded_train_id.values.tolist() == [101, 162]
        assert profile.train_id_offset.values.tolist() == [1, 2]
        assert profile.time_units.values[[0, 3]].tolist() == ["ns", "us"]
        assert profile.signal_units.values[[0, 3]].tolist() == ["V", "mV"]
        assert profile.sample_start.values[[0, 3]].tolist() == [0, 2]
        assert profile.sample_count.values.tolist() == [2, 0, 0, 3]
        assert profile.candidate_count.values.tolist() == [1, 0, 2, 1]
        assert profile.candidate_train_id.values.tolist() == [101, 141, 142, 162]
        np.testing.assert_array_equal(profile.time, [0.0, 0.1, -2.0, 0.0, 5.0])
        np.testing.assert_array_equal(profile.signal, [1.0, 2.0, 3.0, 4.0, 7.0])
    with xr.open_dataset(
        fragment, group="laser.profile_1030", engine="h5netcdf"
    ) as missing:
        assert missing.status.values.tolist() == ["missing"] * 4
        assert missing.sizes["sample"] == missing.sizes["candidate"] == 0
        assert missing.sizes["matched_trigger_id"] == 0
    with xr.open_dataarray(
        fragment, group=".preview/laser.profile_515", engine="h5netcdf"
    ) as preview:
        assert preview.time.attrs["units"] == "ns"
        assert preview.attrs["units"] == "V"
        np.testing.assert_array_equal(preview.time, [0.0, 0.1])


def test_dipole_context_without_triggers_writes_no_laser_data(laser_context, tmp_path):
    ctx, instances, profile_calls = laser_context
    results = ctx.execute(_LaserRun(), 13, 6659, {})
    assert len(instances) == 1
    assert not profile_calls
    fragment = results.save(tmp_path, 6659, 13)
    with h5py.File(fragment) as stored:
        assert not any(name.startswith("laser.") for name in stored)
