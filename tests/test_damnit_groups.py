import json
import logging
from collections import Counter
from dataclasses import asdict
from io import BytesIO

import h5py
import numpy as np
import pytest
import xarray as xr
from PIL import Image

damnit_context = pytest.importorskip("damnit.context")
if not hasattr(damnit_context, "Group"):
    pytest.skip("DAMNIT with Group support is required", allow_module_level=True)
xmarks = pytest.importorskip("xmarks")

from dipole_groups import dipole as dipole_group
from dipole_groups import visar as visar_group

from dipole_analysis.visar import VISAR_DEVICES, OffsetWindow
from dipole_analysis.visar.association import TrainIdMatch
from dipole_analysis.visar.profiles import DipoleProfile

PROFILE_TIME_NS = np.arange(-500.0, 501.0)
PROFILE_SIGNAL_V = np.where((PROFILE_TIME_NS >= 0) & (PROFILE_TIME_NS <= 10), 8.0, 1.0)


def _context(code):
    context = damnit_context.ContextFile.from_str(code)
    context.check()
    return context


def _values(results, name):
    return results.cells[name].data


def _marks(image):
    observed = xmarks.get_annotations(image, validate_coords=True)
    return {mark["id"]: mark for mark in observed["annotations"]}


class _CameraRun:
    def __init__(self, number, *camera_names):
        self.number = number
        self.detectors = {VISAR_DEVICES[name]["detector"] for name in camera_names}
        self.instrument_sources = {source for source, _ in self.detectors}

    def __getitem__(self, key):
        assert key in self.detectors
        return object()


class _Camera:
    def __init__(self, run, name, offset, *, single=False, shutter_only=False):
        reference = 90
        trigger_ids = [100] if single else [100, 120]
        shot_ids = [trigger + offset for trigger in trigger_ids]
        frame_ids = np.array([reference, *shot_ids], dtype=np.uint64)
        size = frame_ids.size
        matches = [
            TrainIdMatch(trigger, (frame,), "matched", frame, offset)
            for trigger, frame in zip(trigger_ids, shot_ids)
        ]
        matches.insert(1, TrainIdMatch(110, (), "missing"))
        selection = {
            "method": "shutter" if shutter_only else "offset_windows",
            "windows": [],
            "matches": [] if shutter_only else [asdict(match) for match in matches],
            "shot_frames": list(
                zip(shot_ids if shutter_only else trigger_ids, shot_ids)
            ),
        }
        self.name = name
        self.shot_frames = dict(selection["shot_frames"])
        self.dipole = self
        self.dataset = xr.Dataset(
            data_vars={
                "image": (
                    ("trainId", "dim_0", "dim_1"),
                    np.arange(size * 6).reshape(size, 2, 3) + run.number,
                ),
            },
            coords={
                "trainId": frame_ids,
                "type": ("trainId", ["reference"] + ["shot"] * len(shot_ids)),
                "time_axis": (
                    ("trainId", "dim_1"),
                    [[0.0, 1.0, 2.0], [1.0, 3.0, 5.0], [2.0, 3.0, 4.0]][:size],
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
            values[: self.dataset.sizes["trainId"]],
            dims="trainId",
            coords=self.dataset.trainId.coords,
            attrs={"units": units},
        )

    def sweep_time(self):
        self.dataset["Sweep time"] = xr.DataArray(20, attrs={"units": "ns"})
        return 20

    def sweep_delay(self):
        return self._per_frame([2.0, 3.0, 4.0], "ns")

    def fel_delay(self):
        return self._per_frame([0.0, 4.0, 3.0], "ns")

    def energy(self):
        return self._per_frame([np.nan, 33.25, np.nan], "J")

    def delay(self):
        return self._per_frame([0.0, -8.25, np.nan], "ns")

    def sensitivity(self):
        return self._per_frame([2.0, 2.0, 2.0], "km/s")

    def shocks(self):
        return xr.DataArray(
            [[np.nan, np.nan], [3.5, 5.0], [np.nan, np.nan]][
                : self.dataset.sizes["trainId"]
            ],
            dims=("trainId", "Shock time"),
            coords=self.dataset.trainId.coords,
            attrs={"units": "ns"},
        )


def test_visar_context_separates_instances_and_keeps_native_frame_ids(
    monkeypatch, tmp_path, caplog
):
    built = Counter()

    def build_camera(run, name, config_file, *, camera_windows, dipole_windows):
        built[run.number, name] += 1
        offset = 3 if name == "KEPLER1" else -2
        assert config_file == f"{name}.toml"
        assert camera_windows == {name: [OffsetWindow(offset, offset)]}
        return _Camera(run, name, offset)

    monkeypatch.setattr(visar_group, "build_visar", build_camera)
    ctx = _context("""
from dipole_groups import VISAR
from dipole_analysis.visar import OffsetWindow

first = VISAR(
    title="KEPLER 1", camera="KEPLER1", calibration_file="KEPLER1.toml",
    camera_windows={"KEPLER1": [OffsetWindow(3, 3)]},
)
second = VISAR(
    camera="VISAR_1w", calibration_file="VISAR_1w.toml",
    camera_windows={"VISAR_1w": [OffsetWindow(-2, -2)]},
)
""")
    public = (
        "shot",
        "reference",
        "sweep_time",
        "sweep_delay",
        "sensitivity",
        "shocks",
    )
    columns = ctx.vars_to_dict()
    assert set(columns) == {
        f"{instance}.{var}" for instance in ("first", "second") for var in public
    }
    assert columns["first.sweep_time"]["title"] == "KEPLER 1/Sweep/time"
    assert columns["first.sweep_delay"]["title"] == "KEPLER 1/Sweep/delay"

    with caplog.at_level(logging.INFO, logger=visar_group.__name__):
        results = ctx.execute(_CameraRun(1, "KEPLER1", "VISAR_1w"), 1, 6659, {})
    assert not results.errors
    assert built == {(1, "KEPLER1"): 1, (1, "VISAR_1w"): 1}
    shot = _values(results, "first.shot")
    assert set(shot.data_vars) == {"shot_103", "shot_123"}
    first = shot.shot_103
    assert first.attrs["recorded_train_id"] == 103
    assert first.attrs["trigger_train_id"] == 100
    assert first.attrs["train_id_offset"] == 3
    assert first.Time_103.attrs["units"] == "ns"
    assert first.Space_103.attrs["units"] == "um"
    np.testing.assert_array_equal(first.Time_103, [1.0, 3.0, 5.0])
    np.testing.assert_array_equal(shot.shot_123.Time_123, [2.0, 3.0, 4.0])
    second = _values(results, "second.shot")
    assert set(second.data_vars) == {"shot_98", "shot_118"}
    assert second.shot_98.attrs["train_id_offset"] == -2
    marks = _marks(first)
    assert (marks["fel"]["coord"], marks["fel"]["value"]) == ("Time_103", 4.0)
    assert (marks["breakout"]["coord"], marks["breakout"]["value"]) == ("Time_103", 3.5)
    assert marks["fel"].get("label_style", {}).get("offset", [4, -4]) == [4, -4]
    assert marks["breakout"]["label_style"]["offset"] == [4, -22]
    assert marks["breakout_delta"]["label"] == "Δt (FEL − breakout) +0.500 ns"
    assert marks["dipole_energy"]["label"] == "DiPOLE energy 33.25 J"
    assert marks["dipole_delay"]["label"] == "DiPOLE delay -8.25 ns"
    assert marks["sweep_delay"]["label"] == "Sweep delay 3 ns"
    other_marks = _marks(shot.shot_123)
    assert set(other_marks) == {"fel", "sweep_delay"}
    assert (other_marks["fel"]["coord"], other_marks["fel"]["value"]) == (
        "Time_123",
        3.0,
    )
    assert _values(results, "first.reference").trainId.values.tolist() == [90]
    assert _values(results, "first.sweep_time").item() == 20
    np.testing.assert_allclose(_values(results, "first.sweep_delay"), [2.0, 3.0, 4.0])
    assert results.cells["first.sweep_delay"].get_summary() == 3.0
    for camera, data in [("KEPLER1", shot), ("VISAR_1w", second)]:
        message = f"{camera} frame selection: {data.attrs['frame_selection']}"
        assert caplog.messages.count(message) == 1
    selection = json.loads(shot.attrs["frame_selection"])
    assert selection["matches"][1]["trigger_id"] == 110
    assert selection["matches"][1]["status"] == "missing"
    shocks = _values(results, "first.shocks")
    assert shocks.trainId.values.tolist() == [103, 123]
    np.testing.assert_allclose(shocks, [[3.5, 5.0], [np.nan, np.nan]])
    assert results.cells["first.shocks"].get_summary() == 3.5

    fragment = results.save(tmp_path, 6659, 1)
    with xr.open_dataarray(
        fragment, group="first.shocks", engine="h5netcdf", decode_timedelta=False
    ) as stored:
        xr.testing.assert_identical(stored, shocks)
    with xr.open_dataset(
        fragment, group="first.shot", engine="h5netcdf", decode_timedelta=False
    ) as stored:
        assert stored.attrs["frame_selection"] == shot.attrs["frame_selection"]
        xr.testing.assert_identical(stored.shot_103, first)
        xr.testing.assert_identical(stored.shot_123, shot.shot_123)
        assert _marks(stored.shot_103) == marks
        assert _marks(stored.shot_123) == other_marks
    with h5py.File(fragment) as stored:
        assert ".preview/first.shot" not in stored
        png = stored[".reduced/first.shot"][()].tobytes()
        with Image.open(BytesIO(png)) as thumbnail:
            rgb = np.asarray(thumbnail.convert("RGB"))
        _, columns = np.nonzero(np.all(rgb == (231, 106, 255), axis=-1))
        assert columns.mean() == pytest.approx(rgb.shape[1] * 2 / 3, abs=1)
        assert stored[".reduced/first.shocks"][()] == 3.5
        assert "first.breakout_time" not in stored
    with xr.open_dataarray(
        fragment, group=".preview/first.reference", engine="h5netcdf"
    ) as reference:
        assert reference.dims == ("Space", "Time")
        np.testing.assert_array_equal(reference.Time, [0.0, 1.0, 2.0])

    filtered = ctx.filter(variables=["first.shot"])
    later = filtered.execute(_CameraRun(2, "KEPLER1"), 2, 6659, {})
    assert not later.errors
    assert built == {(1, "KEPLER1"): 1, (1, "VISAR_1w"): 1, (2, "KEPLER1"): 1}
    assert _values(later, "first.shot").shot_103.values[0, 0] == 8


@pytest.mark.parametrize("camera, shutter_only", [("KEPLER1", False), ("SOP", True)])
def test_visar_context_saves_single_shot_as_dataarray(
    camera, shutter_only, monkeypatch, tmp_path
):
    def build_camera(run, name, config_file, *, camera_windows, dipole_windows):
        image_camera = _Camera(run, name, 3, single=True, shutter_only=shutter_only)
        if shutter_only:
            image_camera.dataset.time_axis.values[1, :] = np.nan
            image_camera.shocks = lambda: pytest.fail("SOP has no shock detection")
        return image_camera

    monkeypatch.setattr(visar_group, "build_visar", build_camera)
    ctx = _context(f"""
from dipole_groups import VISAR

camera = VISAR(camera={camera!r}, calibration_file="unused.toml")
""")
    results = ctx.execute(_CameraRun(1, camera), 1, 6659, {})
    assert not results.errors
    shot = _values(results, "camera.shot")
    assert isinstance(shot, xr.DataArray)
    assert shot.trainId.item() == 103
    np.testing.assert_array_equal(shot.values, [[7, 8, 9], [10, 11, 12]])
    marks = _marks(shot)
    if shutter_only:
        assert shot.dims == ("Space", "camera_column")
        assert shot.camera_column.attrs["units"] == "pixel"
        assert "trigger_train_id" not in shot.coords
        assert "train_id_offset" not in shot.coords
        assert set(marks) == {"dipole_energy", "dipole_delay", "sweep_delay"}
    else:
        assert shot.dims == ("Space", "Time")
        assert shot.trigger_train_id.item() == 100
        assert shot.train_id_offset.item() == 3
        assert (marks["fel"]["coord"], marks["fel"]["value"]) == ("Time", 4.0)
        assert (marks["breakout"]["coord"], marks["breakout"]["value"]) == (
            "Time",
            3.5,
        )

    fragment = results.save(tmp_path, 6659, 1)
    with xr.open_dataarray(
        fragment, group="camera.shot", engine="h5netcdf", decode_timedelta=False
    ) as stored:
        xr.testing.assert_identical(stored, shot)
        assert _marks(stored) == marks
    with h5py.File(fragment) as stored:
        assert ".preview/camera.shot" not in stored


@pytest.mark.parametrize("blank", [False, True])
def test_kepler_context_saves_shared_roi_and_original_axes(monkeypatch, tmp_path, blank):
    run = _CameraRun(1, "KEPLER2")
    camera = _Camera(run, "KEPLER2", 3)
    camera.dataset = camera.dataset.pad({"dim_0": (1, 2), "dim_1": (2, 1)})
    images = camera.dataset.image.fillna(0).astype(np.int16)
    images.values[0, 3, 4] = 4  # Extend the ROI in the reference.
    images.values[2, 1, 1] = -2  # Extend it in the second shot.
    camera.dataset["image"] = xr.zeros_like(images) if blank else images
    camera.dataset = camera.dataset.assign_coords(
        time_axis=(
            ("trainId", "dim_1"),
            [np.arange(6), np.arange(6) + 1, np.full(6, np.nan)],
            {"units": "ns"},
        ),
        space_axis=(
            ("trainId", "dim_0"),
            [np.arange(5) * 2] * 3,
            {"units": "um"},
        ),
    )
    original = camera.dataset.image.copy(deep=True)
    monkeypatch.setattr(visar_group, "build_visar", lambda *args, **kwargs: camera)
    ctx = _context("""
from dipole_groups import VISAR

camera = VISAR(camera="KEPLER2", calibration_file="unused.toml")
""")
    results = ctx.execute(run, 1, 6659, {})
    assert not results.errors
    rows, columns = (slice(0, 5), slice(0, 6)) if blank else (slice(1, 4), slice(1, 5))
    roi = {
        "roi_row_start": rows.start,
        "roi_row_stop": rows.stop,
        "roi_column_start": columns.start,
        "roi_column_stop": columns.stop,
    }

    fragment = results.save(tmp_path, 6659, 1)
    with (
        xr.open_dataset(fragment, group="camera.shot", engine="h5netcdf") as shots,
        xr.open_dataset(fragment, group="camera.reference", engine="h5netcdf") as refs,
        xr.open_dataarray(
            fragment, group=".preview/camera.reference", engine="h5netcdf"
        ) as preview,
    ):
        for array in (shots.shot_103, shots.shot_123, refs.image, preview):
            assert {key: array.attrs[key] for key in roi} == roi
        np.testing.assert_array_equal(shots.shot_103, original.values[1, rows, columns])
        np.testing.assert_array_equal(shots.shot_123, original.values[2, rows, columns])
        np.testing.assert_array_equal(
            shots.shot_103.Time_103, camera.dataset.time_axis.values[1, columns]
        )
        np.testing.assert_array_equal(
            shots.shot_103.Space_103, camera.dataset.space_axis.values[1, rows]
        )
        np.testing.assert_array_equal(
            shots.shot_123.camera_column_123, np.arange(6)[columns]
        )
        np.testing.assert_array_equal(refs.image[0], original.values[0, rows, columns])
        np.testing.assert_array_equal(preview, refs.image[0])
    xr.testing.assert_identical(camera.dataset.image, original)


def test_visar_context_skips_an_absent_camera(monkeypatch, tmp_path):
    def build_camera(*args, **kwargs):
        pytest.fail("A run without the detector should not build its VISAR analysis")

    monkeypatch.setattr(visar_group, "build_visar", build_camera)
    ctx = _context("""
from dipole_groups import VISAR

camera = VISAR(camera="SOP", calibration_file="unused.toml")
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
            _profile(100, 101, PROFILE_TIME_NS, PROFILE_SIGNAL_V, "ns", "V"),
            DipoleProfile(TrainIdMatch(120, (), "missing"), None),
            DipoleProfile(TrainIdMatch(140, (141, 142), "ambiguous"), None),
            _profile(160, 162, [-2.0, 0.0, 5.0], [3.0, 4.0, 7.0], "us", "mV"),
        ]


@pytest.fixture
def laser_context(monkeypatch, request):
    instances = []
    profile_calls = []

    def build_laser(camera, run, *, dipole_windows):
        assert camera is None
        instances.append(dipole_windows)
        return _Laser(run.triggers, profile_calls)

    monkeypatch.setattr(dipole_group, "DIPOLE", build_laser)
    mode, settings = getattr(request, "param", ("automatic", ""))
    context = _context(f"""
from dipole_groups import DiPOLE
from dipole_analysis.visar import OffsetWindow

laser = DiPOLE(
    dipole_windows={{"dipole_energy": [OffsetWindow(-1, -1)]}},
    profile_515_channel=2, profile_515_train_id_offset=OffsetWindow(1, 2),
    profile_1030_channel=8, profile_1030_train_id_offset=1,
    {settings}
)
""")
    return context, instances, profile_calls, mode


@pytest.mark.parametrize(
    "laser_context",
    [
        ("automatic", ""),
        ("full", "crop_profiles=False,"),
        ("fixed", "profile_515_window_ns=(-2, 20),"),
    ],
    ids=["automatic", "full", "fixed"],
    indirect=True,
)
def test_dipole_context_serializes_unequal_native_profiles(laser_context, tmp_path):
    ctx, instances, profile_calls, mode = laser_context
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

    assert _values(results, "laser.profile_1030") is None
    fragment = results.save(tmp_path, 6659, 12)
    with h5py.File(fragment) as stored:
        assert "laser.profile_1030" not in stored
        assert ".reduced/laser.profile_1030" not in stored
        for name in ("laser.power", "laser.profile_515"):
            png = stored[f".reduced/{name}"][()].tobytes()
            with Image.open(BytesIO(png)) as image:
                pixels = np.asarray(image.convert("RGB"))
            # Each trace occupies its own row, including a one-sample crop.
            ink = np.any(pixels != pixels[0, 0], axis=2)
            top, bottom = np.array_split(ink, 2)
            assert top.any() and bottom.any()
            assert not ink[len(ink) // 2].any()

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
        start = profile.source_sample_start.values[0]
        count = profile.sample_count.values[0]
        if mode == "automatic":
            assert 0 < start < 500 and 511 < start + count < PROFILE_TIME_NS.size
        elif mode == "full":
            assert (start, count) == (0, PROFILE_TIME_NS.size)
        else:
            assert (start, count) == (498, 23)
        second_start, second_count = (1, 1) if mode == "fixed" else (0, 3)
        assert profile.source_sample_start.values.tolist() == [
            start,
            0,
            0,
            second_start,
        ]
        assert profile.source_sample_count.values.tolist() == [
            PROFILE_TIME_NS.size,
            0,
            0,
            3,
        ]
        assert profile.sample_start.values[[0, 3]].tolist() == [0, count]
        assert profile.sample_count.values.tolist() == [count, 0, 0, second_count]
        assert profile.candidate_count.values.tolist() == [1, 0, 2, 1]
        assert profile.candidate_train_id.values.tolist() == [101, 141, 142, 162]
        retained = slice(start, start + count)
        second = slice(second_start, second_start + second_count)
        np.testing.assert_array_equal(
            profile.time, np.r_[PROFILE_TIME_NS[retained], [-2.0, 0.0, 5.0][second]]
        )
        np.testing.assert_array_equal(
            profile.signal, np.r_[PROFILE_SIGNAL_V[retained], [3.0, 4.0, 7.0][second]]
        )
    with xr.open_dataarray(
        fragment, group=".preview/laser.profile_515", engine="h5netcdf"
    ) as preview:
        assert preview.time.attrs["units"] == "ns"
        assert preview.attrs["units"] == "V"
        np.testing.assert_array_equal(preview.time, PROFILE_TIME_NS[retained])
        np.testing.assert_array_equal(preview, PROFILE_SIGNAL_V[retained])


def test_dipole_single_trace_sparklines(laser_context, monkeypatch, tmp_path):
    ctx, *_ = laser_context
    time = [-2.0, 0.0, 5.0]
    signal = [3.0, 4.0, 7.0]
    power = xr.DataArray(
        [[np.nan] * 3, signal, [np.nan] * 3, [np.nan] * 3],
        coords={"trainId": [100, 120, 140, 160], "time [ns]": time},
    )
    monkeypatch.setattr(_Laser, "trace", lambda self: power)

    def profiles(self, *args, **kwargs):
        return [
            DipoleProfile(TrainIdMatch(100, (), "missing"), None),
            _profile(120, 121, time, signal, "ns", "V"),
            DipoleProfile(TrainIdMatch(140, (), "missing"), None),
            DipoleProfile(TrainIdMatch(160, (), "missing"), None),
        ]

    monkeypatch.setattr(_Laser, "profiles", profiles)
    results = ctx.execute(_LaserRun(100, 120, 140, 160), 12, 6659, {})
    assert not results.errors
    with h5py.File(results.save(tmp_path, 6659, 12)) as stored:
        for name in ("power", "profile_515", "profile_1030"):
            summary = stored[f".reduced/laser.{name}"]
            assert summary.attrs["summary_type"] == "trendline"
            np.testing.assert_array_equal(summary, [time, signal])


@pytest.mark.parametrize("samples", [0, 3])
def test_dipole_skips_uncalibrated_power(laser_context, monkeypatch, samples):
    ctx, *_ = laser_context
    power = xr.DataArray(np.full((4, samples), np.nan), dims=("trainId", "time"))
    monkeypatch.setattr(_Laser, "trace", lambda self: power)
    results = ctx.execute(_LaserRun(100, 120, 140, 160), 12, 6659, {})
    assert not results.errors
    assert _values(results, "laser.power") is None
    assert results.cells["laser.power"].get_summary() is None
    assert "laser.triggers" in results.cells


def test_dipole_context_without_triggers_writes_no_laser_data(laser_context, tmp_path):
    ctx, instances, profile_calls, _ = laser_context
    results = ctx.execute(_LaserRun(), 13, 6659, {})
    assert len(instances) == 1
    assert not profile_calls
    fragment = results.save(tmp_path, 6659, 13)
    with h5py.File(fragment) as stored:
        assert not any(name.startswith("laser.") for name in stored)


def test_dipole_context_rejects_fixed_windows_with_full_profiles():
    with pytest.raises(ValueError, match="Fixed profile windows require crop_profiles"):
        _context("""
from dipole_groups import DiPOLE

laser = DiPOLE(crop_profiles=False, profile_515_window_ns=(0, 20))
""")


def test_online_camera_cells_use_recorded_ids_and_trigger_offsets():
    from dipole_analysis.damnit.online import camera_cells

    camera = _Camera(_CameraRun(1), "VISAR_1w", 1, single=True)
    cells = camera_cells(camera)
    assert set(cells) == {
        "visar_1w.shot",
        "visar_1w.reference",
        "visar_1w.sweep_time",
        "visar_1w.sweep_delay",
        "visar_1w.sensitivity",
        "visar_1w.shocks",
    }
    shot = cells["visar_1w.shot"].data
    assert shot.trainId.item() == 101
    assert shot.trigger_train_id.item() == 100
    assert shot.train_id_offset.item() == 1
    assert {"fel", "breakout"} <= _marks(shot).keys()
    assert cells["visar_1w.reference"].data.trainId.item() == 90
    assert cells["visar_1w.shocks"].get_summary() == 3.5


def test_online_dipole_cells_do_not_require_camera_or_scope_data(monkeypatch):
    from dipole_analysis import visar
    from dipole_analysis.damnit.online import dipole_cells

    def laser(camera, run):
        assert camera is None
        return _Laser(run.triggers, [])

    monkeypatch.setattr(visar, "DIPOLE", laser)
    assert dipole_cells(_LaserRun()) == {}
    cells = dipole_cells(_LaserRun(100, 120, 140, 160))
    assert set(cells) == {
        "dipole_analysis.triggers",
        "dipole_analysis.energy",
        "dipole_analysis.delay",
    }
    assert cells["dipole_analysis.triggers"].get_summary() == 4
    assert cells["dipole_analysis.energy"].get_summary() == 10.0
    assert cells["dipole_analysis.delay"].get_summary() == pytest.approx(8 / 3)


def test_online_submission_protects_merged_results(tmp_path):
    import sqlite3
    from contextlib import closing

    from dipole_analysis.damnit.online import eligible_cells

    with closing(sqlite3.connect(tmp_path / "runs.sqlite")) as db:
        db.executescript("""
            CREATE TABLE metameta(key, value);
            INSERT INTO metameta VALUES ('proposal', 9316);
            CREATE TABLE run_variables(proposal, run, name, provenance);
            INSERT INTO run_variables VALUES
                (9316, 57, 'a', 'Metro'),
                (9316, 57, 'b', 'HedRunAnalysis'),
                (9316, 57, 'c', 'context.py'),
                (9316, 57, 'd', NULL),
                (9316, 58, 'e', 'context.py');
        """)
    cells = dict.fromkeys("abcde", 1)
    replace = {"Metro", "HedRunAnalysis"}
    assert eligible_cells(tmp_path, 9316, 57, cells, replace=replace) == {
        "a": 1,
        "b": 1,
        "e": 1,
    }
    with pytest.raises(ValueError, match="p009317"):
        eligible_cells(tmp_path, 9317, 57, cells, replace=replace)
