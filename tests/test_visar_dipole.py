import json
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from extra_data.exceptions import PropertyNameError, SourceNameError

from dipole_analysis.visar import DIPOLE, VISAR, OffsetWindow, visar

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
        self.instrument_sources = set()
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


def test_scalar_diagnostics_round_trip_to_hdf5(recorded_run, tmp_path):
    run = recorded_run([100], energy=[(101, 22)], delay=[(100, 4)])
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


@pytest.fixture
def scope_reads(monkeypatch):
    def install(waveforms):
        reads = []

        def read(tag):
            reads.append(tag)
            return waveforms[tag]

        monkeypatch.setattr(
            visar,
            "read_scope",
            lambda run: SimpleNamespace(
                tags=np.array(sorted(waveforms), dtype=np.uint64),
                sample_rate=1e9,
                read=read,
            ),
        )
        return reads

    return install


@pytest.mark.parametrize("middle_capture", [False, True], ids=["absent", "flat"])
def test_trace_associates_acquisitions_to_shots_and_camera_rows(
    recorded_run, scope_reads, middle_capture
):
    samples = np.zeros(32)
    samples[10:13] = [10, 20, 10]
    waveforms = {
        80: (samples * 100, 80, 0),
        101: (samples, 91, 32),
        103: (samples * 100, 91, 64),
        123: (samples * 100, 123, 0),
        141: (samples * 2, 141, 0),
        143: (samples * 100, 141, 32),
    }
    if middle_capture:
        waveforms[121] = (np.zeros_like(samples), 121, 0)
    reads = scope_reads(waveforms)
    run = recorded_run(
        [100, 120, 140],
        energy=[(100, 12), (120, 120), (140, 24), (143, 143)],
        cameras={"KEPLER1": [80, 103, 123, 143]},
    )
    windows = {"dipole_trace": [OffsetWindow(1, 1)]}
    standalone = DIPOLE(None, run, dipole_windows=windows)
    camera = VISAR(
        run,
        camera_windows={"KEPLER1": [OffsetWindow(3, 3)]},
        dipole_windows=windows,
    )

    shot_trace = standalone.trace()
    camera_trace = camera.dipole.trace()

    assert shot_trace.name == camera_trace.name == "Trace"
    assert shot_trace.dims == camera_trace.dims == ("trainId", "time [ns]")
    assert shot_trace.attrs["units"] == camera_trace.attrs["units"] == "W"
    assert shot_trace.trainId.values.tolist() == [100, 120, 140]
    assert camera_trace.trainId.values.tolist() == [80, 103, 123, 143]
    assert camera_trace.type.values.tolist() == ["reference", "shot", "shot", "shot"]
    assert np.isnan(camera_trace.sel(trainId=80)).all()
    assert np.isnan(camera_trace.sel(trainId=123)).all()
    np.testing.assert_allclose(camera_trace.values[1:], shot_trace.values)
    np.testing.assert_allclose(shot_trace.attrs["durations"], [3, np.nan, 3])
    np.testing.assert_allclose(camera_trace.attrs["durations"], [np.nan, 3, np.nan, 3])

    # The second detected pulse uses the energy for trigger 140 even when
    # trigger 120 supplies no pulse. Power retains the pulse-duration scaling.
    for frame, energy in [(103, 12), (143, 24)]:
        pulse = camera_trace.sel(trainId=frame, **{"time [ns]": slice(0, 2)})
        expected = np.array([0.25, 0.5, 0.25]) * energy / 3e-9
        np.testing.assert_allclose(pulse.values, expected)

    diagnostics = json.loads(camera_trace.attrs["train_id_association"])
    assert diagnostics["matches"] == association_matches(shot_trace)
    assert diagnostics["matches"] == [
        {
            "trigger_id": trigger,
            "candidate_ids": [trigger + 1] if present else [],
            "status": "matched" if present else "missing",
            "recorded_id": trigger + 1 if present else None,
            "offset": 1 if present else None,
        }
        for trigger, present in [(100, True), (120, middle_capture), (140, True)]
    ]
    expected_acquisitions = [(100, 101, 91, 32), (140, 141, 141, 0)]
    if middle_capture:
        expected_acquisitions.insert(1, (120, 121, 121, 0))
    fields = ("trigger_id", "acquisition_tag", "storage_tag", "sample_start")
    assert [
        tuple(waveform[key] for key in fields) for waveform in diagnostics["waveforms"]
    ] == expected_acquisitions
    assert [waveform["sample_count"] for waveform in diagnostics["waveforms"]] == [
        samples.size
    ] * len(expected_acquisitions)
    assert [waveform["pulse_status"] for waveform in diagnostics["waveforms"]] == (
        ["detected", "no_pulse", "detected"]
        if middle_capture
        else ["detected", "detected"]
    )
    assert sorted(reads) == sorted(
        [acquisition[1] for acquisition in expected_acquisitions] * 2
    )


def test_trace_resolves_competing_triggers_without_camera_frames(
    recorded_run, scope_reads
):
    samples = np.r_[np.zeros(8), np.ones(4), np.zeros(8)]
    reads = scope_reads({103: (samples, 103, 0), 121: (samples, 121, 0)})
    run = recorded_run(
        [100, 102, 120],
        energy=[(100, 12), (102, 15), (120, 24)],
        cameras={"KEPLER1": [110, 130]},
    )
    camera = VISAR(
        run,
        camera_windows={"KEPLER1": [OffsetWindow(10, 10)]},
        dipole_windows={"dipole_trace": [OffsetWindow(1, 3)]},
    )

    trace = camera.dipole.trace()

    assert trace.trainId.values.tolist() == [110, 130]
    assert np.isnan(trace.sel(trainId=110)).all()
    assert np.isfinite(trace.sel(trainId=130)).any()
    matches = association_matches(trace)
    assert [match["trigger_id"] for match in matches] == [100, 102, 120]
    assert [match["status"] for match in matches] == [
        "ambiguous",
        "ambiguous",
        "matched",
    ]
    assert [match["candidate_ids"] for match in matches] == [[103], [103], [121]]
    assert reads == [121]


def test_reference_only_trace_reports_scope_match_without_reading_it(
    recorded_run, scope_reads
):
    reads = scope_reads({100: (np.ones(8), 100, 0)})
    run = recorded_run([100], energy=[(100, 12)], cameras={"KEPLER1": [80]})
    camera = VISAR(run, camera_windows={"KEPLER1": [OffsetWindow(3, 3)]})

    trace = camera.dipole.trace()

    assert trace.trainId.values.tolist() == [80]
    assert trace.type.values.tolist() == ["reference"]
    assert trace.shape == (1, 0)
    np.testing.assert_allclose(trace.attrs["durations"], [np.nan])
    diagnostics = json.loads(trace.attrs["train_id_association"])
    assert diagnostics["matches"] == [
        {
            "trigger_id": 100,
            "candidate_ids": [100],
            "status": "matched",
            "recorded_id": 100,
            "offset": 0,
        }
    ]
    assert diagnostics["waveforms"] == reads == []


def test_trace_parameters_preserve_onset_and_export_defaults(
    recorded_run, scope_reads, tmp_path
):
    samples = np.tile([-1.0, 1.0], 16)
    samples[1:5] = 25
    later_samples = np.tile([-1.0, 1.0], 16)
    later_samples[10:14] = 25
    scope_reads({100: (samples, 100, 0), 120: (later_samples, 120, 0)})
    dipole = DIPOLE(None, recorded_run([100, 120], energy=[(100, 12), (120, 24)]))

    narrow = dipole.trace(margin=1)
    np.testing.assert_array_equal(narrow["time [ns]"], np.arange(-1, 5))

    path = tmp_path / "trace.h5"
    dipole.to_h5(path, "DiPOLE")

    default = dipole.trace()
    np.testing.assert_array_equal(default["time [ns]"], np.arange(-5, 9))
    edge_pulse = default.sel(trainId=100)
    assert np.isnan(edge_pulse.sel(**{"time [ns]": slice(-5, -2)})).all()
    assert edge_pulse.sel(**{"time [ns]": -1}).item() < 0
    assert edge_pulse.sel(**{"time [ns]": 0}).item() == pytest.approx(12 / (4 * 4e-9))
    np.testing.assert_allclose(default.sel(**{"time [ns]": slice(-1, 4)}), narrow)

    high_threshold = dipole.trace(threshold_sigma=20)
    assert np.isnan(high_threshold).all()
    assert np.isnan(high_threshold.attrs["durations"]).all()
    xr.testing.assert_identical(dipole.trace(), default)

    with xr.open_dataset(path, group="DiPOLE", engine="h5netcdf") as saved:
        np.testing.assert_allclose(saved.Trace, default)
        np.testing.assert_array_equal(saved["time [ns]"], default["time [ns]"])
        np.testing.assert_allclose(saved.Trace.attrs["durations"], [4, 4])
        assert (
            saved.Trace.attrs["train_id_association"]
            == default.attrs["train_id_association"]
        )


def test_missing_ch2_signal_does_not_use_other_traces(recorded_run):
    run = recorded_run([100], energy=[(100, 12)])
    run.run_metadata = lambda: {"creationDate": "20260101T000000Z"}
    source = "HED_DIPOLE/SCOPE/PROFILES_515:ch2.output"
    run.keys["HED_DIPOLE/SCOPE/PROFILES_1030:ch5.output", "data.signal"] = (
        RecordedKey([100], [30])
    )
    run.instrument_sources.add(source)
    run.keys[source, "data.corrected"] = RecordedKey([100], [10])
    run.keys["HED_PLAYGROUND/SCOPE/TEXTRONIX_TEST:output", "ch1.corrected"] = (
        RecordedKey([100], [20])
    )

    trace = DIPOLE(None, run).trace()

    assert trace.shape == (1, 0)
    assert association_matches(trace)[0]["status"] == "missing"


def test_no_scope_keeps_rows_and_allows_scalar_export(recorded_run, tmp_path):
    dipole = DIPOLE(
        None, recorded_run([100, 120], energy=[(100, 12)], delay=[(120, 4)])
    )
    path = tmp_path / "no_scope.h5"

    dipole.to_h5(path, "DiPOLE")

    with xr.open_dataset(path, group="DiPOLE", engine="h5netcdf") as saved:
        assert saved.Trace.dims == ("trainId", "time [ns]")
        assert saved.trainId.values.tolist() == [100, 120]
        assert np.isnan(saved.Trace).all()
        np.testing.assert_allclose(saved.Trace.attrs["durations"], [np.nan, np.nan])
        assert [match["status"] for match in association_matches(saved.Trace)] == [
            "missing",
            "missing",
        ]
        np.testing.assert_allclose(saved.Energy, [12, np.nan])
        np.testing.assert_allclose(saved.Delay, [np.nan, 4])
