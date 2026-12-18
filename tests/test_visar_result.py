import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import h5py
import numpy as np
import pytest
import toml
import xarray as xr

from dipole_analysis.visar import (
    VISAR,
    OffsetWindow,
    VISARResult,
    visar,
    write_visar_h5,
)


@pytest.fixture
def make_camera(monkeypatch, tmp_path, request):
    name = getattr(request, "param", "SOP")
    is_ham = name == "VISAR_2w"
    shot_frame = 101 if is_ham else 103
    proposal = 11658 if is_ham else 6659
    sweep = 20 if is_ham else 10

    class Run(dict):
        control_sources = frozenset()

        def select_trains(self, trains):
            return self

        def run_metadata(self):
            return {"proposalNumber": proposal, "runNumber": 383}

    frames = np.array([80, shot_frame], dtype=np.uint64)
    image = np.full((2, 2, 3), 14, dtype=np.uint16)
    detector = Mock()
    detector.train_id_coordinates.return_value = frames
    detector.ndarray.return_value = image
    sweep_delay = xr.DataArray([1, 2], dims="trainId", coords={"trainId": frames})
    energy = xr.DataArray([12], dims="trainId", coords={"trainId": [100]})
    delay = xr.DataArray([0, 3], dims="trainId", coords={"trainId": [80, 100]})

    def control(data, units):
        key = MagicMock(units=units)
        key.train_id_coordinates.return_value = data.trainId.values
        key.xarray.return_value = data.copy()
        key.__getitem__.side_effect = lambda trains: control(
            data.isel(trainId=data.trainId.isin(trains.value)), units
        )
        return key

    if is_ham:
        devices = {
            "detector": (
                "HED_IA2_LH/EXP/HAM_STREAK_CAMERA:daqOutput",
                "data.image.pixels",
            ),
            "ctrl": "HED_IA2_LH/EXP/HAM_STREAK_CAMERA",
            "trigger": "HED_EXP_VISAR/TSYS/ARM_2_TRIG",
            "arm": "COMP_HED_VISAR/MDL/VISAR_SENSITIVITY_ARM_2",
        }
    else:
        devices = visar.VISAR_DEVICES["SOP"]
    trigger_property = "actualPosition" if is_ham else "actualDelay"
    run = Run(
        {
            devices["detector"]: detector,
            devices["trigger"]: {trigger_property: control(sweep_delay, "ns")},
            devices["ctrl"]: SimpleNamespace(run_value=lambda key: f"{sweep} ns"),
            visar.DIPOLE_SCALAR_KEYS["dipole_energy"]: control(energy, "J"),
            visar.DIPOLE_SCALAR_KEYS["dipole_delay"]: control(delay, "ns"),
        }
    )
    run.instrument_sources = {devices["detector"][0]}
    if is_ham:
        run[devices["arm"]] = {
            "zeroDelayPosition": control(sweep_delay, "mm"),
            "etalonThickness": control(sweep_delay, "mm"),
            "motorDisplacement": control(sweep_delay, "mm"),
            "sensitivity": control(sweep_delay, "km/s"),
            "temporalDelay": control(sweep_delay, "ns"),
        }
    config = tmp_path / "calibration.toml"
    config.write_text(
        toml.dumps(
            {
                "global": {"dx": 2},
                name: {
                    "pixDipole_0ns": {f"{sweep}ns": 0},
                    "pixXray": 1,
                    "positionTrigger_ref": {f"{sweep}ns": 0},
                    "timeAxisPolynomial": {f"{sweep}ns": [1]},
                },
            }
        )
    )
    waveform = np.zeros(32)
    waveform[10:13] = [10, 20, 10]
    monkeypatch.setattr(visar, "dipole_trigger", lambda run: np.array([100]))
    monkeypatch.setattr(visar, "ppu_trigger", lambda run: [])
    monkeypatch.setattr(
        visar,
        "read_scope",
        lambda run: SimpleNamespace(
            tags=np.array([100], dtype=np.uint64),
            sample_rate=1e9,
            read=lambda tag: (waveform, tag, 0),
        ),
    )

    def make(windows=None):
        camera_windows = None if windows is None else {name: windows}
        return VISAR(run, name, config, camera_windows=camera_windows)

    return make


def test_analyze_loads_the_complete_result(make_camera, monkeypatch, tmp_path):
    camera = make_camera([OffsetWindow(3, 3)])
    source_path = tmp_path / "source.h5"
    source_data = xr.Dataset({"source_values": ("sample", [5, 6])})
    source_data.to_netcdf(source_path, engine="h5netcdf")

    with xr.open_dataset(source_path, engine="h5netcdf", cache=False) as source:
        camera.dataset["source_values"] = source.source_values
        camera.dipole.dataset["source_values"] = source.source_values
        calibration = camera.cal.dataset().assign(source_values=source.source_values)
        monkeypatch.setattr(camera.cal, "dataset", lambda: calibration)
        result = camera.analyze()
    source_path.unlink()

    assert isinstance(result, VISARResult)
    assert result.camera_name == "SOP"
    for data in (result.data, result.calibration, result.dipole):
        xr.testing.assert_identical(data.source_values, source_data.source_values)
    assert result.data.trainId.values.tolist() == [80, 103]
    assert result.data.type.values.tolist() == ["reference", "shot"]
    selection = json.loads(result.data.attrs["frame_selection"])
    assert selection["shot_frames"] == [[100, 103]]
    np.testing.assert_array_equal(result.data.image, np.full((2, 4, 6), 14))
    np.testing.assert_allclose(
        result.data["Time axis"].sel(trainId=103), np.arange(6) - 1
    )
    assert result.calibration.dx.item() == 2
    assert result.calibration.dx.attrs["units"] == "um"
    xr.testing.assert_identical(result.dipole.trainId, result.data.trainId)
    xr.testing.assert_identical(result.dipole.type, result.data.type)
    np.testing.assert_allclose(result.dipole.Energy, [np.nan, 12])
    np.testing.assert_allclose(result.dipole.Delay, [0, 3])
    trace = result.dipole.Trace
    np.testing.assert_array_equal(trace["time [ns]"], np.arange(-5, 8))
    np.testing.assert_allclose(trace.attrs["durations"], [np.nan, 3])
    assert trace.attrs["units"] == "W"
    association = json.loads(trace.attrs["train_id_association"])
    assert association["matches"][0]["recorded_id"] == 100

    path = tmp_path / "run.h5"
    write_visar_h5(result, path)
    assert_written_result(path, result)


def test_analyze_preserves_diagnostics_for_an_empty_selection(make_camera, tmp_path):
    camera = make_camera([])
    result = camera.analyze()
    xr.testing.assert_identical(camera.frame_data(), result.data)
    camera.detector.ndarray.assert_not_called()

    for data in (result.data, result.dipole):
        assert data.sizes["trainId"] == 0
        assert data.trainId.dtype == np.uint64
        assert data.type.dims == ("trainId",)
    selection = json.loads(result.data.attrs["frame_selection"])
    assert selection["method"] == "offset_windows"
    assert selection["shot_frames"] == []
    assert selection["matches"][0]["status"] == "unconfigured"
    xr.testing.assert_identical(result.calibration, xr.Dataset())

    path = tmp_path / "empty.h5"
    write_visar_h5(result, path)
    assert_written_result(path, result)


def test_frame_data_reads_axes_without_scope(make_camera, monkeypatch):
    camera = make_camera([OffsetWindow(3, 3)])
    scope = Mock(side_effect=AssertionError("frame_data should not read the scope"))
    monkeypatch.setattr(visar, "read_scope", scope)

    frames = camera.frame_data()
    xr.testing.assert_identical(camera.frame_data(), frames)
    camera.detector.ndarray.assert_called_once_with()
    scope.assert_not_called()
    assert set(frames.data_vars) == {"image"}
    assert frames.trainId.values.tolist() == [80, 103]
    assert frames.type.values.tolist() == ["reference", "shot"]
    assert json.loads(frames.attrs["frame_selection"])["shot_frames"] == [[100, 103]]
    np.testing.assert_array_equal(frames.image, np.full((2, 4, 6), 14))
    shot = frames.image.sel(trainId=103)
    assert shot.time_axis.dims == ("dim_1",)
    assert shot.space_axis.dims == ("dim_0",)
    np.testing.assert_allclose(shot.time_axis, np.arange(6) - 1)
    np.testing.assert_allclose(shot.space_axis, [-3, -1, 1, 3])
    assert shot.time_axis.attrs["units"] == "ns"
    assert shot.space_axis.attrs["units"] == "um"


@pytest.mark.parametrize("make_camera", ["VISAR_2w"], indirect=True)
def test_analyze_and_write_ham_camera(make_camera, tmp_path):
    result = make_camera().analyze()

    assert result.camera_name == "VISAR_2w"
    assert result.data.trainId.values.tolist() == [80, 101]
    assert result.data.type.values.tolist() == ["reference", "shot"]
    selection = json.loads(result.data.attrs["frame_selection"])
    assert selection["shot_frames"] == [[100, 101]]
    np.testing.assert_array_equal(result.data.image, np.full((2, 4, 6), 14))
    np.testing.assert_allclose(
        result.data["Time axis"].sel(trainId=101), np.arange(6) - 1
    )
    np.testing.assert_allclose(result.data.Sensitivity, [1, 2])
    assert result.data.Sensitivity.attrs["units"] == "km/s"
    assert result.data["Sweep time"].item() == 20
    assert result.data.Shocks.sizes == {"trainId": 2, "Shock time": 0}
    np.testing.assert_allclose(result.dipole.Energy.sel(trainId=101), 12)

    path = tmp_path / "run.h5"
    write_visar_h5(result, path)
    assert_written_result(path, result)


def make_result(camera_name, frames, shock_count, map_size, trace_size):
    coords = {"trainId": frames}
    data = xr.Dataset(
        {"Shocks": (("trainId", "Shock time"), np.ones((len(frames), shock_count)))},
        coords=coords,
    )
    calibration = xr.Dataset({"Dewarp source": ("x", np.arange(map_size))})
    dipole = xr.Dataset(
        {"Trace": (("trainId", "time [ns]"), np.ones((len(frames), trace_size)))},
        coords=coords | {"time [ns]": np.arange(trace_size)},
    )
    return VISARResult(camera_name, data, calibration, dipole)


def assert_written_result(path, result):
    for subgroup, expected in (
        ("", result.data),
        ("/calibration", result.calibration),
        ("/dipole", result.dipole),
    ):
        with xr.open_dataset(
            path, group=f"{result.camera_name}{subgroup}", engine="h5netcdf"
        ) as written:
            xr.testing.assert_identical(written, expected)


def test_write_replaces_analysis_and_preserves_other_groups(tmp_path):
    path = tmp_path / "run.h5"
    previous = make_result("KEPLER1", [80, 103], 2, 3, 7)
    previous.data["obsolete_camera"] = xr.DataArray([1], dims="old_camera")
    previous.calibration["obsolete_calibration"] = xr.DataArray([2], dims="old_map")
    previous.dipole["obsolete_dipole"] = xr.DataArray([3], dims="old_trace")
    other_camera = make_result("KEPLER2", [81, 104], 1, 2, 4)
    write_visar_h5(previous, path)
    write_visar_h5(other_camera, path)
    with h5py.File(path, "a") as store:
        annotations = store["KEPLER1"].create_group("annotations")
        annotations.attrs["reviewer"] = "observer"
        annotations["accepted"] = [103]

    updated = make_result("KEPLER1", [80, 107, 121], 0, 5, 3)
    write_visar_h5(updated, path)

    assert_written_result(path, updated)
    assert_written_result(path, other_camera)
    with h5py.File(path) as store:
        assert set(store) == {"KEPLER1", "KEPLER2"}
        annotations = store["KEPLER1/annotations"]
        assert annotations.attrs["reviewer"] == "observer"
        assert annotations["accepted"][:].tolist() == [103]


def test_failed_serialization_preserves_previous_result(tmp_path):
    path = tmp_path / "run.h5"
    previous = make_result("KEPLER1", [80, 103], 2, 3, 7)
    write_visar_h5(previous, path)
    updated = make_result("KEPLER1", [107, 121, 145], 0, 5, 3)
    updated.dipole.attrs["invalid_attribute"] = object()

    with pytest.raises(TypeError, match="invalid_attribute"):
        write_visar_h5(updated, path)

    assert_written_result(path, previous)
    with h5py.File(path) as store:
        assert set(store) == {"KEPLER1"}


def test_rewrite_leaves_independently_linked_data_intact(tmp_path):
    path = tmp_path / "run.h5"
    result = make_result("KEPLER2", [103], 1, 2, 4)
    write_visar_h5(result, path)
    with h5py.File(path, "a") as store:
        store["archived_shocks"] = store["KEPLER2/Shocks"]

    result.data.Shocks.values[:] = 7
    write_visar_h5(result, path)
    with h5py.File(path) as store:
        np.testing.assert_array_equal(store["archived_shocks"][:], [[1]])
        np.testing.assert_array_equal(store["KEPLER2/Shocks"][:], [[7]])


@pytest.mark.parametrize("existing_file", [False, True], ids=["new", "plain-netcdf"])
def test_repeated_writes_keep_file_size_bounded(tmp_path, existing_file):
    path = tmp_path / "run.h5"
    image = np.zeros((1, 512, 512), dtype=np.float32)
    data = xr.Dataset({"image": (("trainId", "y", "x"), image)})
    result = VISARResult("SOP", data, xr.Dataset(), xr.Dataset())
    if existing_file:
        data.to_netcdf(path, group="SOP", engine="h5netcdf")

    sizes = []
    for generation in range(6):
        image.fill(generation)
        write_visar_h5(result, path)
        sizes.append(path.stat().st_size)

    assert max(sizes) <= 2 * image.nbytes + 256 * 1024, sizes
    assert_written_result(path, result)


def test_result_api_works_without_a_run_backend(tmp_path):
    script = """
import sys
sys.modules["extra_data"] = None
sys.modules["h5netcdf"] = None
sys.modules["h5py"] = None

from dipole_analysis.visar import VISARResult
from xarray import Dataset

result = VISARResult("SOP", Dataset(), Dataset(), Dataset())
del sys.modules["h5netcdf"], sys.modules["h5py"]

from dipole_analysis.visar import write_visar_h5

write_visar_h5(result, sys.argv[1])
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path / "run.h5")], check=True)
