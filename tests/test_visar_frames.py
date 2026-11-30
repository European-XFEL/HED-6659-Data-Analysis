from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr

from hed_6659.visar import visar


@pytest.fixture
def make_camera(monkeypatch):
    def make(frames, triggers, ppu=(), shutter=(), name="KEPLER1", proposal=6659):
        detector = Mock()
        detector.drop_empty_trains.return_value.train_id_coordinates.return_value = (
            np.array(frames, dtype=np.uint64)
        )
        camera = object.__new__(visar._StreakCamera)
        camera.name = name
        camera.visar = {"detector": "frames"}
        camera.run = {"frames": detector}
        camera.run_number = 383
        camera.proposal_number = proposal
        monkeypatch.setattr(visar, "dipole_trigger", lambda run: np.array(triggers))
        monkeypatch.setattr(visar, "ppu_trigger", lambda run: ppu)
        monkeypatch.setattr(visar, "dipole_ppu_open", lambda run: xr.DataArray(shutter))
        return camera

    return make


def test_missing_frames_do_not_borrow_from_next_shot(make_camera):
    camera = make_camera([103, 107, 124, 132], [100, 110, 120, 150], ppu=[107])
    assert camera.shot_frames == {100: 103, 120: 124}
    assert camera.coords.trainId.values.tolist() == [103, 124, 132]
    assert camera.coords.type.values.tolist() == ["shot", "shot", "reference"]


def test_delayed_camera_uses_the_following_frame(make_camera):
    camera = make_camera([80, 100, 103, 120], [100, 120], name="VISAR_1w")
    assert camera.shot_frames == {100: 103}
    assert camera.coords.trainId.values.tolist() == [80, 103]
    assert camera.coords.type.values.tolist() == ["reference", "shot"]


def test_shutter_selects_recorded_frames_without_trigger(make_camera):
    camera = make_camera(
        [80, 90, 100, 112], [], ppu=[80], shutter=[100, 101, 112], proposal=9316
    )
    assert camera.shot_frames == {100: 100, 112: 112}
    assert camera.coords.trainId.values.tolist() == [90, 100, 112]
    assert camera.coords.type.values.tolist() == ["reference", "shot", "shot"]


def test_proposal_6659_requires_a_trigger(make_camera):
    camera = make_camera([80, 100], [], shutter=[100])
    assert camera.shot_frames == {}
    assert camera.coords.trainId.size == 0


def test_cameras_pool_evidence_by_trigger_and_keep_their_own_frame_ids():
    names = ["KEPLER1", "VISAR_1w"]
    run = SimpleNamespace(
        instrument_sources={visar.VISAR_DEVICES[name]["detector"][0] for name in names}
    )
    cameras = visar._VISARRun(run, None)
    for name, offset, candidates in [
        ("KEPLER1", 1, {100: [9.0, 12.0], 200: [9.0]}),
        ("VISAR_1w", 21, {100: [9.1, 12.1], 200: [8.0]}),
    ]:
        camera = object.__new__(visar._VISAR)
        camera._cameras = cameras
        camera._frame_selection = (
            {trigger: trigger + offset for trigger in candidates},
            80,
        )
        camera.dataset = xr.Dataset(coords=camera.coords)
        camera._shock_candidates = Mock(return_value=candidates.items())
        cameras.cameras[name] = camera

    for name, first_shot, second_shot in [
        ("KEPLER1", 101, 201),
        ("VISAR_1w", 121, 221),
    ]:
        result = cameras.camera(name).shocks()
        assert result.dims == ("trainId", "Shock time")
        assert result.attrs["units"] == "ns"
        np.testing.assert_allclose(result.sel(trainId=first_shot), [9.05, 12.05])
        assert np.isnan(result.sel(trainId=[80, second_shot])).all()
        cameras.camera(name)._shock_candidates.assert_called_once_with()


def test_reprocessing_replaces_shock_times_in_hdf5(tmp_path):
    camera = object.__new__(visar._VISAR)
    camera.name = "KEPLER1"
    camera.proposal_number, camera.run_number = 6659, 383
    camera.compute = Mock()
    camera.cal = Mock()
    for frames, width in [([100, 101], 2), ([100, 101], 0), ([100, 101, 120], 1)]:
        camera.dataset = xr.Dataset(
            {"Shocks": (("trainId", "Shock time"), np.ones((len(frames), width)))},
            coords={"trainId": frames},
        )
        camera.to_h5(tmp_path, filename="run.h5")
        with xr.open_dataset(
            tmp_path / "run.h5", group="KEPLER1", engine="h5netcdf"
        ) as ds:
            xr.testing.assert_identical(ds, camera.dataset)
