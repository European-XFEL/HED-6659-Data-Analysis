import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr

from hed_6659.visar import VISAR, OffsetWindow, visar
from hed_6659.visar.association import TrainIdMatch


def recorded_frames(frames):
    detector = Mock()
    detector.train_id_coordinates.return_value = np.array(frames, dtype=np.uint64)
    return detector


@pytest.fixture
def make_camera(monkeypatch):
    def make(
        frames,
        triggers,
        ppu=(),
        shutter=(),
        name="KEPLER1",
        proposal=6659,
        *,
        windows=None,
    ):
        camera = object.__new__(visar._StreakCamera)
        camera._cameras = SimpleNamespace(
            camera_windows={} if windows is None else {name: windows}
        )
        camera.name = name
        camera.visar = {"detector": "frames"}
        camera.run = {"frames": recorded_frames(frames)}
        camera.run_number = 383
        camera.proposal_number = proposal
        monkeypatch.setattr(visar, "dipole_trigger", lambda run: np.array(triggers))
        monkeypatch.setattr(visar, "ppu_trigger", lambda run: ppu)
        monkeypatch.setattr(visar, "dipole_ppu_open", lambda run: xr.DataArray(shutter))
        return camera

    return make


def test_missing_frames_do_not_borrow_from_next_shot(make_camera):
    camera = make_camera([103, 107, 124, 132], [100, 110, 120, 150], ppu=[107])
    assert camera.frame_matches is None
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


@pytest.mark.parametrize("offset", [3, -2])
def test_configured_offset_preserves_recorded_frame_and_leaves_final_shot_missing(
    make_camera, offset
):
    shot_frame = 100 + offset
    camera = make_camera(
        [80, shot_frame, 500], [100, 150], windows=[OffsetWindow(offset, offset)]
    )

    assert tuple(camera.frame_matches) == (
        TrainIdMatch(100, (shot_frame,), "matched", shot_frame, offset),
        TrainIdMatch(150, (), "missing"),
    )
    assert camera.shot_frames == {100: shot_frame}
    assert camera.coords.trainId.values.tolist() == [80, shot_frame]
    assert camera.coords.type.values.tolist() == ["reference", "shot"]


def test_ambiguous_frames_are_excluded_from_shots_and_reference(make_camera):
    camera = make_camera(
        [105, 201, 201, 301, 400],
        [100, 104, 200, 300],
        windows=[OffsetWindow(1, 5)],
    )

    assert tuple(camera.frame_matches) == (
        TrainIdMatch(100, (105,), "ambiguous"),
        TrainIdMatch(104, (105,), "ambiguous"),
        TrainIdMatch(200, (201, 201), "ambiguous"),
        TrainIdMatch(300, (301,), "matched", 301, 1),
    )
    assert camera.shot_frames == {300: 301}
    assert camera.coords.trainId.values.tolist() == [301, 400]
    assert camera.coords.type.values.tolist() == ["shot", "reference"]


def test_ppu_only_exposure_excludes_offset_frame_from_reference(make_camera):
    camera = make_camera([81, 90, 103], [100], ppu=[78], windows=[OffsetWindow(3, 3)])

    assert camera.shot_frames == {100: 103}
    assert camera.coords.trainId.values.tolist() == [90, 103]
    assert camera.coords.type.values.tolist() == ["reference", "shot"]


def test_partial_window_keeps_confirmed_shot_and_suppresses_reference(make_camera):
    camera = make_camera(
        [80, 103, 161, 500],
        [100, 130, 160],
        windows=[OffsetWindow(3, 3, last_trigger=130)],
    )

    assert tuple(camera.frame_matches) == (
        TrainIdMatch(100, (103,), "matched", 103, 3),
        TrainIdMatch(130, (), "missing"),
        TrainIdMatch(160, (), "unconfigured"),
    )
    assert camera.shot_frames == {100: 103}
    assert camera.coords.trainId.values.tolist() == [103]
    assert camera.coords.type.values.tolist() == ["shot"]


def test_explicit_empty_windows_leave_shots_unconfigured(make_camera):
    camera = make_camera([80, 100], [100], windows=[])

    assert tuple(camera.frame_matches) == (TrainIdMatch(100, (), "unconfigured"),)
    assert camera.shot_frames == {}
    assert camera.coords.trainId.size == 0


def test_public_visar_shock_pool_uses_windows_for_each_camera(monkeypatch):
    names = ("KEPLER1", "VISAR_1w")

    class Run(dict):
        instrument_sources = {
            visar.VISAR_DEVICES[name]["detector"][0] for name in names
        }

        def run_metadata(self):
            return {"proposalNumber": 6659, "runNumber": 383}

        def select_trains(self, train_ids):
            selected.append(train_ids.value.tolist())
            return self

    selected = []
    run = Run()
    for name, ids in zip(names, ([80, 103, 203], [90, 98])):
        device = visar.VISAR_DEVICES[name]
        run.update((device[key], None) for key in ("arm", "trigger", "ctrl"))
        run[device["detector"]] = recorded_frames(ids)

    def image(camera):
        frames = camera.coords.trainId.values
        pixels = np.broadcast_to(frames[:, None, None], (len(frames), 2, 2))
        return xr.DataArray(
            pixels.astype(np.float32),
            dims=("trainId", "y", "x"),
            coords={"trainId": frames},
        )

    def time_axis(camera):
        frames = camera.coords.trainId.values
        return xr.DataArray(
            frames[:, None] + [0.0, 20.0],
            dims=("trainId", "x"),
            coords={"trainId": frames},
        )

    monkeypatch.setattr(visar, "dipole_trigger", lambda run: np.array([100, 200]))
    monkeypatch.setattr(visar, "ppu_trigger", lambda run: [])
    for camera_cls in (visar._KEPLER, visar._VISAR_1w):
        monkeypatch.setattr(camera_cls, "image", image)
        monkeypatch.setattr(camera_cls, "_time_axis", time_axis)

    prepared = []

    def prepare_reference(reference, *, camera):
        assert reference[0, 0] == {"KEPLER1": 80, "VISAR_1w": 90}[camera]
        prepared.append(camera)

        def candidates(shot, time):
            frame = shot[0, 0]
            np.testing.assert_array_equal(time, [frame, frame + 20])
            return [{103: 9.0, 98: 9.1, 203: 9.1}[frame]]

        return SimpleNamespace(candidates=candidates)

    monkeypatch.setattr(visar, "ShockReference", prepare_reference)

    camera = VISAR(
        run,
        camera_windows={
            "KEPLER1": [OffsetWindow(3, 3)],
            "VISAR_1w": [OffsetWindow(-2, -2)],
        },
    )

    assert camera.shot_frames == {100: 103, 200: 203}
    shocks = camera.shocks()
    np.testing.assert_allclose(shocks.sel(trainId=103), [9.05])
    assert np.isnan(shocks.sel(trainId=203)).all()
    assert prepared == list(names)
    assert selected == [[80, 103, 203], [90, 98]]
    selection = json.loads(camera.dataset.attrs["frame_selection"])
    assert selection["method"] == "offset_windows"
    assert selection["matches"] == [
        {
            "trigger_id": 100,
            "recorded_id": 103,
            "offset": 3,
            "candidate_ids": [103],
            "status": "matched",
        },
        {
            "trigger_id": 200,
            "recorded_id": 203,
            "offset": 3,
            "candidate_ids": [203],
            "status": "matched",
        },
    ]


def test_batch_validates_windows_before_writing_any_camera(monkeypatch, tmp_path):
    monkeypatch.setattr(visar, "open_run", lambda proposal, run: object())
    with pytest.raises(ValueError, match="must not overlap"):
        visar.save_visar_run(
            6659,
            28,
            None,
            tmp_path,
            camera_windows={"KEPLER2": [OffsetWindow(3, 3), OffsetWindow(4, 4)]},
        )
    assert list(tmp_path.iterdir()) == []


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
    camera.cal = SimpleNamespace(dataset=xr.Dataset)
    for frames, width in [([100, 101], 2), ([100, 101], 0), ([100, 101, 120], 1)]:
        camera.dataset = xr.Dataset(
            {"Shocks": (("trainId", "Shock time"), np.ones((len(frames), width)))},
            coords={"trainId": frames},
        )
        camera.dipole = SimpleNamespace(
            compute=Mock(), dataset=xr.Dataset(coords={"trainId": frames})
        )
        camera.to_h5(tmp_path, filename="run.h5")
        with xr.open_dataset(
            tmp_path / "run.h5", group="KEPLER1", engine="h5netcdf"
        ) as ds:
            xr.testing.assert_identical(ds, camera.dataset)


def test_missing_delay_keeps_the_image_plottable_in_pixels(monkeypatch):
    from matplotlib.figure import Figure

    camera = object.__new__(visar._StreakCamera)
    camera.dataset = xr.Dataset(
        {
            "image": (("trainId", "y", "x"), np.ones((1, 2, 3))),
            "Time axis": (("trainId", "x"), [[np.nan] * 3]),
            "Space axis": ("y", [-1.0, 1.0]),
            "Difference X-drive": ("trainId", [np.nan]),
            "Shocks": (("trainId", "Shock time"), [[4.5]]),
        },
        coords={"trainId": [103], "type": ("trainId", ["shot"])},
    )
    camera._frame_selection = ({100: 103}, None)
    camera.run = {}
    camera.compute = Mock()
    camera.format = Mock(return_value="Test camera")
    monkeypatch.setattr(visar, "sample_name", lambda run, tid: "sample")
    figure = Figure()
    ax = camera.plot(103, ax=figure.subplots(), fig=figure)

    assert "pixel" in ax.get_xlabel()
    assert ax.images[0].get_extent()[:2] == [0, 2]
    assert not ax.collections
    assert not figure.axes[1].get_xticks().size
