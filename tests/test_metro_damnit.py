from io import BytesIO
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import h5py
import numpy as np
import pytest
import xarray as xr
from PIL import Image

damnit = pytest.importorskip("damnit")
pytest.importorskip("metropc.frontend")
xmarks = pytest.importorskip("xmarks")
if not hasattr(damnit, "submit"):
    pytest.skip("DAMNIT submit is required", allow_module_level=True)

import metropc.euxfel  # noqa: F401
from damnit.backend import extract_data
from damnit.backend.combine import combine
from damnit.backend.db import DamnitDB
from dipole_views.damnit import _Writer
from dipole_views.daq import DAQ_STATE, PROPOSAL_NUMBER, RUN_NUMBER
from dipole_views.visar import DIPOLE_DELAY, DIPOLE_ENERGY, DIPOLE_TRIGGER, SHUTTER

from dipole_analysis.visar.association import TrainIdMatch
from dipole_analysis.visar.devices import VISAR_DEVICES
from dipole_analysis.visar.metro_stream import FrameEvidence, ShotResult


def daq(proposal=9876, run=7, state="ACQUIRING"):
    return {
        f"karabo#{DAQ_STATE}": state,
        f"karabo#{PROPOSAL_NUMBER}": proposal,
        f"karabo#{RUN_NUMBER}": run,
    }


@pytest.fixture
def proposal_db(tmp_path, monkeypatch):
    monkeypatch.setenv("XFEL_DATA_ROOT", str(tmp_path))

    def create(proposal):
        directory = tmp_path / "HED/202601" / f"p{proposal:06d}" / "usr/Shared/amore"
        directory.mkdir(parents=True)
        with DamnitDB.from_dir(directory, create=True) as db:
            db.metameta["proposal"] = proposal
        return directory

    return create


def test_publisher_rejects_mismatched_proposal_database(proposal_db):
    with DamnitDB.from_dir(proposal_db(9876)) as db:
        db.metameta["proposal"] = 9877
    with pytest.raises(ValueError, match="is not a p009876 database"):
        _Writer(9876, 7)._eligible({"dipole_analysis.energy": 40.0})


def test_publisher_waits_for_a_usable_profile():
    writer = _Writer(9876, 7)
    scope = "DiPOLE/515nm/CH1"
    missing = TrainIdMatch(100, (), "missing")
    shot = ShotResult(100, 7, {scope: missing}, {}, np.empty(0), None)
    assert writer._cells("dipole", {"profile_shots": {scope: shot}}) == {}

    match = TrainIdMatch(120, (121,), "matched", 121, 1)
    wave = xr.DataArray(
        [0.0, 1.0, 0.0],
        coords={"sample": [-1.0, 0.0, 1.0]},
        attrs={"time_units": "ns", "source_sample_start": 0, "source_sample_count": 3},
    )
    frames = {scope: FrameEvidence(payload=wave)}
    shot = ShotResult(120, 7, {scope: match}, frames, np.empty(0), None)
    cells = writer._cells("dipole", {"profile_shots": {scope: shot}})
    profile = cells["dipole_analysis.profile_515"]
    assert profile.data.status.values.tolist() == ["missing", "matched"]
    np.testing.assert_array_equal(profile.get_summary(), [wave.sample, wave])


@pytest.mark.parametrize("with_fel", [True, False])
def test_publisher_shows_first_shot_thumbnail(proposal_db, monkeypatch, with_fel):
    proposal, run = 9876, 7
    proposal_db(proposal)
    fragments = []
    monkeypatch.setattr(
        extract_data, "notify_new_file", lambda *args: fragments.append(Path(args[-1]))
    )
    writer = _Writer(proposal, run)
    pixels = np.arange(64, dtype=np.uint16).reshape(8, 8)
    time_axis = np.arange(8.0) ** 2
    name = "visar_2w.shot"

    def publish(train_id):
        image = xr.DataArray(
            pixels if train_id == 100 else pixels[::-1],
            attrs={
                "recorded_train_id": train_id,
                "trigger_train_id": train_id,
                "train_id_offset": 0,
                "fel_ns": time_axis[2] if with_fel else None,
            },
        )
        evidence = FrameEvidence(payload=(image, time_axis, np.arange(8.0)))
        shot = ShotResult(train_id, run, {}, {"VISAR_2w": evidence}, np.empty(0), None)
        assert "submitted 1 DAMNIT columns" in writer.publish(
            [("shot", shot)], Event(), Event()
        )
        return fragments[-1]

    fragment = publish(100)
    with h5py.File(fragment) as stored:
        png = stored[f".reduced/{name}"][()].tobytes()
        assert f".preview/{name}" not in stored
    with Image.open(BytesIO(png)) as thumbnail:
        rgb = np.asarray(thumbnail.convert("RGB"))
    rows, columns = np.nonzero(np.all(rgb == (231, 106, 255), axis=-1))
    if with_fel:
        assert np.unique(rows).size == rgb.shape[0]
        assert columns.mean() == pytest.approx(rgb.shape[1] * 2.5 / 8, abs=1)
    else:
        assert not rows.size
    with xr.open_dataarray(fragment, group=name, engine="h5netcdf") as stored:
        np.testing.assert_array_equal(stored.values, pixels)
        np.testing.assert_array_equal(stored.Time, time_axis)

    fragment = publish(120)
    with h5py.File(fragment) as stored:
        assert stored[f".reduced/{name}"][()].tobytes() == png
        assert f".preview/{name}" not in stored
    with xr.open_dataset(fragment, group=name, engine="h5netcdf") as stored:
        np.testing.assert_array_equal(stored.shot_100, pixels)
        np.testing.assert_array_equal(stored.shot_120, pixels[::-1])
        if with_fel:
            for tid in (100, 120):
                marks = xmarks.get_annotations(
                    stored[f"shot_{tid}"], validate_coords=True
                )
                assert marks["annotations"][0]["coord"] == f"Time_{tid}"


def test_publisher_submits_context_cells_and_allows_later_processing(
    stages, tmp_path, monkeypatch, proposal_db
):
    proposal = 9876
    database = proposal_db(proposal)
    with DamnitDB.from_dir(database) as db:
        assert not db.variable_names()

    notifications = []
    blocked = Event()
    release = Event()

    def merge_fragment(directory, proposal, run, path):
        assert directory == database
        if not blocked.is_set():
            blocked.set()
            assert release.wait(5)
        path = Path(path)
        with h5py.File(path) as fragment:
            provenance = fragment.attrs["provenance"]
        reduced = extract_data.load_reduced_data(path)
        combine(path, database / "extracted_data" / f"p{proposal}_r{run}.h5")
        with DamnitDB.from_dir(database) as db:
            extract_data.add_to_db(reduced, db, proposal, run, provenance=provenance)
        notifications.append(path)

    monkeypatch.setattr(extract_data, "notify_new_file", merge_fragment)
    calibration = tmp_path / "calibration.toml"
    calibration.write_text("[global]\n[SOP]\n")
    source = (
        "from dipole_views.visar import offset_window, streak_views\n"
        "from dipole_views.profiles import ProfileScope\n"
        "from dipole_views.damnit import DamnitPublisher\n"
        f"visar = streak_views(11658, {str(calibration)!r}, "
        "camera_windows={'SOP': (offset_window(0, 0),)}, "
        "profiles=(ProfileScope(1030, crop=False),))\n"
        "DamnitPublisher(visar.cameras)"
    )
    status = "view#DAMNIT/status"
    send = stages(source, subscriptions=(status,))
    device = VISAR_DEVICES["SOP"]
    stream, key = device["detector"]
    pixels = np.arange(64, dtype=np.uint16).reshape(8, 8)
    camera = {
        f"karabo#{stream.replace(':daqOutput', ':output')}[{key}]": pixels,
        f"karabo#{device['ctrl']}.timeRange": "20 ns",
    }
    scope = "karabo#HED_DIPOLE/SCOPE/PROFILES_1030:ch1.output"
    time_axis = np.arange(10.0)
    assert send(1, 80, 0, {**daq(), f"karabo#{DIPOLE_TRIGGER}": 80}) == {}
    assert send(0, 81, 1, daq()) == {}
    send.set_parameters({"DAMNIT/enabled": True})
    try:
        send(0, 90, 2, {**daq(), **camera, f"karabo#{SHUTTER}": False})
        assert blocked.wait(5)
        send(
            1,
            100,
            3,
            {
                **daq(),
                **camera,
                f"karabo#{SHUTTER}": True,
                f"karabo#{DIPOLE_TRIGGER}": 100,
                f"karabo#{DIPOLE_ENERGY}": 35.0,
                f"karabo#{DIPOLE_DELAY}": 2.5,
            },
        )
        send(
            0,
            101,
            4,
            {
                **daq(),
                scope + "[data.timeAxis]": time_axis,
                scope + "[data.corrected]": 2 * time_axis,
                scope + "[data.trainId]": 101,
                scope + "[data.nr_points]": time_axis.size,
                "karabo#HED_DIPOLE/SCOPE/PROFILES_1030.ch1.timeUnit": "ns",
            },
        )
        send(
            1, 90, 5, {**camera, **daq(state="MONITORING"), f"karabo#{SHUTTER}": False}
        )
        send(0, 100, 6, {**daq(), f"karabo#{DIPOLE_TRIGGER}": 100})
    finally:
        release.set()

    deadline = monotonic() + 10
    seq = 7
    while monotonic() < deadline:
        output = send(1, 101 + seq, seq, daq())
        if len(notifications) == 3 and status in output:
            assert "submitted 1 DAMNIT columns" in output[status]
            break
        seq += 1
        sleep(0.01)
    else:
        pytest.fail(f"Expected three Metro submissions, got {len(notifications)}")

    with DamnitDB.from_dir(database) as db:
        # The GUI has a run row even before DAMNIT supplies its start time.
        assert (
            db.conn.execute(
                "SELECT start_time FROM run_info WHERE proposal=? AND run=7",
                (proposal,),
            ).fetchone()
            is not None
        )
        # The read API lists only runs with a populated start time.
        db.ensure_run(proposal, 7, start_time=1)
    result = damnit.Damnit(database)[7]
    np.testing.assert_array_equal(result["dipole_analysis.triggers"].read(), [100])
    assert result["dipole_analysis.energy"].summary() == 35.0
    assert result["dipole_analysis.delay"].summary() == 2.5
    profile_cell = result["dipole_analysis.profile_1030"]
    np.testing.assert_array_equal(profile_cell.summary(), [time_axis, 2 * time_axis])
    profile = profile_cell.read()
    np.testing.assert_array_equal(profile.recorded_train_id, [101])
    np.testing.assert_array_equal(profile.trainId, [100])
    np.testing.assert_array_equal(profile.time, time_axis)
    np.testing.assert_array_equal(profile.signal, 2 * time_axis)
    keys = result.keys()
    assert {"sop.shot", "sop.reference"} <= set(keys)
    assert result["sop.sweep_time"].summary() == 20

    # Simulate the combiner receiving a later offline submission for the same key.
    damnit.submit(
        proposal,
        7,
        {"dipole_analysis.energy": 36.0},
        provenance="context.py",
    )
    writer = _Writer(proposal, 7)
    output = writer.publish(
        [("dipole", {"trigger_id": 110, "energy": 38.0, "delay": 2.0})],
        Event(),
        Event(),
    )
    assert "kept 1 existing DAMNIT columns" in output
    assert damnit.Damnit(database)[7, "dipole_analysis.energy"].summary() == 36.0
    expected = {"dipole_analysis.energy": 40.0, "legacy_energy": 40.0}
    assert writer._eligible(expected) == {"legacy_energy": 40.0}


@pytest.mark.parametrize("proposal, run", [(9877, 7), (9876, 8), (9876, 7)])
def test_daq_stop_cancels_pending_writes_and_routes_next_acquisition(
    stages, monkeypatch, proposal_db, proposal, run
):
    directory = proposal_db(9876)
    if proposal != 9876:
        directory = proposal_db(proposal)
    next_daq = daq(proposal, run)

    entered = Event()
    release = Event()
    check = _Writer._eligible

    def wait_before_submit(self, cells):
        eligible = check(self, cells)
        if not entered.is_set():
            entered.set()
            assert release.wait(5)
        return eligible

    submissions = []

    def submit(proposal, run, cells, *, provenance, damnit_dir):
        triggers = cells["dipole_analysis.triggers"].data
        submissions.append((proposal, run, list(triggers.values), damnit_dir))

    monkeypatch.setattr(damnit, "submit", submit)
    status = "view#DAMNIT/status"
    send = stages(
        "from dipole_views.damnit import DamnitPublisher\n"
        "@View.Compute_Reduce(name='VISAR/association', hidden=True)\n"
        "def association(): pass\n"
        "DamnitPublisher({})",
        patch=("dipole_views.damnit._Writer._eligible", wait_before_submit),
        subscriptions=(status,),
        parameters={"DAMNIT/enabled": True},
    )

    def shot(tid, seq, controls):
        return send(seq % 2, tid, seq, {**controls, f"karabo#{DIPOLE_TRIGGER}": tid})

    assert "Waiting" in shot(80, 0, daq(state="MONITORING"))[status]
    assert "Waiting" in shot(81, 1, daq(run=0))[status]
    assert "Waiting" in shot(82, 2, daq(proposal=None))[status]
    assert "Waiting" in shot(83, 3, daq(state=None))[status]

    try:
        assert "p009876 r0007" in shot(90, 4, daq())[status]
        assert entered.wait(5)
        shot(91, 5, daq())
        assert "Waiting" in shot(92, 6, daq(state="MONITORING"))[status]
        assert shot(89, 7, daq()) == {}
        assert f"p{proposal:06d} r{run:04d}" in shot(93, 8, next_daq)[status]
    finally:
        release.set()

    deadline = monotonic() + 8
    for seq in range(9, 1000):
        output = send(0, 100 + seq, seq, next_daq)
        if "submitted 3 DAMNIT columns" in output.get(status, ""):
            break
        assert monotonic() < deadline, output
        sleep(0.01)
    else:
        pytest.fail("The new acquisition did not submit")
    assert submissions == [(proposal, run, [93], directory)]
