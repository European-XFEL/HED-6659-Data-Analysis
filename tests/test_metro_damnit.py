from pathlib import Path
from threading import Event
from time import monotonic, sleep

import h5py
import numpy as np
import pytest

damnit = pytest.importorskip("damnit")
pytest.importorskip("metropc.frontend")
pytest.importorskip("xmarks")
if not hasattr(damnit, "submit"):
    pytest.skip("DAMNIT submit is required", allow_module_level=True)

import metropc.euxfel  # noqa: F401
from damnit.backend import extract_data
from damnit.backend.combine import combine
from damnit.backend.db import DamnitDB

from hed_6659.metro.damnit import _Writer
from hed_6659.metro.daq import DAQ_STATE, PROPOSAL_NUMBER, RUN_NUMBER
from hed_6659.metro.visar import DIPOLE_DELAY, DIPOLE_ENERGY, DIPOLE_TRIGGER, SHUTTER
from hed_6659.visar.devices import VISAR_DEVICES


def daq(proposal=9876, run=7, state="ACQUIRING"):
    return {
        f"karabo#{DAQ_STATE}": state,
        f"karabo#{PROPOSAL_NUMBER}": proposal,
        f"karabo#{RUN_NUMBER}": run,
    }


def test_publisher_submits_context_cells_and_allows_later_processing(
    stages, tmp_path, monkeypatch
):
    database = tmp_path / "amore"
    database.mkdir()
    proposal = 9876
    with DamnitDB.from_dir(database, create=True) as db:
        db.metameta["proposal"] = proposal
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
        "from hed_6659.metro.visar import streak_views\n"
        "from hed_6659.metro.profiles import ProfileScope\n"
        "from hed_6659.metro.damnit import DamnitPublisher\n"
        "from hed_6659.visar import OffsetWindow\n"
        f"visar = streak_views(11658, {str(calibration)!r}, "
        "camera_windows={'SOP': (OffsetWindow(0, 0),)}, "
        "profiles=(ProfileScope(1030, crop=False),))\n"
        "DamnitPublisher(visar.cameras)"
    )
    status = "view#DAMNIT/status"
    send = stages(
        source,
        subscriptions=(status,),
        parameters={"DAMNIT/directory": str(database)},
    )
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
    profile = result["dipole_analysis.profile_1030"].read()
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
        damnit_dir=database,
    )
    writer = _Writer(proposal, 7, database)
    output = writer.publish(
        [("dipole", {"trigger_id": 110, "energy": 38.0, "delay": 2.0})],
        Event(),
        Event(),
    )
    assert "kept 1 existing DAMNIT columns" in output
    assert damnit.Damnit(database)[7, "dipole_analysis.energy"].summary() == 36.0
    expected = {"dipole_analysis.energy": 40.0, "legacy_energy": 40.0}
    assert writer._eligible(expected) == {"legacy_energy": 40.0}


def test_daq_stop_cancels_pending_writes_and_routes_next_proposal(
    stages, tmp_path, monkeypatch
):
    from damnit import api

    for proposal in (9876, 9877):
        directory = tmp_path / str(proposal) / "usr/Shared/amore"
        directory.mkdir(parents=True)
        with DamnitDB.from_dir(directory, create=True) as db:
            db.metameta["proposal"] = proposal
    monkeypatch.setattr(api, "find_proposal", lambda proposal: tmp_path / str(proposal))

    entered = Event()
    release = Event()
    check = _Writer._eligible

    def wait_before_submit(self, cells):
        eligible = check(self, cells)
        if self.proposal == 9876:
            entered.set()
            assert release.wait(5)
        return eligible

    monkeypatch.setattr(_Writer, "_eligible", wait_before_submit)
    submissions = []

    def submit(proposal, run, cells, *, provenance, damnit_dir):
        triggers = cells["dipole_analysis.triggers"].data
        submissions.append((proposal, run, list(triggers.values), damnit_dir))

    monkeypatch.setattr(damnit, "submit", submit)
    status = "view#DAMNIT/status"
    send = stages(
        "from hed_6659.metro.damnit import DamnitPublisher\n"
        "@View.Compute_Reduce(name='VISAR/association', hidden=True)\n"
        "def association(): pass\n"
        "DamnitPublisher({})",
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
        assert "p009877 r0007" in shot(93, 8, daq(proposal=9877))[status]
    finally:
        release.set()

    deadline = monotonic() + 8
    for seq in range(9, 1000):
        output = send(0, 100 + seq, seq, daq(proposal=9877))
        if "submitted 3 DAMNIT columns" in output.get(status, ""):
            break
        assert monotonic() < deadline, output
        sleep(0.01)
    else:
        pytest.fail("The new acquisition did not submit")
    assert submissions == [(9877, 7, [93], tmp_path / "9877/usr/Shared/amore")]
