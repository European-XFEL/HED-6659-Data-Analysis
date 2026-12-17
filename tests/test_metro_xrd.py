from itertools import count
from threading import Event
from time import monotonic

import numpy as np
import pytest

pytest.importorskip("metropc.frontend")
import metropc.euxfel  # noqa: F401
from dipole_views.daq import DAQ_STATE, PROPOSAL_NUMBER
from dipole_views.visar import (
    DIPOLE_ENERGY,
    DIPOLE_TRIGGER,
    FEL_TRAINS,
    FEL_TRIGGER,
    RUN_NUMBER,
    SHUTTER,
    SHUTTER_BITS,
)
from metropc.frontend import Context
from metropc.stage import ReduceContext
from pyFAI.detectors import Detector
from pyFAI.integrator.azimuthal import AzimuthalIntegrator

from dipole_analysis.visar.devices import VISAR_DEVICES
from dipole_analysis.xrd.varex import XRDGeometry
from tests.conftest import CONTEXT

HED_CONTEXT = CONTEXT.with_name("context.py")
CAMERAS = ("KEPLER1", "VISAR_1w", "VISAR_2w")
MASTER_PPU = "HED_PLAYGROUND/MDL/MASTER_TIMER_PPU.sequenceStart"
PREFIX = "view#VAREX/"
PANEL = "karabo#HED_EXP_VAREX/CAM/{}:daqOutput[data.image.pixels]"
DIRECT_PANEL = "karabo#HED_EXP_VAREX/CAM/{}:output[data.image.pixels]"


def test_hed_context_uses_live_instruments_without_a_proposal():
    ctx = Context(HED_CONTEXT.read_text(), path=str(HED_CONTEXT), event_alias="train")
    assert "instrument_setup" not in ctx.parameters
    assert {v.split("/")[0] for v in ctx.views if v.endswith("/rawData")} == set(
        CAMERAS
    )
    for camera in CAMERAS:
        source, key = VISAR_DEVICES[camera]["detector"]
        live = source.replace(":daqOutput", ":output")
        assert (
            str(ctx.views[f"{camera}/frame"].args["image"]) == f"karabo#{live}[{key}]"
        )
        assert f"{camera}/breakout" in ctx.views
    for number in (1, 2):
        path = ctx.views["VAREX/event"].args[f"panel{number}"]
        assert (
            str(path) == PANEL.format(number) + f"@HED_DAQ_DATA/VAREX/{number}:output"
        )
    assert {
        "DAQ/acquisition",
        "DAMNIT/status",
        "triggerFEL",
        "triggerDipole",
        "dipoleEnergy",
        "dipoleDelay",
        "VAREX/shockFraction",
    } <= ctx.views.keys()
    assert not ctx.parameters["DAMNIT/enabled"]
    assert "DAMNIT/directory" not in ctx.parameters
    assert ctx.parameters["VAREX/downsample"] == 4
    assert ctx.parameters["varex_direct"] is False


@pytest.mark.parametrize("path", [HED_CONTEXT, CONTEXT])
@pytest.mark.parametrize("replay", [False, True])
def test_varex_direct_paths_are_live_only(path, replay, tmp_path):
    params = {"varex_direct": True}
    if path == CONTEXT:
        calibration = tmp_path / "synthetic.toml"
        calibration.write_text("[global]\n[KEPLER1]\n[KEPLER2]\n[SOP]\n[VISAR_1w]\n")
        params.update(instrument_setup=6659, calibration_file=str(calibration))
    if replay:
        params.update(proposal=9316, replay_run=30)
    ctx = Context(
        path.read_text(),
        path=str(path),
        event_alias="train",
        features=["replay"] if replay else [],
        parameters=params,
    )
    expected = PANEL if replay else DIRECT_PANEL
    for view in ("VAREX/event", "VAREX/darkStatus"):
        for number in (1, 2):
            source = ctx.views[view].args[f"panel{number}"]
            assert str(source) == expected.format(number)


def test_hed_replay_matches_all_cameras_and_corrects_both_panels(stages):
    sample = "HED_TEST/MDL/POSITION.sample"
    shots = [f"view#{camera}/shot" for camera in CAMERAS]
    send = stages(
        HED_CONTEXT.read_text(),
        features=("replay",),
        parameters={
            "proposal": 9876,
            "replay_run": 7,
            "sample_source": sample,
            # The synthetic images use native pixels and no detector calibration.
            "visar_calibration_file": "",
            "varex_calibration_file": "",
            # The last camera frame arrives two trains after the trigger.
            "kepler1_offsets": [1, 1],
            "visar_1w_offsets": [0, 2],
            "visar_2w_offsets": [0, 1],
        },
        subscriptions=(
            *shots,
            PREFIX + "shot/varex1",
            PREFIX + "shot/varex2",
            PREFIX + "shot/intensity",
            "view#info/VISAR",
        ),
    )
    dark = np.full((8, 10), 20, dtype=np.uint16)
    pattern = np.arange(dark.size, dtype=np.uint16).reshape(dark.shape)
    send(0, 100, 0, event(100, panel1=dark, panel2=dark + 2))
    trigger = event(101, panel1=dark + pattern, panel2=dark + 1, shot=True)
    out = send(1, 101, 1, {**trigger, f"karabo#{sample}": "foil"})
    assert PREFIX + "shot/intensity" not in out
    for number, signal in ((1, pattern[::4, ::4]), (2, -1)):
        panel = out[PREFIX + f"shot/varex{number}"]
        np.testing.assert_array_equal(panel, signal)
        np.testing.assert_array_equal(panel["Row [px]"], [0, 4])
        np.testing.assert_array_equal(panel["Column [px]"], [0, 4, 8])
        assert panel.attrs["sample"] == "foil"
        assert panel.attrs["proposal"] == 9876
        assert panel.attrs["run_number"] == 7

    def frame(camera):
        source, key = VISAR_DEVICES[camera]["detector"]
        return {f"karabo#{source}[{key}]": dark}

    send(0, 102, 2, {**frame("KEPLER1"), **frame("VISAR_2w")})
    out = send(1, 103, 3, frame("VISAR_1w"))
    for name in shots:
        assert out[name].dims == ("Row [px]", "Column [px]")
        assert out[name].attrs["trigger_train_id"] == 101
        assert out[name].attrs["sample"] == "foil"
    assert "VAREX2 available (1 darks)" in out["view#info/VISAR"]


def test_replay_parameters_select_instrument_setup_independently_of_proposal(tmp_path):
    calibration = tmp_path / "calibration.toml"
    calibration.write_text("[global]\n[KEPLER1]\n[KEPLER2]\n[SOP]\n[VISAR_1w]\n")
    ctx = Context(
        CONTEXT.read_text(),
        path=str(CONTEXT),
        event_alias="train",
        features=["replay"],
        parameters={
            "instrument_setup": 6659,
            "proposal": 9876,
            "replay_run": 1111,
            "calibration_file": str(calibration),
        },
    )
    assert {
        "KEPLER2/shot",
        "VAREX/preshot/cake",
        "VAREX/shockFraction",
    } <= ctx.views.keys()
    assert "DiPOLE/515nm/CH1/profile" not in ctx.views
    assert str(ctx.views["VAREX/event"].args["panel1"]) == PANEL.format(1)
    assert str(ctx.views["VAREX/event"].args["panel2"]) == PANEL.format(2)
    assert ctx.parameters["proposal"] == 9876
    assert ctx.parameters["VAREX/downsample"] == 4
    assert "DAMNIT/status" not in ctx.views


def event(
    tid, *, live=False, run=7, panel1=None, panel2=None, preshot=False, shot=False
):
    paths = {
        f"karabo#{MASTER_PPU}": tid if preshot else 0,
        f"karabo#{DIPOLE_TRIGGER}": tid if shot else 0,
        f"karabo#{FEL_TRIGGER}": 0,
        f"karabo#{FEL_TRAINS}": 1,
        f"karabo#{SHUTTER}": False,
    }
    if live:
        paths[f"karabo#{RUN_NUMBER}"] = run
    for index, pixels in enumerate((panel1, panel2), start=1):
        if pixels is not None:
            path = PANEL.format(index)
            if live:
                path += f"@HED_DAQ_DATA/VAREX/{index}:output"
            paths[path] = pixels
    return paths


def test_live_dark_status_distinguishes_missing_frames_and_shutter_state(stages):
    status = PREFIX + "darkStatus"
    send = stages(
        HED_CONTEXT.read_text(),
        parameters={"visar_calibration_file": "", "varex_calibration_file": ""},
        subscriptions=(status,),
    )
    pixels = np.full((2, 3), 10, dtype=np.uint16)

    def train(tid, bits, **panels):
        data = event(tid, live=True, run=0, **panels)
        del data[f"karabo#{SHUTTER}"]
        data[f"karabo#{SHUTTER_BITS}"] = bits
        return send(tid % 2, tid, tid - 100, data)[status]

    idle = train(100, 4130)
    assert "VAREX1 missing frame" in idle
    assert "VAREX2 missing frame" in idle
    blocked = train(101, 34, panel1=pixels, panel2=pixels)
    assert "shutter open" in blocked
    assert "isOpened=None" in blocked
    assert "switch=34" in blocked
    assert blocked.count("no dark") == 2
    partial = train(102, 4130, panel1=pixels)
    assert "shutter closed" in partial
    assert "VAREX1 frame received, last dark 102" in partial
    assert "VAREX2 missing frame, no dark" in partial
    both = train(103, 4130, panel1=pixels, panel2=pixels)
    assert both.count("last dark 103") == 2
    stopped = train(104, 4130)
    assert stopped.count("missing frame, last dark 103") == 2
    unknown = train(105, 0, panel1=pixels, panel2=pixels)
    assert "shutter unknown" in unknown
    assert unknown.count("last dark 103") == 2


@pytest.mark.parametrize("direct", [False, True])
def test_varex_direct_shutter_wins_over_conflicting_switch(stages, direct):
    status = PREFIX + "darkStatus"
    shot = PREFIX + "shot/"
    send = stages(
        HED_CONTEXT.read_text(),
        parameters={
            "visar_calibration_file": "",
            "varex_calibration_file": "",
            "varex_direct": direct,
        },
        subscriptions=(status, shot + "status", shot + "varex1", shot + "varex2"),
    )
    start = 2826972830

    def train(seq, opened, bits, value, *, trigger=False):
        tid = start + seq
        pixels = np.full((2, 3), value, dtype=np.uint16)
        if direct:
            data = event(tid, live=True, shot=trigger)
            data[DIRECT_PANEL.format(1)] = pixels
            data[DIRECT_PANEL.format(2)] = pixels + 1
        else:
            data = event(tid, live=True, panel1=pixels, panel2=pixels + 1, shot=trigger)
        data[f"karabo#{SHUTTER}"] = opened
        data[f"karabo#{SHUTTER_BITS}"] = bits
        return send(seq % 2, tid, seq, data)

    closed = train(0, False, 34, 10)[status]
    assert "shutter closed" in closed
    assert "isOpened=False" in closed and "switch=34" in closed
    assert closed.count(f"last dark {start}") == 2
    opened = train(1, True, 4130, 100)[status]
    assert "shutter open" in opened
    assert opened.count(f"last dark {start}") == 2
    out = train(2, True, 34, 50, trigger=True)
    seq = 3
    deadline = monotonic() + 3
    while shot + "status" not in out and monotonic() < deadline:
        out = train(seq, True, 34, 50)
        seq += 1
    for name in ("varex1", "varex2"):
        image = out[shot + name]
        np.testing.assert_array_equal(image, [[40]])
        assert tuple(image.attrs["dark_train_ids"]) == (start,)


def test_live_triggers_follow_only_the_master_timers(stages):
    status = PREFIX + "triggerStatus"
    fel = "view#triggerFEL"
    shot = "view#triggerDipole"
    sequences = count()
    send = stages(
        HED_CONTEXT.read_text(),
        parameters={"visar_calibration_file": "", "varex_calibration_file": ""},
        subscriptions=(status, fel, shot),
    )

    def train(tid, *, master=None, ppu=0, dipole=None):
        controls = {
            f"karabo#{RUN_NUMBER}": 7,
            f"karabo#{PROPOSAL_NUMBER}": 9316,
            f"karabo#{DAQ_STATE}": "ACQUIRING",
            f"karabo#{FEL_TRIGGER}": ppu,
            f"karabo#{FEL_TRAINS}": 1,
        }
        if master is not None:
            controls[f"karabo#{MASTER_PPU}"] = master
        if dipole is not None:
            controls[f"karabo#{DIPOLE_TRIGGER}"] = dipole
        seq = next(sequences)
        return send(seq % 2, tid, seq, controls)

    for tid, master in [(100, None), (101, 99)]:
        out = train(tid, master=master, ppu=tid, dipole=0)
        assert fel not in out and shot not in out
        assert "No preshot" in out[status]

    out = train(102, master=102)
    assert out[fel] == 102 and shot not in out
    assert "captured preshot 102" in out[status]
    out = train(103, dipole=103)
    assert out[shot] == 103 and fel not in out
    assert "captured shot 103" in out[status]
    out = train(104, master=104, dipole=104)
    assert "captured shot 104" in out[status]
    assert "captured preshot 102" in out[status]

    train(105, master=106)
    assert "captured preshot 106" in train(106)[status]
    gap = train(108, master=107)[status]
    assert "Waiting for preshot 107 (train gap 106 to 108)" in gap
    assert "Missed preshot 107" in train(109, dipole=109)[status]


@pytest.fixture
def small_geometry(monkeypatch):
    # Use small integration grids so the test exercises the Metro wire format
    # and shared pyFAI processing without sending a full-size cake.
    ai = AzimuthalIntegrator(
        dist=0.1,
        poni1=0.00015,
        poni2=0.00015,
        wavelength=1e-10,
        detector=Detector(pixel1=1e-4, pixel2=1e-4, max_shape=(4, 3)),
    )
    integrate1d, integrate2d = ai.integrate1d, ai.integrate2d
    monkeypatch.setattr(
        ai, "integrate1d", lambda data, npt, **kw: integrate1d(data, 4, **kw)
    )
    monkeypatch.setattr(
        ai,
        "integrate2d",
        lambda data, npt, npt_azim, **kw: integrate2d(data, 4, 3, **kw),
    )

    class Projection:
        def project(self, panels):
            return panels["Varex1"] + panels["Varex2"]

    geometry = XRDGeometry(poni=ai, projection=Projection())
    monkeypatch.setattr(XRDGeometry, "from_config", lambda path: geometry)

    return geometry, integrate1d, integrate2d


@pytest.mark.parametrize("proposal", [6659, 9316])
def test_replay_integrates_and_pairs_two_distributed_exposures(
    stages, small_geometry, monkeypatch, tmp_path, proposal
):
    # Model queued trains reaching the reducer after a slow file-replay integration.
    check_arrival = ReduceContext.is_event_in_time

    def delayed_arrival(self, data, late_key, early_key):
        if data.get("internal#sequence_id", 0) > 0 and early_key == "pool_departure":
            data["internal#pool_departure"] -= 10
        return check_arrival(self, data, late_key, early_key)

    monkeypatch.setattr(ReduceContext, "is_event_in_time", delayed_arrival)
    _, integrate1d, integrate2d = small_geometry
    measures = (
        "trainId",
        "varex1",
        "varex2",
        "projection",
        "intensity",
        "sigma",
        "count",
        "cake",
        "cakeCount",
    )
    views = [f"{kind}/{name}" for kind in ("preshot", "shot") for name in measures]
    views += ["shockFraction", "scaledPreshot", "shotVsScaledPreshot", "difference"]
    calibration = tmp_path / "synthetic.toml"
    calibration.write_text("[global]\n[KEPLER1]\n[VISAR_1w]\n[VISAR_2w]\n")
    send = stages(
        HED_CONTEXT.read_text(),
        features=("replay",),
        parameters={
            "proposal": proposal,
            "replay_run": 7,
            "visar_calibration_file": str(calibration),
            "varex_calibration_file": "small.toml",
            "VAREX/downsample": 2,
            # Finalize the VISAR summary on the same train as the exposure.
            **{f"{camera.lower()}_offsets": [0, 0] for camera in CAMERAS},
        },
        subscriptions=[*(PREFIX + name for name in views), "view#info/VISAR"],
    )

    dark = np.full((3, 4), 20, dtype=np.uint16)
    pattern = 2 * np.arange(1, 13, dtype=np.uint16).reshape(3, 4)
    # A 1/30 update from 19 to 49 gives a dark of 20.
    send(0, 100, 0, event(100, panel1=dark - 1, panel2=dark))
    send(1, 101, 1, event(101, panel1=dark + 29, panel2=dark))
    exposures = {}
    for worker, (kind, tid, scale) in enumerate(
        (("preshot", 102, 2), ("shot", 103, 1))
    ):
        panel1 = scale * pattern
        panel2 = scale * np.flipud(pattern)
        out = send(
            worker,
            tid,
            worker + 2,
            event(
                tid,
                panel1=dark + panel1,
                panel2=dark + panel2,
                preshot=True,
                shot=kind == "shot",
            ),
        )
        prefix = PREFIX + kind + "/"
        assert out[prefix + "trainId"] == tid
        other = "shot" if kind == "preshot" else "preshot"
        assert PREFIX + other + "/trainId" not in out
        for index, values in ((1, panel1), (2, panel2)):
            frame = out[prefix + f"varex{index}"]
            np.testing.assert_array_equal(frame, values[::2, ::2])
            assert tuple(frame.attrs["dark_train_ids"]) == (100, 101)
            assert frame.attrs["run_number"] == 7
        if proposal == 6659:
            projection = panel1.T + panel2[::-1, ::-1].T
        else:
            projection = panel1 + panel2[::-1, ::-1]
        np.testing.assert_array_equal(out[prefix + "projection"], projection)
        options = {
            "unit": "q_A^-1",
            "correctSolidAngle": False,
            "polarization_factor": 0,
        }
        expected = integrate1d(
            projection.astype(float), 4, error_model="poisson", **options
        )
        cake = integrate2d(projection.astype(float), 4, 3, **options)
        for field in ("intensity", "sigma", "count"):
            curve = out[prefix + field]
            np.testing.assert_array_equal(curve, getattr(expected, field))
            np.testing.assert_array_equal(curve.coords[curve.dims[0]], expected.radial)
        image = out[prefix + "cake"]
        np.testing.assert_array_equal(image, cake.intensity)
        coverage = out[prefix + "cakeCount"]
        np.testing.assert_array_equal(coverage, cake.count)
        assert coverage.coords.equals(image.coords)
        np.testing.assert_array_equal(image.coords[image.dims[0]], cake.azimuthal)
        np.testing.assert_array_equal(image.coords[image.dims[1]], cake.radial)
        exposures[kind] = out[prefix + "intensity"]
        if kind == "preshot":
            assert PREFIX + "shockFraction" not in out
            assert PREFIX + "shotVsScaledPreshot" not in out
    fraction = out[PREFIX + "shockFraction"]
    assert fraction == pytest.approx(0.5, abs=1e-5)
    scaled = out[PREFIX + "scaledPreshot"]
    assert scaled.attrs["preshot_train_id"] == 102
    assert scaled.attrs["shot_train_id"] == 103
    np.testing.assert_array_equal(scaled, fraction * exposures["preshot"])
    overlay = out[PREFIX + "shotVsScaledPreshot"]
    q = scaled.dims[0]
    assert overlay.dims == ("Trace", q)
    assert overlay.Trace.values.tolist() == ["Shot", "Scaled preshot"]
    np.testing.assert_array_equal(overlay[q], scaled[q])
    np.testing.assert_array_equal(overlay.sel(Trace="Shot"), exposures["shot"])
    np.testing.assert_array_equal(overlay.sel(Trace="Scaled preshot"), scaled)
    assert overlay.attrs["preshot_train_id"] == 102
    assert overlay.attrs["shot_train_id"] == 103
    assert overlay.attrs["multiplier"] == fraction
    html = out["view#info/VISAR"]
    assert "VAREX1 available (2 darks), VAREX2 available (2 darks)" in html
    assert "Preshot train 102 · Scale ×0.5000" in html
    np.testing.assert_array_equal(
        out[PREFIX + "difference"], exposures["shot"] - scaled
    )

    # The next replay lap reuses the train IDs and has its own dark correction.
    send.set_parameters({"VAREX/downsample": 1})
    send(1, 100, 4, event(100, panel1=dark + 10, panel2=dark + 10))
    out = send(
        0, 103, 5, event(103, panel1=dark + 10 + pattern, panel2=dark + 10, shot=True)
    )
    assert out[PREFIX + "shot/trainId"] == 103
    assert tuple(out[PREFIX + "shot/varex1"].attrs["dark_train_ids"]) == (100,)
    np.testing.assert_array_equal(out[PREFIX + "shot/varex1"], pattern)
    assert PREFIX + "shockFraction" not in out
    assert PREFIX + "shotVsScaledPreshot" not in out
    assert "VAREX1 available (1 darks)" in out["view#info/VISAR"]
    assert "No fitted preshot" in out["view#info/VISAR"]


def test_live_integration_leaves_other_trains_free_and_preserves_runs(
    stages, small_geometry, monkeypatch
):
    geometry, _, _ = small_geometry
    started, release = Event(), Event()
    project = geometry.projection.project

    def wait_for_release(panels):
        started.set()
        if not release.wait(5):
            raise TimeoutError(
                "Metro did not process the next trains during integration"
            )
        return project(panels)

    monkeypatch.setattr(geometry.projection, "project", wait_for_release)
    submitted = []

    def collect_xrd(self, observations, cancelled, shutdown):
        for kind, value in observations:
            if kind == "xrd":
                result, _ = value
                submitted.append((self.proposal, self.run, result))
        return f"r{self.run}: submitted"

    views = ("runNumber", "trainId", "varex1", "varex2", "intensity")
    subscriptions = [
        PREFIX + f"{role}/{name}" for role in ("preshot", "shot") for name in views
    ]
    send = stages(
        HED_CONTEXT.read_text(),
        parameters={"varex_calibration_file": "small.toml"},
        patch=("dipole_views.damnit._Writer.publish", collect_xrd),
        subscriptions=[
            *subscriptions,
            PREFIX + "shockFraction",
            "view#dipoleEnergy",
            "view#DAMNIT/status",
        ],
    )

    def train(tid, run, *, proposal=9876, **inputs):
        controls = {
            f"karabo#{DAQ_STATE}": "ACQUIRING",
            f"karabo#{PROPOSAL_NUMBER}": proposal,
            f"karabo#{DIPOLE_ENERGY}": tid,
        }
        controls.update(event(tid, live=True, run=run, **inputs))
        out = send(tid % 2, tid, tid - 50, controls)
        assert out.pop("view#dipoleEnergy") == tid
        out.pop("view#DAMNIT/status", None)
        return out

    dark = np.full((3, 4), 20, dtype=np.uint16)
    try:
        assert train(50, 7, panel1=dark, panel2=dark) == {}
        assert train(51, 7, panel1=dark + 12, panel2=dark + 12, preshot=True) == {}
        assert started.wait(5)

        assert train(52, 7, panel1=dark + 6, panel2=dark + 6, shot=True) == {}
        # Reuse run 7 in a different proposal while the old results are queued.
        assert train(53, 7, proposal=9877, panel1=dark + 60, panel2=dark + 60) == {}
        assert (
            train(54, 7, proposal=9877, panel1=dark + 64, panel2=dark + 64, shot=True)
            == {}
        )
        # A new acquisition in the same proposal keeps both running darks.
        # Only VAREX 2 receives a new closed-shutter frame.
        assert train(55, 9, proposal=9877, panel2=dark + 30) == {}
        assert train(56, 9, proposal=9877, panel1=dark, panel2=dark, shot=True) == {}
        send.set_parameters({"DAMNIT/enabled": True})
    finally:
        release.set()

    completed = []
    tid = 57
    deadline = monotonic() + 5
    while len(completed) < 4 and monotonic() < deadline:
        out = train(tid, 9, proposal=9877)
        if out:
            completed.append(out)
        tid += 1
    assert len(completed) == 4
    first, paired, next_run, carried = completed
    for out, role, run, tag in (
        (first, "preshot", 7, 51),
        (paired, "shot", 7, 52),
        (next_run, "shot", 7, 54),
        (carried, "shot", 9, 56),
    ):
        assert out[PREFIX + role + "/runNumber"] == run
        assert out[PREFIX + role + "/trainId"] == tag
    assert paired[PREFIX + "shockFraction"] == pytest.approx(0.5, abs=1e-5)
    assert PREFIX + "shockFraction" not in next_run
    for field in ("varex1", "varex2"):
        frame = next_run[PREFIX + "shot/" + field]
        np.testing.assert_array_equal(frame, [[4]])
        assert frame.attrs["train_id"] == 54
        assert frame.attrs["proposal"] == 9877
        assert tuple(frame.attrs["dark_train_ids"]) == (53,)
    assert PREFIX + "shot/intensity" in carried
    assert PREFIX + "shockFraction" not in carried
    np.testing.assert_allclose(carried[PREFIX + "shot/varex1"], [[-60]])
    np.testing.assert_allclose(carried[PREFIX + "shot/varex2"], [[-59]])
    while not submitted and monotonic() < deadline:
        train(tid, 9, proposal=9877)
        tid += 1
    [(proposal, run, result)] = submitted
    assert (proposal, run, result.proposal, result.train_id) == (9877, 9, 9877, 56)
    np.testing.assert_allclose(result.panels["VAREX2"].image, -59)


@pytest.mark.parametrize("arm2_offset", [0, 1])
def test_live_patient_camera_train_can_overtake_dipole_trigger(stages, arm2_offset):
    from metropc.buffer import EventBuffer

    # Runs 49 and 53 had HAM at T. In 50 and 51 all streaks were at T+1.
    trigger = 2827414860
    views = [f"view#{name}/shot" for name in CAMERAS]
    send = stages(
        HED_CONTEXT.read_text(),
        parameters={"visar_calibration_file": "", "varex_calibration_file": ""},
        subscriptions=(
            *views,
            "view#VISAR/triggerTrainId",
            PREFIX + "shot/varex1",
            PREFIX + "shot/varex2",
            PREFIX + "triggerStatus",
        ),
    )
    inputs = {}
    for camera in CAMERAS:
        source, key = VISAR_DEVICES[camera]["detector"]
        live = source.replace(":daqOutput", ":output")
        inputs[f"karabo#{live}[{key}]"] = arm2_offset if camera == "VISAR_2w" else 1
    panels = {PANEL.format(i) + f"@HED_DAQ_DATA/VAREX/{i}:output" for i in (1, 2)}
    buffer = EventBuffer.by_strategy("patient", panels | inputs.keys(), 20)
    pixels = np.full((8, 8), 10, dtype=np.uint16)
    dispatched = []
    shots = []
    images = []
    # PATIENT expires events in first-arrival order. Model the HAM frame
    # arriving two train periods before the DAQ panels for the same tag.
    for offset in range(-25, 35):
        now = trigger + offset
        for name in panels:
            buffer.add_input(now - 2, name, pixels + (40 if offset == 2 else 0), now)
        for name, tag_offset in inputs.items():
            lag = 0 if "HAM_STREAK" in name else 2
            if offset == tag_offset + lag:
                buffer.add_input(trigger + tag_offset, name, pixels, now)
        for tag, data in buffer.ready_events(now):
            seq = len(dispatched)
            dispatched.append(tag)
            controls = event(tag, live=True, run=50)
            controls[f"karabo#{DIPOLE_TRIGGER}"] = trigger
            controls[f"karabo#{DIPOLE_ENERGY}"] = 33.25 if tag == trigger else 0
            controls[f"karabo#{DAQ_STATE}"] = "ACQUIRING"
            controls[f"karabo#{PROPOSAL_NUMBER}"] = 9316
            controls[f"karabo#{SHUTTER}"] = trigger <= tag < trigger + 5
            out = send(seq % 2, tag, seq, {**controls, **data})
            if "view#VISAR/triggerTrainId" in out:
                shots.append(out)
            if PREFIX + "shot/varex1" in out:
                images.append(out)
    assert (dispatched.index(trigger + 1) < dispatched.index(trigger)) == bool(
        arm2_offset
    )
    assert (len(shots), len(images)) == (1, 1)
    assert shots[0]["view#VISAR/triggerTrainId"] == trigger
    for name in views:
        attrs = shots[0][name].attrs
        assert attrs["trigger_train_id"] == trigger
        assert attrs["recorded_train_id"] == trigger + (
            arm2_offset if "VISAR_2w" in name else 1
        )
        assert attrs["dipole_energy_j"] == 33.25
    for number in (1, 2):
        image = images[0][PREFIX + f"shot/varex{number}"]
        assert image.attrs["train_id"] == trigger
        assert image.attrs["run_number"] == 50
        np.testing.assert_array_equal(image, 40)


def test_live_results_survive_dropped_publication_trains(stages, monkeypatch):
    from dipole_views.xrd_stream import XRDStream

    started, release = Event(), Event()
    analyze = XRDStream.analyze

    def wait_for_drop(self, capture):
        started.set()
        assert release.wait(5)
        return analyze(self, capture)

    check_arrival = ReduceContext.is_event_in_time

    def delay_reduce(self, data, late_key, early_key):
        if data.get("internal#train_id") == 105 and early_key == "pool_departure":
            data["internal#pool_departure"] -= 10
        return check_arrival(self, data, late_key, early_key)

    monkeypatch.setattr(ReduceContext, "is_event_in_time", delay_reduce)
    visar, xrd = "view#VISAR/triggerTrainId", PREFIX + "shot/trainId"
    send = stages(
        HED_CONTEXT.read_text(),
        parameters={"visar_calibration_file": "", "varex_calibration_file": ""},
        subscriptions=(visar, xrd),
        patch=("dipole_views.xrd_stream.XRDStream.analyze", wait_for_drop),
    )

    def train(tid, state="done"):
        data = event(tid, live=True, shot=tid == 100)
        data[f"karabo#{DAQ_STATE}"] = "ACQUIRING"
        data[f"karabo#{PROPOSAL_NUMBER}"] = 9316
        if state == "dropped_overdue_pool":
            data["internal#frontend_queued"] = 0.0
        return send(tid % 2, tid, -1, data, expected_state=state)

    try:
        assert train(100) == {}
        assert started.wait(5)
        # Deliver an empty camera train while the VAREX result is still held.
        assert train(101) == {}
    finally:
        release.set()
    assert train(104, "dropped_overdue_pool") == {}
    assert train(105, "dropped_overdue_reduce") == {}
    assert train(106) == {visar: 100, xrd: 100}
    assert train(107) == {}


@pytest.mark.parametrize("limit", [1.0, 2.0])
def test_live_transfer_limit_and_drop_counters(stages, monkeypatch, limit):
    from metropc.stage import PoolContext

    for stage, train, key in (
        (PoolContext, 102, "frontend_queued"),
        (ReduceContext, 103, "pool_departure"),
    ):
        check = stage.is_event_in_time

        def delayed(self, data, late, early, *, train=train, key=key, check=check):
            if data["internal#train_id"] == train and early == key:
                data[f"internal#{early}"] = data[f"internal#{late}"] - 1.0138
            return check(self, data, late, early)

        monkeypatch.setattr(stage, "is_event_in_time", delayed)

    status = "view#Metro/transferStatus"
    params = {"visar_calibration_file": "", "varex_calibration_file": ""}
    if limit == 1:
        params["transfer_timeout_s"] = limit
    send = stages(HED_CONTEXT.read_text(), parameters=params, subscriptions=(status,))
    for seq in range(5):
        tid = 100 + seq
        state = "done"
        if limit == 1 and tid in (102, 103):
            state = "dropped_overdue_pool" if tid == 102 else "dropped_overdue_reduce"
        out = send(seq % 2, tid, seq, event(tid, live=True), expected_state=state)
    n = int(limit == 1)
    assert f"Pool timeouts {n} · Reduce timeouts {n}" in out[status]
    assert f"Limit {limit:g} s" in out[status]
    if n:
        assert "Last timeout at reduce on train 103" in out[status]


def test_early_camera_frames_require_their_own_trigger_and_run(stages):
    shot = "view#VISAR_2w/shot"
    summary = "view#VISAR/shotSummary"
    status = PREFIX + "triggerStatus"
    source, key = VISAR_DEVICES["VISAR_2w"]["detector"]
    path = f"karabo#{source.replace(':daqOutput', ':output')}[{key}]"
    send = stages(
        HED_CONTEXT.read_text(),
        parameters={"visar_calibration_file": "", "varex_calibration_file": ""},
        subscriptions=(shot, summary, status),
    )

    def train(tid, trigger, run, frame=False):
        data = event(tid, live=True, run=run)
        data[f"karabo#{DIPOLE_TRIGGER}"] = trigger
        if frame:
            data[path] = np.ones((8, 8), dtype=np.uint16)
        return send(tid % 2, tid, -1, data)

    train(99, 100, 50)
    assert "Waiting for shot 100" in train(101, 100, 50, frame=True)[status]
    missed = train(107, 100, 50)
    assert "Missed shot 100" in missed[status]
    assert shot not in missed and summary not in missed

    train(201, 200, 50, frame=True)
    train(200, 200, 51)
    train(201, 200, 51)
    changed = train(207, 200, 51)
    assert "VISAR_2w missing" in changed[summary]
    assert shot not in changed

    train(301, 300, 51, frame=True)
    train(300, 300, 51, frame=True)
    train(301, 300, 51, frame=True)
    ambiguous = train(307, 300, 51)
    assert "VISAR_2w ambiguous" in ambiguous[summary]
    assert shot not in ambiguous

    # T+20 must not expire T+1 even if T itself arrives after both.
    train(401, 400, 51, frame=True)
    train(420, 400, 51, frame=True)
    train(402, 400, 51)
    train(400, 400, 51)
    assert train(405, 400, 51)[shot].attrs["recorded_train_id"] == 401


@pytest.mark.parametrize(
    "run, trigger, first, ahead",
    [(113, 2827695939, -1, 1), (122, 2827718448, -8, 12)],
)
def test_live_preshot_arriving_after_later_panel_train(
    stages, monkeypatch, run, trigger, first, ahead
):
    from dipole_views.xrd_stream import XRDStream

    # A context reload must replace the worker's previous capture logic.
    def stale_capture(*args, **kwargs):
        pytest.fail("Metro reused the previous context's XRDStream")

    monkeypatch.setattr(XRDStream, "capture", stale_capture)
    status = PREFIX + "triggerStatus"
    preshot = PREFIX + "preshot/"
    published = []

    def collect(self, observations, cancelled, shutdown):
        for kind, value in observations:
            if kind == "xrd":
                result, _ = value
                published.append((self.proposal, self.run, result.train_id))

    send = stages(
        HED_CONTEXT.read_text(),
        parameters={
            "visar_calibration_file": "",
            "varex_calibration_file": "",
            "DAMNIT/enabled": True,
        },
        patch=("dipole_views.damnit._Writer.publish", collect),
        subscriptions=(status, "view#triggerFEL", preshot + "varex1"),
    )

    def train(offset, value):
        tid = trigger + offset
        pixels = np.full((4, 4), value, dtype=np.uint16)
        data = event(tid, live=True, run=run, panel1=pixels, panel2=pixels)
        data[f"karabo#{MASTER_PPU}"] = trigger
        data[f"karabo#{DAQ_STATE}"] = "ACQUIRING"
        data[f"karabo#{PROPOSAL_NUMBER}"] = 9316
        return send(tid % 2, tid, -1, data)

    train(first, 10)
    gap = train(ahead, 40)[status]
    assert f"Waiting for preshot {trigger}" in gap
    assert "Late preshots recovered since reload · 0" in gap
    for offset in range(first + 1, 0):
        train(offset, 10)
    out = train(0, 60)
    assert out["view#triggerFEL"] == trigger
    assert f"captured preshot {trigger}" in out[status]
    assert f"arrived after train {trigger + ahead}" in out[status]
    assert "Late preshots recovered since reload · 1" in out[status]
    images = []
    deadline = monotonic() + 3
    for offset in count(ahead + 1):
        if preshot + "varex1" in out:
            images.append(out[preshot + "varex1"])
        if published or monotonic() >= deadline:
            break
        out = train(offset, 10)
    assert published == [(9316, run, trigger)]
    (image,) = images
    np.testing.assert_array_equal(image, [[50]])
    assert tuple(image.attrs["dark_train_ids"]) == (trigger + first,)


@pytest.mark.parametrize(
    "run, trigger, ahead",
    [
        (126, 2827724940, (20, 20)),
        (135, 2827747320, (2,)),
        (135, 2827747320, (2, 3, 4, 5, 6)),
        (137, 2827749980, (20, 2, 5, 9)),
    ],
)
def test_live_trains_overtaking_the_offset_cameras(stages, run, trigger, ahead):
    # Runs 126–128 had HAM at T and T+20. The other cameras tagged T+1.
    # Even a train with no camera data can finish before KEPLER1 correction.
    summary = "view#VISAR/shotSummary"
    published = []
    submitted = Event()

    def collect(self, observations, cancelled, shutdown):
        for kind, shot in observations:
            if kind == "shot":
                published.append(
                    (self.proposal, self.run, shot.trigger_id, set(shot.frames))
                )
                submitted.set()

    send = stages(
        HED_CONTEXT.read_text(),
        parameters={
            "visar_calibration_file": "",
            "varex_calibration_file": "",
            "DAMNIT/enabled": True,
        },
        patch=("dipole_views.damnit._Writer.publish", collect),
        subscriptions=(summary, *(f"view#{name}/shot" for name in CAMERAS)),
    )

    def train(offset, *cameras):
        tid = trigger + offset
        data = event(tid, live=True, run=run)
        data[f"karabo#{DAQ_STATE}"] = "ACQUIRING"
        data[f"karabo#{PROPOSAL_NUMBER}"] = 9316
        data[f"karabo#{DIPOLE_TRIGGER}"] = trigger
        data[f"karabo#{DIPOLE_ENERGY}"] = 21.9 if offset == 0 else 0
        for camera in cameras:
            source, key = VISAR_DEVICES[camera]["detector"]
            path = f"karabo#{source.replace(':daqOutput', ':output')}[{key}]"
            data[path] = np.full((8, 8), 10 + offset, dtype=np.uint16)
        return send(tid % 2, tid, -1, data)

    assert train(0, "VISAR_2w") == {}
    for offset in ahead:
        cameras = ("VISAR_2w",) if offset == 20 else ()
        assert train(offset, *cameras) == {}
    out = train(1, "KEPLER1", "VISAR_1w")
    if 5 not in ahead:
        assert out == {}
        out = train(5)
    assert "missing" not in out[summary]
    assert f"Late train {trigger + 1}" in out[summary]
    for name in CAMERAS:
        image = out[f"view#{name}/shot"]
        offset = 0 if name == "VISAR_2w" else 1
        assert image.attrs["recorded_train_id"] == trigger + offset
        assert image.attrs["dipole_energy_j"] == 21.9
    assert train(21, "KEPLER1", "VISAR_1w") == {}
    assert submitted.wait(3)
    assert published == [(9316, run, trigger, set(CAMERAS))]


def test_deferred_ham_does_not_replace_missing_frames_or_cross_runs(stages):
    summary = "view#VISAR/shotSummary"
    shot = "view#VISAR_2w/shot"
    source, key = VISAR_DEVICES["VISAR_2w"]["detector"]
    path = f"karabo#{source.replace(':daqOutput', ':output')}[{key}]"
    send = stages(
        HED_CONTEXT.read_text(),
        parameters={"visar_calibration_file": "", "varex_calibration_file": ""},
        subscriptions=(summary, shot),
    )

    def train(tid, trigger, run, ham=False):
        data = event(tid, live=True, run=run)
        data[f"karabo#{DIPOLE_TRIGGER}"] = trigger
        if ham:
            data[path] = np.ones((8, 8), dtype=np.uint16)
        return send(tid % 2, tid, -1, data)

    assert train(100, 100, 126, ham=True) == {}
    assert train(120, 100, 126, ham=True) == {}
    missing = train(121, 100, 126)
    assert "Train 101 did not arrive" in missing[summary]
    assert "KEPLER1 missing" in missing[summary]
    assert "VISAR_1w missing" in missing[summary]
    assert missing[shot].attrs["recorded_train_id"] == 100

    assert train(200, 200, 126, ham=True) == {}
    assert train(220, 200, 126, ham=True) == {}
    assert train(221, 221, 127) == {}
    assert train(222, 221, 127) == {}
    changed = train(226, 221, 127)
    assert "Train 222 had no streak frames" in changed[summary]
    assert "VISAR_2w missing" in changed[summary]
    assert shot not in changed
