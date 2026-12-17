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


def test_varex_trigger_status_and_live_ppu_guards(stages):
    status = PREFIX + "triggerStatus"
    sequences = count()
    send = stages(
        HED_CONTEXT.read_text(),
        parameters={"visar_calibration_file": "", "varex_calibration_file": ""},
        subscriptions=(status,),
    )

    def train(tid, *, master=0, ppu=0, count=1, dipole=0, recording=True):
        controls = event(tid, live=True)
        controls[f"karabo#{MASTER_PPU}"] = master
        controls[f"karabo#{FEL_TRIGGER}"] = ppu
        controls[f"karabo#{FEL_TRAINS}"] = count
        controls[f"karabo#{PROPOSAL_NUMBER}"] = 9316
        if recording:
            controls[f"karabo#{DAQ_STATE}"] = "ACQUIRING"
        if dipole is None:
            del controls[f"karabo#{DIPOLE_TRIGGER}"]
        else:
            controls[f"karabo#{DIPOLE_TRIGGER}"] = dipole
        # Metro still assigns consecutive sequence IDs across train gaps.
        seq = next(sequences)
        return send(seq % 2, tid, seq, controls)[status]

    assert "No preshot" in train(100, ppu=100, count=2)
    assert "No preshot" in train(101, ppu=101, dipole=None)
    assert "No preshot" in train(102, ppu=102, master=103)
    assert "captured preshot 103 (master timer)" in train(103)
    assert "DAQ not acquiring" in train(104, ppu=104, recording=False)
    train(105, master=106, ppu=106)
    assert "Missed preshot 106 (train gap 105 to 107)" in train(107, master=106)
    captured = "Run 7 captured preshot 108 (PPU fallback)"
    assert captured in train(108, master=106, ppu=108)
    assert captured in train(109, master=106, ppu=109, dipole=109)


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


@pytest.mark.parametrize("master", ["current", "missing", "stale"])
def test_live_integration_leaves_other_trains_free_and_preserves_runs(
    stages, small_geometry, monkeypatch, master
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
        if inputs.get("preshot") or inputs.get("shot"):
            controls[f"karabo#{FEL_TRIGGER}"] = tid
        if master == "missing":
            del controls[f"karabo#{MASTER_PPU}"]
        elif master == "stale":
            controls[f"karabo#{MASTER_PPU}"] = 49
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
