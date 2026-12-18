from types import SimpleNamespace

import numpy as np
import pytest
from dipole_views.xrd_stream import XRDStream

from dipole_analysis.xrd.varex import XRDGeometry


@pytest.fixture
def stream(monkeypatch):
    # State tests only need a positive lineout on the common q grid.
    def analyze_panels(**measurement):
        panels = measurement["panels"]
        lineout = None
        if all(panel.image is not None for panel in panels.values()):
            lineout = SimpleNamespace(
                radial=np.arange(3.0),
                intensity=panels["VAREX1"].image[0] + panels["VAREX2"].image[0],
            )
        return SimpleNamespace(**measurement, lineout=lineout)

    geometry = SimpleNamespace(analyze_panels=analyze_panels)
    monkeypatch.setattr(XRDGeometry, "from_config", lambda path: geometry)
    return XRDStream("test.toml", dark_alpha=0.5)


@pytest.fixture
def train(stream):
    def send(tid, *, run=1, first=20, second=40, capture_only=False, **timing):
        def pixels(value):
            if value is None:
                return None
            return np.full((2, 3), value, dtype=np.uint16)

        controls = {
            "dipole_start": 0,
            "fel_start": 0,
            "ppu_start": 0,
            "ppu_count": 1,
            "shutter_open": False,
        }
        exposure = stream.capture(
            run, tid, panel1=pixels(first), panel2=pixels(second), **(controls | timing)
        )
        if capture_only or exposure is None:
            return exposure
        return stream.analyze(exposure)

    return send


def test_dark_gates_and_announced_sequences(train):
    train(90, ppu_start=91, ppu_count=3, second=None)
    # A new train sequence is announced while the previous window is still active.
    train(91, ppu_start=93, ppu_count=3)
    train(93)
    train(95)
    train(96, shutter_open=True)
    train(97, shutter_open=None)
    train(98, ppu_start=98, ppu_count=None)
    train(99, first=24, second=45, fel_start=102)
    train(100, first=1200, second=47)
    train(100, first=2400, second=2400)
    train(101, second=255)
    preshot, fit = train(102, first=10, second=30)
    assert preshot.kind == "preshot"
    assert fit is None
    first, second = preshot.panels.values()
    assert first.dark_train_ids == (90, 99, 100, 101)
    assert second.dark_train_ids == (99, 100, 101)
    np.testing.assert_array_equal(first.image, 10 - ((22 + 1200) / 2 + 20) / 2)
    np.testing.assert_array_equal(second.image, 30 - (46 + 255) / 2)


def test_dark_updates_between_runs_and_without_timer_readbacks(train):
    train(1, run=None, first=100, second=None, fel_start=None, ppu_count=None)
    train(2, run=0, first=80, second=200)
    train(3, run=0, first=900, second=900, dipole_start=3)
    train(4, run=0, first=900, second=900, shutter_open=True)
    shot, _ = train(5, dipole_start=5, shutter_open=True)
    first, second = shot.panels.values()
    assert first.dark_train_ids == (1, 2)
    assert second.dark_train_ids == (2,)
    np.testing.assert_array_equal(first.image, -70)
    np.testing.assert_array_equal(second.image, -160)


def test_dark_continues_after_thirty_frames_with_bounded_history():
    stream = XRDStream(None)
    frame = np.full((2, 3), 100, dtype=np.uint16)
    for tid in range(1, 31):
        stream.capture(1, tid, panel1=frame, shutter_open=False)
    frame.fill(40)
    stream.capture(1, 31, panel1=frame, shutter_open=False)
    shot = stream.capture(1, 32, panel1=frame, dipole_start=32)
    panel = shot.panels["VAREX1"]
    np.testing.assert_allclose(panel.image, -58)
    assert panel.dark_train_ids == tuple(range(2, 32))
    np.testing.assert_array_equal(frame, 40)


def test_dark_shape_change_and_reset(stream):
    a = np.ones((3, 4), dtype=np.uint16)
    b = a[:2]
    stream.capture(1, 1, panel1=a, panel2=a, shutter_open=False)
    stream.capture(1, 2, panel1=b, panel2=a[:0], shutter_open=False)
    shot = stream.capture(1, 3, panel1=b, panel2=a, dipole_start=3)
    assert shot.panels["VAREX1"].dark_train_ids == (2,)
    assert shot.panels["VAREX2"].dark_train_ids == (1,)
    stream.reset()
    shot = stream.capture(1, 3, panel1=b, panel2=a, dipole_start=3)
    assert all(p.status == "missing_dark" for p in shot.panels.values())


def test_same_run_restart_keeps_dark_but_clears_preshot(train):
    train(1)
    train(2, fel_start=2)
    shot, fit = train(3, dipole_start=3, new_acquisition=True, shutter_open=True)
    assert fit is None
    assert shot.panels["VAREX1"].dark_train_ids == (1,)


def test_trigger_priority_missing_preshot_and_run_reset(train):
    # Early exposures use exactly the darks already recorded for each panel.
    train(10, first=2, second=None)
    early, fit = train(11, fel_start=11)
    assert early.panels["VAREX1"].dark_train_ids == (10,)
    assert early.panels["VAREX2"].status == "missing_dark"
    assert early.lineout is None
    train(12, first=4, second=8)
    preshot, _ = train(13, fel_start=13)
    first, second = preshot.panels.values()
    assert first.dark_train_ids == (10, 12)
    assert second.dark_train_ids == (12,)
    np.testing.assert_array_equal(first.image, 17)
    np.testing.assert_array_equal(second.image, 32)
    shot, fit = train(14, dipole_start=14, fel_start=14, first=12, second=24)
    assert shot.kind == "shot"
    assert (fit.preshot_id, fit.shot_id) == (13, 14)
    missing, _ = train(15, fel_start=15, second=None)
    assert missing.panels["VAREX2"].status == "missing_frame"
    _, fit = train(16, dipole_start=16)
    assert fit is None
    train(17, fel_start=17)
    fresh, fit = train(18, run=2, dipole_start=18)
    assert fresh.panels["VAREX1"].dark_train_ids == (10, 12)
    assert fresh.panels["VAREX2"].dark_train_ids == (12,)
    assert fit is None
    # Late data from the old run must not reset or contaminate the current run.
    train(19, run=2)
    assert train(17, run=1) is None
    newest, _ = train(20, run=2, dipole_start=20)
    assert newest.panels["VAREX1"].dark_train_ids == (10, 12, 19)
    assert train(21, run=None) is None
    recovered, _ = train(22, run=2, dipole_start=22)
    assert recovered.panels["VAREX1"].dark_train_ids == (10, 12, 19, 21)


def test_queued_exposures_keep_their_own_darks_and_fit_state(stream, train):
    train(21, first=2, second=4)
    before = train(22, fel_start=22, capture_only=True)
    train(23, first=4, second=10)
    after = train(24, dipole_start=24, capture_only=True)
    train(25, run=2, first=10, second=12)
    other_run = train(26, run=2, dipole_start=26, capture_only=True)
    preshot, _ = stream.analyze(before)
    shot, fit = stream.analyze(after)
    assert preshot.panels["VAREX1"].dark_train_ids == (21,)
    assert shot.panels["VAREX1"].dark_train_ids == (21, 23)
    np.testing.assert_array_equal(preshot.panels["VAREX1"].image, 18)
    np.testing.assert_array_equal(shot.panels["VAREX1"].image, 17)
    assert (fit.preshot_id, fit.shot_id) == (22, 24)
    shot2, fit2 = stream.analyze(other_run)
    assert shot2.panels["VAREX1"].dark_train_ids == (21, 23, 25)
    np.testing.assert_array_equal(shot2.panels["VAREX1"].image, 13.5)
    assert fit2 is None


def test_partial_results_require_no_geometry_and_failed_preshot_invalidates_fit(
    stream, train, monkeypatch
):
    missing, _ = train(30, fel_start=30)
    assert missing.poni is None
    assert "geometry" not in vars(stream)
    train(31, first=1, second=2)
    train(32, fel_start=32)

    def fail(**measurement):
        raise RuntimeError("integration failed")

    with monkeypatch.context() as patch:
        patch.setattr(stream.geometry, "analyze_panels", fail)
        with pytest.raises(RuntimeError, match="integration failed"):
            train(33, fel_start=33)
    _, fit = train(34, dipole_start=34)
    assert fit is None


@pytest.mark.parametrize("announcement", [90, 92])
def test_late_preshot_uses_only_preceding_darks_and_pairs_once(train, announcement):
    train(90, fel_start=91 if announcement == 90 else None)
    train(92, first=40, second=60, fel_start=91 if announcement == 92 else None)
    train(93, first=50, second=70)
    assert train(91, run=2, fel_start=91) is None
    assert train(91, proposal=42, fel_start=91) is None
    preshot, _ = train(91, first=30, second=50, fel_start=91)
    assert preshot.kind == "preshot"
    for panel in preshot.panels.values():
        assert panel.dark_train_ids == (90,)
        np.testing.assert_array_equal(panel.image, 10)
    assert train(91, fel_start=91) is None
    assert train(92) is None
    shot, fit = train(94, first=45, second=65, dipole_start=94)
    assert shot.panels["VAREX1"].dark_train_ids == (90, 92, 93)
    assert (fit.preshot_id, fit.shot_id) == (91, 94)


def test_late_preshot_expires_at_next_exposure_or_new_acquisition(train):
    train(100, fel_start=101)
    train(102)
    train(103, dipole_start=103)
    assert train(101, fel_start=101) is None
    train(104, fel_start=105)
    train(106)
    train(107, new_acquisition=True)
    assert train(105, fel_start=105) is None
    train(108, fel_start=109, dipole_start=109)
    train(110)
    assert train(109, fel_start=109) is None


def test_open_shutter_fallback_excludes_bursts_and_never_pairs_with_a_shot(train):
    # The previous run's master readback persists. Only 100 and 104 are dark.
    train(100, shutter_open=True, dipole_start=80, ppu_start=101, ppu_count=3)
    for tid in (101, 102, 103):
        train(tid, shutter_open=True, first=999)
    train(104, shutter_open=True, first=24)
    train(105, shutter_open=True, first=999, ppu_start=None)
    pre, _ = train(106, shutter_open=True, fel_start=106, first=50)
    assert pre.panels["VAREX1"].dark_train_ids == (100, 104)
    np.testing.assert_array_equal(pre.panels["VAREX1"].image, 28)
    assert pre.lineout is not None

    train(107, shutter_open=True, dipole_start=110)
    train(109, first=10, second=20)
    shot, fit = train(110, shutter_open=True)
    assert shot.kind == "shot"
    assert shot.panels["VAREX1"].dark_train_ids == (109,)
    assert shot.lineout is not None
    assert fit is None


def test_dipole_announcement_disables_fallback_for_the_acquisition(train):
    train(100, shutter_open=True)
    train(101, shutter_open=True, dipole_start=110)
    blocked, _ = train(102, shutter_open=True, fel_start=102)
    assert blocked.panels["VAREX1"].status == "missing_dark"


def test_fallback_is_panel_local_and_cannot_reach_shots_or_other_acquisitions(train):
    train(10, first=3, second=None)
    train(11, shutter_open=True)
    pre = train(12, shutter_open=True, fel_start=12, capture_only=True)
    assert pre.fallback_panels == ("VAREX2",)
    assert pre.panels["VAREX1"].dark_train_ids == (10,)
    assert pre.panels["VAREX2"].dark_train_ids == (11,)
    shot, _ = train(13, shutter_open=True, dipole_start=13)
    assert shot.panels["VAREX2"].status == "missing_dark"
    train(14, shutter_open=True)
    later, _ = train(15, shutter_open=True, fel_start=15)
    assert later.panels["VAREX2"].status == "missing_dark"

    train(16, run=2, shutter_open=True)
    reset, _ = train(17, run=2, shutter_open=True, new_acquisition=True, fel_start=17)
    assert reset.panels["VAREX1"].dark_train_ids == (10,)
    assert reset.panels["VAREX2"].status == "missing_dark"
    train(18, run=2, shutter_open=True)
    changed, _ = train(19, run=3, shutter_open=True, fel_start=19)
    assert changed.panels["VAREX2"].status == "missing_dark"


@pytest.mark.parametrize("announced", [False, True])
def test_late_fallback_preshot_uses_only_preceding_frames(train, announced):
    train(100, shutter_open=True, fel_start=101)
    train(102, shutter_open=True, first=200, dipole_start=105 if announced else 0)
    pre, _ = train(101, shutter_open=True, fel_start=101)
    assert pre.panels["VAREX1"].dark_train_ids == (() if announced else (100,))
