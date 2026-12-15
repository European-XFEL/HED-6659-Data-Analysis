from types import SimpleNamespace

import numpy as np
import pytest

from dipole_analysis.xrd.stream import XRDStream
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
    return XRDStream("test.toml", n_dark_frames=2)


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
    train(98, fel_start=None)
    train(99, first=24, second=45, fel_start=102)
    train(100, first=1200, second=47)
    train(100, first=2400, second=2400)
    train(101, second=255)
    preshot, fit = train(102, first=10, second=30)
    assert preshot.kind == "preshot"
    assert fit is None
    first, second = preshot.panels.values()
    assert first.dark_train_ids == (90, 99)
    assert second.dark_train_ids == (99, 100)
    np.testing.assert_array_equal(first.image, -12)
    np.testing.assert_array_equal(second.image, -16)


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
    assert all(
        p.status == "missing_dark" and p.dark_train_ids == ()
        for p in fresh.panels.values()
    )
    assert fit is None
    # Late data from the old run must not reset or contaminate the current run.
    train(19, run=2)
    assert train(17, run=1) is None
    newest, _ = train(20, run=2, dipole_start=20)
    assert newest.panels["VAREX1"].dark_train_ids == (19,)
    assert train(21, run=None) is None
    recovered, _ = train(22, run=2, dipole_start=22)
    assert recovered.panels["VAREX1"].dark_train_ids == (19,)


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
    assert shot2.panels["VAREX1"].dark_train_ids == (25,)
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
