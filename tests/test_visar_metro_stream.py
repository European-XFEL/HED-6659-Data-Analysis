import numpy as np

from dipole_analysis.visar.association import OffsetWindow, TrainIdMatch
from dipole_analysis.visar.metro_stream import FrameEvidence, ShotStream


def test_stream_pools_crossings_using_physical_train_metadata():
    def analyze(camera, frame, dipole_delay):
        delay, crossing = frame.payload
        return FrameEvidence([crossing + delay - dipole_delay], camera)

    stream = ShotStream(
        {
            "early": [OffsetWindow(-2, -2)],
            "late": [OffsetWindow(21, 21)],
            "missing": [OffsetWindow(1, 1)],
        },
        analyze=analyze,
    )
    assert stream.advance(98, frames={"early": FrameEvidence(payload=(2.0, 7.0))}) == ()
    assert stream.advance(100, trigger_id=100, trigger_payload=3.0) == ()
    assert stream.advance(120, trigger_id=100) == ()
    (result,) = stream.advance(121, frames={"late": FrameEvidence(payload=(1.1, 8.0))})

    assert result.trigger_id == 100
    assert result.matches == {
        "early": TrainIdMatch(100, (98,), "matched", 98, -2),
        "late": TrainIdMatch(100, (121,), "matched", 121, 21),
        "missing": TrainIdMatch(100, (), "missing"),
    }
    assert set(result.frames) == {"early", "late"}
    np.testing.assert_allclose(result.shock_times_ns, [6.05])
    assert result.breakout_ns == result.shock_times_ns[0]
    assert stream.advance(160) == ()


def test_stream_waits_for_competing_trigger_and_reserves_ambiguity():
    references = []

    def unclaimed(camera, train, frame):
        references.append((camera, train, frame.payload))

    stream = ShotStream({"camera": [OffsetWindow(-2, 1)]}, on_unclaimed=unclaimed)
    assert (
        stream.advance(90, frames={"camera": FrameEvidence(payload="reference")}) == ()
    )
    assert stream.advance(100, trigger_id=100) == ()
    evidence = FrameEvidence([5.0, 5.1], "potential shot")
    assert stream.advance(101, frames={"camera": evidence}) == ()
    (first,) = stream.advance(103, trigger_id=103)
    (second,) = stream.advance(106)

    assert first.matches["camera"] == TrainIdMatch(100, (101,), "ambiguous")
    assert second.matches["camera"] == TrainIdMatch(103, (101,), "ambiguous")
    for result in (first, second):
        assert result.frames == {}
        assert result.breakout_ns is None
    assert references == [("camera", 90, "reference")]


def test_stream_excludes_late_deliveries_and_clears_previous_run():
    stream = ShotStream({"camera": [OffsetWindow(2, 2)]})
    assert stream.advance(10, run_id=1, trigger_id=10) == ()
    assert stream.advance(20, run_id=2, trigger_id=20) == ()
    assert stream.advance(11, run_id=1, frames={"camera": FrameEvidence()}) == ()
    assert stream.advance(20, run_id=2, frames={"camera": FrameEvidence()}) == ()
    (shot,) = stream.advance(22, frames={"camera": FrameEvidence([4.0])})
    assert shot.run_id == 2
    assert shot.matches["camera"] == TrainIdMatch(20, (22,), "matched", 22, 2)
    assert shot.breakout_ns is None

    stream.reset(run_id=3)
    assert stream.advance(8, trigger_id=8) == ()
    (replayed,) = stream.advance(10)
    assert replayed.run_id == 3
    assert replayed.matches["camera"] == TrainIdMatch(8, (), "missing")
