from collections import ChainMap
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

pytest.importorskip("metropc.frontend")

import metropc.euxfel  # noqa: F401
import toml
import zmq
from metropc.frontend import Context
from metropc.stage import PoolContext, ReduceContext, StageZmqContext

from hed_6659.metro.visar import (
    DIPOLE_DELAY,
    DIPOLE_ENERGY,
    DIPOLE_TRIGGER,
    RUN_NUMBER,
    SHUTTER,
)
from hed_6659.visar.devices import VISAR_DEVICES
from tests.test_visar_shocks import fringe_images

CONTEXT = Path(__file__).resolve().parents[1] / "scripts" / "metro_context.py"


@pytest.fixture
def stages():
    with ExitStack() as exits:

        def start(source, *, subscriptions):
            address = f"inproc://test-visar-{uuid4()}"
            reduce_address, output_address = address + "-reduce", address + "-output"

            def create_stage(cls, identity):
                const_data = {}
                internal = {"internal#identity": identity}
                runner = SimpleNamespace(
                    const_data=const_data,
                    pipeline_data=ChainMap(const_data, internal),
                    sockets=zmq.Poller(),
                    feedback={},
                )
                cls.prepare_stage(runner, reduce_address, output_address)
                exits.callback(cls.finalize_stage, runner)
                ctx = cls(
                    source,
                    path=str(CONTEXT),
                    event_alias="train",
                    sr=runner,
                )
                internal["internal#context"] = ctx
                return ctx

            reduce = create_stage(ReduceContext, "reduce")
            workers = [create_stage(PoolContext, f"pool{i}") for i in range(2)]
            receiver = exits.enter_context(StageZmqContext.instance().socket(zmq.SUB))
            names = (*subscriptions, "event")
            for name in names:
                receiver.setsockopt_string(zmq.SUBSCRIBE, name)
            receiver.connect(output_address)
            for _ in names:
                assert reduce.sr.sockets.poll(2000)
                reduce.serve_output()

            def send(worker, tid, sequence, paths=None):
                event = {
                    "internal#train_id": tid,
                    "internal#ctx_version": 0,
                    "internal#sequence_id": sequence,
                    **(paths or {}),
                }
                workers[worker].on_event(event)
                assert reduce.sr.sockets.poll(2000)
                reduce.serve_reduce()

                messages = {}
                while receiver.poll(2000):
                    opcode, data = receiver.recv_protocol()
                    if opcode == b"event":
                        assert data["state"] == "done"
                        assert data["train_id"] == tid
                        return messages
                    messages[opcode.decode()] = data["data"]
                pytest.fail(f"Metro failed to emit an event after train {tid}")

            return send

        yield start


def test_staged_profile_preserves_native_time_and_checks_recorded_tag(stages):
    profile = "view#DiPOLE/1030nm/CH1/"
    send = stages(
        "from hed_6659.metro.profiles import ProfileScope\n"
        "ProfileScope(1030, window_ns=(-10.0, 40.0))",
        subscriptions=(profile + "profile", profile + "recordedTrainId"),
    )
    time = np.arange(-12.0, 43.0) + 0.125
    signal = np.arange(time.size, dtype=np.float32)
    scope = "karabo#HED_DIPOLE/SCOPE/PROFILES_1030:ch1.output"
    inputs = {
        scope + "[data.timeAxis]": time,
        scope + "[data.corrected]": signal,
        scope + "[data.trainId]": 51,
        scope + "[data.nr_points]": time.size,
        "karabo#HED_DIPOLE/SCOPE/PROFILES_1030.ch1.timeUnit": "ns",
    }

    assert send(1, 50, 0, inputs) == {}
    output = send(0, 51, 1, inputs)
    assert output[profile + "recordedTrainId"] == 51
    trace = output[profile + "profile"]
    selection = (time >= -10.0) & (time <= 40.0)
    assert trace.dims == ("Time [ns]",)
    assert trace.dtype == signal.dtype
    assert trace.attrs["recorded_train_id"] == 51
    np.testing.assert_array_equal(trace.coords["Time [ns]"], time[selection])
    np.testing.assert_array_equal(trace, signal[selection])


def test_missing_dewarp_file_preserves_recorded_frame(stages, tmp_path):
    calibration = tmp_path / "synthetic.toml"
    calibration.write_text(
        toml.dumps(
            {
                "global": {"dirTransformationMaps": str(tmp_path)},
                "KEPLER1": {"transformationMaps": {"20ns": "missing.csv"}},
            }
        )
    )
    source = (
        "from hed_6659.metro.visar import streak_views\n"
        "from hed_6659.visar import OffsetWindow\n"
        f"streak_views(11658, {str(calibration)!r}, replay_run=1, "
        "camera_windows={'KEPLER1': [OffsetWindow(1, 1)]})"
    )
    prefix = "view#KEPLER1/"
    send = stages(source, subscriptions=(prefix + "shot", prefix + "matchStatus"))
    send(0, 100, 0, {f"karabo#{DIPOLE_TRIGGER}": 100})
    device = VISAR_DEVICES["KEPLER1"]
    stream, key = device["detector"]
    pixels = np.arange(64, dtype=np.uint16).reshape(8, 8)
    output = send(
        1,
        101,
        1,
        {
            f"karabo#{stream.replace(':daqOutput', ':output')}[{key}]": pixels,
            f"karabo#{device['ctrl']}.sweepSpeed": 2,
        },
    )
    shot = output[prefix + "shot"]
    assert output[prefix + "matchStatus"] == "100 matched [101]"
    assert shot.attrs["corrected"] is False
    assert "missing.csv" in shot.attrs["calibration_issue"]
    assert shot.dims == ("Row [px]", "Column [px]")
    np.testing.assert_array_equal(shot, pixels[::4, ::4])


def test_staged_visar_pools_camera_evidence_at_the_physical_trigger(stages, tmp_path):
    calibration = tmp_path / "synthetic.toml"
    calibration.write_text(
        toml.dumps(
            {
                "global": {
                    "dx": 2.0,
                    "pixXray": 20,
                    "pixDipole_0ns": {"20ns": 2},
                    "timeAxisPolynomial": {"20ns": [0.15]},
                    "positionTrigger_ref": {"20ns": 0.5},
                },
                **{name: {} for name in ("KEPLER1", "VISAR_2w", "VISAR_1w", "SOP")},
            }
        )
    )
    source = CONTEXT.read_text()
    config = (
        "/gpfs/exfel/exp/HED/202601/p011658/usr/Shared/metro/"
        "visar_calibration_values_new.toml"
    )
    assert config in source
    source = source.replace(config, str(calibration))
    context = Context(source, path=str(CONTEXT), event_alias="train")
    prefixes = ("VISAR/", "VISAR_2w/", "VISAR_1w/", "SOP/")
    send = stages(
        source,
        subscriptions=(
            "view#KEPLER1/matchStatus",
            *(
                view.path
                for name, view in context.views.items()
                if name.startswith(prefixes) and not view.hidden
            ),
        ),
    )

    def frame(camera, pixels):
        device = VISAR_DEVICES[camera]
        stream, key = device["detector"]
        live = stream.replace(":daqOutput", ":output")
        return {
            f"karabo#{live}[{key}]": pixels.T,
            f"karabo#{device['ctrl']}.timeRange": "20 ns",
            f"karabo#{device['trigger']}.actualDelay": 1.5,
        }

    def train(worker, tid, sequence, paths=None, *, run=1, shutter=False):
        return send(
            worker,
            tid,
            sequence,
            {
                f"karabo#{RUN_NUMBER}": run,
                f"karabo#{SHUTTER}": shutter,
                **(paths or {}),
            },
        )

    arm2, arm3 = "VISAR_2w", "VISAR_1w"
    amplitude = 400 - 250 * (np.arange(200) >= 100)
    reference, shot, _ = fringe_images(0, amplitude)
    flat = np.full_like(reference, 100)
    flat_views = train(1, 89, 0, {**frame(arm2, flat), **frame(arm3, flat)})
    assert "view#VISAR_2w/reference" not in flat_views
    assert "view#VISAR_1w/reference" not in flat_views
    refs = train(
        0,
        90,
        1,
        {
            **frame(arm2, reference),
            **frame(arm3, reference),
            **frame("SOP", reference),
            f"karabo#{DIPOLE_DELAY}": 1.2,
        },
    )
    assert "view#VISAR_2w/reference" in refs
    assert "view#VISAR_1w/reference" in refs
    assert refs["view#SOP/reference"].dims == ("Distance [um]", "Time [ns]")
    assert refs["view#SOP/reference"].attrs["recorded_train_id"] == 90

    trigger = {
        f"karabo#{DIPOLE_TRIGGER}": 100,
        f"karabo#{DIPOLE_DELAY}": 4.7,
        f"karabo#{DIPOLE_ENERGY}": 33.25,
    }
    trigger_train = train(1, 100, 2, {**trigger, **frame("SOP", shot)}, shutter=True)
    assert "view#VISAR/triggerTrainId" not in trigger_train
    arm2_inputs = {**frame(arm2, shot), f"karabo#{DIPOLE_DELAY}": 99.0}
    early = train(0, 101, 3, arm2_inputs, shutter=True)
    assert "view#VISAR_2w/shot" not in early
    output = train(1, 102, 4, frame(arm3, shot), shutter=True)
    assert output["view#VISAR/triggerTrainId"] == 100
    sop = output["view#SOP/shot"]
    assert sop.dims == ("Distance [um]", "Time [ns]")
    assert sop.attrs["reference_train_id"] == 90
    assert sop.attrs["dipole_delay_ns"] == 4.7
    assert output["view#SOP/triggerTrainId"] == output["view#SOP/trainId"] == 100
    assert "breakout_ns" not in sop.attrs
    assert "SOP/breakout" not in context.views
    assert "SOP/breakoutMinusFEL" not in context.views
    for camera, recorded in ((arm2, 101), (arm3, 102)):
        prefix = f"view#{camera}/"
        image = output[prefix + "shot"]
        assert image.dims == ("Distance [um]", "Time [ns]")
        assert output[prefix + "triggerTrainId"] == 100
        assert output[prefix + "trainId"] == recorded
        assert output[prefix + "trainIdOffset"] == recorded - 100
        assert image.attrs["dipole_delay_ns"] == 4.7
        assert image.attrs["dipole_energy_j"] == 33.25
        assert image.attrs["reference_train_id"] == 90
        np.testing.assert_allclose(image["Time [ns]"][:3], [-4.0, -3.4, -2.8])
        assert output[prefix + "xrayDelay"] == pytest.approx(-2.0)
        assert output[prefix + "breakout"] == pytest.approx(12.54864865)
        assert output[prefix + "breakoutMinusFEL"] == pytest.approx(14.54864865)
    # Each camera supplies two crossings separated by more than the cluster
    # tolerance. The crossings agree across cameras and establish two shocks.
    np.testing.assert_allclose(
        output["view#VISAR/shockTimes"], [12.54864865, 12.86972973]
    )
    assert output["view#KEPLER1/matchStatus"] == "100 missing []"

    train(0, 200, 5, {**frame(arm2, shot), f"karabo#{DIPOLE_TRIGGER}": 200})
    train(1, 201, 6, frame(arm2, shot))
    ambiguous = train(0, 202, 7)
    assert ambiguous["view#VISAR_2w/matchStatus"] == "200 ambiguous [200, 201]"
    assert ambiguous["view#VISAR_1w/matchStatus"] == "200 missing []"
    assert "view#VISAR_2w/shot" not in ambiguous
    assert "view#VISAR/shockTimes" not in ambiguous

    next_trigger = {**trigger, f"karabo#{DIPOLE_TRIGGER}": 300}
    train(1, 300, 8, {**frame(arm2, shot), **next_trigger}, run=2, shutter=True)
    next_run = train(0, 303, 9, frame(arm2, reference), run=2)
    assert next_run["view#VISAR_2w/triggerTrainId"] == 300
    assert next_run["view#VISAR_2w/trainIdOffset"] == 0
    assert "view#VISAR_2w/reference" in next_run
    assert "reference_train_id" not in next_run["view#VISAR_2w/shot"].attrs
    assert "view#VISAR/shockTimes" not in next_run
