import shutil
import subprocess
import sys

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("metropc.frontend")

import metropc.euxfel  # noqa: F401
import toml
from dipole_views import devices
from dipole_views.visar import (
    DIPOLE_DELAY,
    DIPOLE_ENERGY,
    DIPOLE_TRIGGER,
    RUN_NUMBER,
    SHUTTER,
)
from metropc.frontend import Context

from dipole_analysis.varex_sources import VAREX_SOURCES
from dipole_analysis.visar.devices import VISAR_DEVICES
from tests.conftest import CONTEXT
from tests.test_visar_shocks import fringe_images


def test_metro_template_matches_recorded_sources():
    assert devices.VISAR_DEVICES == VISAR_DEVICES
    assert devices.VAREX_SOURCES == VAREX_SOURCES


def test_moved_contexts_load_without_worker_dependencies(tmp_path):
    copy = shutil.copytree(CONTEXT.parent, tmp_path / "metro", symlinks=True)
    directory = copy.rename(tmp_path / "experiment")
    assert not (directory / "dipole_analysis").is_symlink()
    cameras = ("KEPLER1", "KEPLER2", "VISAR_2w", "VISAR_1w", "SOP")
    calibration = directory / "calibration.toml"
    calibration.write_text(toml.dumps({name: {} for name in ("global", *cameras)}))
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import sys
from pathlib import Path

import metropc.euxfel
from metropc.frontend import Context

blocked = {'dipole_analysis', 'damnit', 'cv2', 'fabio', 'hexrd', 'pyFAI'}
if sys.version_info >= (3, 11):
    blocked.add('toml')
assert not blocked.intersection(sys.modules)
sys.modules.update(dict.fromkeys(blocked))
historical = Path(sys.argv[1])
for setup, view in [(11658, 'DiPOLE/1030nm/CH1/profile'),
                    (6659, 'VAREX/shockFraction'), (None, 'VAREX/shot/varex1')]:
    path = historical if setup else historical.with_name('context.py')
    params = ({'instrument_setup': setup, 'calibration_file': 'calibration.toml'}
              if setup else {'visar_calibration_file': 'calibration.toml'})
    for replay in (False, True):
        if replay:
            params.update(proposal=setup or 1234, replay_run=1111)
        ctx = Context(path.read_text(), path=str(path), event_alias='train',
                      parameters=params, features=['replay'] if replay else [])
        import dipole_views
        assert Path(dipole_views.__file__).parent.parent == path.parent
        assert 'VISAR/shotSummary' in ctx.views
        assert 'info/VISAR' in ctx.views
        assert view in ctx.views
""",
            str(directory / CONTEXT.name),
        ],
        cwd=tmp_path,
        check=True,
    )


def test_staged_profile_only_publishes_matched_shots(stages, tmp_path):
    calibration = tmp_path / "synthetic.toml"
    calibration.write_text("[global]\n")
    profile = "view#DiPOLE/1030nm/CH1/"
    send = stages(
        "from dipole_views.profiles import ProfileScope\n"
        "from dipole_views.visar import streak_views\n"
        "scope = ProfileScope(1030, window_ns=(-10.0, 40.0))\n"
        f"streak_views(11658, {str(calibration)!r}, replay_run=1, "
        "camera_windows={}, profiles=(scope,))",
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

    assert send(0, 49, 0, {**inputs, scope + "[data.trainId]": 49}) == {}
    assert send(1, 50, 1, {**inputs, f"karabo#{DIPOLE_TRIGGER}": 50}) == {}
    output = send(0, 51, 2, inputs)
    assert output[profile + "recordedTrainId"] == 51
    trace = output[profile + "profile"]
    selection = (time >= -10.0) & (time <= 40.0)
    assert trace.dims == ("Time [ns]",)
    assert trace.dtype == signal.dtype
    assert trace.attrs["recorded_train_id"] == 51
    assert trace.attrs["trigger_train_id"] == 50
    assert trace.attrs["train_id_offset"] == 1
    np.testing.assert_array_equal(trace.coords["Time [ns]"], time[selection])
    np.testing.assert_array_equal(trace, signal[selection])
    assert send(1, 60, 3, {f"karabo#{DIPOLE_TRIGGER}": 60}) == {}
    assert send(0, 61, 4, inputs) == {}  # The embedded tag is for another train.


def test_staged_515_scope_waits_for_the_pulse_capture(stages, tmp_path):
    calibration = tmp_path / "synthetic.toml"
    cameras = ("KEPLER1", "VISAR_2w", "VISAR_1w", "SOP")
    calibration.write_text(toml.dumps({name: {} for name in ("global", *cameras)}))
    config = (
        "/gpfs/exfel/exp/HED/202601/p011658/usr/Shared/metro/"
        "visar_calibration_values_new.toml"
    )
    source = CONTEXT.read_text().replace(config, str(calibration))
    prefix = "view#DiPOLE/515nm/CH1/"
    profile, status = prefix + "profile", prefix + "matchStatus"
    send = stages(
        source,
        features=("replay",),
        subscriptions=(profile, status),
    )
    scope = "karabo#HED_DIPOLE/SCOPE/PROFILES_515:ch1.output"
    time_ns = np.arange(1000) * 0.1

    def capture(tid, signal):
        return {
            scope + "[data.corrected]": signal,
            scope + "[data.timeAxis]": time_ns,
            scope + "[data.trainId]": tid,
            scope + "[data.nr_points]": time_ns.size,
            "karabo#HED_DIPOLE/SCOPE/PROFILES_515.ch1.timeUnit": "ns",
        }

    baseline = np.zeros(time_ns.size)
    pulse = baseline.copy()
    pulse[400:420] = 5
    assert send(0, 100, 0, {**capture(100, baseline), f"karabo#{DIPOLE_TRIGGER}": 100}) == {}
    assert send(1, 101, 1, capture(101, baseline)) == {}
    assert send(0, 109, 2, capture(109, baseline)) == {}
    output = send(1, 110, 3, capture(110, pulse))
    trace = output[profile]
    np.testing.assert_array_equal(trace, pulse)
    np.testing.assert_array_equal(trace["Time [ns]"], time_ns)
    assert trace.attrs["source_sample_start"] == 0
    assert trace.attrs["source_sample_count"] == time_ns.size
    assert trace.attrs["recorded_train_id"] == 110
    assert trace.attrs["trigger_train_id"] == 100
    assert trace.attrs["train_id_offset"] == 10
    assert output[status] == "Trigger 100 · recorded 110 (+10 trains)"
    assert send(0, 120, 4, {f"karabo#{DIPOLE_TRIGGER}": 120}) == {}
    missing = send(1, 130, 5)
    assert profile not in missing
    assert missing[status] == "Trigger 120 · missing"


def test_staged_shot_info_updates_only_for_the_matching_varex_shot(stages, tmp_path):
    calibration = tmp_path / "synthetic.toml"
    calibration.write_text("[global]\n[KEPLER1]\n")
    send = stages(
        "from dipole_views.visar import offset_window, streak_views\n"
        f"streak_views(6659, {str(calibration)!r}, replay_run=7, "
        "camera_windows={'KEPLER1': [offset_window(1, 1)]})\n"
        "@View.Compute_Reduce(name='VAREX/shotInfo', hidden=True)\n"
        "def xrd(tid: 'internal#train_id'):\n"
        "    if tid in (100, 203, 302):\n"
        "        shot = {100: 100, 203: 200, 302: 200}[tid]\n"
        "        return dict(run_number=7, train_id=shot, status=f'VAREX1 shot {shot}',"
        " preshot_train_id=shot-10, multiplier=0.5)\n",
        subscriptions=("view#info/VISAR",),
    )

    def trigger(tid, sequence):
        assert send(0, tid, sequence, {f"karabo#{DIPOLE_TRIGGER}": tid}) == {}

    info = "view#info/VISAR"
    trigger(100, 0)
    assert "VAREX1 shot 100" in send(1, 101, 1)[info]
    trigger(200, 2)
    before = send(1, 201, 3)[info]
    assert "train 200" in before and "VAREX1" not in before
    after = send(0, 203, 4)[info]
    assert "train 200" in after and "VAREX1 shot 200" in after
    trigger(300, 5)
    assert "train 300" in send(1, 301, 6)[info]
    assert send(0, 302, 7) == {}


def test_kepler_displays_trim_padding_before_downsampling(tmp_path):
    calibration = tmp_path / "synthetic.toml"
    calibration.write_text("[global]\n[KEPLER1]\n[KEPLER2]\n[VISAR_1w]\n[SOP]\n")
    views = Context(
        CONTEXT.read_text(),
        path=str(CONTEXT),
        event_alias="train",
        parameters={"instrument_setup": 6659, "calibration_file": str(calibration)},
    ).views
    pixels = np.zeros((14, 17), dtype=np.uint16)
    pixels[1:10, 3:14] = 100
    pixels[5, :] = 0  # An interior zero row belongs to the image.
    frame = xr.DataArray(
        pixels,
        attrs={"corrected": True, "sweep_ns": 20, "sweep_delay_ns": 0, "fel_ns": 1.0},
    )
    time = np.arange(17) * 0.25
    space = np.arange(14) * 2 - 13
    shot = views["KEPLER1/shot"](((frame, time, space), (2.0,)))
    expected = pixels[1:10:4, 3:14:4]
    np.testing.assert_array_equal(shot, expected)
    np.testing.assert_array_equal(shot["Time [ns]"], time[3:14:4])
    np.testing.assert_array_equal(shot["Distance [um]"], space[1:10:4])
    assert set(shot.attrs["vlines"]) == {1.0, 2.0}
    assert shot.dtype == pixels.dtype

    for view, key in (("reference", "references"), ("shutterFrame", "shutter_frames")):
        image = views[f"KEPLER2/{view}"]({key: {"KEPLER2": frame}})
        np.testing.assert_array_equal(image, expected)
        np.testing.assert_array_equal(image["Row [px]"], [1, 5, 9])
        np.testing.assert_array_equal(image["Column [px]"], [3, 7, 11])

    for camera, image in (
        ("KEPLER1", xr.zeros_like(frame)),
        ("KEPLER1", frame.assign_attrs(corrected=False)),
        ("VISAR_1w", frame),
    ):
        shot = views[f"{camera}/shot"](((image, None, None), ()))
        np.testing.assert_array_equal(shot, image.values[::4, ::4])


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
        "from dipole_views.visar import offset_window, streak_views\n"
        f"streak_views(11658, {str(calibration)!r}, replay_run=1, "
        "camera_windows={'KEPLER1': [offset_window(1, 1)]})"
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


def test_file_replay_matches_uncalibrated_frames_across_workers_and_laps(
    stages, tmp_path
):
    calibration = tmp_path / "synthetic.toml"
    cameras = ("KEPLER1", "VISAR_2w", "VISAR_1w", "SOP")
    calibration.write_text(toml.dumps({name: {} for name in ("global", *cameras)}))
    source = CONTEXT.read_text()
    config = (
        "/gpfs/exfel/exp/HED/202601/p011658/usr/Shared/metro/"
        "visar_calibration_values_new.toml"
    )
    source = source.replace(config, str(calibration))

    def missing_opencv(self, image, sweep):
        raise ModuleNotFoundError(name="cv2")

    prefix = "view#KEPLER1/"
    send = stages(
        source,
        features=("replay",),
        patch=("dipole_views.visar.StreakCamera._correct", missing_opencv),
        subscriptions=(prefix + "shot", prefix + "info", "view#VISAR/shotSummary"),
    )
    stream, key = VISAR_DEVICES["KEPLER1"]["detector"]
    pixels = np.arange(64, dtype=np.uint16).reshape(8, 8)
    for sequence in (0, 3):
        assert send(0, 100, sequence, {f"karabo#{DIPOLE_TRIGGER}": 100}) == {}
        assert send(1, 101, sequence + 1, {f"karabo#{stream}[{key}]": pixels}) == {}
        output = send(0, 102, sequence + 2)
        assert "Trigger 100 · KEPLER1 101" in output["view#VISAR/shotSummary"]
        shot = output[prefix + "shot"]
        assert shot.attrs["run_id"] is None
        assert shot.attrs["trigger_train_id"] == 100
        assert shot.attrs["train_id_offset"] == 1
        assert shot.dims == ("Row [px]", "Column [px]")
        assert "OpenCV is unavailable" in output[prefix + "info"]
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
            "view#info/VISAR",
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
        "karabo#HED_PLAYGROUND/MDL/SamplePositionList_2.actualSampleName": "A < B & C",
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
        assert list(image.attrs["vlines"].values()) == [
            "FEL (-2.000 ns)",
            "\nVISAR breakout (12.549 ns)",
        ]
    # Each camera supplies two crossings separated by more than the cluster
    # tolerance. The crossings agree across cameras and establish two shocks.
    np.testing.assert_allclose(
        output["view#VISAR/shockTimes"], [12.54864865, 12.86972973]
    )
    assert output["view#KEPLER1/matchStatus"] == "100 missing []"
    html = output["view#info/VISAR"]
    assert '<table width="100%"' in html
    assert "font-size: 24pt" in html
    assert "font-size: 19.2pt" in html
    assert "DiPOLE shot · train 100 · run 1" in html
    assert "Sample A &lt; B &amp; C" in html
    assert "Energy 33.25 J · Delay 4.7 ns" in html
    assert "Confirmed shocks 12.549, 12.870 ns" in html
    assert "Missing" in html
    assert "VISAR 2w" in html and ">101</td>" in html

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
