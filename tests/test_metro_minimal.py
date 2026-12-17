from pathlib import Path

import numpy as np
import pytest

from dipole_analysis.visar.image import correct_binned_image

pytest.importorskip("metropc.frontend")
import metropc.euxfel  # noqa: F401

CONTEXT = Path(__file__).resolve().parents[1] / "contexts/metro/context_minimal.py"
DIPOLE = "karabo#HED_PLAYGROUND/MDL/MASTER_TIMER_DIPOLE.sequenceStart"
PPU = "karabo#HED_XTD6_PPU/MDL/PPU_TRIGGER.trainTrigger.sequenceStart"
HAM = "karabo#HED_IA2_LH/EXP/HAM_STREAK_CAMERA:output[data.image.pixels]"
KEPLER = "karabo#HED_SYDOR_TEST/CAM/KEPLER_1:output[data.image.pixels]"
ARM3 = "karabo#HED_EXP_VISAR/EXP/ARM_3_STREAK:output[data.image.pixels]"
PANEL = "karabo#HED_EXP_VAREX/CAM/{0}:daqOutput[data.image.pixels]@HED_DAQ_DATA/VAREX/{0}:output"
PIXELS = np.arange(12, dtype=np.uint16).reshape(3, 4)


def test_separate_shot_trains_in_reverse_order(stages):
    send = stages(
        CONTEXT.read_text(),
        parameters={"visar_calibration_file": "", "KEPLER1/downsample": 1},
        subscriptions=(
            "view#triggerDipole",
            "view#VISAR/triggerTrainId",
            "view#KEPLER1/shot",
            "view#VISAR_1w/shot",
            "view#VISAR_2w/shot",
            "view#VISAR_2w/shotAtTrigger",
            "view#VAREX/shot/varex1",
            "view#VAREX/shot/varex2",
            "view#VAREX/preshot/varex1",
        ),
    )
    t = 2827432560  # Run 57 had HAM at T and both other streaks at T+1.
    timers = {DIPOLE: t, PPU: t}
    out = send(
        0,
        t + 1,
        -1,
        {**timers, KEPLER: PIXELS, ARM3: PIXELS + 1, PANEL.format(1): PIXELS},
    )
    assert out.pop("view#VISAR/triggerTrainId") == t
    kepler = out.pop("view#KEPLER1/shot")
    assert not kepler.attrs["corrected"]
    assert "vlines" not in kepler.attrs
    np.testing.assert_array_equal(kepler, PIXELS)
    np.testing.assert_array_equal(
        out.pop("view#VISAR_1w/shot"), correct_binned_image(PIXELS + 1)[::4, ::4]
    )
    assert not out
    out = send(
        1,
        t,
        -1,
        {
            **timers,
            HAM: PIXELS,
            PANEL.format(1): PIXELS + 2,
            PANEL.format(2): PIXELS + 3,
        },
    )
    assert out.pop("view#triggerDipole") == t
    np.testing.assert_array_equal(
        out.pop("view#VISAR_2w/shotAtTrigger"), correct_binned_image(PIXELS)[::4, ::4]
    )
    np.testing.assert_array_equal(out.pop("view#VAREX/shot/varex1"), PIXELS + 2)
    np.testing.assert_array_equal(out.pop("view#VAREX/shot/varex2"), PIXELS + 3)
    assert not out
    assert not send(0, t + 2, -1, {**timers, HAM: PIXELS, PANEL.format(2): PIXELS})
    out = send(1, t + 21, -1, {DIPOLE: t + 20, HAM: PIXELS})
    np.testing.assert_array_equal(
        out["view#VISAR_2w/shot"], correct_binned_image(PIXELS)[::4, ::4]
    )


@pytest.mark.parametrize("offset", [0, 1])
def test_direct_varex_timers_and_missing_panel(stages, offset):
    shot = "view#VAREX/shot/varex2"
    pre = "view#VAREX/preshot/varex2"
    send = stages(
        CONTEXT.read_text(),
        parameters={"varex_offset": offset, "visar_calibration_file": ""},
        subscriptions=(shot, pre),
    )
    data = {PANEL.format(2): PIXELS}
    assert not send(0, 99, -1, data)
    assert not send(1, 100 + (1 - offset), -1, {**data, PPU: 100})
    out = send(0, 100 + offset, -1, {**data, PPU: 100})
    assert set(out) == {pre}
    np.testing.assert_array_equal(out[pre], PIXELS)
    out = send(1, 120 + offset, -1, {**data, DIPOLE: 120})
    assert set(out) == {shot}
    np.testing.assert_array_equal(out[shot], PIXELS)


def test_visar_geometry_and_fel_on_both_ham_trains(stages, tmp_path):
    calibration = tmp_path / "visar.toml"
    calibration.write_text("""
[VISAR_2w]
dx = 1.2
pixDipole_0ns.20ns = 2
pixXray = 4
positionTrigger_ref.20ns = 100
timeAxisPolynomial.20ns = [0.5]
""")
    at_trigger = "view#VISAR_2w/shotAtTrigger"
    later = "view#VISAR_2w/shot"
    send = stages(
        CONTEXT.read_text(),
        parameters={
            "visar_calibration_file": str(calibration),
            "VISAR_2w/downsample": 1,
        },
        subscriptions=(at_trigger, later),
    )
    inputs = {
        DIPOLE: 100,
        HAM: PIXELS,
        "karabo#HED_IA2_LH/EXP/HAM_STREAK_CAMERA.timeRange": b"20 ns",
        "karabo#HED_EXP_VISAR/TSYS/ARM_2_TRIG.actualPosition": 100.5,
    }
    delay = "karabo#APP_DIPOLE/MDL/DIPOLE_TIMING.actualPosition"
    for tid, name in [(101, later), (100, at_trigger)]:
        out = send(tid % 2, tid, -1, {**inputs, delay: 0.25})
        assert set(out) == {name}
        image = out[name]
        assert image.attrs["trigger_train_id"] == 100
        assert image.attrs["recorded_train_id"] == tid
        np.testing.assert_array_equal(image, correct_binned_image(PIXELS))
        np.testing.assert_allclose(image["Distance [um]"], (np.arange(6) - 2.5) * 1.2)
        np.testing.assert_allclose(image["Time [ns]"], np.arange(8) * 0.5 - 0.75)
        assert image.attrs["vlines"] == {0.75: "FEL (0.750 ns)"}

    image = send(1, 121, -1, {**inputs, DIPOLE: 120})[later]
    assert image.attrs["corrected"]
    assert image.dims == ("Distance [um]", "Column [px]")
    assert "vlines" not in image.attrs
