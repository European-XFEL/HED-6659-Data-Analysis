import subprocess
import sys

import cv2
import numpy as np
import pytest

from dipole_analysis.visar import ShockReference, group_shocks, shock_candidates


def fringe_images(phase, amplitude):
    rows = np.arange(100)[:, None]
    carrier = 2 * np.pi * rows / 12
    reference = np.broadcast_to(1500 + 400 * np.cos(carrier), (100, 200))
    noise = np.random.default_rng(1).normal(0, 4, reference.shape)
    shot = 1500 + amplitude * np.cos(carrier + phase) + noise

    # Include a zero border so ROI extraction must account for the time offset.
    border = ((7, 7), (12, 12))
    reference = np.pad(np.rint(reference).astype(np.uint16), border)
    shot = np.pad(np.rint(shot).astype(np.uint16), border)
    time = np.arange(reference.shape[1]) * 0.08 - 2
    return reference, shot, time


def test_regional_fringe_candidates():
    rows, cols = np.ogrid[:100, :200]
    phase = 0.75 * (cols >= np.where(rows < 50, 140, 160))
    amplitude = 400 - 200 * (cols >= np.where(rows < 50, 120, 100))
    candidates = shock_candidates(*fringe_images(phase, amplitude))

    # The reference SBO detector selects the earliest region for each signal.
    # Phase and amplitude both contribute the first crossing to the cluster.
    expected = [6.718333333, 6.718333333, 8.335, 9.951666667]
    np.testing.assert_allclose(np.sort(candidates), expected, rtol=0, atol=1e-8)
    np.testing.assert_allclose(group_shocks(candidates), [expected[0]])


def test_only_decreasing_fringe_amplitude_is_a_candidate():
    cols = np.arange(200)
    amplitude = 400 + 100 * (cols >= 80) - 200 * (cols >= 120)
    candidates = shock_candidates(*fringe_images(0, amplitude))
    np.testing.assert_allclose(candidates, [8.335])


def test_stationary_fringes_and_blank_frames():
    reference, _, time = fringe_images(0, 400)
    for frame in (reference, np.zeros_like(reference)):
        assert np.size(shock_candidates(frame, frame, time)) == 0


@pytest.mark.parametrize("camera", ["VISAR_1w", "VISAR_2w", "KEPLER1", "KEPLER2"])
def test_prepared_reference_matches_detector_on_camera_grid(camera):
    rows, cols = np.ogrid[:100, :200]
    reference, _, _ = fringe_images(0, 400)
    prepared = ShockReference(reference, camera=camera)
    options = {"W": 15, "F": 2, "p_thresh": 1e-4, "ds": 0.15, "regs": 4}
    expected_times = []

    for onset, delay in [(100, 0), (110, 1.3)]:
        phase = 0.75 * (cols >= np.where(rows < 50, onset + 40, onset + 60))
        amplitude = 400 - 200 * (cols >= np.where(rows < 50, onset + 20, onset))
        _, shot, time = fringe_images(phase, amplitude)
        time = time + delay + 0.001 * (time - time[0]) ** 2

        if camera.startswith("KEPLER"):
            expected = shock_candidates(
                cv2.resize(reference, (1024, 1024), interpolation=cv2.INTER_LINEAR),
                cv2.resize(shot, (1024, 1024), interpolation=cv2.INTER_LINEAR),
                np.linspace(time[0], time[-1], 1024),
                **options,
            )
        else:
            expected = shock_candidates(reference, shot, time, **options)

        assert expected.size
        expected_times.append(expected[0])
        np.testing.assert_array_equal(
            prepared.candidates(shot, time, **options), expected
        )
        np.testing.assert_array_equal(
            shock_candidates(reference, shot, time, camera=camera, **options),
            expected,
        )

    assert expected_times[0] < expected_times[1]


def test_kepler_rejects_misaligned_shot_or_invalid_time_before_resampling():
    cols = np.arange(200)
    reference, shot, time = fringe_images(0.75 * (cols >= 140), 400)
    prepared = ShockReference(reference, camera="KEPLER1")
    assert prepared.candidates(shot, time).size
    time_with_nan = time.copy()
    time_with_nan[100] = np.nan
    time_with_duplicate = time.copy()
    time_with_duplicate[100] = time[99]

    for invalid_shot, invalid_time in [
        (shot[:-1], time),
        (shot, time[:-1]),
        (shot, time_with_nan),
        (shot, time_with_duplicate),
    ]:
        assert prepared.candidates(invalid_shot, invalid_time).size == 0
        candidates = shock_candidates(
            reference, invalid_shot, invalid_time, camera="KEPLER1"
        )
        assert candidates.size == 0


@pytest.mark.parametrize("camera", ["SOP", "KEPLER3"])
def test_unsupported_shock_camera(camera):
    reference, shot, time = fringe_images(0, 400)
    with pytest.raises(ValueError):
        ShockReference(reference, camera=camera)
    with pytest.raises(ValueError):
        shock_candidates(reference, shot, time, camera=camera)


def test_shock_api_imports_without_extra_data():
    script = """
import sys
sys.modules["extra_data"] = None
from dipole_analysis.visar import ShockReference, group_shocks, shock_candidates
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_complete_linkage_discards_singletons_and_orders_means_by_time():
    # 1.00, 1.11 and 1.24 form a chain, but its span exceeds 0.192 ns.
    candidates = [6.0, 1.24, 1.0, 2.0, 1.11, 6.0]
    np.testing.assert_allclose(group_shocks(candidates), [1.055, 6.0])


@pytest.mark.parametrize("candidates", [[], [4.0], [1.0, 5.0]])
def test_no_supported_cluster(candidates):
    assert np.size(group_shocks(candidates)) == 0
