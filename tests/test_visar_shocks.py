import numpy as np
import pytest

from hed_6659.visar.shock import group_shocks, shock_candidates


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


def test_complete_linkage_discards_singletons_and_orders_means_by_time():
    # 1.00, 1.11 and 1.24 form a chain, but its span exceeds 0.192 ns.
    candidates = [6.0, 1.24, 1.0, 2.0, 1.11, 6.0]
    np.testing.assert_allclose(group_shocks(candidates), [1.055, 6.0])


@pytest.mark.parametrize("candidates", [[], [4.0], [1.0, 5.0]])
def test_no_supported_cluster(candidates):
    assert np.size(group_shocks(candidates)) == 0
