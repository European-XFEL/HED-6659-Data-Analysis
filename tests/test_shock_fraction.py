import csv
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from hed_6659.xrd import varex
from hed_6659.xrd.shock_fraction import estimate_shock_fraction, plot_shock_fraction


def test_weighted_asymmetric_fit():
    # The positive residual in the first bin has weight 0.5 * (1/2)**2.
    # The negative residual in the second bin has weight 1.
    fraction = estimate_shock_fraction([1, 2, np.nan, 7], [0.8, 0.6, 3, np.inf])
    assert fraction == pytest.approx((0.125 * 0.8 + 2 * 0.6) / (0.125 + 4), abs=1e-5)


@pytest.mark.parametrize("scale, expected", [(-1, 0), (0.6, 0.6), (2, 1)])
def test_bounded_preshot_multiplier(scale, expected):
    preshot = np.array([-1, 0, 4, 8])
    fraction = estimate_shock_fraction(preshot, scale * preshot)
    assert 0 <= fraction <= 1
    # The notebook's trust-constr solver approaches active bounds from the interior.
    assert fraction == pytest.approx(expected, abs=2e-4)


@pytest.mark.parametrize("preshot, shot", [([0], [3]), ([1], [np.nan]), ([1, 2], [1])])
def test_unusable_lineouts(preshot, shot):
    with pytest.raises(ValueError):
        estimate_shock_fraction(preshot, shot)


def test_failed_projection_saves_detector_data_without_a_lineout():
    processor = object.__new__(varex.XRDProcessor)
    processor.project = Mock(return_value=None)
    processor.save = Mock()
    assert processor.process_train(20, "preshot") is None
    processor.save.assert_called_once_with(20, "preshot")


def test_plot_shows_scaled_preshot_and_signed_difference():
    q = np.array([2.0, 2.5, 3.0])
    preshot = np.array([1.0, 4.0, 8.0])
    shot = np.array([1.5, 1.0, 7.0])
    figure = plot_shock_fraction(q, preshot, shot, 0.5, 20, 30)
    overlay, residual = figure.axes
    for line, expected in zip(
        [*overlay.lines, residual.lines[-1]], [shot, [0.5, 2, 4], [1, -1, 3]], strict=True,
    ):
        np.testing.assert_array_equal(line.get_xdata(), q)
        np.testing.assert_array_equal(line.get_ydata(), expected)


def test_run_pairs_only_preceding_fel_only_trains(monkeypatch, tmp_path):
    monkeypatch.setattr(varex, "fel_trigger", lambda run: [60, 20, 40, 30])
    monkeypatch.setattr(varex, "dipole_trigger", lambda run: [10, 30, 50, 70, 80])
    q = np.arange(3)
    intensity = np.array([1, 5, 2])
    lineout = SimpleNamespace(radial=q, intensity=intensity)
    half = SimpleNamespace(radial=q, intensity=0.5 * intensity)
    lineouts = {
        10: half,
        20: lineout,
        30: half,
        40: None,
        50: half,
        60: half,
        70: SimpleNamespace(radial=q + 1, intensity=intensity),
        80: SimpleNamespace(radial=q, intensity=0.25 * intensity),
    }
    processor = object.__new__(varex.XRDProcessor)
    processor.run = object()
    processor.output = tmp_path
    processor.process_train = Mock(side_effect=lambda tid, kind: lineouts[tid])
    processor.process()

    processor.process_train.assert_any_call(30, kind="shot")
    assert processor.process_train.call_count == len(lineouts)
    with (tmp_path / "shock_fraction.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["preshot_train_id"], row["shot_train_id"]) for row in rows] == [
        ("20", "30"), ("60", "80"),
    ]
    assert [float(row["shock_fraction"]) for row in rows] == pytest.approx([0.5, 0.5], abs=1e-5)
    assert sorted(p.name for p in tmp_path.glob("*.png")) == [
        "shock_fraction_tid_30.png", "shock_fraction_tid_80.png",
    ]
