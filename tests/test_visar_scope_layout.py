from types import SimpleNamespace

import numpy as np
import pytest

from scripts.inspect_dipole_scope import inspect_run, scope_layout

POINTS = 8
TRIGGER_LEVEL = 1.44
SCOPE_SOURCE = "HED_PLAYGROUND/SCOPE/TEXTRONIX_TEST"
TRIGGER_SOURCE = "HED_PLAYGROUND/MDL/MASTER_TIMER_DIPOLE"


def _trigger_rows(blocks_per_row, segments_per_row=10):
    rows = np.zeros((len(blocks_per_row), segments_per_row * POINTS))
    for row, block_count in zip(rows, blocks_per_row):
        for block in range(block_count):
            start = block * POINTS
            row[start + 4 : start + POINTS] = 4.0
    return rows


def test_packed_rows_assign_each_segment_to_its_indexed_entry():
    rows = _trigger_rows([5, 0, 0, 0, 0, 3, 0, 0])
    rows[1:5] = 6e-307

    assert scope_layout(rows, POINTS, TRIGGER_LEVEL) == [
        (0, 0),
        (0, 8),
        (0, 16),
        (0, 24),
        (0, 32),
        (5, 0),
        (5, 8),
        (5, 16),
    ]


def test_one_segment_per_indexed_entry():
    rows = _trigger_rows([1, 1, 1], segments_per_row=1)

    assert scope_layout(rows, POINTS, TRIGGER_LEVEL) == [(0, 0), (1, 0), (2, 0)]


@pytest.mark.parametrize(
    "blocks_per_row",
    [
        pytest.param([2, 0, 0, 1], id="missing-segment"),
        pytest.param([0, 2, 0], id="orphaned-first-entry"),
        pytest.param([2, 1, 0], id="overlapping-rows"),
        pytest.param([3, 0], id="excess-segment"),
    ],
)
def test_inconsistent_segment_counts_raise(blocks_per_row):
    rows = _trigger_rows(blocks_per_row)

    with pytest.raises(ValueError):
        scope_layout(rows, POINTS, TRIGGER_LEVEL)


def test_segment_with_two_rising_edges_raises():
    rows = _trigger_rows([1], segments_per_row=1)
    rows[0, 1:3] = 4.0

    with pytest.raises(ValueError):
        scope_layout(rows, POINTS, TRIGGER_LEVEL)


class RecordedScopeRun:
    def __init__(self):
        self.control_sources = {SCOPE_SOURCE, TRIGGER_SOURCE}
        self.instrument_sources = {SCOPE_SOURCE + ":output"}
        self.train_ids = np.arange(100, 122, dtype=np.uint64)
        self.acquisition_ids = np.array([100, 111, 121], dtype=np.uint64)
        count = np.isin(self.train_ids, self.acquisition_ids).astype(np.uint64)
        first = np.cumsum(count) - count
        self.file = SimpleNamespace(
            train_ids=self.train_ids,
            get_index=lambda source, group: (first, count),
        )
        ch1 = np.zeros((3, 10 * POINTS))
        ch1[0, [0, POINTS, 2 * POINTS]] = [0.09, 0.02, 0.01]
        ch2 = np.zeros_like(ch1)
        ch2[0, [0, POINTS, 2 * POINTS]] = [0.01, 0.08, 0.02]
        self.values = {
            (SCOPE_SOURCE, "triggerSource"): [b"CH4"],
            (SCOPE_SOURCE, "triggerLevel"): [TRIGGER_LEVEL],
            (SCOPE_SOURCE + ":output", "ch1.corrected"): ch1,
            (SCOPE_SOURCE + ":output", "ch2.corrected"): ch2,
            (SCOPE_SOURCE + ":output", "ch4.corrected"): _trigger_rows([3, 0, 0]),
            (TRIGGER_SOURCE, "sequenceStart"): [111, 120],
        }
        for channel in (1, 2, 4):
            self.values[SCOPE_SOURCE + ":output", f"ch{channel}.nr_points"] = [
                POINTS
            ] * 3
            self.values[SCOPE_SOURCE + ":output", f"ch{channel}.nr_frames"] = [1] * 3
            self.values[SCOPE_SOURCE + ":output", f"ch{channel}.trainId"] = (
                self.acquisition_ids
            )

    def __getitem__(self, source_key):
        values = np.asarray(self.values[source_key])
        return SimpleNamespace(
            files=[self.file],
            shape=values.shape,
            ndarray=lambda: values,
            train_id_coordinates=lambda: self.acquisition_ids,
            train_from_id=lambda train_id: (
                train_id,
                values[np.searchsorted(self.acquisition_ids, train_id)],
            ),
        )

    def run_metadata(self):
        return {"runNumber": 1}


def test_inspect_run_matches_by_acquisition_tag_and_reports_missing_trigger():
    matched, missing = inspect_run(RecordedScopeRun())

    assert matched["status"] == "matched"
    assert matched["trigger_id"] == matched["acquisition_tag"] == 111
    assert matched["storage_tag"] == 100
    assert matched["sample_start"] == POINTS
    assert matched["sample_count"] == POINTS
    assert matched["ch1_peak_v"] == pytest.approx(0.02)
    assert matched["ch1_strongest_other_tag"] == 100
    assert matched["ch2_peak_v"] == pytest.approx(0.08)
    assert matched["ch2_strongest_other_tag"] == 121
    assert missing["trigger_id"] == 120
    assert missing["status"] == "missing"
