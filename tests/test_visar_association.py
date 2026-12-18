from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from dipole_analysis.visar.association import (
    OffsetWindow,
    TrainIdMatch,
    match_train_ids,
)


def test_offset_changes_and_trigger_order():
    windows = [
        OffsetWindow(3, 5, first_trigger=110, last_trigger=120),
        OffsetWindow(-2, -1, first_trigger=100, last_trigger=109),
    ]

    results = match_train_ids([120, 100, 109, 110, 125], [125, 98, 113, 108], windows)

    assert results == [
        TrainIdMatch(120, (125,), "matched", 125, 5),
        TrainIdMatch(100, (98,), "matched", 98, -2),
        TrainIdMatch(109, (108,), "matched", 108, -1),
        TrainIdMatch(110, (113,), "matched", 113, 3),
        TrainIdMatch(125, (), "unconfigured"),
    ]


def test_sop_recordings_alternate_between_trigger_id_and_one_train_later():
    triggers = [
        2179682700,
        2179683140,
        2179683500,
        2179684020,
        2179684480,
        2179684900,
    ]
    recorded_ids = [
        2179682699,
        2179682701,
        2179683140,
        2179683142,
        2179683501,
        2179684021,
        2179684480,
        2179684901,
    ]

    results = match_train_ids(triggers, recorded_ids, [OffsetWindow(0, 1)])

    assert [result.status for result in results] == ["matched"] * len(triggers)
    assert [result.recorded_id for result in results] == [
        2179682701,
        2179683140,
        2179683501,
        2179684021,
        2179684480,
        2179684901,
    ]
    assert [result.offset for result in results] == [1, 0, 1, 1, 0, 1]


def test_open_trigger_ranges_and_unconfigured_gap():
    windows = [
        OffsetWindow(0, 0, last_trigger=3),
        OffsetWindow(0, 0, first_trigger=5),
    ]

    results = match_train_ids(range(6), [0, 3, 4, 5], windows)

    assert [result.status for result in results] == [
        "matched",
        "missing",
        "missing",
        "matched",
        "unconfigured",
        "matched",
    ]


def test_sparse_recordings_do_not_extend_matching_past_offset_window():
    results = match_train_ids(
        [100, 110, 120], [112, 119, 1_000_000_000], [OffsetWindow(1, 2)]
    )

    assert results == [
        TrainIdMatch(100, (), "missing"),
        TrainIdMatch(110, (112,), "matched", 112, 2),
        TrainIdMatch(120, (), "missing"),
    ]


def test_competing_triggers_keep_all_candidates_without_reusing_recorded_id():
    results = match_train_ids([100, 102, 110], [105, 111, 103], [OffsetWindow(1, 3)])

    assert results == [
        TrainIdMatch(100, (103,), "ambiguous"),
        TrainIdMatch(102, (103, 105), "ambiguous"),
        TrainIdMatch(110, (111,), "matched", 111, 1),
    ]


def test_duplicate_observations_are_ambiguous():
    assert match_train_ids([100], [101, 101], [OffsetWindow(1, 1)]) == [
        TrainIdMatch(100, (101, 101), "ambiguous")
    ]


def test_uint64_train_ids_use_signed_arithmetic():
    largest = np.iinfo(np.uint64).max
    results = match_train_ids(
        np.array([largest, 0], dtype=np.uint64),
        np.array([largest - 1], dtype=np.uint64),
        [OffsetWindow(-2, -1)],
    )

    assert results == [
        TrainIdMatch(largest, (largest - 1,), "matched", largest - 1, -1),
        TrainIdMatch(0, (), "missing"),
    ]
    assert type(results[0].trigger_id) is int
    assert type(results[0].recorded_id) is int


def test_empty_inputs():
    assert match_train_ids([], [100], [OffsetWindow(0, 0)]) == []
    assert match_train_ids([100], [], [OffsetWindow(0, 0)]) == [
        TrainIdMatch(100, (), "missing")
    ]
    assert match_train_ids([100], [100], []) == [TrainIdMatch(100, (), "unconfigured")]


@pytest.mark.parametrize(
    "windows",
    [
        [OffsetWindow(0, 0), OffsetWindow(1, 1, first_trigger=110)],
        [
            OffsetWindow(0, 0, first_trigger=110),
            OffsetWindow(1, 1, last_trigger=110),
        ],
        [OffsetWindow(0, 0, last_trigger=110), OffsetWindow(1, 1, last_trigger=109)],
    ],
)
def test_overlapping_trigger_ranges_are_rejected_even_without_triggers(windows):
    with pytest.raises(ValueError, match="validity ranges must not overlap"):
        match_train_ids([], [], windows)


def test_invalid_windows():
    with pytest.raises(ValueError, match="min_offset"):
        OffsetWindow(2, 1)
    with pytest.raises(ValueError, match="first_trigger"):
        OffsetWindow(0, 0, first_trigger=110, last_trigger=100)
    with pytest.raises(ValueError, match="last_trigger must be nonnegative"):
        OffsetWindow(0, 0, last_trigger=-1)
    with pytest.raises(TypeError, match="max_offset must be an integer"):
        OffsetWindow(0, 1.0)
    with pytest.raises(TypeError, match="OffsetWindow instances"):
        match_train_ids([], [], [(0, 0)])


def test_invalid_train_ids():
    with pytest.raises(ValueError, match="trigger IDs must be unique"):
        match_train_ids([100, 100], [], [])
    with pytest.raises(TypeError, match="trigger ID must be an integer"):
        match_train_ids([True], [], [])
    with pytest.raises(ValueError, match="recorded ID must be nonnegative"):
        match_train_ids([], [-1], [])


def test_windows_and_results_are_immutable():
    window = OffsetWindow(1, 1)
    result = match_train_ids([100], [101], [window])[0]

    with pytest.raises(FrozenInstanceError):
        window.min_offset = 0
    with pytest.raises(FrozenInstanceError):
        result.recorded_id = 100
