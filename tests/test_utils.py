import h5py
import numpy as np
import pytest
from extra_data import DataCollection

from dipole_analysis.utils import ppu_trigger, run_sample_name, sample_name

SAMPLE_POSITION_LIST = "HED_PLAYGROUND/MDL/SamplePositionList_2"
SAMPLE_MOVER = "COMP_HED_IA2_DLC/MDL/DlcSampleMover"


@pytest.fixture
def sample_run(tmp_path):
    def open_run(properties, proposal=11658, counts=None):
        if counts is None:
            counts = {source: [1, 0, 1, 1] for source in properties}
        train_count = len(next(iter(counts.values())))
        path = tmp_path / "sample.h5"
        with h5py.File(path, "w") as file:
            file["METADATA/dataFormatVersion"] = [b"1.2"]
            file["METADATA/proposalNumber"] = [proposal]
            file["METADATA/dataSources/dataSourceId"] = [
                f"CONTROL/{source}".encode() for source in properties
            ]
            file["INDEX/trainId"] = np.arange(100, 100 + train_count, dtype=np.uint64)
            file["INDEX/flag"] = np.ones(train_count, dtype=np.uint8)
            for source, keys in properties.items():
                count = np.array(counts[source], dtype=np.uint64)
                file[f"INDEX/{source}/first"] = count.cumsum() - count
                file[f"INDEX/{source}/count"] = count
                for key, values in keys.items():
                    file[f"CONTROL/{source}/{key}/value"] = values
        return DataCollection.from_paths([str(path)], is_single_run=True)

    return open_run


def test_sample_name_uses_the_actual_name_on_the_selected_train(sample_run):
    with sample_run(
        {
            SAMPLE_POSITION_LIST: {
                "actualSampleName": [b"Z", b"A", b"Z"],
                "sampleName": [b"requested"] * 3,
            },
            SAMPLE_MOVER: {"sampleName": [b"legacy"] * 3},
        }
    ) as run:
        assert sample_name(run, 100) == "Z"
        assert sample_name(run, np.uint64(102)) == "A"
        assert sample_name(run) == ["A", "Z"]
        assert sample_name(run, 101) == "-"
        assert sample_name(run, 104) == "-"


@pytest.mark.parametrize("source_present", [False, True], ids=["no-source", "no-key"])
@pytest.mark.parametrize(
    ("proposal", "source", "other_source", "other_key"),
    [
        pytest.param(
            6659, SAMPLE_MOVER, SAMPLE_POSITION_LIST, "actualSampleName", id="6659"
        ),
        pytest.param(
            9316, SAMPLE_MOVER, SAMPLE_POSITION_LIST, "actualSampleName", id="9316"
        ),
        pytest.param(
            11658, SAMPLE_POSITION_LIST, SAMPLE_MOVER, "sampleName", id="11658"
        ),
    ],
)
def test_sample_name_without_the_proposal_property(
    sample_run, proposal, source, other_source, other_key, source_present
):
    properties = {other_source: {other_key: [b"other"] * 3}}
    if source_present:
        properties[source] = {"unrelated": [b"value"] * 3}

    with sample_run(properties, proposal=proposal) as run:
        assert sample_name(run, 100) == "-"
        assert sample_name(run) == "-"
        assert run_sample_name(run) == "-"


@pytest.mark.parametrize(
    ("proposal", "expected", "run_names"),
    [
        pytest.param(
            6659,
            ["mover-Z", "UNKNOWN", "mover-A", "-", "", "mover-Z"],
            ["", "UNKNOWN", "mover-A", "mover-Z"],
            id="6659",
        ),
        pytest.param(
            9316,
            ["foil-Z", "foil-A", "foil-Z", "-", "foil-A", "foil-A"],
            ["foil-A", "foil-Z"],
            id="9316",
        ),
        pytest.param(
            11658,
            ["actual", "position-101", "-", "position-103", "position-104", "-"],
            ["actual", "position-101", "position-103", "position-104"],
            id="11658",
        ),
    ],
)
def test_sample_name_uses_only_the_proposal_source_on_each_train(
    sample_run, proposal, expected, run_names
):
    with sample_run(
        {
            SAMPLE_POSITION_LIST: {
                "actualSampleName": [
                    b"actual",
                    b"position-101",
                    b"position-103",
                    b"position-104",
                ]
            },
            SAMPLE_MOVER: {
                "actualSampleName": [
                    b"foil-Z",
                    b"foil-A",
                    b"foil-Z",
                    b"foil-A",
                    b"foil-A",
                ],
                "sampleName": [
                    b"mover-Z",
                    b"UNKNOWN",
                    b"mover-A",
                    b"",
                    b"mover-Z",
                ],
            },
        },
        proposal=proposal,
        counts={
            SAMPLE_POSITION_LIST: [1, 1, 0, 1, 1, 0],
            SAMPLE_MOVER: [1, 1, 1, 0, 1, 1],
        },
    ) as run:
        assert [sample_name(run, tid) for tid in run.train_ids] == expected
        assert sample_name(run) == run_names
        assert sample_name(run, 106) == "-"


@pytest.mark.parametrize(
    ("shot", "preshot", "expected"),
    [
        (102, 100, "foil-B"),
        (101, 100, "-"),  # The mover has no readback on the shot train.
        (None, 100, "foil-A"),
        (None, None, "foil-A, foil-B"),
    ],
)
def test_run_sample_name_prefers_shot_then_preshot(sample_run, shot, preshot, expected):
    properties = {SAMPLE_MOVER: {"actualSampleName": [b"foil-A", b"foil-B", b"foil-A"]}}
    for timer, train in [("DIPOLE", shot), ("PPU", preshot)]:
        if train is not None:
            source = f"HED_PLAYGROUND/MDL/MASTER_TIMER_{timer}"
            properties[source] = {"sequenceStart": [train] * 3}

    with sample_run(properties, proposal=9316) as run:
        assert run_sample_name(run) == expected


def test_6659_uses_mover_without_a_position_list(sample_run):
    with sample_run(
        {SAMPLE_MOVER: {"sampleName": [b"mover"] * 3}}, proposal=6659
    ) as run:
        assert sample_name(run, 100) == "mover"
        assert sample_name(run, 101) == "-"
        assert sample_name(run) == ["mover"]


@pytest.mark.parametrize(
    ("starts", "length", "offset", "expected"),
    [
        ([102] * 4, 1, 0, [102]),  # The only recorded start is in this run.
        ([95, 98, 102, 102], 3, 0, [100, 102, 103]),  # Both run boundaries.
        ([100, 101, 101, 102], 2, -1, [100, 101, 102]),  # Overlapping sequences.
    ],
)
def test_ppu_trigger_selects_in_run_sequence_trains(
    sample_run, starts, length, offset, expected
):
    ppu = "HED_XTD6_PPU/MDL/PPU_TRIGGER"
    with sample_run(
        {
            ppu: {
                "trainTrigger/sequenceStart": np.array(starts, dtype=np.uint64),
                "trainTrigger/numberOfTrains": [length] * 4,
            }
        },
        counts={ppu: [1, 1, 1, 1]},
    ) as run:
        assert ppu_trigger(run, offset=offset) == expected
