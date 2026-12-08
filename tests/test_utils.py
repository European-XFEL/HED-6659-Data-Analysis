import h5py
import numpy as np
import pytest
from extra_data import DataCollection

from hed_6659.utils import sample_name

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


@pytest.mark.parametrize("recorded", [False, True])
def test_sample_name_without_the_actual_name_property(sample_run, recorded):
    properties = {SAMPLE_MOVER: {"sampleName": [b"legacy"] * 3}}
    if recorded:
        properties[SAMPLE_POSITION_LIST] = {"sampleName": [b"requested"] * 3}

    with sample_run(properties) as run:
        assert sample_name(run, 100) == "-"
        assert sample_name(run) == "-"


@pytest.mark.parametrize(
    ("proposal", "expected", "run_names"),
    [
        (
            6659,
            ["actual", "mover-101", "mover-102", "mover-103", "UNKNOWN", "-"],
            ["UNKNOWN", "actual", "mover-101", "mover-102", "mover-103"],
        ),
        (
            11658,
            ["actual", "UNKNOWN", "-", "", "UNKNOWN", "-"],
            ["", "UNKNOWN", "actual"],
        ),
    ],
)
def test_legacy_sample_mover_fallback_depends_on_proposal_and_exact_train(
    sample_run, proposal, expected, run_names
):
    with sample_run(
        {
            SAMPLE_POSITION_LIST: {
                "actualSampleName": [b"actual", b"UNKNOWN", b"", b"UNKNOWN"]
            },
            SAMPLE_MOVER: {
                "sampleName": [
                    b"ignored",
                    b"mover-101",
                    b"mover-102",
                    b"mover-103",
                    b"",
                ]
            },
        },
        proposal=proposal,
        counts={
            SAMPLE_POSITION_LIST: [1, 1, 0, 1, 1, 0],
            SAMPLE_MOVER: [1, 1, 1, 1, 1, 0],
        },
    ) as run:
        assert [sample_name(run, tid) for tid in run.train_ids] == expected
        assert sample_name(run) == run_names
        assert sample_name(run, 106) == "-"


def test_6659_uses_mover_when_position_list_is_absent(sample_run):
    with sample_run(
        {SAMPLE_MOVER: {"sampleName": [b"mover"] * 3}}, proposal=6659
    ) as run:
        assert sample_name(run, 100) == "mover"
        assert sample_name(run, 101) == "-"
        assert sample_name(run) == ["mover"]
