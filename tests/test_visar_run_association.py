from types import SimpleNamespace

import numpy as np
import pytest
from extra_data.exceptions import PropertyNameError, SourceNameError

from dipole_analysis.visar import OffsetWindow, associate_run
from dipole_analysis.visar.association import TrainIdMatch

TRIGGER_SOURCE = "HED_PLAYGROUND/MDL/MASTER_TIMER_DIPOLE"
CAMERA_KEY = "HED_SYDOR_TEST/CAM/KEPLER_2:daqOutput", "data.image.pixels"
HAM_KEY = "HED_IA2_LH/EXP/HAM_STREAK_CAMERA:daqOutput", "data.image.pixels"
ARM_3_KEY = "HED_EXP_VISAR/EXP/ARM_3_STREAK:daqOutput", "data.image.pixels"
TRACE_KEY = "HED_PLAYGROUND/SCOPE/TEXTRONIX_TEST:output", "ch1.corrected"
ENERGY_KEY = "APP_DIPOLE/MDL/DIPOLE_DIAGNOSTIC", "energy2W"
DELAY_KEY = "APP_DIPOLE/MDL/DIPOLE_TIMING", "actualPosition"


class RecordedRun:
    def __init__(self, triggers, observations):
        self.control_sources = {TRIGGER_SOURCE} if triggers else set()
        self.train_ids = list(triggers)
        self.observations = observations

    def run_metadata(self):
        return {"creationDate": "20241128T105717Z"}

    def __getitem__(self, key):
        if key == (TRIGGER_SOURCE, "sequenceStart"):
            return SimpleNamespace(ndarray=lambda: np.array(self.train_ids, np.uint64))
        observations = self.observations[key]
        if isinstance(observations, Exception):
            raise observations
        return SimpleNamespace(
            train_id_coordinates=lambda: np.array(observations, np.uint64)
        )


@pytest.mark.parametrize(
    ("trigger", "frames", "offset", "other_offset"),
    [
        pytest.param(
            2178756140, range(2178756083, 2178756204, 20), 3, 4, id="p6659-r28"
        ),
        pytest.param(
            2178791200, range(2178791144, 2178791245, 20), 4, 3, id="p6659-r29"
        ),
    ],
)
def test_kepler2_association_uses_the_run_specific_offset(
    trigger, frames, offset, other_offset
):
    run = RecordedRun([trigger], {CAMERA_KEY: frames})
    expected = trigger + offset
    assert associate_run(run, {"KEPLER2": [OffsetWindow(offset, offset)]}) == {
        "KEPLER2": [TrainIdMatch(trigger, (expected,), "matched", expected, offset)]
    }
    assert associate_run(
        run, {"KEPLER2": [OffsetWindow(other_offset, other_offset)]}
    ) == {"KEPLER2": [TrainIdMatch(trigger, (), "missing")]}


@pytest.mark.parametrize(
    ("trigger", "frames", "offset"),
    [
        pytest.param(2179519140, range(2179519081, 2179519202, 20), 1, id="p6659-r144"),
        pytest.param(
            2179519620,
            [
                2179519541,
                2179519561,
                2179519581,
                2179519601,
                2179519622,
                2179519641,
                2179519661,
                2179519681,
            ],
            2,
            id="p6659-r145",
        ),
        pytest.param(2179519980, range(2179519921, 2179520042, 20), 1, id="p6659-r146"),
    ],
)
def test_visar_1w_association_accepts_variable_offsets_within_a_window(
    trigger, frames, offset
):
    run = RecordedRun([trigger], {ARM_3_KEY: frames})
    recorded = trigger + offset
    match = TrainIdMatch(trigger, (recorded,), "matched", recorded, offset)

    assert associate_run(run, {"VISAR_1w": [OffsetWindow(1, 2)]}) == {
        "VISAR_1w": [match]
    }
    exact = match if offset == 1 else TrainIdMatch(trigger, (), "missing")
    assert associate_run(run, {"VISAR_1w": [OffsetWindow(1, 1)]}) == {
        "VISAR_1w": [exact]
    }


def test_visar_2w_association_reads_ham_detector_tags():
    run = RecordedRun([100, 200], {HAM_KEY: [80, 100, 201]})
    assert associate_run(run, {"VISAR_2w": [OffsetWindow(0, 1)]}) == {
        "VISAR_2w": [
            TrainIdMatch(100, (100,), "matched", 100, 0),
            TrainIdMatch(200, (201,), "matched", 201, 1),
        ]
    }


def test_dipole_sources_use_their_own_native_tags_and_keep_duplicate_entries():
    run = RecordedRun(
        [100, 110], {TRACE_KEY: [98, 108, 108], ENERGY_KEY: [100], DELAY_KEY: [111]}
    )
    assert associate_run(
        run,
        {
            "dipole_trace": [OffsetWindow(-2, -2)],
            "dipole_energy": [OffsetWindow(0, 0)],
            "dipole_delay": [OffsetWindow(1, 1)],
        },
    ) == {
        "dipole_trace": [
            TrainIdMatch(100, (98,), "matched", 98, -2),
            TrainIdMatch(110, (108, 108), "ambiguous"),
        ],
        "dipole_energy": [
            TrainIdMatch(100, (100,), "matched", 100, 0),
            TrainIdMatch(110, (), "missing"),
        ],
        "dipole_delay": [
            TrainIdMatch(100, (), "missing"),
            TrainIdMatch(110, (111,), "matched", 111, 1),
        ],
    }


def test_trace_association_uses_ch2_tags_from_2026():
    source = "HED_DIPOLE/SCOPE/PROFILES_515:ch2.output"
    run = RecordedRun(
        [100],
        {
            TRACE_KEY: [100],
            (source, "data.signal"): [100],
            (source, "data.corrected"): [101],
        },
    )
    run.run_metadata = lambda: {"creationDate": "20260101T000000Z"}

    assert associate_run(run, {"dipole_trace": [OffsetWindow(0, 1)]}) == {
        "dipole_trace": [TrainIdMatch(100, (101,), "matched", 101, 1)]
    }


def test_missing_sources_keys_and_observations_leave_triggers_in_results():
    run = RecordedRun(
        [100, 110],
        {
            TRACE_KEY: SourceNameError(TRACE_KEY[0]),
            ENERGY_KEY: PropertyNameError(ENERGY_KEY[1], ENERGY_KEY[0]),
            DELAY_KEY: [],
        },
    )
    sources = ["dipole_trace", "dipole_energy", "dipole_delay"]
    results = associate_run(
        run, {source: [OffsetWindow(0, 0, last_trigger=100)] for source in sources}
    )
    assert results == {
        source: [
            TrainIdMatch(100, (), "missing"),
            TrainIdMatch(110, (), "unconfigured"),
        ]
        for source in sources
    }


def test_absent_trigger_source_produces_no_associations():
    run = RecordedRun([], {CAMERA_KEY: [100]})

    assert associate_run(run, {"KEPLER2": [OffsetWindow(0, 0)]}) == {"KEPLER2": []}


def test_unrelated_io_failure_propagates():
    run = RecordedRun([100], {TRACE_KEY: OSError("unreadable index")})

    with pytest.raises(OSError, match="unreadable index"):
        associate_run(run, {"dipole_trace": [OffsetWindow(0, 0)]})


def test_unknown_source_is_rejected():
    run = RecordedRun([100], {})

    with pytest.raises(ValueError, match="KEPLER3"):
        associate_run(run, {"KEPLER3": [OffsetWindow(0, 0)]})
