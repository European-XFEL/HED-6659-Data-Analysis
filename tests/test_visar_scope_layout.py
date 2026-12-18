import json
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from dipole_analysis.visar import DIPOLE, OffsetWindow
from dipole_analysis.visar.scope import scope_layout
from scripts.inspect_dipole_scope import inspect_run

POINTS = 8
TRIGGER_LEVEL = 1.44
SCOPE_SOURCE = "HED_PLAYGROUND/SCOPE/TEXTRONIX_TEST"
PROFILE_SCOPE = "HED_DIPOLE/SCOPE/PROFILES_515"
CH2 = f"{PROFILE_SCOPE}:ch2.output"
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
    def __init__(self, packed=True):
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
        if packed:
            ch4 = _trigger_rows([3, 0, 0])
            acquisition_starts = (0, [0, POINTS, 2 * POINTS])
        else:
            ch4 = _trigger_rows([1, 1, 1], segments_per_row=1)
            acquisition_starts = (slice(None), 0)
        ch1 = np.zeros_like(ch4)
        ch1[acquisition_starts] = [0.09, 0.02, 0.01]
        ch1[(0, POINTS + 1) if packed else (1, 1)] = 0.01
        ch2 = np.zeros_like(ch1)
        ch2[acquisition_starts] = [0.01, 0.08, 0.02]
        self.values = {
            (SCOPE_SOURCE, "samplerate"): [1e9],
            (SCOPE_SOURCE, "triggerSource"): [b"CH4"],
            (SCOPE_SOURCE, "triggerLevel"): [TRIGGER_LEVEL],
            (SCOPE_SOURCE + ":output", "ch1.corrected"): ch1,
            (SCOPE_SOURCE + ":output", "ch2.corrected"): ch2,
            (SCOPE_SOURCE + ":output", "ch4.corrected"): ch4,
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


@pytest.mark.parametrize("packed", [True, False], ids=["packed", "ordinary"])
def test_dipole_trace_reads_exact_acquisition_from_scope_layout(packed, monkeypatch):
    run = RecordedScopeRun(packed=packed)
    dipole = DIPOLE(None, run)
    energy = xr.DataArray([20, 120], dims="trainId", coords=dipole.dataset.coords)
    monkeypatch.setattr(dipole, "energy", lambda: energy)

    trace = dipole.trace()

    assert trace.trainId.values.tolist() == [111, 120]
    pulse = trace.sel(trainId=111, **{"time [ns]": slice(0, 1)})
    np.testing.assert_allclose(pulse, np.array([2, 1]) / 3 * (20 / 2e-9))
    np.testing.assert_allclose(trace.attrs["durations"], [2, np.nan])
    assert np.isnan(trace.sel(trainId=120)).all()
    diagnostics = json.loads(trace.attrs["train_id_association"])
    (waveform,) = diagnostics["waveforms"]
    assert waveform["trigger_id"] == waveform["acquisition_tag"] == 111
    assert waveform["storage_tag"] == (100 if packed else 111)
    assert waveform["sample_start"] == (POINTS if packed else 0)
    assert waveform["sample_count"] == POINTS


@pytest.fixture
def dual_scope_trace(monkeypatch):
    run = RecordedScopeRun()
    run.instrument_sources.add(CH2)
    run.values[PROFILE_SCOPE, "samplerate"] = [10e9]
    signal = np.zeros((3, 16))
    signal[:, 5:8] = [1, 3, 2]
    run.values[CH2, "data.corrected"] = signal
    run.values[CH2, "data.signal"] = np.zeros_like(signal)

    def trace(date, proposal=12345, **kwargs):
        run.run_metadata = lambda: {"creationDate": date, "proposalNumber": proposal}
        laser = DIPOLE(None, run, **kwargs)
        energy = xr.DataArray([20, 12], dims="trainId", coords=laser.dataset.coords)
        monkeypatch.setattr(laser, "energy", lambda: energy)
        return laser.trace(margin=0)

    return trace


def test_before_2026_keeps_ch1_even_with_ch2_present(dual_scope_trace):
    power = dual_scope_trace("20251231T235959Z")
    np.testing.assert_allclose(power.attrs["durations"], [2, np.nan])
    np.testing.assert_allclose(power[0], np.array([2, 1]) / 3 * (20 / 2e-9))


@pytest.mark.parametrize("date", ["20260101T000000Z", "20270101T000000Z", None])
def test_modern_or_undated_run_uses_corrected_ch2_and_sample_rate(
    dual_scope_trace, date
):
    power = dual_scope_trace(date)
    np.testing.assert_allclose(power["time [ns]"], [0, 0.1, 0.2])
    np.testing.assert_allclose(power.attrs["durations"], [0.3, np.nan])
    np.testing.assert_allclose(power[0], np.array([1, 3, 2]) * 20 / 6 / 0.3e-9)


@pytest.mark.parametrize("proposal", [9316, 11658])
def test_ch2_offset_and_override(dual_scope_trace, proposal):
    default = dual_scope_trace("20261206T030609Z", proposal)
    exact = dual_scope_trace(
        "20261206T030609Z",
        proposal,
        dipole_windows={"dipole_trace": [OffsetWindow(0, 0)]},
    )
    (shot,) = json.loads(default.attrs["train_id_association"])["waveforms"]
    assert (shot["trigger_id"], shot["acquisition_tag"]) == (111, 121)
    (shot,) = json.loads(exact.attrs["train_id_association"])["waveforms"]
    assert (shot["trigger_id"], shot["acquisition_tag"]) == (111, 111)
    np.testing.assert_allclose(default.attrs["durations"], [0.3, np.nan])
