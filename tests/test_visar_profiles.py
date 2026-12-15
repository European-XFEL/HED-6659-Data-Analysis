import h5py
import numpy as np
import pytest
import xarray as xr
from extra_data import DataCollection

from dipole_analysis.visar import (
    DIPOLE,
    DipoleProfile,
    OffsetWindow,
    read_dipole_profiles,
)
from dipole_analysis.visar.association import TrainIdMatch

TIMER = "HED_PLAYGROUND/MDL/MASTER_TIMER_DIPOLE"
SIGNAL = np.array([-0.25, 1.5, 0.125], dtype=np.float32)
TIME = np.array([-1.9, -1.5, 0.25], dtype=np.float64)
PULSE_TIME = 1_767_225_600_000_000_000
MS = 1_000_000


@pytest.fixture
def profile_run(tmp_path):
    def open_run(
        tags,
        *,
        triggers=(100, 120),
        proposal=11658,
        wavelength=1030,
        channel=2,
        time_unit=b"us",
        time_unit_overrides=None,
        axis_unit=None,
        signal_unit=None,
        timer_timestamps=None,
        integration_timestamps=None,
        actual_train_ids=None,
        missing_scope_control=(),
        overrides=None,
        omit=(),
    ):
        """Create a small run with the recorded profile scope source layout."""
        path = tmp_path / "profiles.h5"
        train_ids = np.arange(100, 125, dtype=np.uint64)
        scope = f"HED_DIPOLE/SCOPE/PROFILES_{wavelength}"
        output = f"{scope}:ch{channel}.output"
        sources = [f"CONTROL/{TIMER}", f"CONTROL/{scope}", f"INSTRUMENT/{output}"]
        counts = {
            TIMER: np.ones_like(train_ids),
            scope: (~np.isin(train_ids, missing_scope_control)).astype(np.uint64),
            f"{output}/data": np.count_nonzero(
                train_ids[:, None] == np.array(tags, dtype=np.uint64), axis=1
            ).astype(np.uint64),
        }
        captures = {
            "corrected": SIGNAL + np.arange(len(tags), dtype=SIGNAL.dtype)[:, None],
            "timeAxis": np.tile(TIME, (len(tags), 1)),
            "trainId": np.asarray(tags, dtype=np.uint64),
            "nr_points": np.full(len(tags), SIGNAL.size, dtype=np.int32),
            **(overrides or {}),
        }
        with h5py.File(path, "w") as file:
            file["METADATA/dataFormatVersion"] = [b"1.2"]
            file["METADATA/proposalNumber"] = [proposal]
            file["METADATA/dataSources/dataSourceId"] = np.asarray(sources, dtype="S")
            file["INDEX/trainId"] = train_ids
            file["INDEX/flag"] = np.ones(train_ids.size, dtype=np.uint8)
            for source, count in counts.items():
                file[f"INDEX/{source}/first"] = count.cumsum() - count
                file[f"INDEX/{source}/count"] = count
            # Include a stale tag from before the run in the timer data.
            trigger_values = list(triggers) + [99] * (train_ids.size - len(triggers))
            file[f"CONTROL/{TIMER}/sequenceStart/value"] = np.asarray(
                trigger_values, dtype=np.uint64
            )
            if timer_timestamps is not None:
                file[f"CONTROL/{TIMER}/actualTrainId/timestamp"] = np.asarray(
                    [timer_timestamps.get(tag, 0) for tag in train_ids],
                    dtype=np.uint64,
                )
                if actual_train_ids is None:
                    actual_train_ids = {tag: tag for tag in triggers}
                file[f"CONTROL/{TIMER}/actualTrainId/value"] = np.asarray(
                    [actual_train_ids.get(tag, 99) for tag in train_ids],
                    dtype=np.uint64,
                )
            scope_tags = train_ids[counts[scope] == 1]
            if integration_timestamps is not None:
                scope_times = []
                latest = PULSE_TIME - 2_000 * MS
                observed_tags = set(tags)
                for tag in train_ids:
                    if tag in integration_timestamps or tag in observed_tags:
                        latest = integration_timestamps.get(tag, 0)
                    scope_times.append(latest)
                file[f"CONTROL/{scope}/ch1/rawIntegration/timestamp"] = np.asarray(
                    scope_times, dtype=np.uint64
                )[counts[scope] == 1]
                file[f"CONTROL/{scope}/ch1/rawIntegration/value"] = np.zeros(
                    scope_tags.size, dtype=np.float64
                )
            file[f"CONTROL/{scope}/timeUnit/value"] = [b"ns"] * scope_tags.size
            if time_unit is not None:
                time_unit_overrides = time_unit_overrides or {}
                file[f"CONTROL/{scope}/ch{channel}/timeUnit/value"] = [
                    time_unit_overrides.get(tag, time_unit) for tag in scope_tags
                ]
            for name, values in captures.items():
                if name in omit:
                    continue
                data = file.create_dataset(
                    f"INSTRUMENT/{output}/data/{name}", data=values
                )
                if name == "corrected" and signal_unit is not None:
                    data.attrs["unitSymbol"] = signal_unit
                if name == "timeAxis" and axis_unit is not None:
                    data.attrs["unitSymbol"] = axis_unit
        return DataCollection.from_paths([str(path)], is_single_run=True)

    return open_run


@pytest.mark.parametrize(
    ("proposal", "wavelength", "channel", "time_unit", "signal_unit", "tags", "offset"),
    [
        (11658, 515, 4, "ns", "V", [100, 102, 109], 0),
        (11658, 515, 4, "ns", "V", [101, 102, 109], 1),
        (11658, 1030, 2, "us", None, [100, 101, 109], 1),
        (6659, 1030, 8, "ns", None, [100, 101, 109], 0),
    ],
)
def test_profile_preserves_the_recorded_signal_and_time_axis(
    profile_run, proposal, wavelength, channel, time_unit, signal_unit, tags, offset
):
    with profile_run(
        tags,
        triggers=(120, 100, 100),
        proposal=proposal,
        wavelength=wavelength,
        channel=channel,
        time_unit=time_unit.encode(),
        signal_unit=signal_unit,
    ) as run:
        matched, missing = read_dipole_profiles(run, wavelength, channel)
        method_matched, method_missing = DIPOLE(None, run).profiles(wavelength, channel)

    assert isinstance(matched, DipoleProfile)
    assert (
        matched.match
        == method_matched.match
        == TrainIdMatch(100, (100 + offset,), "matched", 100 + offset, offset)
    )
    assert (
        missing
        == method_missing
        == DipoleProfile(TrainIdMatch(120, (), "missing"), None, "offset_window")
    )
    assert (
        matched.association_method
        == method_matched.association_method
        == "offset_window"
    )
    waveform = matched.waveform
    xr.testing.assert_identical(waveform, method_matched.waveform)
    assert waveform.name == "signal"
    assert waveform.dims == ("time",)
    np.testing.assert_array_equal(waveform.values, SIGNAL + tags.index(100 + offset))
    np.testing.assert_array_equal(waveform.time.values, TIME)
    assert waveform.dtype == SIGNAL.dtype
    assert waveform.time.dtype == TIME.dtype
    assert waveform.time.attrs["units"] == time_unit
    assert waveform.attrs.get("units") == signal_unit


def test_515_default_does_not_choose_between_both_eligible_tags(profile_run):
    with profile_run([100, 101], triggers=(100,), wavelength=515) as run:
        assert read_dipole_profiles(run, 515, 2) == [
            DipoleProfile(
                TrainIdMatch(100, (100, 101), "ambiguous"), None, "offset_window"
            )
        ]


def test_profile_reads_channel_time_units_at_each_recorded_tag(profile_run):
    with profile_run(
        [100, 121],
        wavelength=515,
        time_unit=b"ns",
        time_unit_overrides={100: b"us", 121: b"ms"},
    ) as run:
        profiles = read_dipole_profiles(run, 515, 2)

    assert [profile.match for profile in profiles] == [
        TrainIdMatch(100, (100,), "matched", 100, 0),
        TrainIdMatch(120, (121,), "matched", 121, 1),
    ]
    assert [profile.waveform.time.attrs["units"] for profile in profiles] == [
        "us",
        "ms",
    ]


def test_profile_uses_explicit_axis_unit_when_channel_control_is_unavailable(
    profile_run,
):
    with profile_run([101], time_unit=None, axis_unit="us") as run:
        profile, _ = read_dipole_profiles(run, 1030, 2)

    assert profile.waveform.time.attrs["units"] == "us"


@pytest.mark.parametrize("as_iterable", [False, True])
def test_profile_accepts_bounded_and_empty_window_overrides(profile_run, as_iterable):
    rule = OffsetWindow(0, 0, last_trigger=100)
    if as_iterable:
        rule = iter([rule])
    with profile_run([100, 101, 121]) as run:
        dipole = DIPOLE(None, run)
        matched, unconfigured = dipole.profiles(1030, 2, train_id_offset=rule)
        empty_windows = dipole.profiles(1030, 2, train_id_offset=[])

    assert matched.match == TrainIdMatch(100, (100,), "matched", 100, 0)
    np.testing.assert_array_equal(matched.waveform.values, SIGNAL)
    assert unconfigured == DipoleProfile(
        TrainIdMatch(120, (), "unconfigured"), None, "offset_window"
    )
    assert empty_windows == [
        DipoleProfile(TrainIdMatch(tag, (), "unconfigured"), None, "offset_window")
        for tag in (100, 120)
    ]


@pytest.mark.parametrize("offset", [4, np.int64(-3), 0])
def test_profile_uses_exact_signed_offset(profile_run, offset):
    tags = [107, 109, 110, 111, 113, 114]
    with profile_run(tags, triggers=(110, 120)) as run:
        matched, missing = read_dipole_profiles(run, 1030, 2, train_id_offset=offset)
        method_matched, method_missing = DIPOLE(None, run).profiles(
            1030, 2, train_id_offset=offset
        )

    recorded_id = 110 + int(offset)
    assert (
        matched.match
        == method_matched.match
        == TrainIdMatch(110, (recorded_id,), "matched", recorded_id, int(offset))
    )
    assert (
        missing
        == method_missing
        == DipoleProfile(TrainIdMatch(120, (), "missing"), None, "offset_window")
    )
    xr.testing.assert_identical(matched.waveform, method_matched.waveform)
    np.testing.assert_array_equal(matched.waveform, SIGNAL + tags.index(recorded_id))
    np.testing.assert_array_equal(matched.waveform.time, TIME)


@pytest.mark.parametrize("offset", [True, np.bool_(False), 1.0, [1], "1"])
def test_profile_rejects_invalid_offset_rules(profile_run, offset):
    with profile_run([101]) as run:
        with pytest.raises(TypeError):
            read_dipole_profiles(run, 1030, 2, train_id_offset=offset)
        with pytest.raises(TypeError):
            DIPOLE(None, run).profiles(1030, 2, train_id_offset=offset)


def test_profile_does_not_read_ambiguous_acquisitions(profile_run):
    tags = [103, 111, 111, 121, 122, 124]
    with profile_run(
        tags,
        triggers=(100, 102, 110, 120, 123),
        overrides={"trainId": np.array([99, 99, 99, 99, 99, 124], dtype=np.uint64)},
    ) as run:
        profiles = read_dipole_profiles(
            run, 1030, 2, train_id_offset=OffsetWindow(1, 3)
        )

    assert [profile.match for profile in profiles] == [
        TrainIdMatch(100, (103,), "ambiguous"),
        TrainIdMatch(102, (103,), "ambiguous"),
        TrainIdMatch(110, (111, 111), "ambiguous"),
        TrainIdMatch(120, (121, 122), "ambiguous"),
        TrainIdMatch(123, (124,), "matched", 124, 1),
    ]
    assert all(profile.waveform is None for profile in profiles[:-1])
    np.testing.assert_array_equal(profiles[-1].waveform, SIGNAL + 5)


@pytest.mark.parametrize("wavelength", [515, 1030])
def test_ch1_uses_each_shots_timestamp_with_inclusive_bounds(profile_run, wavelength):
    later_pulse = PULSE_TIME + 2_000 * MS
    with profile_run(
        [101, 107, 112, 121],
        wavelength=wavelength,
        channel=1,
        timer_timestamps={100: PULSE_TIME, 120: later_pulse},
        integration_timestamps={
            101: PULSE_TIME - 50 * MS - 1,
            107: PULSE_TIME - 50 * MS,
            112: later_pulse + 450 * MS,
            121: later_pulse + 450 * MS + 1,
        },
    ) as run:
        profiles = read_dipole_profiles(run, wavelength, 1, train_id_offset=None)
        via_dipole = DIPOLE(None, run).profiles(wavelength, 1)

    assert [profile.match for profile in profiles] == [
        TrainIdMatch(100, (107,), "matched", 107, 7),
        TrainIdMatch(120, (112,), "matched", 112, -8),
    ]
    for index, (profile, via_method) in enumerate(zip(profiles, via_dipole), start=1):
        assert (
            profile.association_method == via_method.association_method == "timestamp"
        )
        assert profile.match == via_method.match
        xr.testing.assert_identical(profile.waveform, via_method.waveform)
        np.testing.assert_array_equal(profile.waveform, SIGNAL + index)
        np.testing.assert_array_equal(profile.waveform.time, TIME)


@pytest.mark.parametrize(
    ("tags", "trigger_times", "candidates"),
    [
        pytest.param([106, 107], {100: 0}, [(106, 107)], id="multiple-acquisitions"),
        pytest.param([106, 106], {100: 0}, [(106, 106)], id="duplicate-recorded-id"),
        pytest.param(
            [106], {100: 0, 102: 100}, [(106,), (106,)], id="competing-triggers"
        ),
    ],
)
def test_ch1_reports_ambiguous_timestamp_claims(
    profile_run, tags, trigger_times, candidates
):
    with profile_run(
        tags,
        channel=1,
        triggers=tuple(trigger_times),
        timer_timestamps={
            tag: PULSE_TIME + delay * MS for tag, delay in trigger_times.items()
        },
        integration_timestamps={tag: PULSE_TIME + tag * MS for tag in tags},
        overrides={"trainId": [99] * len(tags)},
    ) as run:
        profiles = read_dipole_profiles(run, 1030, 1)

    assert profiles == [
        DipoleProfile(TrainIdMatch(trigger, eligible, "ambiguous"), None, "timestamp")
        for trigger, eligible in zip(trigger_times, candidates)
    ]


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"timer_timestamps": None}, id="missing-timer-property"),
        pytest.param(
            {"timer_timestamps": {100: PULSE_TIME}}, id="zero-timer-timestamp"
        ),
        pytest.param(
            {"actual_train_ids": {100: 99, 120: 120}}, id="stale-timer-train-id"
        ),
        pytest.param(
            {"integration_timestamps": None}, id="missing-integration-property"
        ),
        pytest.param(
            {"integration_timestamps": {101: PULSE_TIME + 100 * MS}},
            id="zero-timestamp-on-other-acquisition",
        ),
        pytest.param({"missing_scope_control": (121,)}, id="missing-control-record"),
    ],
)
def test_ch1_reports_unconfigured_when_timestamp_evidence_is_incomplete(
    profile_run, options
):
    timing = {
        "timer_timestamps": {100: PULSE_TIME, 120: PULSE_TIME + 2_000 * MS},
        "integration_timestamps": {
            101: PULSE_TIME + 100 * MS,
            121: PULSE_TIME + 2_100 * MS,
        },
    }
    with profile_run([101, 121], channel=1, **(timing | options)) as run:
        profiles = read_dipole_profiles(run, 1030, 1)

    assert profiles == [
        DipoleProfile(TrainIdMatch(trigger, (), "unconfigured"), None, "timestamp")
        for trigger in (100, 120)
    ]


@pytest.mark.parametrize(
    ("preceding_timestamp", "missing_scope_control"),
    [
        pytest.param(PULSE_TIME + 100 * MS, (), id="stale-timestamp"),
        pytest.param(PULSE_TIME, (100,), id="missing-preceding-record"),
    ],
)
def test_ch1_requires_a_fresh_integration_timestamp(
    profile_run, preceding_timestamp, missing_scope_control
):
    with profile_run(
        [101],
        channel=1,
        triggers=(100,),
        timer_timestamps={100: PULSE_TIME},
        integration_timestamps={100: preceding_timestamp, 101: PULSE_TIME + 100 * MS},
        missing_scope_control=missing_scope_control,
    ) as run:
        profiles = read_dipole_profiles(run, 1030, 1)

    assert profiles == [
        DipoleProfile(TrainIdMatch(100, (101,), "unconfigured"), None, "timestamp")
    ]


def test_ch1_cannot_exclude_an_out_of_window_acquisition_with_a_stale_timestamp(
    profile_run,
):
    with profile_run(
        [101, 109],
        channel=1,
        triggers=(100,),
        timer_timestamps={100: PULSE_TIME},
        integration_timestamps={
            101: PULSE_TIME + 100 * MS,
            108: PULSE_TIME + 600 * MS,
            109: PULSE_TIME + 600 * MS,
        },
    ) as run:
        profiles = read_dipole_profiles(run, 1030, 1)

    assert profiles == [
        DipoleProfile(TrainIdMatch(100, (101,), "unconfigured"), None, "timestamp")
    ]


@pytest.mark.parametrize("tags", [[], [101]], ids=["no-acquisition", "out-of-window"])
def test_ch1_reports_missing_when_there_are_no_eligible_acquisitions(profile_run, tags):
    timing = (
        {
            "timer_timestamps": {100: PULSE_TIME},
            "integration_timestamps": {101: PULSE_TIME + 451 * MS},
        }
        if tags
        else {}
    )
    with profile_run(tags, channel=1, triggers=(100,), **timing) as run:
        profiles = read_dipole_profiles(run, 1030, 1)

    assert profiles == [
        DipoleProfile(TrainIdMatch(100, (), "missing"), None, "timestamp")
    ]


@pytest.mark.parametrize("rule", [1, OffsetWindow(1, 1), [OffsetWindow(1, 1)]])
def test_ch1_explicit_offsets_bypass_timestamp_matching(profile_run, rule):
    with profile_run(
        [101, 112],
        channel=1,
        triggers=(100,),
        timer_timestamps={100: PULSE_TIME},
        actual_train_ids={100: 99},
        integration_timestamps={112: PULSE_TIME + 100 * MS},
    ) as run:
        [profile] = DIPOLE(None, run).profiles(1030, 1, train_id_offset=rule)

    assert profile.match == TrainIdMatch(100, (101,), "matched", 101, 1)
    assert profile.association_method == "offset_window"
    np.testing.assert_array_equal(profile.waveform, SIGNAL)


@pytest.mark.parametrize(
    ("proposal", "channel", "expected_offset"),
    [
        pytest.param(11658, 8, 1, id="ch8-does-not-use-ch1-timing"),
        pytest.param(6659, 1, 0, id="other-proposal-ch1-keeps-exact-tag"),
    ],
)
def test_only_11658_ch1_defaults_to_timestamp_matching(
    profile_run, proposal, channel, expected_offset
):
    with profile_run(
        [100, 101, 102],
        proposal=proposal,
        channel=channel,
        triggers=(100,),
        timer_timestamps={100: PULSE_TIME},
        integration_timestamps={
            100: PULSE_TIME - 200 * MS,
            101: PULSE_TIME - 100 * MS,
            102: PULSE_TIME + 100 * MS,
        },
    ) as run:
        [profile] = read_dipole_profiles(run, 1030, channel)

    tag = 100 + expected_offset
    assert profile.match == TrainIdMatch(100, (tag,), "matched", tag, expected_offset)
    assert profile.association_method == "offset_window"
    np.testing.assert_array_equal(profile.waveform, SIGNAL + expected_offset)


@pytest.mark.parametrize(
    ("channel", "omit"),
    [(3, ()), (2, ("corrected",))],
    ids=["missing-source", "missing-signal-key"],
)
def test_profile_with_absent_signal_reports_missing(profile_run, channel, omit):
    with profile_run([101, 121], omit=omit) as run:
        assert read_dipole_profiles(run, 1030, channel) == [
            DipoleProfile(TrainIdMatch(tag, (), "missing"), None, "offset_window")
            for tag in (100, 120)
        ]


def test_profile_with_only_pre_run_trigger_returns_empty(profile_run):
    with profile_run([101, 121], triggers=(), omit=("timeAxis",)) as run:
        assert read_dipole_profiles(run, 1030, 2) == []


@pytest.mark.parametrize(
    ("options", "error"),
    [
        pytest.param(
            {"overrides": {"trainId": [100]}},
            r"data\.trainId",
            id="embedded-tag-mismatch",
        ),
        pytest.param(
            {"overrides": {"nr_points": [2]}},
            r"data\.nr_points",
            id="sample-count-mismatch",
        ),
        pytest.param(
            {"overrides": {"timeAxis": [TIME[:2]]}},
            r"data\.timeAxis",
            id="paired-array-shape-mismatch",
        ),
        pytest.param(
            {"omit": ("timeAxis",)}, r"data\.timeAxis", id="missing-time-axis"
        ),
        pytest.param(
            {"time_unit": None}, r"ch2\.timeUnit", id="missing-channel-time-unit"
        ),
        pytest.param(
            {"axis_unit": "ns"}, r"data\.timeAxis", id="conflicting-time-unit"
        ),
    ],
)
def test_profile_rejects_malformed_matched_capture(profile_run, options, error):
    with profile_run([101], **options) as run, pytest.raises(ValueError, match=error):
        read_dipole_profiles(run, 1030, 2)
