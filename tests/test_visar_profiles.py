import h5py
import numpy as np
import pytest
import xarray as xr
from extra_data import DataCollection

from hed_6659.visar import DIPOLE, DipoleProfile, OffsetWindow, read_dipole_profiles
from hed_6659.visar.association import TrainIdMatch

TIMER = "HED_PLAYGROUND/MDL/MASTER_TIMER_DIPOLE"
SIGNAL = np.array([-0.25, 1.5, 0.125], dtype=np.float32)
TIME = np.array([-1.9, -1.5, 0.25], dtype=np.float64)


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
            scope: np.ones_like(train_ids),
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
            file[f"CONTROL/{scope}/timeUnit/value"] = [b"ns"] * train_ids.size
            if time_unit is not None:
                time_unit_overrides = time_unit_overrides or {}
                file[f"CONTROL/{scope}/ch{channel}/timeUnit/value"] = [
                    time_unit_overrides.get(tag, time_unit) for tag in train_ids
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
        == DipoleProfile(TrainIdMatch(120, (), "missing"), None)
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
            DipoleProfile(TrainIdMatch(100, (100, 101), "ambiguous"), None)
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


def test_profile_accepts_bounded_and_empty_window_overrides(profile_run):
    with profile_run([100, 101, 121]) as run:
        dipole = DIPOLE(None, run)
        matched, unconfigured = dipole.profiles(
            1030, 2, windows=[OffsetWindow(0, 0, last_trigger=100)]
        )
        empty_windows = dipole.profiles(1030, 2, windows=[])

    assert matched.match == TrainIdMatch(100, (100,), "matched", 100, 0)
    np.testing.assert_array_equal(matched.waveform.values, SIGNAL)
    assert unconfigured == DipoleProfile(TrainIdMatch(120, (), "unconfigured"), None)
    assert empty_windows == [
        DipoleProfile(TrainIdMatch(tag, (), "unconfigured"), None) for tag in (100, 120)
    ]


@pytest.mark.parametrize("offset", [4, np.int64(-3), 0])
def test_profile_uses_exact_signed_offset(profile_run, offset):
    tags = [107, 109, 110, 111, 113, 114]
    with profile_run(tags, triggers=(110, 120)) as run:
        matched, missing = read_dipole_profiles(run, 1030, 2, offset=offset)
        method_matched, method_missing = DIPOLE(None, run).profiles(
            1030, 2, offset=offset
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
        == DipoleProfile(TrainIdMatch(120, (), "missing"), None)
    )
    xr.testing.assert_identical(matched.waveform, method_matched.waveform)
    np.testing.assert_array_equal(matched.waveform, SIGNAL + tags.index(recorded_id))
    np.testing.assert_array_equal(matched.waveform.time, TIME)


@pytest.mark.parametrize("offset", [True, np.bool_(False), 1.0])
def test_profile_rejects_non_integer_offsets(profile_run, offset):
    with profile_run([101]) as run:
        with pytest.raises(TypeError, match="offset"):
            read_dipole_profiles(run, 1030, 2, offset=offset)
        with pytest.raises(TypeError, match="offset"):
            DIPOLE(None, run).profiles(1030, 2, offset=offset)


@pytest.mark.parametrize("windows", [[], [OffsetWindow(0, 0)]], ids=["empty", "set"])
def test_profile_rejects_combining_offset_and_windows(profile_run, windows):
    with profile_run([100]) as run:
        with pytest.raises(ValueError, match=r"offset.*windows|windows.*offset"):
            read_dipole_profiles(run, 1030, 2, offset=0, windows=windows)
        with pytest.raises(ValueError, match=r"offset.*windows|windows.*offset"):
            DIPOLE(None, run).profiles(1030, 2, offset=0, windows=windows)


def test_profile_does_not_read_ambiguous_acquisitions(profile_run):
    tags = [103, 111, 111, 121, 122, 124]
    with profile_run(
        tags,
        triggers=(100, 102, 110, 120, 123),
        overrides={"trainId": np.array([99, 99, 99, 99, 99, 124], dtype=np.uint64)},
    ) as run:
        profiles = read_dipole_profiles(run, 1030, 2, windows=[OffsetWindow(1, 3)])

    assert [profile.match for profile in profiles] == [
        TrainIdMatch(100, (103,), "ambiguous"),
        TrainIdMatch(102, (103,), "ambiguous"),
        TrainIdMatch(110, (111, 111), "ambiguous"),
        TrainIdMatch(120, (121, 122), "ambiguous"),
        TrainIdMatch(123, (124,), "matched", 124, 1),
    ]
    assert all(profile.waveform is None for profile in profiles[:-1])
    np.testing.assert_array_equal(profiles[-1].waveform, SIGNAL + 5)


@pytest.mark.parametrize(
    ("channel", "omit"),
    [(3, ()), (2, ("corrected",))],
    ids=["missing-source", "missing-signal-key"],
)
def test_profile_with_absent_signal_reports_missing(profile_run, channel, omit):
    with profile_run([101, 121], omit=omit) as run:
        assert read_dipole_profiles(run, 1030, channel) == [
            DipoleProfile(TrainIdMatch(tag, (), "missing"), None) for tag in (100, 120)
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
