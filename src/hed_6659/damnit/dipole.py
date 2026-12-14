"""DAMNIT variables for DiPOLE data associated with physical laser triggers."""

from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
import xarray as xr
from damnit_ctx import Cell, Group, Variable

from ..visar import DIPOLE, DipoleProfile, OffsetWindow
from ..visar.profile_window import (
    select_profile_waveform,
    validate_profile_time_window,
)


def _scalar_cell(readout):
    values = readout.values
    finite = values[np.isfinite(values)]
    return Cell(readout, summary_value=finite.mean() if finite.size else "missing")


def _trace_cell(data, traces, *, share_time=False):
    """Use DAMNIT's native sparkline for one trace and stack multiple traces."""
    if not traces:
        return None

    cell = Cell(data, preview=traces[0])
    if len(traces) == 1:
        return cell

    from matplotlib.figure import Figure

    figure = Figure(figsize=(3, 1), dpi=100)
    axes = figure.subplots(len(traces), sharex=share_time)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1, hspace=0.1)
    for ax, trace in zip(axes, traces):
        time = trace[trace.dims[0]]
        single_point = np.isfinite(trace.values).sum() == 1
        ax.plot(time, trace, marker="o" if single_point else None)
        ax.margins(x=0.02, y=0.12)
        ax.set_axis_off()
    cell.summary_value = Cell(figure).get_summary()
    return cell


def _profile_dataset(
    profiles: list[DipoleProfile], wavelength_nm: int, channel: int
) -> xr.Dataset:
    """Pack variable-length captures and candidate lists in trigger order."""
    matches = [profile.match for profile in profiles]
    resolved = [match for match in matches if match.recorded_id is not None]
    waveforms = [profile.waveform for profile in profiles]
    captures = [waveform for waveform in waveforms if waveform is not None]
    sample_count = np.asarray(
        [0 if waveform is None else waveform.size for waveform in waveforms],
        dtype=np.int64,
    )
    candidate_count = np.asarray(
        [len(match.candidate_ids) for match in matches],
        dtype=np.int64,
    )

    return xr.Dataset(
        data_vars={
            "status": ("trainId", [match.status for match in matches]),
            "association_method": (
                "trainId",
                [profile.association_method for profile in profiles],
            ),
            "recorded_train_id": (
                "matched_trigger_id",
                np.asarray([match.recorded_id for match in resolved], dtype=np.uint64),
            ),
            "train_id_offset": (
                "matched_trigger_id",
                np.asarray([match.offset for match in resolved], dtype=np.int64),
                {"long_name": "Recorded train ID minus physical trigger ID"},
            ),
            "candidate_start": ("trainId", candidate_count.cumsum() - candidate_count),
            "candidate_count": ("trainId", candidate_count),
            "candidate_train_id": (
                "candidate",
                np.fromiter(
                    (tag for match in matches for tag in match.candidate_ids),
                    dtype=np.uint64,
                ),
            ),
            "sample_start": ("trainId", sample_count.cumsum() - sample_count),
            "sample_count": ("trainId", sample_count),
            "source_sample_start": (
                "trainId",
                np.asarray(
                    [
                        waveform.attrs["source_sample_start"]
                        if waveform is not None
                        else 0
                        for waveform in waveforms
                    ],
                    dtype=np.int64,
                ),
                {"long_name": "First retained sample index in the native acquisition"},
            ),
            "source_sample_count": (
                "trainId",
                np.asarray(
                    [
                        waveform.attrs["source_sample_count"]
                        if waveform is not None
                        else 0
                        for waveform in waveforms
                    ],
                    dtype=np.int64,
                ),
                {"long_name": "Number of samples in the native acquisition"},
            ),
            "signal": (
                "sample",
                np.concatenate([capture.values for capture in captures])
                if captures
                else np.empty(0),
            ),
            "time": (
                "sample",
                np.concatenate([capture.time.values for capture in captures])
                if captures
                else np.empty(0),
            ),
            "signal_units": (
                "trainId",
                [
                    waveform.attrs.get("units", "") if waveform is not None else ""
                    for waveform in waveforms
                ],
            ),
            "time_units": (
                "trainId",
                [
                    waveform.time.attrs["units"] if waveform is not None else ""
                    for waveform in waveforms
                ],
            ),
        },
        coords={
            "trainId": np.asarray(
                [match.trigger_id for match in matches], dtype=np.uint64
            ),
            "matched_trigger_id": np.asarray(
                [match.trigger_id for match in resolved], dtype=np.uint64
            ),
        },
        attrs={"wavelength_nm": wavelength_nm, "channel": channel},
    )


def _profile_cell_from_matches(profiles, wavelength_nm, channel):
    dataset = _profile_dataset(profiles, wavelength_nm, channel)
    traces = [
        profile.waveform
        for profile in profiles
        if profile.waveform is not None and np.isfinite(profile.waveform.values).any()
    ]
    return _trace_cell(dataset, traces)


def _profile_cell(
    dipole, wavelength_nm, channel, train_id_offset, crop_profiles, window_ns
):
    if not dipole.dataset.sizes["trainId"]:
        return None
    profiles = dipole.profiles(wavelength_nm, channel, train_id_offset=train_id_offset)
    profiles = [
        replace(
            profile,
            waveform=select_profile_waveform(
                profile.waveform, crop=crop_profiles, window_ns=window_ns
            ),
        )
        if profile.waveform is not None
        else profile
        for profile in profiles
    ]
    return _profile_cell_from_matches(profiles, wavelength_nm, channel)


@Group(tags=["Laser", "DiPOLE"])
class DiPOLE:
    """Compute standalone DiPOLE measurements from a DAMNIT raw run.

    `dipole_windows` configures train ID matching for `dipole_energy`,
    `dipole_delay` and `dipole_trace`. Each profile scope defaults to channel 1
    and uses the reader's proposal-specific association rule. Set its
    `profile_515_train_id_offset` or `profile_1030_train_id_offset` to an exact
    signed offset or to offset windows to override the reader's default.

    Profile datasets store one row per physical trigger. By default, matched
    waveforms are cropped around detected pulses. Captures without a reliably
    detected pulse are stored in full. Set `profile_515_window_ns` or
    `profile_1030_window_ns` to a pair of inclusive bounds in ns on that
    scope's native time axis to select a fixed window. Set `crop_profiles=False`
    to always store full captures and leave both fixed windows unset. Each row's
    `sample_start` and `sample_count` locate its native `signal` and `time`
    samples in the stored dataset.
    `source_sample_start` gives the zero-based start of the retained slice in
    the original capture. Add `sample_count` for the exclusive stop.
    `source_sample_count` gives the original length.
    `candidate_start` and `candidate_count` index the recorded train ID
    candidates. `recorded_train_id` and `train_id_offset` are indexed by
    `matched_trigger_id`. An empty units string means the units are
    unspecified. Power and profile cells show a sparkline for one trace or
    a stack of traces in trigger order. Cells without usable traces stay
    empty. Otherwise the first trace is the detail preview and all matches
    are stored.
    """

    dipole_windows: Mapping[str, Sequence[OffsetWindow]] | None = None
    crop_profiles: bool = True
    profile_515_window_ns: Sequence[float] | None = None
    profile_1030_window_ns: Sequence[float] | None = None
    profile_515_channel: int = 1
    profile_1030_channel: int = 1
    profile_515_train_id_offset: int | OffsetWindow | Sequence[OffsetWindow] | None = (
        None
    )
    profile_1030_train_id_offset: int | OffsetWindow | Sequence[OffsetWindow] | None = (
        None
    )

    def __post_init__(self):
        for window_ns in (self.profile_515_window_ns, self.profile_1030_window_ns):
            if window_ns is not None:
                if not self.crop_profiles:
                    raise ValueError("Fixed profile windows require crop_profiles=True")
                validate_profile_time_window(window_ns)

    @Variable(data="raw", transient=True)
    def _dipole(self, run):
        return DIPOLE(None, run, dipole_windows=self.dipole_windows)

    @Variable(title="Triggers", data="raw")
    def triggers(self, run, dipole: "self#_dipole"):  # noqa: F821
        """Physical laser trigger train IDs. The summary is the number of triggers."""
        train_ids = dipole.dataset.trainId
        if train_ids.size:
            return Cell(
                train_ids.rename("trigger_train_id"), summary_value=train_ids.size
            )

    @Variable(title="Energy", data="raw")
    def energy(self, run, dipole: "self#_dipole"):  # noqa: F821
        """Energy per physical trigger. The summary is the mean of finite values."""
        if dipole.dataset.sizes["trainId"]:
            return _scalar_cell(dipole.energy())

    @Variable(title="Delay", data="raw")
    def delay(self, run, dipole: "self#_dipole"):  # noqa: F821
        """Delay per physical trigger. The summary is the mean of finite values."""
        if dipole.dataset.sizes["trainId"]:
            return _scalar_cell(dipole.delay())

    @Variable(title="Power", data="raw")
    def power(self, run, dipole: "self#_dipole"):  # noqa: F821
        """Calibrated power per trigger, with time relative to pulse onset."""
        if dipole.dataset.sizes["trainId"]:
            power = dipole.trace()
            calibrated = np.flatnonzero(np.isfinite(power.values).any(axis=1))
            traces = [power.isel(trainId=i) for i in calibrated]
            return _trace_cell(power, traces, share_time=True)

    @Variable(title="515 nm profile", data="raw")
    def profile_515(self, run, dipole: "self#_dipole"):  # noqa: F821
        """All matched 515 nm profile captures and per-trigger diagnostics."""
        return _profile_cell(
            dipole,
            515,
            self.profile_515_channel,
            self.profile_515_train_id_offset,
            self.crop_profiles,
            self.profile_515_window_ns,
        )

    @Variable(title="1030 nm profile", data="raw")
    def profile_1030(self, run, dipole: "self#_dipole"):  # noqa: F821
        """All matched 1030 nm profile captures and per-trigger diagnostics."""
        return _profile_cell(
            dipole,
            1030,
            self.profile_1030_channel,
            self.profile_1030_train_id_offset,
            self.crop_profiles,
            self.profile_1030_window_ns,
        )
