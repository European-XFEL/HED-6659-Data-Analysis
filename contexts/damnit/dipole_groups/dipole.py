"""DAMNIT variables for DiPOLE data associated with physical laser triggers."""

from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
from damnit_ctx import Cell, Group, Variable

from dipole_analysis.damnit.dipole import (
    profile_cell_from_matches,
    scalar_cell,
    trace_cell,
)
from dipole_analysis.visar import DIPOLE, OffsetWindow
from dipole_analysis.visar.profile_window import (
    select_profile_waveform,
    validate_profile_time_window,
)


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
    return profile_cell_from_matches(profiles, wavelength_nm, channel)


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
            return scalar_cell(dipole.energy())

    @Variable(title="Delay", data="raw")
    def delay(self, run, dipole: "self#_dipole"):  # noqa: F821
        """Delay per physical trigger. The summary is the mean of finite values."""
        if dipole.dataset.sizes["trainId"]:
            return scalar_cell(dipole.delay())

    @Variable(title="Power", data="raw")
    def power(self, run, dipole: "self#_dipole"):  # noqa: F821
        """Calibrated power per trigger, with time relative to pulse onset."""
        if dipole.dataset.sizes["trainId"]:
            power = dipole.trace()
            calibrated = np.flatnonzero(np.isfinite(power.values).any(axis=1))
            traces = [power.isel(trainId=i) for i in calibrated]
            return trace_cell(power, traces, share_time=True)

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
