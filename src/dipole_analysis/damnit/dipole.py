"""Format DiPOLE scalar and waveform measurements for DAMNIT."""

import numpy as np
import xarray as xr
from damnit_ctx import Cell

from ..visar import DipoleProfile


def scalar_cell(readout):
    values = readout.values
    finite = values[np.isfinite(values)]
    return Cell(readout, summary_value=finite.mean() if finite.size else "missing")


def trace_cell(data, traces, *, share_time=False):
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


def profile_cell_from_matches(profiles, wavelength_nm, channel):
    dataset = _profile_dataset(profiles, wavelength_nm, channel)
    traces = [
        profile.waveform
        for profile in profiles
        if profile.waveform is not None and np.isfinite(profile.waveform.values).any()
    ]
    return trace_cell(dataset, traces)
