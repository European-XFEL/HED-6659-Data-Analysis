"""Extract DiPOLE power pulses from individually identified acquisitions."""

import json
from dataclasses import asdict, dataclass

import numpy as np
import xarray as xr
from scipy.stats import median_abs_deviation

from .association import match_train_ids


@dataclass
class _Pulse:
    power: np.ndarray
    before_onset: int
    duration_ns: float
    status: str


def _extract_pulse(samples, energy, dt_ns, threshold_sigma, margin_ns):
    """Crop around the longest contiguous above-threshold interval."""
    if not samples.size or not np.isfinite(samples).all():
        return None
    noise = median_abs_deviation(samples, scale="normal")
    above = samples > np.median(samples) + threshold_sigma * noise
    edges = np.flatnonzero(np.diff(above, prepend=False, append=False))
    if not edges.size:
        return None
    intervals = edges.reshape(-1, 2)
    start, stop = intervals[np.argmax(intervals[:, 1] - intervals[:, 0])]
    duration_ns = float(stop - start) * dt_ns
    margin = int(margin_ns / dt_ns)
    left = max(0, int(start) - margin)
    right = min(samples.size, int(stop) + margin)
    # Preserve the experimental power scaling used by DIPOLE.trace().
    denominator = samples[start:stop].sum() * (duration_ns * 1e-9)
    if not np.isfinite(energy):
        status = "missing_energy"
    elif denominator == 0 or not np.isfinite(denominator):
        status = "invalid_scale"
    else:
        return _Pulse(
            samples[left:right] * (energy / denominator),
            int(start) - left,
            duration_ns,
            "detected",
        )
    return _Pulse(np.full(right - left, np.nan), int(start) - left, duration_ns, status)


def power_traces(
    scope, triggers, shot_frames, windows, energy, threshold_sigma, margin
):
    """Align scope power with the native train IDs of the supplied energy rows."""
    matches = match_train_ids(triggers, () if scope is None else scope.tags, windows)
    frames = energy.trainId.values.tolist()
    row_by_frame = {frame: row for row, frame in enumerate(frames)}
    pulses = {}
    waveforms = []
    durations = np.full(len(frames), np.nan)
    dt_ns = 1e9 / scope.sample_rate if scope is not None and len(scope.tags) else np.nan
    for match in matches:
        if match.recorded_id is None or match.trigger_id not in shot_frames:
            continue
        frame = shot_frames[match.trigger_id]
        row = row_by_frame[frame]
        samples, storage_tag, sample_start = scope.read(match.recorded_id)
        pulse = _extract_pulse(
            samples, energy.values[row], dt_ns, threshold_sigma, margin
        )
        waveforms.append(
            {
                "trigger_id": match.trigger_id,
                "frame_id": frame,
                "acquisition_tag": match.recorded_id,
                "storage_tag": int(storage_tag),
                "sample_start": int(sample_start),
                "sample_count": samples.size,
                "pulse_status": pulse.status if pulse else "no_pulse",
            }
        )
        if pulse is not None:
            pulses[row] = pulse
            durations[row] = pulse.duration_ns

    before = max((p.before_onset for p in pulses.values()), default=0)
    after = max((p.power.size - p.before_onset for p in pulses.values()), default=0)
    power = np.full((len(frames), before + after), np.nan)
    for row, pulse in pulses.items():
        start = before - pulse.before_onset
        power[row, start : start + pulse.power.size] = pulse.power

    return xr.DataArray(
        power,
        dims=("trainId", "time [ns]"),
        coords={
            "trainId": energy.trainId,
            "type": energy.coords["type"],
            "time [ns]": np.arange(-before, after) * dt_ns,
        },
        name="Trace",
        attrs={
            "units": "W",
            "durations": durations,
            "threshold_sigma": threshold_sigma,
            "margin_ns": margin,
            "train_id_association": json.dumps(
                {
                    "windows": [asdict(window) for window in windows],
                    "matches": [asdict(match) for match in matches],
                    "waveforms": waveforms,
                }
            ),
        },
    )
