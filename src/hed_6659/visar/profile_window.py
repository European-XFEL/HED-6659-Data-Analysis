"""Select contiguous samples from a DiPOLE profile in its recorded time base."""

from collections.abc import Sequence

import numpy as np
import xarray as xr
from scipy.stats import median_abs_deviation

_NS_PER_UNIT = {"fs": 1e-6, "ps": 1e-3, "ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}


def _ns_per_time_unit(unit: str) -> float:
    symbol = unit.strip().replace("µ", "u").replace("μ", "u")
    try:
        return _NS_PER_UNIT[symbol]
    except KeyError:
        raise ValueError(f"Unknown profile time unit {unit!r}") from None


def _slice_profile(waveform: xr.DataArray, start: int, stop: int) -> xr.DataArray:
    """Keep [start, stop) and record its position in the original acquisition."""
    return waveform.isel(time=slice(start, stop)).assign_attrs(
        source_sample_start=waveform.attrs.get("source_sample_start", 0) + start,
        source_sample_count=waveform.attrs.get("source_sample_count", waveform.size),
    )


def validate_profile_time_window(window_ns: Sequence[float]) -> tuple[float, float]:
    """Return finite, increasing time bounds in nanoseconds."""
    bounds = np.asarray(window_ns)
    if bounds.shape != (2,) or bounds.dtype.kind not in "iuf":
        raise ValueError("A profile time window requires two numeric bounds in ns")
    start, stop = map(float, bounds)
    if not (np.isfinite(start) and np.isfinite(stop) and start < stop):
        raise ValueError(
            "A profile time window requires finite bounds with start < stop"
        )
    return start, stop


def _select_profile_time_window(
    waveform: xr.DataArray, window_ns: Sequence[float]
) -> xr.DataArray:
    """Keep native samples between the two inclusive time bounds in ns."""
    start, stop = validate_profile_time_window(window_ns)
    scale = _ns_per_time_unit(waveform.time.attrs.get("units", ""))
    times = waveform.time.values
    inside = (times >= start / scale) & (times <= stop / scale)
    hits = np.flatnonzero(inside)
    if not hits.size:
        raise ValueError(
            f"No profile samples in the requested window [{start}, {stop}] ns"
        )
    left, right = int(hits[0]), int(hits[-1]) + 1
    if hits.size != right - left:
        raise ValueError("Profile time window maps to disjoint sample intervals")
    return _slice_profile(waveform, left, right)


def _crop_profile_waveform(waveform: xr.DataArray) -> xr.DataArray:
    """Keep all sustained excursions with baseline margins on the native axis.

    An excursion requires three consecutive samples on one side of the
    median and farther than five robust standard deviations from it. Retain
    the interval spanning all qualifying excursions and add 5 ns on each
    side, with at least three samples where available. For unfamiliar time
    units, the margin is three samples. Keep the full trace if the data or
    time axis cannot establish an excursion bracketed by baseline.
    """
    signal = np.asarray(waveform.values, dtype=float)
    time = waveform.time.values
    count = signal.size
    if (
        count < 3
        or not np.isfinite(signal).all()
        or not np.isfinite(time).all()
        or not np.all(time[1:] > time[:-1])
    ):
        return _slice_profile(waveform, 0, count)

    centered = signal - np.median(signal)
    noise = median_abs_deviation(signal, scale="normal")
    if noise == 0:
        # A quantized baseline can have zero MAD even when it varies by an ADC step.
        noise = np.quantile(np.abs(np.diff(signal)), 0.95)
    excursion = np.where(np.abs(centered) > 5 * noise, np.sign(centered), 0)
    edges = np.flatnonzero(np.diff(excursion, prepend=0, append=0))
    starts, stops = edges[:-1], edges[1:]
    sustained = (stops - starts >= 3) & (excursion[starts] != 0)
    starts, stops = starts[sustained], stops[sustained]
    if not starts.size:
        return _slice_profile(waveform, 0, count)

    first, last = int(starts[0]), int(stops[-1] - 1)
    if first == 0 or last == count - 1:
        # A step at the acquisition boundary cannot identify which level is baseline.
        return _slice_profile(waveform, 0, count)
    start, stop = max(0, first - 3), min(count, last + 4)
    try:
        margin = 5 / _ns_per_time_unit(waveform.time.attrs.get("units", ""))
    except ValueError:
        return _slice_profile(waveform, start, stop)
    start = min(start, int(np.searchsorted(time, time[first] - margin)))
    stop = max(stop, int(np.searchsorted(time, time[last] + margin, side="right")))
    return _slice_profile(waveform, start, stop)


def select_profile_waveform(
    waveform: xr.DataArray,
    *,
    crop: bool = True,
    window_ns: Sequence[float] | None = None,
) -> xr.DataArray:
    """Select a native profile for output, retaining its acquisition indices.

    The default uses the signal to choose a window. Supply inclusive bounds
    in nanoseconds to select a known part of the trace, or crop=False to keep
    the complete acquisition.
    """
    if waveform.dims != ("time",) or "time" not in waveform.coords:
        raise ValueError(
            "A scope profile must have one dimension with native time coordinates"
        )
    if window_ns is not None:
        if not crop:
            raise ValueError("Fixed profile windows require crop=True")
        return _select_profile_time_window(waveform, window_ns)
    if crop:
        return _crop_profile_waveform(waveform)
    return _slice_profile(waveform, 0, waveform.size)
