import numpy as np
import pytest
import xarray as xr

from dipole_analysis.visar import select_profile_waveform


@pytest.mark.parametrize("descending", [False, True])
def test_time_window_preserves_native_samples_and_original_indices(descending):
    times = np.arange(-3, 5) * 0.001
    if descending:
        times = times[::-1]
    profile = xr.DataArray(
        np.arange(8, dtype=np.int16),
        dims="time",
        coords={"time": ("time", times, {"units": "µs"})},
        attrs={"units": "mV"},
    )
    window = select_profile_waveform(profile, window_ns=(-2, 3))
    narrower = select_profile_waveform(window, window_ns=(-1, 2))
    indices = np.flatnonzero((times >= -0.001) & (times <= 0.002))
    np.testing.assert_array_equal(narrower.time, times[indices])
    np.testing.assert_array_equal(narrower, profile.values[indices])
    assert narrower.dtype == profile.dtype
    assert narrower.attrs == {
        "units": "mV",
        "source_sample_count": 8,
        "source_sample_start": indices[0],
    }
    assert narrower.time.attrs == {"units": "µs"}
    assert profile.attrs == {"units": "mV"}


@pytest.mark.parametrize(
    "bounds, message",
    [((2, 1), "start < stop"), ((np.nan, 3), "finite"), ((3, 5), "No profile samples")],
)
def test_time_window_reports_invalid_or_empty_interval(bounds, message):
    trace = xr.DataArray([1, 2], coords={"time": ("time", [0, 1], {"units": "ns"})})
    with pytest.raises(ValueError, match=message):
        select_profile_waveform(trace, window_ns=bounds)


@pytest.mark.parametrize(("unit", "scale"), [("ns", 1), ("µs", 1e-3)])
def test_profile_crop_keeps_both_polarities_and_native_samples(unit, scale):
    signal = np.resize(np.array([-1, 0, 1], dtype=np.float32), 200)
    signal[2] = 50
    signal[60:70] += 25
    signal[110:115] -= 18
    # The five-nanosecond margins fall between samples.
    time = (np.arange(200) * 0.6 - 50) * scale
    waveform = xr.DataArray(
        signal,
        coords={"time": xr.Variable("time", time, attrs={"units": unit})},
        dims="time",
        name="signal",
        attrs={"units": "V"},
    )

    cropped = select_profile_waveform(waveform)

    expected = waveform.isel(time=slice(52, 123)).assign_attrs(
        source_sample_start=52, source_sample_count=200
    )
    xr.testing.assert_identical(cropped, expected)
    assert waveform.attrs == {"units": "V"}


@pytest.mark.parametrize("nonfinite", [False, True])
def test_profile_crop_preserves_inconclusive_trace(nonfinite):
    # The quantized baseline has zero MAD and includes small three-sample excursions.
    signal = np.resize([0, 0, 0, 0, -1, -1, -1, 0, 1], 300).astype(float)
    if nonfinite:
        signal[100:120] = 30
        signal[200] = np.nan
    else:
        signal[100] = 30
    waveform = xr.DataArray(signal, dims="time", coords={"time": np.arange(300)})

    cropped = select_profile_waveform(waveform)

    xr.testing.assert_identical(
        cropped, waveform.assign_attrs(source_sample_start=0, source_sample_count=300)
    )


def test_automatic_window_keeps_step_that_extends_beyond_the_acquisition():
    signal = np.zeros(100)
    signal[20:] = 10
    waveform = xr.DataArray(signal, coords={"time": np.arange(100)})
    cropped = select_profile_waveform(waveform)
    np.testing.assert_array_equal(cropped, waveform)
    assert cropped.attrs["source_sample_start"] == 0
