import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from dipole_analysis.visar import space_axis_um, time_axis_ns


def test_time_axis_uses_ascending_coefficients_and_fractional_dipole_zero():
    result = time_axis_ns(
        4,
        [2, 0.5],
        dipole_zero_pixel=1.5,
        dipole_delay_ns=3,
        sweep_delay_ns=1,
        fel_offset_ns=0.75,
    )

    np.testing.assert_allclose(result, [-6.875, -4.375, -0.875, 3.625])


@pytest.mark.parametrize(
    ("timing", "expected"),
    [
        ({"dipole_delay_ns": [1]}, [[-1, 1]]),
        ({"sweep_delay_ns": [1]}, [[1, 3]]),
        ({"fel_offset_ns": [1]}, [[-1, 1]]),
    ],
)
def test_single_entry_timing_vectors_keep_a_train_dimension(timing, expected):
    offsets = {"dipole_delay_ns": 0, "sweep_delay_ns": 0} | timing

    result = time_axis_ns(2, [2], dipole_zero_pixel=0, **offsets)

    np.testing.assert_allclose(result, expected)


def test_nonfinite_timing_affects_only_its_train():
    result = time_axis_ns(
        2,
        [2],
        dipole_zero_pixel=1,
        dipole_delay_ns=[2, np.nan, 3],
        sweep_delay_ns=4,
        fel_offset_ns=[0, 1, 2],
    )

    np.testing.assert_allclose(result, [[0, 2], [np.nan, np.nan], [-3, -1]])


@pytest.mark.parametrize(
    ("delay", "sweep"),
    [([1], [1, 2]), ([], [1]), ([[1, 2]], 0)],
)
def test_time_axis_rejects_mismatched_or_multidimensional_timing(delay, sweep):
    with pytest.raises(ValueError):
        time_axis_ns(
            4, [1], dipole_zero_pixel=0, dipole_delay_ns=delay, sweep_delay_ns=sweep
        )


@pytest.mark.parametrize(("columns", "delay", "shape"), [(4, [], (0, 4)), (0, 0, (0,))])
def test_time_axis_handles_empty_inputs(columns, delay, shape):
    result = time_axis_ns(
        columns, [1], dipole_zero_pixel=0, dipole_delay_ns=delay, sweep_delay_ns=0
    )

    assert result.shape == shape


@pytest.mark.parametrize(
    ("rows", "expected"),
    [(0, []), (1, [0]), (3, [-3, 0, 3]), (4, [-4.5, -1.5, 1.5, 4.5])],
)
def test_space_axis_is_centered_on_the_corrected_rows(rows, expected):
    np.testing.assert_allclose(space_axis_um(rows, 3), expected)


def test_axis_api_imports_without_extra_data():
    script = """
import sys
sys.modules["extra_data"] = None
from dipole_analysis.visar import space_axis_um, time_axis_ns
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize(
    ("rate", "fel_offset"),
    [(None, 0), ("4.5 MHz", 443.077), (b"2.25 MHz", 886.1538)],
)
def test_camera_axes_use_selected_run_timing_and_preserve_train_coordinates(
    rate, fel_offset
):
    from dipole_analysis.visar.visar import CalibrationData, _StreakCamera

    camera = object.__new__(_StreakCamera)
    camera._frame_selection = ({100: 101, 200: 201}, 80)
    camera.dataset = xr.Dataset(coords=camera.coords)
    camera.dataset["image"] = (("trainId", "dim_0", "dim_1"), np.zeros((3, 4, 3)))
    camera.dataset["Sweep delay"] = ("trainId", [1, 2, 5])
    delays = xr.DataArray([3, 0], dims="trainId", coords={"trainId": [201, 80]})
    camera.dipole = SimpleNamespace(delay=lambda: delays)
    camera.sweep_time = lambda: 10
    camera.cal = CalibrationData(camera)
    camera.cal.config.update(
        dx=3,
        pixDipole_0ns={"10ns": 1.5, "20ns": 1},
        timeAxisPolynomial={"10ns": [0.5, 0.25], "20ns": [1]},
    )

    class Selection(dict):
        @property
        def control_sources(self):
            return self.keys()

    camera.sel = Selection()
    if rate is not None:
        first_rate = "2.25 MHz" if isinstance(rate, str) else b"4.5 MHz"
        camera.sel["APP_DIPOLE/MDL/DIPOLE_TIMING"] = {
            "addNbBunches": SimpleNamespace(ndarray=lambda: np.array([0, 2, 1])),
            "accRepRate": SimpleNamespace(ndarray=lambda: np.array([first_rate, rate])),
        }

    time = camera._time_axis()
    space = camera._space_axis()

    assert time.dims == ("trainId", "Time")
    assert space.dims == ("trainId", "Space")
    assert time.attrs == {"units": "ns"}
    assert space.attrs == {"units": "um"}
    for axis in (time, space):
        assert axis.trainId.values.tolist() == [80, 101, 201]
        assert axis.type.values.tolist() == ["reference", "shot", "shot"]
    expected_time = np.array(
        [[-0.3125, 0.4375, 1.6875], [np.nan] * 3, [0.6875, 1.4375, 2.6875]]
    )
    np.testing.assert_allclose(time.values, expected_time - fel_offset)
    np.testing.assert_allclose(space.values, [[-4.5, -1.5, 1.5, 4.5]] * 3)
