import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from dipole_analysis.visar import (
    build_dewarp_maps,
    correct_binned_image,
    correct_kepler_image,
)


@pytest.mark.parametrize("width", [2, 3])
def test_binned_image_preserves_the_calibrated_pixel_geometry(width):
    raw = np.array([[10, 30, 60], [110, 150, 200]], dtype=np.uint16)[:, :width]
    # The camera pipeline historically supplied the raw rows before columns
    # to OpenCV, whose resize argument gives the output width before height.
    expanded = cv2.resize(raw, (4, 2 * width), interpolation=cv2.INTER_CUBIC)
    expected = np.flipud(np.rot90(expanded))

    corrected = correct_binned_image(raw)

    assert corrected.shape == (4, 2 * width)
    assert corrected.dtype == np.uint16
    np.testing.assert_array_equal(corrected, expected)


@pytest.fixture
def kepler_sample():
    raw = np.array(
        [[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]], dtype=np.uint8
    )
    map_x = np.array([[1, 2, 0], [0, 1, np.nan]], dtype=np.float32)
    map_y = np.array([[0, 2, 3], [1, 3, np.nan]], dtype=np.float32)
    expected = np.array([[10, 31, 23], [0, 20, 12]], dtype=np.uint8)
    return raw, map_x, map_y, expected


def test_kepler_maps_sample_rotated_rows_and_columns_before_horizontal_flip(
    kepler_sample,
):
    raw, map_x, map_y, expected = kepler_sample
    corrected = correct_kepler_image(raw, map_x, map_y)

    assert corrected.dtype == raw.dtype
    np.testing.assert_array_equal(corrected, expected)


@pytest.mark.parametrize("camera", ["binned", "kepler"])
def test_batch_and_empty_images_keep_frame_shape_and_dtype(camera, kepler_sample):
    raw, map_x, map_y, _ = kepler_sample
    frames = np.stack([raw, raw + 5]).astype(np.float32)
    if camera == "binned":
        correct = correct_binned_image
        args = ()
        shape = (6, 8)
    else:
        correct = correct_kepler_image
        args = (map_x, map_y)
        shape = (2, 3)

    corrected = correct(frames, *args)
    empty = correct(frames[:0], *args)

    assert corrected.shape == (2, *shape)
    assert empty.shape == (0, *shape)
    assert corrected.dtype == empty.dtype == frames.dtype
    np.testing.assert_array_equal(
        corrected, np.stack([correct(frame, *args) for frame in frames])
    )


def test_dewarp_map_interpolates_source_columns_and_rows_on_output_grid():
    # Input points express src_row = row + col / 2 and src_col = col + 2 * row
    # on the output square (0, 0) to (2, 2).
    points = [[0, 0, 0, 0], [1, 2, 0, 2], [2, 4, 2, 0], [3, 6, 2, 2]]

    map_x, map_y = build_dewarp_maps(np.array(points), (3, 4))

    assert map_x.dtype == map_y.dtype == np.float32
    np.testing.assert_array_equal(
        map_x, [[0, 1, 2, np.nan], [2, 3, 4, np.nan], [4, 5, 6, np.nan]]
    )
    np.testing.assert_array_equal(
        map_y, [[0, 0.5, 1, np.nan], [1, 1.5, 2, np.nan], [2, 2.5, 3, np.nan]]
    )


def test_image_api_imports_without_extra_data():
    script = """
import sys
sys.modules["extra_data"] = None
from dipole_analysis.visar import build_dewarp_maps, correct_binned_image, correct_kepler_image
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize("camera_name", ["_StreakCamera", "_VISAR", "_KEPLER"])
def test_camera_image_preserves_train_coordinates_and_caches_pixels(
    camera_name, kepler_sample
):
    import xarray as xr

    from dipole_analysis.visar import visar

    raw, map_x, map_y, kepler_expected = kepler_sample
    camera = object.__new__(getattr(visar, camera_name))
    camera.dataset = xr.Dataset(
        coords={"trainId": [123], "type": ("trainId", ["shot"])}
    )
    camera.detector = Mock()
    camera.detector.ndarray.return_value = raw[None]
    camera.cal = SimpleNamespace(map=Mock(return_value=(map_x, map_y)))

    image = camera.image()

    assert image.dims == ("trainId", "dim_0", "dim_1")
    assert image.trainId.values.tolist() == [123]
    assert image.type.values.tolist() == ["shot"]
    expected = (
        kepler_expected if camera_name == "_KEPLER" else correct_binned_image(raw)
    )
    np.testing.assert_array_equal(image.values, expected[None])
    xr.testing.assert_identical(camera.image(), image)
    camera.detector.ndarray.assert_called_once_with()
    if camera_name == "_KEPLER":
        camera.cal.map.assert_called_once_with()


def test_camera_calibration_reads_maps_for_the_selected_sweep(tmp_path):
    from dipole_analysis.visar.visar import CalibrationData

    points = [[0, 0, 0, 0], [1, 0, 1, 0], [0, 2, 0, 2], [1, 2, 1, 2]]
    np.savetxt(tmp_path / "10ns.csv", points, delimiter=",")
    camera = SimpleNamespace(
        detector=SimpleNamespace(entry_shape=(2, 3)),
        sweep_time=lambda: 10,
    )
    calibration = CalibrationData(camera)
    calibration.config.update(
        transformationMaps={"10ns": "10ns.csv", "20ns": "missing.csv"},
        dirTransformationMaps=str(tmp_path),
    )

    map_x, map_y = calibration.map()

    np.testing.assert_array_equal(map_x, [[0, 1, 2], [0, 1, 2]])
    np.testing.assert_array_equal(map_y, [[0, 0, 0], [1, 1, 1]])
