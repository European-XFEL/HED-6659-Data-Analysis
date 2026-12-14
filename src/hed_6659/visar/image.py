"""Correct streak camera images using NumPy arrays.

Images can be a single `(rows, columns)` frame or a batch of shape
`(frames, rows, columns)`, including a batch of zero frames. Both corrections
preserve the image dtype. Supported dtypes are uint8, uint16, int16, float32,
and float64.

To reuse a KEPLER calibration for multiple frames or batches::

    map_x, map_y = build_dewarp_maps(control_points, output_shape)
    corrected_shots = correct_kepler_image(shots, map_x, map_y)
    corrected_reference = correct_kepler_image(reference, map_x, map_y)
"""

from operator import index

import cv2
import numpy as np
from scipy.interpolate import griddata

__all__ = ["build_dewarp_maps", "correct_binned_image", "correct_kepler_image"]


def _nonzero_slices(image: np.ndarray) -> tuple[slice, slice]:
    """Bound nonzero pixels in a 2D image, keeping the full grid if blank."""

    def extent(occupied):
        indices = np.flatnonzero(occupied)
        if not indices.size:
            return slice(0, occupied.size)
        return slice(int(indices[0]), int(indices[-1]) + 1)

    return extent(image.any(axis=1)), extent(image.any(axis=0))


def _as_frames(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim not in (2, 3) or 0 in image.shape[-2:]:
        raise ValueError("image must contain 2D frames with nonzero rows and columns")
    if image.dtype not in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
        raise TypeError("image dtype must be uint8, uint16, int16, float32, or float64")
    return image[None] if image.ndim == 2 else image


def correct_binned_image(image: np.ndarray) -> np.ndarray:
    """Correct 2×2 binning and orientation for SOP, VISAR_1w and VISAR_2w frames.

    The established calibration grid has shape `(2 * rows, 2 * columns)`.
    Use OpenCV cubic interpolation with the output row count as the resize
    width and the output column count as the resize height. The subsequent
    90° counterclockwise rotation and vertical flip transpose the resized frame
    into calibration grid order.
    """
    frames = _as_frames(image)
    count, rows, columns = frames.shape
    corrected = np.empty((count, 2 * rows, 2 * columns), dtype=frames.dtype)
    for frame, output in zip(frames, corrected):
        # A counterclockwise rotation followed by a vertical flip is a transpose.
        output[:] = cv2.resize(
            frame, (2 * rows, 2 * columns), interpolation=cv2.INTER_CUBIC
        ).T
    return corrected[0] if np.ndim(image) == 2 else corrected


def correct_kepler_image(
    image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray
) -> np.ndarray:
    """Rotate, dewarp, and orient KEPLER frames.

    Rotate each frame 90° counterclockwise, sample it with OpenCV cubic
    interpolation, then flip the result horizontally. The maps give source
    column (`map_x`) and row (`map_y`) coordinates in the rotated frame.
    They must be equally shaped 2D arrays and their shape defines the output
    frame shape. Pixels beyond the frame use a constant zero border. Map
    entries outside the calibration hull, represented by NaN, also yield zero.
    """
    frames = _as_frames(image)
    map_x = np.asarray(map_x, dtype=np.float32)
    map_y = np.asarray(map_y, dtype=np.float32)
    if map_x.ndim != 2 or map_x.shape != map_y.shape or not map_x.size:
        raise ValueError("map_x and map_y must have the same nonempty 2D shape")

    corrected = np.empty((len(frames), *map_x.shape), dtype=frames.dtype)
    for frame, output in zip(frames, corrected):
        dewarped = cv2.remap(
            np.rot90(frame),
            map_x,
            map_y,
            cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
        )
        output[:] = np.fliplr(dewarped)
    return corrected[0] if np.ndim(image) == 2 else corrected


def build_dewarp_maps(
    control_points: np.ndarray, output_shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate KEPLER calibration points into OpenCV remapping arrays.

    Each row in `control_points` gives a source row, source column,
    destination row, and destination column in that order. Source coordinates
    refer to the rotated frame and destination coordinates to the dewarped
    frame before the final horizontal flip. Supply at least three noncollinear
    destination points.

    Linearly interpolate the source coordinates on a grid of shape
    `output_shape` (rows, columns). Return `(map_x, map_y)` as float32 arrays,
    with NaN outside the convex hull of the destination control points.
    """
    points = np.asarray(control_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 4 or len(points) < 3:
        raise ValueError("control_points must have shape (n, 4) with at least 3 points")
    if not np.isfinite(points).all():
        raise ValueError("control_points must be finite")
    rows, columns = map(index, output_shape)
    if rows <= 0 or columns <= 0:
        raise ValueError("output_shape must contain positive rows and columns")

    grid_rows, grid_columns = np.ogrid[:rows, :columns]
    source = griddata(
        points[:, 2:], points[:, :2], (grid_rows, grid_columns), method="linear"
    )
    return source[..., 1].astype(np.float32), source[..., 0].astype(np.float32)
