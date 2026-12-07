"""Compute calibrated streak camera axes from pixel counts and timing values."""

from operator import index

import numpy as np

__all__ = ["space_axis_um", "time_axis_ns"]


def _pixel_count(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    try:
        count = index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if count < 0:
        raise ValueError(f"{name} must be nonnegative")
    return count


def _time_polynomial(coefficients) -> np.poly1d:
    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.ndim != 1 or coefficients.size == 0:
        raise ValueError("coefficients must be a nonempty one-dimensional sequence")
    return np.poly1d(np.append(coefficients[::-1], 0.0))


def time_axis_ns(
    n_columns: int,
    coefficients,
    *,
    dipole_zero_pixel,
    dipole_delay_ns,
    sweep_delay_ns,
    fel_offset_ns=0.0,
) -> np.ndarray:
    """Return one calibrated time in nanoseconds per corrected image column.

    Supply the sweep calibration coefficients in ascending power order,
    starting with the linear term in ns/pixel. The polynomial has zero
    intercept. Supply the calibrated DiPOLE zero as a column index in
    `dipole_zero_pixel`, the DiPOLE delay in ns as `dipole_delay_ns`, the
    sweep trigger delay minus its calibration reference in ns as
    `sweep_delay_ns`, and the FEL time offset in ns as `fel_offset_ns`.
    The value at column x is P(x) - (P(dipole_zero_pixel) + dipole_delay_ns
    - sweep_delay_ns) - fel_offset_ns.

    Each keyword timing input can be scalar or a one-dimensional sequence.
    All sequences must have the same length and follow frame order. Scalar
    inputs return shape `(n_columns,)` when used alone and apply to every
    frame when used with sequences. A batch returns shape `(frames,
    n_columns)` and may have zero frames. Use NaN for missing timing values.

    For example, calibrate two 1024-column frames with different DiPOLE delays
    and the same sweep delay relative to the reference.

    >>> times = time_axis_ns(
    ...     1024, [0.02], dipole_zero_pixel=100,
    ...     dipole_delay_ns=[1.0, 1.5], sweep_delay_ns=0.25,
    ... )
    >>> times.shape
    (2, 1024)
    """
    count = _pixel_count(n_columns, "n_columns")
    polynomial = _time_polynomial(coefficients)
    timing = tuple(
        np.asarray(value, dtype=float)
        for value in (dipole_zero_pixel, dipole_delay_ns, sweep_delay_ns, fel_offset_ns)
    )
    if any(value.ndim > 1 for value in timing):
        raise ValueError("timing inputs must be scalar or one-dimensional")
    frame_counts = {len(value) for value in timing if value.ndim == 1}
    if len(frame_counts) > 1:
        raise ValueError("per-frame timing inputs must have the same length")
    if frame_counts:
        timing = tuple(value[..., None] for value in timing)

    zero_pixel, dipole_delay, sweep_delay, fel_offset = timing
    offset = polynomial(zero_pixel) + dipole_delay - sweep_delay
    return polynomial(np.arange(count)) - offset - fel_offset


def space_axis_um(n_rows: int, pixel_size_um) -> np.ndarray:
    """Return corrected image row positions in micrometres, centred at zero.

    Supply the calibrated row spacing in micrometres per pixel as
    `pixel_size_um`. The output has shape `(n_rows,)`.
    """
    count = _pixel_count(n_rows, "n_rows")
    pixel_size = np.asarray(pixel_size_um, dtype=float)
    if pixel_size.ndim != 0:
        raise ValueError("pixel_size_um must be scalar")
    axis = np.arange(count) * pixel_size
    return axis - axis.mean() if axis.size else axis
