#!/usr/bin/env python3
"""Shock breakout detection for calibrated VISAR fringe images (P9316 SBO)."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import median_filter
from scipy.stats import chi2

from .devices import BINNED_VISAR_CAMERAS, KEPLER_CAMERAS

SAMPLE_SPACING_NS = 0.16
FUTURE_POINTS = 1
CLUSTER_TOLERANCE_NS = 1.2 * FUTURE_POINTS * SAMPLE_SPACING_NS
_KEPLER_SIZE = 1024


def _fringe_roi(reference):
    """Locate the central 98% of the Otsu-thresholded reference fringes."""
    import cv2

    x, y, width, height = cv2.boundingRect((reference != 0).astype(np.uint8))
    if width == 0 or height == 0:
        return None

    crop = reference[y : y + height, x : x + width]
    if crop.dtype not in (np.uint8, np.uint16):
        # OpenCV's Otsu threshold requires an unsigned 8- or 16-bit image.
        crop = cv2.normalize(
            crop.astype(float), None, 0, 65535, cv2.NORM_MINMAX, dtype=cv2.CV_16U
        )
    _, mask = cv2.threshold(crop, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if not mask.any():
        return None

    def central_slice(axis, offset):
        profile = mask.mean(axis=axis)
        cumulative = np.cumsum(profile) / profile.sum()
        start, stop = np.searchsorted(cumulative, [0.01, 0.99], side="right")
        return slice(offset + start, offset + stop)

    return central_slice(1, y), central_slice(0, x)


def _carrier_wavelength(reference_roi):
    # Estimate the fringe period from the first 20 time columns.
    profile = reference_roi[:, :20].mean(axis=1)
    if profile.min() == profile.max():
        return None
    size = len(profile)
    spectrum = np.abs(np.fft.fft(profile)[: size // 2 : -1])
    if not spectrum.size or not spectrum.any():
        return None
    carrier_bin = np.argmax(spectrum) + 1
    return round(1 / np.fft.fftfreq(size)[carrier_bin])


def _phase_amplitude(image, wavelength):
    n_fringes = image.shape[0] // wavelength
    image = median_filter(image[: n_fringes * wavelength], size=5)
    # Retain the positive-frequency carrier and its two neighboring bins.
    keep = np.abs(np.arange(image.shape[0]) - n_fringes) <= 1
    filtered = np.fft.ifft(np.fft.fft(image, axis=0) * keep[:, None], axis=0)
    increments = np.zeros(image.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        increments[:, 1:] = np.angle(filtered[:, 1:] / filtered[:, :-1])
    phase = np.unwrap(np.cumsum(increments, axis=1), axis=1)
    return phase, np.abs(filtered)


def _crossings(signal, W, F, p_thresh, increasing):
    """Find the first sample of each excursion below the p-value threshold."""
    windows = sliding_window_view(np.diff(signal), W + F)
    past, future = windows[:, :W], windows[:, W:]
    past_mean = past.mean(axis=1, keepdims=True)
    future_mean = future.mean(axis=1, keepdims=True)
    pooled_rss = ((windows - windows.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    split_rss = ((past - past_mean) ** 2).sum(axis=1) + (
        (future - future_mean) ** 2
    ).sum(axis=1)
    # Both variance estimates use the same divisor, W + F.
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = (W + F) * (
            np.log(pooled_rss / (W + F)) - np.log(split_rss / (W + F))
        )
    change = (future_mean - past_mean).ravel()
    expected_sign = change > 0 if increasing else change < 0
    below = expected_sign & ((1 - chi2.cdf(statistic, df=1)) < p_thresh)
    return W + np.flatnonzero(below & ~np.r_[False, below[:-1]])


def _earliest_region(signal, time, sampled_time, W, F, p_thresh, regs, increasing):
    """Keep all crossings from the region with the earliest first crossing."""
    earliest = np.empty(0)
    region_height = round(signal.shape[0] / regs)
    for index in range(regs):
        rows = signal[index * region_height : (index + 1) * region_height]
        if rows.size == 0:
            continue
        trace = np.interp(sampled_time, time, rows.mean(axis=0))
        crossing_times = sampled_time[_crossings(trace, W, F, p_thresh, increasing)]
        if crossing_times.size and (
            not earliest.size or crossing_times[0] < earliest[0]
        ):
            earliest = crossing_times
    return earliest


def _detector_image(frame, resize):
    if frame.dtype.kind not in "biuf":
        return None
    if resize:
        if frame.dtype not in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
            frame = frame.astype(np.float64)
    elif frame.dtype.kind == "f" and frame.dtype not in (np.float32, np.float64):
        frame = frame.astype(np.float64)
    if not np.isfinite(frame).all():
        return None
    if resize:
        import cv2

        return cv2.resize(
            frame, (_KEPLER_SIZE, _KEPLER_SIZE), interpolation=cv2.INTER_LINEAR
        )
    return frame


class ShockReference:
    """Prepare a corrected reference frame for repeated shock detection.

    The region of interest, fringe wavelength and reference phase are reused
    by each call to :meth:`candidates`. KEPLER1 and KEPLER2 use a 1024 by 1024
    detection grid. VISAR_1w and VISAR_2w use the original image grid.

    For a series of shots with the same corrected reference::

        detector = ShockReference(reference, camera="KEPLER2")
        for shot, time in shot_frames:
            times = group_shocks(detector.candidates(shot, time))
    """

    def __init__(self, reference, *, camera="VISAR_1w"):
        if camera not in (*BINNED_VISAR_CAMERAS, *KEPLER_CAMERAS):
            raise ValueError(
                f"Unsupported camera for VISAR shock detection: {camera!r}"
            )
        self._resize = camera in KEPLER_CAMERAS
        reference = np.asarray(reference)
        self._shape = reference.shape
        self._roi = None
        if reference.ndim != 2 or not reference.size:
            return

        reference = _detector_image(reference, self._resize)
        if reference is None:
            return
        roi = _fringe_roi(reference)
        if roi is None:
            return
        rows, columns = roi
        if columns.stop - columns.start < 2 or rows.stop - rows.start < 3:
            return

        reference_roi = reference[roi]
        wavelength = _carrier_wavelength(reference_roi)
        if wavelength is None:
            return
        self._phase, _ = _phase_amplitude(reference_roi, wavelength)
        self._wavelength = wavelength
        self._roi = roi

    @property
    def usable(self) -> bool:
        """Whether the reference has a fringe region prepared for detection."""
        return self._roi is not None

    def candidates(
        self,
        shot,
        time,
        *,
        W=19,
        F=FUTURE_POINTS,
        p_thresh=1e-5,
        ds=SAMPLE_SPACING_NS,
        regs=5,
    ):
        """Return unclustered crossing times in ns for one corrected shot frame."""
        if W < 1 or F < 1 or regs < 1 or ds <= 0 or np.isnan(ds):
            raise ValueError(
                "Window sizes, region count and sample spacing must be positive"
            )
        if not self.usable:
            return np.empty(0)
        shot, time = np.asarray(shot), np.asarray(time)
        if (
            shot.shape != self._shape
            or time.shape != (self._shape[1],)
            or time.size < 2
            or time.dtype.kind not in "iuf"
        ):
            return np.empty(0)

        if time.dtype not in (np.float32, np.float64):
            time = time.astype(np.float64)
        if not np.isfinite(time).all() or np.any(time[1:] <= time[:-1]):
            return np.empty(0)
        if self._resize:
            time = np.linspace(time[0], time[-1], _KEPLER_SIZE)
        time = time[self._roi[1]]
        count = (time[1] - time[0]) / ds * len(time)
        if not np.isfinite(count):
            return np.empty(0)
        count = int(count)
        if count <= W + F:
            return np.empty(0)
        sampled_time = np.linspace(time[0], time[-1], count)

        shot = _detector_image(shot, self._resize)
        if shot is None:
            return np.empty(0)
        shot_roi = shot[self._roi]
        if shot_roi.min() == shot_roi.max():
            return np.empty(0)
        shot_phase, amplitude = _phase_amplitude(shot_roi, self._wavelength)
        phase = np.abs(shot_phase - self._phase)
        phase_times = _earliest_region(
            phase, time, sampled_time, W, F, p_thresh, regs, True
        )
        amp_times = _earliest_region(
            amplitude, time, sampled_time, W, F, p_thresh, regs, False
        )
        return np.concatenate((phase_times, amp_times))


def shock_candidates(
    reference,
    shot,
    time,
    *,
    camera="VISAR_1w",
    W=19,
    F=FUTURE_POINTS,
    p_thresh=1e-5,
    ds=SAMPLE_SPACING_NS,
    regs=5,
):
    """Return unclustered phase and amplitude crossing times in ns for one shot.

    Supply corrected reference and shot images with the same shape. Rows are
    spatial positions, and columns follow the shot's strictly increasing
    calibrated time axis in ns. KEPLER1 and KEPLER2 images are linearly resized
    to 1024 by 1024 with a uniform time grid spanning the first and last time
    values. VISAR_1w and VISAR_2w keep their original image and time grids.

    W and F count past and future samples at spacing ds (ns). The detector uses
    p_thresh for each of regs spatial regions and returns crossings from the
    earliest region independently for phase and amplitude. Unusable evidence
    returns an empty array. Use :func:`group_shocks` to confirm crossings pooled
    for the same shot, and :class:`ShockReference` to reuse a reference frame.
    """
    return ShockReference(reference, camera=camera).candidates(
        shot, time, W=W, F=F, p_thresh=p_thresh, ds=ds, regs=regs
    )


def group_shocks(candidates, tol=CLUSTER_TOLERANCE_NS):
    """Confirm shocks from candidate times pooled for one physical shot.

    Cluster times by complete linkage with tolerance tol in ns. Return the
    sorted mean times in ns of clusters with at least two candidates.
    """
    times = np.asarray(candidates, dtype=float)
    if times.size < 2:
        return np.empty(0)
    tree = linkage(times[:, None], method="complete")
    labels = fcluster(tree, t=tol, criterion="distance")
    counts = np.bincount(labels)
    confirmed = counts > 1
    totals = np.bincount(labels, weights=times)
    return np.sort(totals[confirmed] / counts[confirmed])
