#!/usr/bin/env python3
"""Shock breakout detection for calibrated VISAR fringe images (P9316 SBO)."""

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import median_filter
from scipy.stats import chi2

SAMPLE_SPACING_NS = 0.16
FUTURE_POINTS = 1
CLUSTER_TOLERANCE_NS = 1.2 * FUTURE_POINTS * SAMPLE_SPACING_NS


def _fringe_roi(reference):
    """Locate the central 98% of the Otsu-thresholded reference fringes."""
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


def shock_candidates(
    reference,
    shot,
    time,
    *,
    W=19,
    F=FUTURE_POINTS,
    p_thresh=1e-5,
    ds=SAMPLE_SPACING_NS,
    regs=5,
):
    """Return unclustered phase and amplitude crossing times (ns) for one camera.

    Rows are spatial positions and columns correspond to the calibrated time
    axis. W and F are counts of past and future samples at spacing ds (ns).
    The earliest region is selected independently for each of the two signals.
    """
    reference, shot, time = np.asarray(reference), np.asarray(shot), np.asarray(time)
    if W < 1 or F < 1 or regs < 1 or ds <= 0:
        raise ValueError(
            "Window sizes, region count and sample spacing must be positive"
        )
    if (
        reference.ndim != 2
        or reference.shape != shot.shape
        or not reference.size
        or time.shape != (reference.shape[1],)
        or not np.isfinite(time).all()
        or np.any(np.diff(time) <= 0)
        or not np.isfinite(reference).all()
        or not np.isfinite(shot).all()
    ):
        return np.empty(0)

    roi = _fringe_roi(reference)
    if roi is None:
        return np.empty(0)
    time = time[roi[1]]
    if len(time) < 2 or roi[0].stop - roi[0].start < 3:
        return np.empty(0)
    count = int((time[1] - time[0]) / ds * len(time))
    if count <= W + F:
        return np.empty(0)
    sampled_time = np.linspace(time[0], time[-1], count)

    wavelength = _carrier_wavelength(reference[roi])
    if wavelength is None:
        return np.empty(0)
    reference_phase, _ = _phase_amplitude(reference[roi], wavelength)
    shot_phase, amplitude = _phase_amplitude(shot[roi], wavelength)
    phase = np.abs(shot_phase - reference_phase)
    phase_times = _earliest_region(
        phase, time, sampled_time, W, F, p_thresh, regs, True
    )
    amp_times = _earliest_region(
        amplitude, time, sampled_time, W, F, p_thresh, regs, False
    )
    return np.concatenate((phase_times, amp_times))


def group_shocks(candidates, tol=CLUSTER_TOLERANCE_NS):
    """Return sorted mean times (ns) of complete-linkage clusters of size ≥ 2."""
    times = np.asarray(candidates, dtype=float)
    if times.size < 2:
        return np.empty(0)
    tree = linkage(times[:, None], method="complete")
    labels = fcluster(tree, t=tol, criterion="distance")
    counts = np.bincount(labels)
    confirmed = counts > 1
    totals = np.bincount(labels, weights=times)
    return np.sort(totals[confirmed] / counts[confirmed])
