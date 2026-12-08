"""Read DiPOLE profile scope waveforms associated with physical shots."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import xarray as xr
from extra_data import DataCollection, by_id
from extra_data.exceptions import PropertyNameError, SourceNameError, TrainIDError

from ..utils import dipole_trigger
from .association import OffsetWindow, TrainIdMatch, _integer, match_train_ids

_CHANNEL_COUNTS = {515: 4, 1030: 8}
_P11658_WINDOWS = {515: OffsetWindow(0, 1), 1030: OffsetWindow(1, 1)}


@dataclass(frozen=True)
class DipoleProfile:
    """Association result and native waveform for one physical DiPOLE trigger."""

    match: TrainIdMatch
    waveform: xr.DataArray | None


def _read_entry(key, field, tag, context):
    try:
        stored_tag, value = key.train_from_id(tag)
    except (IndexError, TrainIDError) as error:
        raise ValueError(
            f"{context}: cannot read {field} at the indexed train"
        ) from error
    if stored_tag != tag:
        raise ValueError(f"{context}: {field} returned train {stored_tag}")
    return np.asarray(value)


def _time_unit(value, context):
    if value.ndim == 0:
        unit = value.item()
        if isinstance(unit, bytes):
            try:
                unit = unit.decode("utf-8")
            except UnicodeDecodeError as error:
                raise ValueError(f"{context}: invalid timeUnit encoding") from error
        if isinstance(unit, str) and unit.strip():
            return unit
    raise ValueError(f"{context}: timeUnit must be a nonempty string")


def _unit_symbol(unit):
    return unit.strip().replace("µ", "u").replace("μ", "u")


def _read_time_unit(unit_data, unit_field, time_key, tag, context):
    axis_unit = time_key.units
    axis_symbol = _unit_symbol(axis_unit) if axis_unit else ""
    if unit_data is not None:
        selected = unit_data[by_id[[tag]]]
        count = len(selected.train_id_coordinates())
        if count == 1:
            unit = _time_unit(_read_entry(selected, unit_field, tag, context), context)
            if axis_symbol and axis_symbol != _unit_symbol(unit):
                raise ValueError(
                    f"{context}: data.timeAxis units disagree with {unit_field}"
                )
            return unit
        if count > 1:
            raise ValueError(f"{context}: expected one {unit_field} record")
    if axis_symbol:
        return axis_unit
    raise ValueError(f"{context}: missing {unit_field} at the recorded train")


def _read_waveform(keys, unit_data, unit_field, tag, attrs):
    context = f"{attrs['source']} train {tag}"
    embedded_tag = _read_entry(keys["data.trainId"], "data.trainId", tag, context)
    if embedded_tag.shape != () or embedded_tag.dtype.kind not in "iu":
        raise ValueError(f"{context}: data.trainId must be an integer scalar")
    if embedded_tag.item() != tag:
        raise ValueError(
            f"{context}: data.trainId {embedded_tag.item()} differs from the indexed train"
        )

    points = _read_entry(keys["data.nr_points"], "data.nr_points", tag, context)
    if points.shape != () or points.dtype.kind not in "iu" or points.item() <= 0:
        raise ValueError(f"{context}: data.nr_points must be a positive integer scalar")

    time_key = keys["data.timeAxis"][by_id[[tag]]]
    signal_key = keys["data.corrected"][by_id[[tag]]]
    unit = _read_time_unit(unit_data, unit_field, time_key, tag, context)
    time = _read_entry(time_key, "data.timeAxis", tag, context)
    signal = _read_entry(signal_key, "data.corrected", tag, context)
    if (
        time.shape != (points.item(),)
        or signal.shape != time.shape
        or time.dtype.kind not in "iuf"
        or signal.dtype.kind not in "iuf"
    ):
        raise ValueError(
            f"{context}: data.corrected and data.timeAxis must each be a "
            f"1D numeric array with data.nr_points ({points.item()}) samples"
        )

    waveform = xr.DataArray(
        signal,
        dims=("time",),
        coords={"time": xr.Variable(("time",), time, attrs={"units": unit})},
        name="signal",
        attrs=attrs,
    )
    if signal_unit := signal_key.units:
        waveform.attrs["units"] = signal_unit
    return waveform


def read_dipole_profiles(
    run: DataCollection,
    wavelength_nm: int,
    channel: int,
    *,
    offset: int | None = None,
    windows: Iterable[OffsetWindow] | None = None,
) -> list[DipoleProfile]:
    """Read one channel's recorded waveforms in physical trigger order.

    Use channel 1–4 at 515 nm or channel 1–8 at 1030 nm. The train ID offset is
    the recorded train ID minus the physical trigger ID. Supply ``offset``
    to require an exact signed train offset for every trigger. For example,
    ``read_dipole_profiles(run, 515, 2, offset=1)`` looks for the waveform
    recorded at each trigger ID plus one. Supply either ``offset`` or
    ``windows``. An empty ``windows`` iterable leaves all triggers unconfigured.

    Call ``read_dipole_profiles(run, 515, 2)`` for automatic matching within
    the bounds for the run's proposal. Proposal 11658 uses offsets 0 through
    +1 at 515 nm because run 936 includes a +1 recording, and uses +1 at
    1030 nm. Other proposals use offset 0. To search a different range,
    pass e.g. ``windows=[OffsetWindow(-4, 4)]``. A match requires a single
    recording in the trigger's window that no other trigger can claim.

    Missing, ambiguous and unconfigured results have no waveform.
    ``profile.match.trigger_id`` is the physical shot train ID.
    For a match, ``profile.match.recorded_id`` gives the scope's recorded
    train ID and ``profile.match.offset`` gives its signed difference from
    the trigger ID.
    A matched waveform preserves the recorded ``data.corrected`` samples
    and their native time axis. The signal has a ``units`` attribute only
    when the file supplies one. The time coordinate is labelled
    with the channel's time unit read at the recorded train ID. If this
    control record is absent, use explicitly recorded time-axis units.
    Raise ``ValueError`` if a matched acquisition has missing or inconsistent
    payload metadata or units.
    """
    wavelength_nm = _integer(wavelength_nm, "wavelength_nm")
    channel = _integer(channel, "channel")
    if wavelength_nm not in _CHANNEL_COUNTS:
        raise ValueError("wavelength_nm must be 515 or 1030")
    channel_count = _CHANNEL_COUNTS[wavelength_nm]
    if not 1 <= channel <= channel_count:
        raise ValueError(
            f"channel must be between 1 and {channel_count} at {wavelength_nm} nm"
        )

    if offset is not None:
        if windows is not None:
            raise ValueError("offset and windows are mutually exclusive")
        offset = _integer(offset, "offset")
        windows = (OffsetWindow(offset, offset),)

    triggers = dipole_trigger(run)
    if windows is None:
        if len(triggers) == 0:
            return []
        if run.run_metadata().get("proposalNumber") == 11658:
            window = _P11658_WINDOWS[wavelength_nm]
        else:
            window = OffsetWindow(0, 0)
        windows = (window,)

    device = f"HED_DIPOLE/SCOPE/PROFILES_{wavelength_nm}"
    source = f"{device}:ch{channel}.output"
    try:
        corrected = run[source, "data.corrected"] if len(triggers) else None
    except (SourceNameError, PropertyNameError):
        corrected = None
    observed = () if corrected is None else corrected.train_id_coordinates()
    matches = match_train_ids(triggers, observed, windows)
    matched_tags = [
        match.recorded_id for match in matches if match.recorded_id is not None
    ]
    if not matched_tags:
        return [DipoleProfile(match, None) for match in matches]

    keys = {"data.corrected": corrected}
    for field in ("data.trainId", "data.nr_points", "data.timeAxis"):
        try:
            selected = run[source, field][by_id[matched_tags]]
        except (SourceNameError, PropertyNameError) as error:
            raise ValueError(
                f"{source}: required property {field} is missing"
            ) from error
        counts = Counter(selected.train_id_coordinates())
        for tag in matched_tags:
            if counts[tag] != 1:
                raise ValueError(f"{source} train {tag}: expected one {field} record")
        keys[field] = selected

    unit_field = f"ch{channel}.timeUnit"
    try:
        unit_data = run[device, unit_field]
    except (SourceNameError, PropertyNameError):
        unit_data = None

    attrs = {"source": source, "wavelength_nm": wavelength_nm, "channel": channel}
    return [
        DipoleProfile(
            match,
            None
            if match.recorded_id is None
            else _read_waveform(keys, unit_data, unit_field, match.recorded_id, attrs),
        )
        for match in matches
    ]
