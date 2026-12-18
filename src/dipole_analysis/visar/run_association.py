"""Read native train IDs for shot association in a recorded EXtra-data run."""

from collections.abc import Iterable, Mapping

from extra_data import DataCollection
from extra_data.exceptions import PropertyNameError, SourceNameError

from ..utils import dipole_trigger
from .association import OffsetWindow, TrainIdMatch, _ordered_windows, match_train_ids
from .devices import VISAR_DEVICES
from .scope import power_scope_key

DIPOLE_SCALAR_KEYS = {
    "dipole_energy": ("APP_DIPOLE/MDL/DIPOLE_DIAGNOSTIC", "energy2W"),
    "dipole_delay": ("APP_DIPOLE/MDL/DIPOLE_TIMING", "actualPosition"),
}

_SOURCE_KEYS = {
    **{name: device["detector"] for name, device in VISAR_DEVICES.items()},
    **DIPOLE_SCALAR_KEYS,
}


def dipole_offset_windows(source_windows):
    """Validate overrides. Resolve the scope default when reading the trace."""
    windows = {name: (OffsetWindow(0, 0),) for name in DIPOLE_SCALAR_KEYS}
    for name, configured in (source_windows or {}).items():
        if name not in windows and name != "dipole_trace":
            raise ValueError(f"Unknown channel in dipole_windows: {name}")
        windows[name] = _ordered_windows(configured)
    return windows


def _recorded_train_ids(run: DataCollection, key: tuple[str, str]) -> Iterable[int]:
    try:
        data = run[key]
    except (SourceNameError, PropertyNameError):
        return ()
    return data.train_id_coordinates()


def associate_run(
    run: DataCollection, source_windows: Mapping[str, Iterable[OffsetWindow]]
) -> dict[str, list[TrainIdMatch]]:
    """Associate each requested source with the authoritative DiPOLE triggers.

    Use a camera name from ``VISAR_DEVICES``, ``dipole_trace``, ``dipole_energy``,
    or ``dipole_delay`` as a mapping key. Each source supplies its own train ID
    coordinates for recorded entries, including repeated IDs when multiple
    entries share a train. The adapter reads the trigger values and source
    coordinates from the supplied run. An absent source or key yields missing
    results for triggers covered by its windows.

    Offsets are recorded train ID minus trigger ID. VISAR_1w tags were one or
    two trains later than the triggers in proposal 6659 runs 144–146. For an
    already opened ``run`` from that set, use the observed offset range and
    bound its application by the first and last trigger of those runs.

    .. code-block:: python

        from dipole_analysis.visar import OffsetWindow, associate_run

        results = associate_run(run, {
            "VISAR_1w": [
                OffsetWindow(1, 2, first_trigger=2179519140, last_trigger=2179519980),
            ],
        })
    """
    keys = _SOURCE_KEYS.copy()
    if "dipole_trace" in source_windows:
        keys["dipole_trace"] = power_scope_key(run)
    unknown = source_windows.keys() - keys.keys()
    if unknown:
        raise ValueError(
            f"Unknown VISAR association sources: {', '.join(sorted(unknown))}"
        )

    triggers = dipole_trigger(run)
    return {
        name: match_train_ids(triggers, _recorded_train_ids(run, keys[name]), windows)
        for name, windows in source_windows.items()
    }
