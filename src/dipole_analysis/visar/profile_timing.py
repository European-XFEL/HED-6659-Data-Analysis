"""Associate CH1 acquisitions with validated DiPOLE timer updates."""

from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable
from itertools import pairwise

from extra_data import DataCollection, by_id

from .association import TrainIdMatch, _resolve_candidates, _train_id

_TIMER = "HED_PLAYGROUND/MDL/MASTER_TIMER_DIPOLE"
_SCOPE_TIMESTAMP = "ch1.rawIntegration.timestamp"
_MIN_DELAY_NS = -50_000_000
_MAX_DELAY_NS = 450_000_000


def _control_integers(run, source, field, train_ids):
    """Read scalar integers with exactly one record for their requested train."""
    try:
        key = run[source, field]
        selected_ids = sorted(set(train_ids).intersection(key.train_ids))
        if not selected_ids:
            return {}
        key = key[by_id[selected_ids]]
        coordinates = key.train_id_coordinates().tolist()
        values = key.ndarray()
    except KeyError:
        return {}
    if values.shape != (len(coordinates),) or values.dtype.kind not in "iu":
        return {}
    counts = Counter(coordinates)
    return {
        train_id: value
        for train_id, value in zip(coordinates, values.tolist())
        if counts[train_id] == 1
    }


def _increasing_timestamps(timestamps):
    return all(
        timestamp is not None and timestamp > 0 for timestamp in timestamps
    ) and all(earlier < later for earlier, later in pairwise(timestamps))


def match_profile_timestamps(
    run: DataCollection,
    device: str,
    triggers: Iterable[int],
    observed: Iterable[int],
) -> list[TrainIdMatch]:
    """Match CH1 acquisitions within the proposal 11658 timestamp window."""
    trigger_ids = [_train_id(value, "trigger ID") for value in triggers]
    ordered_triggers = sorted(set(trigger_ids))
    if len(ordered_triggers) != len(trigger_ids):
        raise ValueError("trigger IDs must be unique")
    if not trigger_ids:
        return []

    observations = sorted(_train_id(value, "recorded ID") for value in observed)
    if not observations:
        return [TrainIdMatch(trigger, (), "missing") for trigger in trigger_ids]
    recorded_ids = sorted(set(observations))

    timer_ids = _control_integers(run, _TIMER, "actualTrainId.value", ordered_triggers)
    timer_times = _control_integers(
        run, _TIMER, "actualTrainId.timestamp", ordered_triggers
    )
    scope_trains = set(recorded_ids).union(recorded - 1 for recorded in recorded_ids)
    scope_times = _control_integers(run, device, _SCOPE_TIMESTAMP, scope_trains)
    # An acquisition or trigger without usable timing may have a competing claim.
    if (
        any(timer_ids.get(trigger) != trigger for trigger in ordered_triggers)
        or not _increasing_timestamps([timer_times.get(t) for t in ordered_triggers])
        or not _increasing_timestamps([scope_times.get(t) for t in recorded_ids])
    ):
        return [TrainIdMatch(trigger, (), "unconfigured") for trigger in trigger_ids]

    observation_times = [scope_times[recorded] for recorded in observations]
    candidates_by_trigger = {}
    for trigger in trigger_ids:
        timer_time = timer_times[trigger]
        start = bisect_left(observation_times, timer_time + _MIN_DELAY_NS)
        stop = bisect_right(observation_times, timer_time + _MAX_DELAY_NS)
        candidates_by_trigger[trigger] = tuple(observations[start:stop])

    # A carried-forward control value may conceal a competing observation.
    if any(
        not 0 <= scope_times[recorded - 1] < scope_times[recorded]
        for recorded in recorded_ids
        if recorded - 1 in scope_times
    ):
        return [
            TrainIdMatch(trigger, candidates, "unconfigured")
            for trigger, candidates in candidates_by_trigger.items()
        ]

    return [
        TrainIdMatch(match.trigger_id, match.candidate_ids, "unconfigured")
        if any(recorded - 1 not in scope_times for recorded in match.candidate_ids)
        else match
        for match in _resolve_candidates(candidates_by_trigger)
    ]
