"""Associate physical shot triggers with the train IDs recorded by one source."""

from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from numbers import Integral
from typing import Literal


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def _train_id(value: int, name: str) -> int:
    train_id = _integer(value, name)
    if train_id < 0:
        raise ValueError(f"{name} must be nonnegative")
    return train_id


@dataclass(frozen=True)
class OffsetWindow:
    """Inclusive bounds on recorded ID minus trigger ID for a trigger range.

    An omitted trigger bound leaves that end of the range open.
    """

    min_offset: int
    max_offset: int
    first_trigger: int | None = field(default=None, kw_only=True)
    last_trigger: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        for name in ("min_offset", "max_offset"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        for name in ("first_trigger", "last_trigger"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _train_id(value, name))
        if self.min_offset > self.max_offset:
            raise ValueError("min_offset must be less than or equal to max_offset")
        if (
            self.first_trigger is not None
            and self.last_trigger is not None
            and self.first_trigger > self.last_trigger
        ):
            raise ValueError("first_trigger must be less than or equal to last_trigger")


@dataclass(frozen=True)
class TrainIdMatch:
    """The result for one trigger, with candidates in ascending recorded-ID order."""

    trigger_id: int
    candidate_ids: tuple[int, ...]
    status: Literal["matched", "missing", "ambiguous", "unconfigured"]
    recorded_id: int | None = None
    offset: int | None = None


def _ordered_windows(windows: Iterable[OffsetWindow]) -> tuple[OffsetWindow, ...]:
    """Validate inclusive trigger ranges and put windows in lookup order."""
    ordered = list(windows)
    if any(not isinstance(window, OffsetWindow) for window in ordered):
        raise TypeError("windows must contain OffsetWindow instances")
    ordered.sort(
        key=lambda window: -1 if window.first_trigger is None else window.first_trigger
    )
    for previous, following in zip(ordered, ordered[1:]):
        if (
            previous.last_trigger is None
            or following.first_trigger is None
            or following.first_trigger <= previous.last_trigger
        ):
            raise ValueError("OffsetWindow trigger validity ranges must not overlap")
    return tuple(ordered)


def match_train_ids(
    triggers: Iterable[int],
    recorded_ids: Iterable[int],
    windows: Iterable[OffsetWindow],
) -> list[TrainIdMatch]:
    """Return one association per trigger, in the supplied trigger order.

    A match requires exactly one eligible observation whose recorded ID is
    eligible for exactly one trigger. Duplicate observations are kept in the
    candidate tuples and make the result ambiguous. A configured trigger
    without candidates is missing, and a trigger outside the validity ranges
    is unconfigured.
    """
    trigger_ids = [_train_id(value, "trigger ID") for value in triggers]
    if len(set(trigger_ids)) != len(trigger_ids):
        raise ValueError("trigger IDs must be unique")
    observations = sorted(_train_id(value, "recorded ID") for value in recorded_ids)

    ordered_windows = _ordered_windows(windows)
    starts = [
        -1 if window.first_trigger is None else window.first_trigger
        for window in ordered_windows
    ]

    candidates_by_trigger: dict[int, tuple[int, ...] | None] = {}
    for trigger in trigger_ids:
        window_index = bisect_right(starts, trigger) - 1
        if window_index < 0:
            candidates_by_trigger[trigger] = None
            continue
        window = ordered_windows[window_index]
        if window.last_trigger is not None and trigger > window.last_trigger:
            candidates_by_trigger[trigger] = None
            continue
        start = bisect_left(observations, trigger + window.min_offset)
        stop = bisect_right(observations, trigger + window.max_offset)
        candidates_by_trigger[trigger] = tuple(observations[start:stop])

    return _resolve_candidates(candidates_by_trigger)


def _resolve_candidates(
    candidates_by_trigger: Mapping[int, tuple[int, ...] | None],
) -> list[TrainIdMatch]:
    """Apply exclusive claims to candidate tuples in trigger order."""
    claims: Counter[int] = Counter()
    for candidates in candidates_by_trigger.values():
        if candidates:
            claims.update(candidates)

    results = []
    for trigger, candidates in candidates_by_trigger.items():
        if candidates is None:
            results.append(TrainIdMatch(trigger, (), "unconfigured"))
        elif not candidates:
            results.append(TrainIdMatch(trigger, (), "missing"))
        elif len(candidates) > 1 or claims[candidates[0]] > 1:
            results.append(TrainIdMatch(trigger, candidates, "ambiguous"))
        else:
            recorded_id = candidates[0]
            results.append(
                TrainIdMatch(
                    trigger, candidates, "matched", recorded_id, recorded_id - trigger
                )
            )
    return results
