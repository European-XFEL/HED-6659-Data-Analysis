"""Associate camera frames and confirm breakout in Metro's reduce stage."""

from collections import OrderedDict, deque
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .association import (
    OffsetWindow,
    TrainIdMatch,
    _ordered_windows,
    _train_id,
    match_train_ids,
)
from .shock import group_shocks


@dataclass(frozen=True)
class FrameEvidence:
    """One camera frame's unclustered crossings and optional processing data."""

    candidates_ns: ArrayLike = ()
    payload: object = None


@dataclass(frozen=True)
class ShotResult:
    """Final camera associations and confirmed times for a physical shot."""

    trigger_id: int
    run_id: Hashable | None
    matches: Mapping[str, TrainIdMatch]
    frames: Mapping[str, FrameEvidence]
    shock_times_ns: NDArray[np.float64]
    trigger_payload: object

    @property
    def breakout_ns(self) -> float | None:
        return float(self.shock_times_ns[0]) if self.shock_times_ns.size else None


class ShotStream:
    """Finalize shot associations using a train-ID watermark in ordered reduce.

    Only a master timer sequence start on its own train opens a shot. Camera
    windows describe the recorded train ID minus that physical train ID. A
    result waits until all eligible frames and competing triggers could have
    arrived. Ambiguous candidates stay reserved and contribute no crossings.

    ``on_unclaimed`` receives camera frames once their possible trigger claims
    are known. ``analyze`` can produce crossings from a matched frame and the
    metadata recorded on its trigger. Both callbacks run in the caller's stage.
    Unclaimed frames are released before shot analysis in each advance. A
    caller using them as references must check that the reference predates the
    shot, since a train gap can make several frames and shots ready together.
    """

    def __init__(
        self,
        camera_windows: Mapping[str, Iterable[OffsetWindow]],
        *,
        analyze: Callable[[str, FrameEvidence, object], FrameEvidence] | None = None,
        on_unclaimed: Callable[[str, int, FrameEvidence], None] | None = None,
    ):
        self._windows = {
            camera: _ordered_windows(windows)
            for camera, windows in camera_windows.items()
        }
        limits = {
            camera: (
                min((window.min_offset for window in windows), default=0),
                max((window.max_offset for window in windows), default=0),
            )
            for camera, windows in self._windows.items()
        }
        self._unclaimed_delay = {
            camera: max(0, -low) for camera, (low, _) in limits.items()
        }
        # A shot at t can have a frame as late as t + high. A second trigger
        # as late as t + high - low could claim the same frame in that camera.
        self._settle_delay = max(
            (max(high, high - low) for low, high in limits.values()), default=0
        )
        # Keep completed triggers and old observations long enough to compete
        # with the oldest pending shot or reference classification.
        self._history_depth = self._settle_delay + max(
            (max(-low, high - low) for low, high in limits.values()), default=0
        )
        self._analyze = analyze
        self._on_unclaimed = on_unclaimed
        self.reset()

    def reset(self, run_id: Hashable | None = None) -> None:
        """Discard pending data at a run or replay boundary."""
        self._run_id = run_id
        self._latest_train: int | None = None
        self._triggers: OrderedDict[int, object] = OrderedDict()
        self._pending: deque[int] = deque()
        self._frames: dict[str, OrderedDict[int, FrameEvidence]] = {
            camera: OrderedDict() for camera in self._windows
        }
        self._unchecked: dict[str, deque[int]] = {
            camera: deque() for camera in self._windows
        }

    def advance(
        self,
        train_id: int,
        *,
        trigger_id: int | None = None,
        trigger_payload: object = None,
        frames: Mapping[str, FrameEvidence] | None = None,
        run_id: Hashable | None = None,
    ) -> tuple[ShotResult, ...]:
        """Ingest one train and emit finalized shots in trigger order.

        Call on trains with missing sources too, so the watermark advances.
        Only a new train can change the run identity. A missing run ID leaves
        it in place. Call :meth:`reset` before replaying earlier trains.
        """
        train = _train_id(train_id, "train ID")
        if self._latest_train is not None and train <= self._latest_train:
            return ()
        if run_id is not None and run_id != self._run_id:
            self.reset(run_id)

        if trigger_id is not None and _train_id(trigger_id, "trigger ID") == train:
            self._triggers[train] = trigger_payload
            self._pending.append(train)
        for camera, evidence in (frames or {}).items():
            self._frames[camera][train] = evidence
            if self._on_unclaimed is not None:
                self._unchecked[camera].append(train)

        due = []
        while self._pending and self._pending[0] <= train - self._settle_delay:
            due.append(self._pending.popleft())
        associations = {trigger: {} for trigger in due}
        for camera, windows in self._windows.items():
            unchecked = self._unchecked[camera]
            check_through = train - self._unclaimed_delay[camera]
            if not due and (not unchecked or unchecked[0] > check_through):
                continue

            observed = self._frames[camera]
            matches = match_train_ids(self._triggers, observed, windows)
            for match in matches:
                if match.trigger_id in associations:
                    associations[match.trigger_id][camera] = match

            if self._on_unclaimed is not None:
                claimed = {
                    recorded for match in matches for recorded in match.candidate_ids
                }
                while unchecked and unchecked[0] <= check_through:
                    recorded = unchecked.popleft()
                    if recorded not in claimed:
                        self._on_unclaimed(camera, recorded, observed[recorded])

        results = tuple(
            self._result(trigger, matches) for trigger, matches in associations.items()
        )
        cutoff = train - self._history_depth
        for history in (self._triggers, *self._frames.values()):
            while history and next(iter(history)) < cutoff:
                history.popitem(last=False)
        self._latest_train = train
        return results

    def _result(self, trigger: int, matches: Mapping[str, TrainIdMatch]) -> ShotResult:
        frames = {}
        crossings = []
        for camera, match in matches.items():
            if match.recorded_id is None:
                continue
            frame = self._frames[camera][match.recorded_id]
            if self._analyze is not None:
                frame = self._analyze(camera, frame, self._triggers[trigger])
            frames[camera] = frame
            times = np.asarray(frame.candidates_ns, dtype=float)
            crossings.extend(times[np.isfinite(times)])
        return ShotResult(
            trigger,
            self._run_id,
            matches,
            frames,
            group_shocks(crossings),
            self._triggers[trigger],
        )
