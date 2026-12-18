"""Worker-only VAREX stream. Metro reloads train ordering with the context."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np

from dipole_analysis.xrd.result import PanelFrame, XRDResult
from dipole_analysis.xrd.shock_fraction import PreshotFit
from dipole_analysis.xrd.varex import XRDGeometry


class _PanelDark:
    """Keep an exponential pixel average and the most recent contributing IDs."""

    def __init__(self):
        self.ids = deque(maxlen=30)
        self.mean = None

    def add(self, train_id, frame, alpha):
        if frame is None:
            return
        frame = np.asarray(frame)
        if frame.ndim != 2 or not frame.size:
            return
        if self.mean is None or self.mean.shape != frame.shape:
            self.mean = np.array(frame, dtype=np.float64, order="C", copy=True)
            self.ids.clear()
        else:
            # Keep native VAREX uint16 updates in place. OpenCV only accepts
            # a subset of integer types as inputs to accumulateWeighted.
            if frame.dtype != np.uint16:
                frame = frame.astype(np.float64, copy=False)
            cv2.accumulateWeighted(frame, self.mean, alpha)
        self.ids.append(train_id)

    def correct(self, frame):
        ids = tuple(self.ids)
        if frame is None or not np.size(frame):
            return PanelFrame(None, ids, "missing_frame")
        if np.ndim(frame) != 2:
            return PanelFrame(None, ids, "invalid_frame")
        if self.mean is None:
            return PanelFrame(None, ids, "missing_dark")
        if np.shape(frame) != self.mean.shape:
            return PanelFrame(None, ids, "dark_shape_mismatch")
        return PanelFrame(np.subtract(frame, self.mean), ids, "available")


@dataclass(frozen=True, eq=False)
class CapturedExposure:
    """Corrected panels at one trigger and the run's preshot-pairing state."""

    proposal: int
    run_number: int
    train_id: int
    kind: str
    sample: str
    panels: dict[str, PanelFrame]
    pairing: PreshotFit
    fallback_panels: tuple[str, ...]


class XRDStream:
    """Capture physical triggers in train order for serial analysis.

    Each panel's first closed-shutter frame seeds its dark. Later eligible
    frames contribute dark_alpha of the updated average, even between runs.
    Shot and preshot pairing remains local to each acquisition.
    """

    def __init__(self, calibration_file, *, dark_alpha=1 / 30, proposal=0):
        if not 0 < dark_alpha <= 1:
            raise ValueError("dark_alpha must be in (0, 1]")
        self.calibration_file = calibration_file
        self.proposal = proposal
        self.dark_alpha = dark_alpha
        self.reset()

    @cached_property
    def geometry(self):
        return XRDGeometry.from_config(self.calibration_file)

    def reset(self):
        """Start a fresh stream, including darks, e.g. on a replay rewind."""
        self.last_train_id = None
        self.darks = {name: _PanelDark() for name in ("VAREX1", "VAREX2")}
        self._start_run(None)

    def _start_run(self, run_number):
        self.run_number = run_number
        self._first_train = self.last_train_id
        self.fallback_darks = {}
        self._dipole_announced = False
        self.pairing = PreshotFit()
        self._shots = set()
        self._preshots = set()
        self._late_preshot = None
        self._ppu_sequences = {}

    def _check_dipole(self, start):
        # A master readback often still names the previous run's shot.
        if start and self._first_train is not None and start >= self._first_train:
            self._dipole_announced = True
            self.fallback_darks.clear()

    @property
    def waiting_for_preshot(self):
        """Train whose preceding darks are still available for late capture."""
        return self._late_preshot[0] if self._late_preshot is not None else None

    def capture(
        self,
        run_number,
        train_id,
        *,
        proposal=None,
        new_acquisition=False,
        panel1=None,
        panel2=None,
        dipole_start=None,
        fel_start=None,
        ppu_start=None,
        ppu_count=None,
        shutter_open=None,
        sample="-",
    ):
        """Snapshot a trigger and its preceding dark correction."""
        tid = int(train_id)
        frames = {"VAREX1": panel1, "VAREX2": panel2}
        previous = self.last_train_id
        if previous is not None and tid <= previous:
            if run_number == self.run_number and (
                proposal is None or proposal == self.proposal
            ):
                self._check_dipole(dipole_start)
            if (
                self._late_preshot is None
                or tid != self._late_preshot[0]
                or dipole_start == tid
                or not run_number
                or run_number != self.run_number
                or (proposal is not None and proposal != self.proposal)
                or new_acquisition
            ):
                return None
            _, darks, fallback = self._late_preshot
            self._late_preshot = None
            return self._exposure(tid, "preshot", sample, frames, darks, fallback)
        if proposal and proposal != self.proposal:
            if self.proposal:
                self.reset()
            self.proposal = int(proposal)
        self.last_train_id = tid
        if run_number is not None:
            run_number = int(run_number) if run_number > 0 else None
            if new_acquisition or run_number != self.run_number:
                self._start_run(run_number)
                previous = None

        # Include announcements first seen on the train that crosses a gap.
        self._check_dipole(dipole_start)
        if dipole_start is not None:
            self._shots.add(int(dipole_start))
        if fel_start is not None:
            self._preshots.add(int(fel_start))
        if previous is not None and tid > previous + 1:
            # A later train reached reduce first. Preserve the preceding darks
            # for the latest skipped preshot before updating them in place.
            missed = max(
                (t for t in self._preshots - self._shots if previous < t < tid),
                default=None,
            )
            if missed is not None:
                self._late_preshot = (
                    missed,
                    deepcopy(self.darks),
                    deepcopy(self.fallback_darks),
                )
        for pending in (self._shots, self._preshots):
            pending.difference_update([t for t in pending if t < tid])

        if ppu_start is not None:
            start = int(ppu_start)
            # A known PPU trigger still excludes its start if the count is absent.
            end = start + max(1, int(ppu_count or 1)) - 1
            if end >= tid:
                self._ppu_sequences[start] = max(
                    end, self._ppu_sequences.get(start, end)
                )
        self._ppu_sequences = {
            start: end for start, end in self._ppu_sequences.items() if end >= tid
        }

        if tid in self._shots:
            kind = "shot"
        elif tid in self._preshots:
            kind = "preshot"
        else:
            ppu_exposed = any(start <= tid for start in self._ppu_sequences)
            if ppu_exposed or shutter_open is None:
                return None
            for name, frame in frames.items():
                if not shutter_open:
                    self.darks[name].add(tid, frame, self.dark_alpha)
                    if self.darks[name].ids:
                        self.fallback_darks.pop(name, None)
                elif (
                    run_number
                    and not self._dipole_announced
                    and not self.darks[name].ids
                    and ppu_start is not None
                    and ppu_count is not None
                    and fel_start is not None
                    and dipole_start is not None
                ):
                    dark = self.fallback_darks.setdefault(name, _PanelDark())
                    dark.add(tid, frame, self.dark_alpha)
            return None

        # Never insert a late preshot after a newer exposure was queued.
        self._late_preshot = None
        if run_number is None:
            return None
        return self._exposure(
            tid, kind, sample, frames, self.darks, self.fallback_darks
        )

    def _exposure(self, tid, kind, sample, frames, darks, fallback):
        used = []
        panels = {}
        for name, frame in frames.items():
            dark = darks[name]
            if (
                kind == "preshot"
                and not self._dipole_announced
                and not dark.ids
                and name in fallback
                and fallback[name].ids
            ):
                dark = fallback[name]
                used.append(name)
            panels[name] = dark.correct(frame)
        return CapturedExposure(
            self.proposal,
            self.run_number,
            tid,
            kind,
            sample,
            panels,
            self.pairing,
            tuple(used),
        )

    def analyze(self, exposure):
        """Integrate captured exposures serially, in capture order, on one worker."""
        measurement = {
            "proposal": exposure.proposal,
            "run_number": exposure.run_number,
            "train_id": exposure.train_id,
            "kind": exposure.kind,
            "sample": exposure.sample,
            "panels": exposure.panels,
        }
        if exposure.kind == "preshot":
            # A failed integration of this preshot must still supersede an older one.
            exposure.pairing.update(exposure.train_id, "preshot", None)
        if self.calibration_file is not None and all(
            panel.image is not None for panel in exposure.panels.values()
        ):
            result = self.geometry.analyze_panels(**measurement)
        else:
            result = XRDResult(**measurement, poni=None)
        # A later DiPOLE shot must never be fitted against an open-shutter dark.
        if exposure.fallback_panels:
            return result, None
        fit = exposure.pairing.update(exposure.train_id, exposure.kind, result.lineout)
        return result, fit
