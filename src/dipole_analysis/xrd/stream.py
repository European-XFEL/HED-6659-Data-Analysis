"""Ordered, run-local darks and fitted references for the VAREX stream."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .result import PanelFrame, XRDResult
from .shock_fraction import PreshotFit
from .varex import XRDGeometry


class _PanelDark:
    """Sum the first eligible frames in float64, retaining their physical IDs."""

    def __init__(self):
        self.ids = []
        self.total = None

    def add(self, train_id, frame, limit):
        if len(self.ids) >= limit or np.ndim(frame) != 2 or not np.size(frame):
            return
        if self.total is None:
            self.total = np.zeros(np.shape(frame), dtype=np.float64)
        if np.shape(frame) == self.total.shape:
            self.total += frame
            self.ids.append(train_id)

    def correct(self, frame):
        ids = tuple(self.ids)
        if frame is None or not np.size(frame):
            return PanelFrame(None, ids, "missing_frame")
        if np.ndim(frame) != 2:
            return PanelFrame(None, ids, "invalid_frame")
        if self.total is None:
            return PanelFrame(None, ids, "missing_dark")
        if np.shape(frame) != self.total.shape:
            return PanelFrame(None, ids, "dark_shape_mismatch")
        corrected = self.total / len(ids)
        np.subtract(frame, corrected, out=corrected)
        return PanelFrame(corrected, ids, "available")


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


class XRDStream:
    """Capture physical triggers in train order for serial analysis.

    Dark correction for each panel uses at most its first 30 eligible acquisitions
    already received in this run. An early exposure can therefore have fewer
    darks than the offline processor, which can read later frames.
    """

    def __init__(self, calibration_file, *, n_dark_frames=30, proposal=6659):
        if n_dark_frames < 1:
            raise ValueError("n_dark_frames must be positive")
        self.calibration_file = calibration_file
        self.proposal = proposal
        self.n_dark_frames = n_dark_frames
        self.reset()

    @cached_property
    def geometry(self):
        return XRDGeometry.from_config(self.calibration_file)

    def reset(self):
        """Clear run data while retaining the calibrated geometry."""
        self.last_train_id = None
        self._start_run(None)

    def _start_run(self, run_number):
        self.run_number = run_number
        self.darks = {name: _PanelDark() for name in ("VAREX1", "VAREX2")}
        self.pairing = PreshotFit()
        self._shots = set()
        self._preshots = set()
        self._ppu_sequences = {}

    def capture(
        self,
        run_number,
        train_id,
        *,
        proposal=None,
        panel1=None,
        panel2=None,
        dipole_start=None,
        fel_start=None,
        ppu_start=None,
        ppu_count=None,
        shutter_open=None,
        sample="-",
    ):
        """Snapshot a trigger and its preceding dark correction on the ordered stream."""
        tid = int(train_id)
        if self.last_train_id is not None and tid <= self.last_train_id:
            return None
        self.last_train_id = tid
        if run_number is None:
            return None
        if int(run_number) <= 0:
            if self.run_number is not None:
                self._start_run(None)
            return None
        if int(run_number) != self.run_number:
            self._start_run(int(run_number))

        # Master timers can announce a trigger before its physical train.
        for pending, start in ((self._shots, dipole_start), (self._preshots, fel_start)):
            if start is not None and int(start) >= tid:
                pending.add(int(start))
            pending.difference_update([t for t in pending if t < tid])

        if ppu_start is not None and ppu_count is not None:
            start = int(ppu_start)
            end = start + int(ppu_count) - 1
            if end >= tid:
                self._ppu_sequences[start] = end
        self._ppu_sequences = {
            start: end for start, end in self._ppu_sequences.items() if end >= tid
        }

        frames = {"VAREX1": panel1, "VAREX2": panel2}
        if tid in self._shots:
            kind = "shot"
        elif tid in self._preshots:
            kind = "preshot"
        else:
            gates_known = all(
                value is not None
                for value in (shutter_open, dipole_start, fel_start, ppu_start, ppu_count)
            )
            ppu_exposed = any(start <= tid for start in self._ppu_sequences)
            if gates_known and not shutter_open and not ppu_exposed:
                for name, frame in frames.items():
                    self.darks[name].add(tid, frame, self.n_dark_frames)
            return None

        panels = {
            name: self.darks[name].correct(frame) for name, frame in frames.items()
        }
        return CapturedExposure(
            self.proposal if proposal is None else proposal,
            self.run_number,
            tid,
            kind,
            sample,
            panels,
            self.pairing,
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
        fit = exposure.pairing.update(exposure.train_id, exposure.kind, result.lineout)
        return result, fit

