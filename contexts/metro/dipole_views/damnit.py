"""Publish finalized Metro results to the maintained HED DAMNIT context."""

# Metro resolves these annotations as train, control and view paths.
# ruff: noqa: F821

import logging
import sqlite3
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import cached_property
from threading import Event
from weakref import finalize

from metropc.context import View, ViewGroup

from .daq import DAQ_STATE, PROPOSAL_NUMBER, RUN_NUMBER, recording_run
from .transfers import TRANSFER_TIMEOUT
from .visar import DIPOLE_DELAY, DIPOLE_ENERGY, DIPOLE_TRIGGER, EARLY_STREAK

_PROVENANCE = "Metro"
log = logging.getLogger(__name__)


class _Writer:
    """Assemble and submit cells in order on one background worker."""

    def __init__(self, proposal, run):
        self.proposal = proposal
        self.run = run
        self.adapters = {}
        self.pending = {}

    @cached_property
    def destination(self):
        from damnit.api import find_proposal

        return find_proposal(self.proposal) / "usr/Shared/amore"

    def _adapter(self, cls):
        if cls not in self.adapters:
            self.adapters[cls] = cls()
        return self.adapters[cls]

    def _cells(self, kind, value):
        # DAMNIT makes the context support modules available on this import.
        import damnit.context  # noqa: F401

        if kind == "xrd":
            from .damnit_xrd import VAREXCells

            return self._adapter(VAREXCells).update(*value)
        if kind == "dipole":
            from .damnit_dipole import DipoleDamnitData

            return self._adapter(DipoleDamnitData).update(self.run, **value)

        from .damnit_visar import VisarCells

        visar = self._adapter(VisarCells)
        if kind == "reference":
            return visar.update_reference(*value)
        return visar.update_shot(value)

    def _eligible(self, cells):
        # Protect results DAMNIT has already merged. The submit API accepts
        # new names, including results produced before a context is registered.
        db_uri = (self.destination / "runs.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(db_uri, uri=True)) as db:
            proposal = db.execute(
                "SELECT value FROM metameta WHERE key = 'proposal'"
            ).fetchone()
            if proposal is None or int(proposal[0]) != self.proposal:
                raise ValueError(
                    f"{self.destination} is not a p{self.proposal:06} database"
                )
            existing = {
                name
                for name, provenance in db.execute(
                    "SELECT name, provenance FROM run_variables WHERE proposal=? AND run=?",
                    (self.proposal, self.run),
                )
                if provenance != _PROVENANCE
            }
        return {name: cell for name, cell in cells.items() if name not in existing}

    def publish(self, observations, cancelled, shutdown):
        if cancelled.is_set() or shutdown.is_set():
            return None

        from damnit import submit

        status = []
        cells, self.pending = self.pending, {}
        for kind, value in observations:
            try:
                cells.update(self._cells(kind, value))
            except Exception:
                log.exception(
                    "Could not prepare %s DAMNIT cells for run %s", kind, self.run
                )
                status.append(f"r{self.run}: failed to prepare {kind} cells")
        if cells:
            try:
                eligible = self._eligible(cells)
                # The DAQ can stop or switch while plots and DB checks are running.
                if cancelled.is_set() or shutdown.is_set():
                    return None
                if eligible:
                    submit(
                        self.proposal,
                        self.run,
                        eligible,
                        provenance=_PROVENANCE,
                        damnit_dir=self.destination,
                    )
                message = f"r{self.run}: submitted {len(eligible)} DAMNIT columns"
                protected = len(cells) - len(eligible)
                if protected:
                    message += f", kept {protected} existing DAMNIT columns"
                status.append(message)
            except Exception:
                # Retry the latest snapshot on the next result in this acquisition.
                self.pending = cells
                log.exception(
                    "DAMNIT submission failed for p%s r%s", self.proposal, self.run
                )
                status.append(f"r{self.run}: DAMNIT submission failed (see log)")
        return " · ".join(status) or None


def _shutdown(worker, stopped):
    stopped.set()
    worker.shutdown(wait=False, cancel_futures=True)


class DamnitPublisher(ViewGroup):
    """Follow the DAQ in Reduce and write through a serial worker."""

    enabled: Parameter = False

    def __init__(self, cameras):
        self.cameras = cameras
        self.acquisition = None
        self.last_train = None
        self.writer = None
        self.worker = None
        self.stopped = Event()
        self.cancelled = Event()
        self.reported_acquisition = None
        self.futures = deque()
        super().__init__(prefix="DAMNIT/")

    def _cancel_submissions(self):
        self.cancelled.set()
        self.cancelled = Event()
        while self.futures:
            self.futures.popleft().cancel()

    def _last_status(self):
        status = None
        while self.futures and self.futures[0].done():
            try:
                status = self.futures.popleft().result() or status
            except Exception:
                log.exception("Could not start DAMNIT submission")
                status = "DAMNIT submission failed (see log)"
        return status

    @View.Compute_Reduce(name="DAQ/acquisition", hidden=True, skip_empty=False)
    def acquisition_for_train(
        self,
        tid: "internal#train_id",
        state: DAQ_STATE = None,
        proposal: PROPOSAL_NUMBER = None,
        run: RUN_NUMBER = None,
        early: EARLY_STREAK = None,
        timeout: TRANSFER_TIMEOUT = None,
    ):
        # A stripped event is not a DAQ stop.
        if (timeout or {}).get("Metro/transferTimeout") == "pool":
            return None
        # A late result from a pool worker must not restore old DAQ state.
        if self.last_train is not None and tid <= self.last_train:
            return None
        identity = recording_run(state, proposal, run)
        previous = self.acquisition[:2] if self.acquisition is not None else None
        # Leave T eligible for publication if its camera train arrived first.
        if early and identity == previous:
            return None
        self.last_train = tid
        if identity != previous:
            self._cancel_submissions()
            # Discard pending cells and accumulated shots even if the same run resumes.
            self.writer = None
            self.acquisition = (*identity, int(tid)) if identity is not None else None
        # A wrapper distinguishes an idle train from an out-of-order train.
        return (self.acquisition,)

    @View.Scalar_Reduce(name="DAMNIT/status", skip_empty=False)
    def publish(
        self,
        tid: "internal#train_id",
        daq: "DAQ/acquisition",
        trigger: DIPOLE_TRIGGER = None,
        energy: DIPOLE_ENERGY = None,
        delay: DIPOLE_DELAY = None,
        association: "VISAR/association" = None,
        diffraction: "view#[by-name]VAREX/analysis*" = None,
    ):
        if not self.enabled:
            if self.futures:
                self._cancel_submissions()
            self.reported_acquisition = None
            return None
        status = self._last_status()
        (acquisition,) = daq
        if acquisition is None:
            return "Waiting for DAQ acquisition with a valid proposal and run number"
        proposal, run, first_train = acquisition

        changes = []
        if trigger == tid:
            changes.append(
                ("dipole", {"trigger_id": int(tid), "energy": energy, "delay": delay})
            )
        if association is not None:
            for camera, image in association["references"].items():
                if (
                    image.attrs["run_id"] == run
                    and image.attrs["recorded_train_id"] >= first_train
                ):
                    payload = self.cameras[camera].calibrated(image, {})
                    changes.append(("reference", (camera, payload)))
            for shot in association["shots"]:
                if shot.run_id == run and shot.trigger_id >= first_train:
                    changes.append(("shot", shot))
            scopes = {
                scope: shot
                for scope, shot in association["profile_shots"].items()
                if shot.run_id == run and shot.trigger_id >= first_train
            }
            if scopes:
                changes.append(("dipole", {"profile_shots": scopes}))

        xrd = (diffraction or {}).get("VAREX/analysis")
        if xrd is not None:
            result = xrd[0]
            if (result.proposal, result.run_number) == (
                proposal,
                run,
            ) and result.train_id >= first_train:
                changes.append(("xrd", xrd))

        if changes:
            if self.writer is None:
                self.writer = _Writer(proposal, run)
            if self.worker is None:
                self.worker = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="damnit"
                )
                finalize(self, _shutdown, self.worker, self.stopped)
            self.futures.append(
                self.worker.submit(
                    self.writer.publish, changes, self.cancelled, self.stopped
                )
            )
        if status is not None:
            return f"p{proposal:06d} · {status}"
        if acquisition != self.reported_acquisition:
            self.reported_acquisition = acquisition
            return f"DAQ acquiring p{proposal:06d} r{run:04d}"
