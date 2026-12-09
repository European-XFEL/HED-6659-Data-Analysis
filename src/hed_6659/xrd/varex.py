"""Analyze dark-corrected frames from the two-panel VAREX geometry."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyFAI
from pyFAI.io.ponifile import PoniFile

from ..utils import sample_name
from .panel import VAREX, shot_trains
from .result import PanelFrame, XRDResult

if TYPE_CHECKING:
    from .projection import Projection


class XRDProcessor:
    """Analyze exact train IDs using an open run and prepared calibration.

    Pass a HEXRD Projection and either a loaded pyFAI integrator or a PONI
    path. Calling analyze_train reads each recorded frame once and has no
    filesystem side effects. The trains mapping gives the shot or preshot
    classification for each physical trigger in the run.
    """

    def __init__(self, run, *, poni, projection: Projection):
        self.run = run
        self.integrator = (
            pyFAI.load(str(poni)) if isinstance(poni, (str, Path)) else poni
        )
        self.poni = PoniFile(self.integrator)
        self.trains = dict(shot_trains(run))
        self.projection = projection
        self.panels = {name: VAREX(run, name) for name in ("VAREX1", "VAREX2")}

    def analyze_train(self, train_id: int) -> XRDResult:
        """Analyze a physical DiPOLE trigger or FEL-only preshot in this run."""
        kind = self.trains[train_id]
        panels = {
            name: PanelFrame(
                reader.frame(train_id), reader.dark_train_ids, reader.status(train_id)
            )
            for name, reader in self.panels.items()
        }
        projected = lineout = cake = None
        if all(panel.image is not None for panel in panels.values()):
            projected = self.projection.project(
                {
                    "Varex1": np.rot90(np.fliplr(panels["VAREX1"].image), k=1),
                    "Varex2": np.rot90(np.fliplr(panels["VAREX2"].image), k=3),
                }
            )
            options = {
                "unit": "q_A^-1",
                "correctSolidAngle": False,
                "polarization_factor": 0,
            }
            lineout = self.integrator.integrate1d(
                projected, 1500, error_model="poisson", **options
            )
            cake = self.integrator.integrate2d(
                projected, 1500, npt_azim=2400, **options
            )
        metadata = self.run.run_metadata()
        return XRDResult(
            proposal=int(metadata["proposalNumber"]),
            run_number=int(metadata["runNumber"]),
            train_id=int(train_id),
            kind=kind,
            sample=sample_name(self.run, train_id),
            panels=panels,
            poni=self.poni,
            projected=projected,
            lineout=lineout,
            cake=cake,
        )
