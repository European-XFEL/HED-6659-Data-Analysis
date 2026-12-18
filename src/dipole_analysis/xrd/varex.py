"""Analyze dark-corrected frames from the two-panel VAREX geometry."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyFAI
import toml
from pyFAI.io.ponifile import PoniFile

from ..utils import sample_name
from .panel import VAREX, shot_trains
from .result import PanelFrame, XRDResult

if TYPE_CHECKING:
    from .projection import Projection

# Add proposals here when the panels were mounted as in p6659.
OLD_ORIENTATION_PROPOSALS = {6659}


def geometry_inputs(calibration_file):
    """Prepare the HEXRD projection and locate the virtual PONI from the TOML."""
    from .projection import Projection

    path = Path(calibration_file)
    config = toml.load(path)["VAREX"]
    return {
        "poni": path.parent / config["poni"],
        "projection": Projection(
            path.parent / config["calibration"],
            path.parent / config["projection"],
        ),
    }


class XRDGeometry:
    """Shared offline and live geometry for a pair of native VAREX panels."""

    def __init__(self, *, poni, projection: Projection):
        self.integrator = (
            pyFAI.load(str(poni)) if isinstance(poni, (str, Path)) else poni
        )
        self.poni = PoniFile(self.integrator)
        self.projection = projection

    @classmethod
    def from_config(cls, calibration_file):
        return cls(**geometry_inputs(calibration_file))

    def analyze_panels(self, *, proposal, run_number, train_id, kind, sample, panels):
        """Project and integrate complete pairs, retaining provenance for partial pairs."""
        projected = lineout = cake = None
        if all(panel.image is not None for panel in panels.values()):
            # Orient only the HEXRD inputs. Keep the native panels for export.
            first = panels["VAREX1"].image
            second = panels["VAREX2"].image
            if proposal in OLD_ORIENTATION_PROPOSALS:
                first = np.rot90(np.fliplr(first), k=1)
                second = np.rot90(np.fliplr(second), k=3)
            else:
                second = np.rot90(second, k=2)
            projected = self.projection.project({"Varex1": first, "Varex2": second})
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
        return XRDResult(
            proposal=proposal,
            run_number=run_number,
            train_id=train_id,
            kind=kind,
            sample=sample,
            panels=panels,
            poni=self.poni,
            projected=projected,
            lineout=lineout,
            cake=cake,
        )


class XRDProcessor:
    """Read physical shot and preshot trains from an open run for this calibration."""

    def __init__(self, run, *, poni, projection):
        self.run = run
        self.geometry = XRDGeometry(poni=poni, projection=projection)
        self.trains = dict(shot_trains(run))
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
        metadata = self.run.run_metadata()
        return self.geometry.analyze_panels(
            proposal=int(metadata["proposalNumber"]),
            run_number=int(metadata["runNumber"]),
            train_id=int(train_id),
            kind=kind,
            sample=sample_name(self.run, train_id),
            panels=panels,
        )
