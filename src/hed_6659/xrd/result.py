"""Loaded VAREX measurements for one physical shot or FEL-only preshot."""

from dataclasses import dataclass

import numpy as np
from pyFAI.containers import Integrate1dResult, Integrate2dResult
from pyFAI.io.ponifile import PoniFile


@dataclass(frozen=True, eq=False)
class PanelFrame:
    """Dark-subtracted pixels in native detector orientation and their provenance."""

    image: np.ndarray | None
    dark_train_ids: tuple[int, ...]
    status: str


@dataclass(frozen=True, eq=False)
class XRDResult:
    """Per-train products, usable after closing the run.

    The projected image uses NaN for missing coverage. The lineout carries
    q (Å⁻¹), intensity and sigma. Cake rows follow azimuth (degrees) and
    columns follow q (Å⁻¹). Partial results retain available panel frames.
    Live partial results can precede geometry loading and then have no PONI.
    """

    proposal: int
    run_number: int
    train_id: int
    kind: str
    sample: str
    panels: dict[str, PanelFrame]
    poni: PoniFile | None
    projected: np.ndarray | None = None
    lineout: Integrate1dResult | None = None
    cake: Integrate2dResult | None = None
