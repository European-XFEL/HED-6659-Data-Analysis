"""VAREX acquisitions on their recorded train IDs."""

from functools import cached_property

import numpy as np
from extra_data import by_id
from extra_data.exceptions import PropertyNameError, SourceNameError

from ..utils import dipole_ppu_open, dipole_trigger, fel_trigger, ppu_trigger
from ..varex_sources import VAREX_SOURCES


def shot_trains(run) -> list[tuple[int, str]]:
    """Classify physical triggers, giving DiPOLE precedence over FEL-only."""
    shots = set(map(int, dipole_trigger(run)))
    triggers = shots.union(map(int, fel_trigger(run)))
    return [(tid, "shot" if tid in shots else "preshot") for tid in sorted(triggers)]


class VAREX:
    """Read one panel and subtract its mean over the first eligible dark frames."""

    def __init__(self, run, name: str, *, n_dark_frames: int = 30):
        if n_dark_frames < 1:
            raise ValueError("n_dark_frames must be positive")
        self.dark_train_ids: tuple[int, ...] = ()
        try:
            self.data = run[VAREX_SOURCES[name], "data.image.pixels"]
        except (SourceNameError, PropertyNameError):
            self.data = None
            return

        if len(self.data.entry_shape) != 2:
            raise ValueError(f"{name} requires 2D frames, got {self.data.entry_shape}")
        tids, counts = np.unique(self.data.train_id_coordinates(), return_counts=True)
        self._frames = set(map(int, tids[counts == 1]))
        self._ambiguous = set(map(int, tids[counts > 1]))
        triggers = shot_trains(run)
        unexposed = self._frames.difference(
            ppu_trigger(run), (tid for tid, _ in triggers)
        )
        darks = unexposed.difference(dipole_ppu_open(run).values)
        # A PPU-only acquisition can have the DiPOLE shutter open throughout.
        if not darks and triggers and all(kind == "preshot" for _, kind in triggers):
            darks = unexposed
        self.dark_train_ids = tuple(sorted(darks)[:n_dark_frames])

    def status(self, train_id: int) -> str:
        """Report whether a unique frame and a measured dark are available."""
        if self.data is None:
            return "missing_source"
        if train_id in self._ambiguous:
            return "ambiguous_frame"
        if train_id not in self._frames:
            return "missing_frame"
        if not self.dark_train_ids:
            return "missing_dark"
        return "available"

    @cached_property
    def dark(self) -> np.ndarray | None:
        """Mean dark image, accumulated one acquisition at a time."""
        if not self.dark_train_ids:
            return None
        total = np.zeros(self.data.entry_shape, dtype=np.float64)
        for _, frame in self.data[by_id[list(self.dark_train_ids)]].trains():
            total += frame
        total /= len(self.dark_train_ids)
        return total

    def frame(self, train_id: int) -> np.ndarray | None:
        """Load the dark-corrected image for this exact train in native orientation."""
        if self.status(train_id) != "available":
            return None
        _, frame = self.data.train_from_id(train_id)
        return frame - self.dark
