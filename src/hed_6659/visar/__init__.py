from .association import OffsetWindow, match_train_ids
from .devices import VISAR_DEVICES

__all__ = [
    "DIPOLE",
    "VISAR",
    "VISAR_DEVICES",
    "OffsetWindow",
    "associate_run",
    "match_train_ids",
    "save_visar_run",
]


def __getattr__(name):
    if name == "associate_run":
        from .run_association import associate_run

        return associate_run
    if name in {"DIPOLE", "VISAR", "save_visar_run"}:
        from . import visar

        return getattr(visar, name)
    raise AttributeError(name)
