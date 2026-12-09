"""Reusable groups for DAMNIT context files.

DAMNIT supplies the damnit_ctx module when it loads the proposal context.
"""

from .dipole import DiPOLE
from .visar import VISAR

__all__ = ["VAREX", "VISAR", "DiPOLE"]


def __getattr__(name):
    if name == "VAREX":
        from .xrd import VAREX

        return VAREX
    raise AttributeError(name)
