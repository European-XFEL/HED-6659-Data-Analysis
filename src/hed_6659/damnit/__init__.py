"""Reusable groups for DAMNIT context files.

DAMNIT supplies the damnit_ctx module when it loads the proposal context.
"""

from .dipole import DiPOLEGroup
from .visar import VISARGroup

__all__ = ["DiPOLEGroup", "VISARGroup"]
