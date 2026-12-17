from importlib import import_module

__version__ = "0.1.0"

__all__ = [
    "DIPOLE",
    "VISAR",
    "VISAR_DEVICES",
    "XRDProcessor",
    "save_visar_run",
    "save_xrd_run",
]


def __getattr__(name):
    """Load each analysis package when one of its entry points is requested."""
    if name in {"visar", "xrd"}:
        return import_module(f".{name}", __name__)
    if name in {"XRDProcessor", "save_xrd_run"}:
        from . import xrd

        return getattr(xrd, name)
    if name in __all__:
        from . import visar

        return getattr(visar, name)
    raise AttributeError(name)
