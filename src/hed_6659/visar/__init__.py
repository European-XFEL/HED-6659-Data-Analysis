from .association import OffsetWindow, match_train_ids
from .devices import VISAR_DEVICES

__all__ = [
    "DIPOLE",
    "VISAR",
    "VISAR_DEVICES",
    "OffsetWindow",
    "associate_run",
    "build_dewarp_maps",
    "correct_binned_image",
    "correct_kepler_image",
    "match_train_ids",
    "save_visar_run",
    "space_axis_um",
    "time_axis_ns",
]


def __getattr__(name):
    if name in {"space_axis_um", "time_axis_ns"}:
        from . import axes

        return getattr(axes, name)
    if name in {"build_dewarp_maps", "correct_binned_image", "correct_kepler_image"}:
        from . import image

        return getattr(image, name)
    if name == "associate_run":
        from .run_association import associate_run

        return associate_run
    if name in {"DIPOLE", "VISAR", "save_visar_run"}:
        from . import visar

        return getattr(visar, name)
    raise AttributeError(name)
