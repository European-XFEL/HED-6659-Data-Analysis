from .association import OffsetWindow, match_train_ids
from .devices import VISAR_DEVICES

__all__ = [
    "DIPOLE",
    "DipoleProfile",
    "VISAR",
    "VISARResult",
    "VISAR_DEVICES",
    "OffsetWindow",
    "ShockReference",
    "associate_run",
    "build_dewarp_maps",
    "correct_binned_image",
    "correct_kepler_image",
    "group_shocks",
    "match_train_ids",
    "read_dipole_profiles",
    "save_visar_run",
    "select_profile_waveform",
    "shock_candidates",
    "space_axis_um",
    "time_axis_ns",
    "write_visar_h5",
]


def __getattr__(name):
    if name == "select_profile_waveform":
        from .profile_window import select_profile_waveform

        return select_profile_waveform
    if name in {"DipoleProfile", "read_dipole_profiles"}:
        from . import profiles

        return getattr(profiles, name)
    if name == "VISARResult":
        from .result import VISARResult

        return VISARResult
    if name == "write_visar_h5":
        from .hdf5 import write_visar_h5

        return write_visar_h5
    if name in {"ShockReference", "group_shocks", "shock_candidates"}:
        from . import shock

        return getattr(shock, name)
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
