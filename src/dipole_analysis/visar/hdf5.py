"""Write computed VISAR results as NetCDF groups in an HDF5 file."""

from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import xarray as xr
from filelock import FileLock

from .result import VISARResult

_ANALYSIS_SUBGROUPS = ("calibration", "dipole")


def write_visar_h5(result: VISARResult, path: str | Path) -> None:
    """Write a computed camera result to `path` and preserve sibling cameras.

    The camera group and its `calibration` and `dipole` subgroups each hold
    one NetCDF dataset. Rewriting the result replaces the variables and
    attributes in those datasets. Store independent annotations in their own
    subgroup to retain them across writes.

    Writers to the same path are serialized. Updates use a temporary copy in
    the output directory so a failed export leaves the previous file intact.
    """
    _validate_camera_name(result.camera_name)
    path = Path(path).resolve()
    lock = FileLock(path.with_name(f".{path.name}.lock"), mode=0o666)
    with lock, TemporaryDirectory(prefix=".visar-", dir=path.parent) as directory:
        staged = Path(directory) / path.name
        if path.exists():
            with h5py.File(path, "r"):
                copy2(path, staged)
        else:
            # Persist free space across sessions for files we create.
            with h5py.File(staged, "x", fs_strategy="fsm", fs_persist=True):
                pass
        _write_camera(result, staged)
        staged.replace(path)


def _can_append(store: h5py.File, name: str, dataset: xr.Dataset) -> bool:
    """Check that xarray can update values and attrs without leaving stale fields."""
    link = store.get(name, getlink=True)
    if link is None:
        return True
    if not isinstance(link, h5py.HardLink):
        return False
    group = store[name]
    if not isinstance(group, h5py.Group) or h5py.h5o.get_info(group.id).rc > 1:
        return False
    try:
        with xr.open_dataset(store.filename, group=name, engine="h5netcdf") as previous:
            if (
                previous.sizes != dataset.sizes
                or previous.variables.keys() != dataset.variables.keys()
                or previous.coords.keys() != dataset.coords.keys()
                or previous.attrs.keys() != dataset.attrs.keys()
                or dataset.encoding
            ):
                return False

            for key, variable in dataset.variables.items():
                # Only overwrite storage owned by this group. A linked array
                # may belong to a sibling camera or an external file.
                if not isinstance(group.get(key, getlink=True), h5py.HardLink):
                    return False
                storage = group[key]
                if (
                    not isinstance(storage, h5py.Dataset)
                    or storage.external
                    or storage.is_virtual
                    or h5py.h5o.get_info(storage.id).rc > 1
                ):
                    return False
                old = previous.variables[key]
                if (
                    old.dims != variable.dims
                    or old.dtype != variable.dtype
                    or variable.dtype.kind not in "biufU"
                    or old.attrs.keys() != variable.attrs.keys()
                    or variable.encoding
                    or {"scale_factor", "add_offset", "missing_value", "_Unsigned"}
                    & old.encoding.keys()
                ):
                    return False

                fill = old.encoding.get("_FillValue")
                if variable.dtype.kind == "f":
                    if fill is None or not np.isnan(fill):
                        return False
                elif fill is not None:
                    return False
    except (OSError, ValueError, KeyError):
        return False

    return True


def _independent_links(group: h5py.Group, *, exclude=()):
    for name in group:
        if name in exclude:
            continue
        link = group.get(name, getlink=True)
        if isinstance(link, (h5py.SoftLink, h5py.ExternalLink)):
            yield name, link
        elif isinstance(obj := group[name], h5py.Group):
            yield name, obj


def _validate_camera_name(camera: str) -> None:
    if (
        not isinstance(camera, str)
        or camera in {"", ".", ".."}
        or "/" in camera
        or "\0" in camera
    ):
        raise ValueError("camera_name must be a single HDF5 group name")


def _write_camera(result: VISARResult, path: Path) -> None:
    """Replace one camera in a private HDF5 file before publication."""
    camera = result.camera_name
    datasets = (
        (camera, result.data),
        (f"{camera}/calibration", result.calibration),
        (f"{camera}/dipole", result.dipole),
    )
    with h5py.File(path, "r+") as store:
        independent = []
        if camera in store:
            if not isinstance(store.get(camera, getlink=True), h5py.HardLink):
                raise ValueError(f"{camera!r} is an HDF5 link")
            previous = store[camera]
            if not isinstance(previous, h5py.Group):
                raise ValueError(f"{camera!r} is not an HDF5 group")

            if not all(
                _can_append(store, group, dataset) for group, dataset in datasets
            ):
                independent.extend(
                    _independent_links(previous, exclude=_ANALYSIS_SUBGROUPS)
                )
                for name in _ANALYSIS_SUBGROUPS:
                    if isinstance(previous.get(name, getlink=True), h5py.HardLink):
                        subgroup = previous[name]
                        if isinstance(subgroup, h5py.Group):
                            independent.extend(
                                (f"{name}/{key}", link)
                                for key, link in _independent_links(subgroup)
                            )
                        subgroup.id.close()

                # Keep extension group handles alive and release the old
                # analysis groups before allocating replacement storage.
                del store[camera]
                previous.id.close()

        for group, dataset in datasets:
            dataset.to_netcdf(path, mode="a", group=group, engine="h5netcdf")

        for key, link in independent:
            store[f"{camera}/{key}"] = link
