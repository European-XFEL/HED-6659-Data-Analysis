"""Build the DAMNIT streak-camera cells from finalized Metro frames."""

import numpy as np
import xarray as xr
from damnit.context import Cell

from dipole_analysis.damnit import visar as visar_cells
from dipole_analysis.visar.devices import KEPLER_CAMERAS

CAMERA_COLUMNS = {
    "KEPLER1": "kepler1",
    "KEPLER2": "kepler2",
    "VISAR_1w": "visar_1w",
    "VISAR_2w": "visar_2w",
    "SOP": "sop",
}

_QUANTITIES = (
    ("sweep_time", "sweep_ns", "ns"),
    ("sweep_delay", "sweep_delay_ns", "ns"),
    ("sensitivity", "sensitivity_m_per_s", "m/s"),
)


def _frame_dataset(camera, payload, kind):
    image, time, space = payload
    tid = image.attrs["recorded_train_id"]
    rows, columns = image.shape
    coords = {
        "trainId": np.asarray([tid], dtype=np.uint64),
        "type": ("trainId", [kind]),
        "time_axis": (
            ("trainId", "dim_1"),
            np.asarray([time]) if time is not None else np.full((1, columns), np.nan),
            {"units": "ns", "long_name": "Time axis"},
        ),
        "space_axis": (
            ("trainId", "dim_0"),
            np.asarray([space]) if space is not None else np.full((1, rows), np.nan),
            {"units": "um", "long_name": "Space axis"},
        ),
    }
    if kind == "shot":
        coords["trigger_train_id"] = (
            "trainId",
            np.asarray([image.attrs["trigger_train_id"]], dtype=np.uint64),
        )
        coords["train_id_offset"] = ("trainId", [image.attrs["train_id_offset"]])
    attrs = {
        key: int(value) if isinstance(value, (bool, np.bool_)) else value
        for key, value in image.attrs.items()
        if value is not None
    }
    data = xr.Dataset(
        {"image": (("trainId", "dim_0", "dim_1"), image.data[None, ...], attrs)},
        coords=coords,
    )
    if camera in KEPLER_CAMERAS:
        cropped = visar_cells.crop_kepler_frames(data)
        # A cropped view otherwise retains the full acquisition while this run
        # accumulates later shots.
        return (
            cropped.copy(deep=True)
            if cropped.image.shape != data.image.shape
            else cropped
        )
    return data


def _shot_quantities(attrs, shocks):
    return xr.Dataset(
        {
            "fel": attrs.get("fel_ns", np.nan),
            "breakout": shocks[0] if len(shocks) else np.nan,
            "dipole_energy": xr.DataArray(
                attrs.get("dipole_energy_j", np.nan), attrs={"units": "J"}
            ),
            "dipole_delay": xr.DataArray(
                attrs.get("dipole_delay_ns", np.nan), attrs={"units": "ns"}
            ),
            "sweep_delay": xr.DataArray(
                attrs.get("sweep_delay_ns", np.nan), attrs={"units": "ns"}
            ),
        }
    )


class _CameraCells:
    def __init__(self, camera):
        self.camera = camera
        self.reference = None
        self.shots = {}

    def _quantities(self):
        rows = [
            (tid, "shot", frame.image.attrs) for tid, (frame, _) in self.shots.items()
        ]
        if self.reference is not None:
            rows.append(
                (
                    self.reference.trainId.item(),
                    "reference",
                    self.reference.image.attrs,
                )
            )
        rows.sort(key=lambda row: row[0])
        trains, types, attrs = zip(*rows)
        variables = {}
        for name, attr, unit in _QUANTITIES:
            values = xr.DataArray(
                [frame.get(attr, np.nan) for frame in attrs],
                dims=["trainId"],
                coords={
                    "trainId": np.asarray(trains, dtype=np.uint64),
                    "type": ("trainId", list(types)),
                },
                attrs={"units": unit},
            )
            cell = visar_cells.quantity_cell(values)
            if cell is not None:
                # The context stores the sweep duration as a scalar.
                variables[name] = (
                    xr.DataArray(cell.get_summary(), attrs=values.attrs)
                    if name == "sweep_time"
                    else cell
                )
        return variables

    def shot_cells(self):
        shot_ids = sorted(self.shots)
        single = len(shot_ids) == 1
        images = {}
        max_shocks = max(len(shocks) for _, shocks in self.shots.values())
        times = np.full((len(shot_ids), max_shocks), np.nan)
        for index, tid in enumerate(shot_ids):
            frame, shocks = self.shots[tid]
            times[index, : len(shocks)] = shocks
            quantities = _shot_quantities(frame.image.attrs, shocks)
            image = visar_cells.shot_image(
                frame.isel(trainId=0), quantities, separate_axes=not single
            )
            if single:
                shot_cell = visar_cells.shot_cell(image, quantities.fel.item())
            else:
                if index == 0:
                    first_fel = quantities.fel.item()
                images[f"shot_{tid}"] = image
        if not single:
            shot_cell = visar_cells.multishot_cell(images, first_fel)
        cells = {"shot": shot_cell}
        first_shocks = times[:, 0] if max_shocks else np.empty(0)
        confirmed = first_shocks[np.isfinite(first_shocks)]
        if confirmed.size:
            data = xr.DataArray(
                times,
                dims=["trainId", "Shock time"],
                coords={
                    "trainId": np.asarray(shot_ids, dtype=np.uint64),
                    "type": ("trainId", ["shot"] * len(shot_ids)),
                },
                attrs={"units": "ns"},
            )
            cells["shocks"] = Cell(data, summary_value=confirmed[0])
        return cells

    def update_shot(self, payload, shocks):
        data = _frame_dataset(self.camera, payload, "shot")
        self.shots[data.trainId.item()] = (data, shocks)
        return {**self.shot_cells(), **self._quantities()}

    def update_reference(self, payload):
        tid = payload[0].attrs["recorded_train_id"]
        if self.reference is not None and tid >= self.reference.trainId.item():
            return {}
        self.reference = _frame_dataset(self.camera, payload, "reference")
        frame = self.reference.isel(trainId=0)
        steps = tuple((size + 511) // 512 for size in frame.image.shape)
        return {
            "reference": Cell(
                self.reference, preview=visar_cells.frame_image(frame, steps=steps)
            ),
            **self._quantities(),
        }


def _prefix(camera, variables):
    prefix = CAMERA_COLUMNS[camera]
    return {f"{prefix}.{name}": value for name, value in variables.items()}


class VisarCells:
    """Keep the live frames for one run and emit the affected DAMNIT columns."""

    def __init__(self):
        self.cameras = {}

    def _camera(self, camera):
        if camera not in self.cameras:
            self.cameras[camera] = _CameraCells(camera)
        return self.cameras[camera]

    def update_shot(self, shot):
        variables = {}
        for camera, evidence in shot.frames.items():
            if camera in CAMERA_COLUMNS:
                shocks = shot.shock_times_ns if camera != "SOP" else ()
                cells = self._camera(camera).update_shot(evidence.payload, shocks)
                variables.update(_prefix(camera, cells))
        return variables

    def update_reference(self, camera, payload):
        if camera not in CAMERA_COLUMNS:
            return {}
        return _prefix(camera, self._camera(camera).update_reference(payload))
