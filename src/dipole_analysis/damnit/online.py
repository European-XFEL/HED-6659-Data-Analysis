"""DAMNIT publishing helpers shared by Metro and the HED run workers."""

import sqlite3
from contextlib import closing

from damnit.context import Cell

from . import xrd as xrd_cells


def eligible_cells(destination, proposal, run, cells, *, replace):
    # Protect results DAMNIT has already merged. The submit API accepts
    # new names, including results produced before a context is registered.
    db_uri = (destination / "runs.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(db_uri, uri=True)) as db:
        stored = db.execute(
            "SELECT value FROM metameta WHERE key = 'proposal'"
        ).fetchone()
        if stored is None or int(stored[0]) != proposal:
            raise ValueError(f"{destination} is not a p{proposal:06} database")
        existing = {
            name
            for name, provenance in db.execute(
                "SELECT name, provenance FROM run_variables WHERE proposal=? AND run=?",
                (proposal, run),
            )
            if provenance not in replace
        }
    return {name: cell for name, cell in cells.items() if name not in existing}


class VAREXCells:
    """Build online XRD cells from ordered exposures.

    Publish the latest preshot as it arrives, then the shot and its reference.
    Keep the latest usable preshot projection and lineout until the shot;
    offline processing can expand those cells to include all run exposures.
    """

    def __init__(self):
        self._run = None
        self._last_train = None
        self._preshot = None
        self._shot_seen = False
        self._preshot_images = set()

    def update(self, result, fit):
        """Return qualified variable names and their updated values."""
        run = (result.proposal, result.run_number)
        if run != self._run:
            self._run = run
            self._last_train = None
            self._preshot = None
            self._shot_seen = False
            self._preshot_images.clear()
        if self._shot_seen or (
            self._last_train is not None and result.train_id <= self._last_train
        ):
            return {}
        self._last_train = result.train_id
        self._shot_seen = result.kind == "shot"
        coords = xrd_cells.exposure_coords(result)
        cells = {
            f"{name.lower()}_{result.kind}": xrd_cells.image(panel.image, coords)
            for name, panel in result.panels.items()
            if panel.image is not None
        }
        if result.cake is not None:
            cells[f"cake_{result.kind}"] = xrd_cells.cake(result.cake, coords)

        if result.kind == "preshot":
            available_images = set(cells)
            for name in self._preshot_images - available_images:
                # An explicit summary clears previously submitted image data.
                cells[name] = Cell(None, summary_value="Unavailable")
            self._preshot_images = available_images

        if result.projected is not None:
            projection = xrd_cells.image(result.projected, coords)
            curve = xrd_cells.lineout(result.lineout, coords)
            if self._shot_seen and self._preshot is not None:
                preshot_image, preshot_curve = self._preshot
                projections = xrd_cells.stack_exposures([preshot_image, projection])
                curves = xrd_cells.stack_exposures([preshot_curve, curve])
            else:
                projections = xrd_cells.stack_exposures([projection])
                curves = xrd_cells.stack_exposures([curve])
                if not self._shot_seen:
                    self._preshot = (projection, curve)
            if fit is not None:
                cells["shock_fraction"] = fit.fraction
                curves = curves.merge(
                    xrd_cells.fit_curves(fit, result.lineout),
                    join="exact",
                    combine_attrs="no_conflicts",
                )
            cells["lineout"] = xrd_cells.lineout_cell(curves)
            cells["projection"] = xrd_cells.projection_cell(projections)

        if self._shot_seen:
            self._preshot = None
        return {f"varex.{name}": cell for name, cell in cells.items()}


def dipole_cells(run):
    """Use physical triggers independently of which camera frames were saved."""
    from ..visar import DIPOLE
    from .dipole import scalar_cell

    laser = DIPOLE(None, run)
    ids = laser.dataset.trainId
    if not ids.size:
        return {}
    return {
        "dipole_analysis.triggers": Cell(
            ids.rename("trigger_train_id"), summary_value=ids.size
        ),
        "dipole_analysis.energy": scalar_cell(laser.energy()),
        "dipole_analysis.delay": scalar_cell(laser.delay()),
    }


def camera_cells(camera):
    """Format the saved camera with the same variables as the DAMNIT group."""
    from . import visar

    frames = visar.frames(camera)
    if not frames.sizes["trainId"]:
        return {}
    cells = {
        "shot": visar.shot(frames, camera),
        "reference": visar.reference(frames),
        "sweep_time": visar.sweep_time(camera),
        "sweep_delay": visar.sweep_delay(camera),
        "sensitivity": visar.sensitivity(camera),
        "shocks": visar.shocks(camera),
    }
    return {
        f"{camera.name.lower()}.{name}": cell
        for name, cell in cells.items()
        if cell is not None
    }
