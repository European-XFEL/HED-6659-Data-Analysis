"""Publish VAREX results to DAMNIT as Metro receives them."""

from damnit.context import Cell

from dipole_analysis.damnit import xrd as xrd_cells


class VAREXCells:
    """Build the example DAMNIT context's XRD cells from ordered Metro results.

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
