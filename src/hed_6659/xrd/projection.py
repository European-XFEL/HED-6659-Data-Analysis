"""HEXRD geometry for projecting the two VAREX panels onto a virtual detector."""

import h5py
import numpy as np
from hexrd.instrument import HEDMInstrument
from hexrd.projections.polar import PolarView
from hexrd.rotations import mapAngle
from scipy.interpolate import RegularGridInterpolator


def _load_instrument(path):
    with h5py.File(path, "r") as stream:
        return HEDMInstrument(instrument_config=stream)


class Projection:
    """Prepare a fixed geometry shared by all trains using this calibration."""

    def __init__(
        self,
        instr_path,
        projection_instr_path,
        two_theta_min=6.0,
        two_theta_max=72.0,
        eta_min=0.0,
        eta_max=360.0,
        pixel_size=(0.025, 0.025),
        cache_coordinate_map=True,
        apply_solid_angle_correction=True,
    ):
        instrument = _load_instrument(instr_path)
        target = _load_instrument(projection_instr_path).detectors["Varex"]
        self._polar_view = PolarView(
            (two_theta_min, two_theta_max),
            instrument,
            eta_min=eta_min,
            eta_max=eta_max,
            pixel_size=pixel_size,
            cache_coordinate_map=cache_coordinate_map,
        )
        self._solid_angles = {}
        if apply_solid_angle_correction:
            self._solid_angles = {
                name: panel.pixel_solid_angles
                for name, panel in instrument.detectors.items()
            }
            self._min_solid_angle = min(a.min() for a in self._solid_angles.values())

        eta, tth = self._polar_view.angular_grid
        self._axes = (np.degrees(eta[:, 0]), np.degrees(tth[0, :]))
        del eta, tth  # Release the full polar grids before building the target grid.
        tth, eta = target.pixel_angles()
        self._target_angles = (
            mapAngle(np.degrees(eta), (0, 360.0), units="degrees"),
            np.degrees(tth),
        )

    def project(self, images: dict[str, np.ndarray]) -> np.ndarray:
        """Project oriented panel images, with NaN outside detector coverage."""
        if self._solid_angles:
            images = {
                name: self._min_solid_angle * (image / self._solid_angles[name])
                for name, image in images.items()
            }
        polar = self._polar_view.warp_image(
            images, pad_with_nans=True, do_interpolation=True
        )
        # The warp result belongs to this train. Fill its mask in place to
        # avoid allocating a second full-size polar image.
        values = polar.data
        values[polar.mask] = np.nan
        interpolate = RegularGridInterpolator(
            self._axes, values, bounds_error=False, fill_value=np.nan
        )
        return interpolate(self._target_angles)
