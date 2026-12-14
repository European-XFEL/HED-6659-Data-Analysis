"""Integrate detector image files to two-theta patterns and azimuthal cakes."""

from functools import lru_cache

import fabio
import h5py
import pyFAI
from pyFAI.multi_geometry import MultiGeometry


@lru_cache(maxsize=10)
def get_azimuthal_integrator(poni_path, integration_type, num_points):
    """Reuse a calibrated integrator for repeated integrations on the same grid."""
    return pyFAI.load(poni_path)


@lru_cache(maxsize=10)
def get_multi_geometry(
    poni_paths,
    integration_type,
    num_points,
    *,
    radial_range=(0, 180),
    azimuth_range=(-180, 180),
):
    """Reuse a multi-panel integrator for a set of PONIs and an angular sector."""
    return MultiGeometry(
        poni_paths,
        unit="2th_deg",
        radial_range=radial_range,
        azimuth_range=azimuth_range,
    )


def _read_image(path):
    with fabio.open(path) as image:
        return image.data


def _write_pattern_and_cake(path, pattern, cake):
    with h5py.File(path, "w") as f:
        f.create_dataset("pattern/tth", data=pattern.radial)
        f.create_dataset("pattern/intensity", data=pattern.intensity)
        f.create_dataset("cake/tth", data=cake.radial)
        f.create_dataset("cake/chi", data=cake.azimuthal)
        f.create_dataset("cake/intensity", data=cake.intensity)


def integrate_single(image_path, poni_path, h5_output_path, num_points=1000):
    """Integrate one image with its PONI, saving the pattern and cake in degrees."""
    ai_1d = get_azimuthal_integrator(poni_path, "1D", num_points)
    ai_2d = get_azimuthal_integrator(poni_path, "2D", num_points)

    image = _read_image(image_path)
    pattern = ai_1d.integrate1d(image, num_points, unit="2th_deg")
    cake = ai_2d.integrate2d(image, num_points, 360, unit="2th_deg")
    _write_pattern_and_cake(h5_output_path, pattern, cake)


def integrate_multiple(
    image_paths,
    poni_paths,
    h5_output_path,
    num_points,
    radial_range=(0, 90),
    azimuth_range=(-180, 180),
):
    """Integrate one image per PONI over the given two-theta and chi ranges in degrees."""
    image_paths = tuple(image_paths)
    poni_paths = tuple(poni_paths)
    if not image_paths or len(image_paths) != len(poni_paths):
        raise ValueError("Provide one PONI per image and at least one image")

    sector = {
        "radial_range": tuple(radial_range),
        "azimuth_range": tuple(azimuth_range),
    }
    mg_1d = get_multi_geometry(poni_paths, "1D", num_points, **sector)
    mg_2d = get_multi_geometry(poni_paths, "2D", num_points, **sector)

    images = [_read_image(path) for path in image_paths]
    pattern = mg_1d.integrate1d(images, num_points)
    cake = mg_2d.integrate2d(images, num_points, 360)
    _write_pattern_and_cake(h5_output_path, pattern, cake)
