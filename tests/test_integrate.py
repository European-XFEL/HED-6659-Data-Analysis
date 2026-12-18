from pathlib import Path

import h5py
import numpy as np
import pytest

from dipole_analysis.xrd import (
    get_azimuthal_integrator,
    get_multi_geometry,
    integrate_multiple,
    integrate_single,
)

DATA = Path(__file__).parent / "data" / "xrd"
IMAGE = DATA / "dummy.tif"
PONI = DATA / "dummy.poni"


def test_integrate_single(tmp_path):
    output = tmp_path / "output.h5"
    integrate_single(IMAGE, PONI, output)

    with h5py.File(output) as f:
        assert f["pattern/tth"].shape == f["pattern/intensity"].shape == (1000,)
        assert f["cake/intensity"].shape == (360, 1000)
        assert f["cake/tth"].shape == (1000,)
        assert f["cake/chi"].shape == (360,)
        assert np.all(np.diff(f["pattern/tth"][:]) > 0)
        assert f["pattern/intensity"][:].max() > 0


def test_integrate_multiple_respects_requested_sector(tmp_path):
    output = tmp_path / "output.h5"
    integrate_multiple(
        [IMAGE, IMAGE],
        [PONI, PONI],
        output,
        50,
        radial_range=(10, 30),
        azimuth_range=(40, 80),
    )

    tth_centers = 10 + (np.arange(50) + 0.5) * 20 / 50
    chi_centers = 40 + (np.arange(360) + 0.5) * 40 / 360
    with h5py.File(output) as f:
        np.testing.assert_allclose(f["pattern/tth"][:], tth_centers, rtol=1e-6)
        np.testing.assert_allclose(f["cake/tth"][:], tth_centers, rtol=1e-6)
        np.testing.assert_allclose(f["cake/chi"][:], chi_centers, rtol=1e-6)
        assert f["pattern/intensity"].shape == (50,)
        assert f["cake/intensity"].shape == (360, 50)
        assert f["pattern/intensity"][:].max() > 0


@pytest.mark.parametrize("images, ponis", [([], []), ([IMAGE, IMAGE], [PONI])])
def test_integrate_multiple_requires_one_calibration_per_image(tmp_path, images, ponis):
    with pytest.raises(ValueError, match="one PONI per image"):
        integrate_multiple(images, ponis, tmp_path / "output.h5", 50)


def test_integrators_are_cached_by_grid_and_geometry():
    ai = get_azimuthal_integrator(PONI, "1D", 1000)
    assert ai.dist == pytest.approx(0.208651380603)
    assert ai is get_azimuthal_integrator(PONI, "1D", 1000)
    assert ai is not get_azimuthal_integrator(PONI, "2D", 1000)
    assert ai is not get_azimuthal_integrator(PONI, "1D", 2000)

    mg = get_multi_geometry((PONI,), "1D", 1000)
    assert mg is get_multi_geometry((PONI,), "1D", 1000)
    assert mg is not get_multi_geometry((PONI,), "2D", 1000)
    assert mg is not get_multi_geometry((PONI,), "1D", 2000)
    assert mg is not get_multi_geometry((PONI,), "1D", 1000, radial_range=(0, 30))
    assert mg is not get_multi_geometry((PONI,), "1D", 1000, azimuth_range=(10, 30))
