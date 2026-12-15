import numpy as np
from hexrd.instrument import HEDMInstrument

from dipole_analysis.xrd.projection import Projection


def instrument_file(path, name, size):
    config = {
        "beam": {"energy": 24, "vector": {"azimuth": 90, "polar_angle": 90}},
        "oscillation_stage": {"chi": 0.0, "translation": [0.0, 0.0, 0.0]},
        "detectors": {
            name: {
                "pixels": {"rows": size, "columns": size, "size": [1.0, 1.0]},
                "transform": {"tilt": [0, 0, 0], "translation": [0, 0, -100]},
            }
        },
    }
    HEDMInstrument(config).write_config(str(path), style="hdf5")
    return path


def test_reuse_projection_preserves_coverage_and_previous_image(tmp_path):
    geometry = Projection(
        instrument_file(tmp_path / "source.h5", "Varex1", 20),
        instrument_file(tmp_path / "target.h5", "Varex", 40),
        two_theta_min=0.0,
        two_theta_max=20.0,
        pixel_size=(0.5, 2.0),
        apply_solid_angle_correction=False,
    )
    panel = np.full((20, 20), 5.0)
    first = geometry.project({"Varex1": panel})
    panel.fill(0)
    second = geometry.project({"Varex1": panel})

    assert first.shape == second.shape == (40, 40)
    assert np.isnan(first[0, 0])
    assert np.isfinite(first[20, 24])
    covered = np.isfinite(first)
    np.testing.assert_array_equal(np.isfinite(second), covered)
    np.testing.assert_allclose(first[covered], 5.0)
    np.testing.assert_array_equal(second[covered], 0.0)
