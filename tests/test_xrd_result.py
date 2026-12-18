from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
import pyFAI
import pytest
from PIL import Image
from pyFAI.detectors import Detector
from pyFAI.integrator.azimuthal import AzimuthalIntegrator

from dipole_analysis.xrd import XRDProcessor, varex, write_xrd_result
from dipole_analysis.xrd.export import plot_cake


def processor_for(monkeypatch, proposal=6659):
    run = Mock()
    run.run_metadata.return_value = {"proposalNumber": proposal, "runNumber": 7}
    panels = {}
    pixels = np.arange(12.0).reshape(3, 4)
    for i, name in enumerate(("VAREX1", "VAREX2")):
        panel = Mock(dark_train_ids=(1, 3))
        panel.frame.return_value = pixels + i
        panel.status.return_value = "available"
        panels[name] = panel
    monkeypatch.setattr(
        "dipole_analysis.xrd.varex.VAREX", lambda run, name: panels[name]
    )
    monkeypatch.setattr("dipole_analysis.xrd.varex.sample_name", lambda run, tid: "Cu")
    monkeypatch.setattr(
        "dipole_analysis.xrd.varex.shot_trains", lambda run: [(8, "shot")]
    )
    projection = Mock()
    projection.project.return_value = np.array(
        [[np.nan, 0, 0], [1, 2, np.nan], [3, 4, 5]], dtype="float64"
    )
    detector = Detector(pixel1=1e-4, pixel2=1e-4, max_shape=(3, 3))
    ai = AzimuthalIntegrator(
        dist=0.1, poni1=0.00015, poni2=0.00015, detector=detector, wavelength=1e-10
    )
    return XRDProcessor(run, poni=ai, projection=projection), panels


@pytest.mark.parametrize("proposal", [9316, 9876])
def test_default_mounting_rotates_only_second_panel(monkeypatch, proposal):
    processor, panels = processor_for(monkeypatch, proposal)
    result = processor.analyze_train(8)
    (oriented,) = processor.geometry.projection.project.call_args.args
    first = panels["VAREX1"].frame.return_value
    second = panels["VAREX2"].frame.return_value
    np.testing.assert_array_equal(oriented["Varex1"], first)
    np.testing.assert_array_equal(oriented["Varex2"], second[::-1, ::-1])
    np.testing.assert_array_equal(result.panels["VAREX1"].image, first)
    np.testing.assert_array_equal(result.panels["VAREX2"].image, second)


def test_add_another_proposal_with_old_mounting(monkeypatch):
    monkeypatch.setattr(
        varex, "OLD_ORIENTATION_PROPOSALS", varex.OLD_ORIENTATION_PROPOSALS | {9876}
    )
    processor, panels = processor_for(monkeypatch, 9876)
    processor.analyze_train(8)
    (oriented,) = processor.geometry.projection.project.call_args.args
    np.testing.assert_array_equal(
        oriented["Varex1"], panels["VAREX1"].frame.return_value.T
    )
    second = panels["VAREX2"].frame.return_value
    np.testing.assert_array_equal(oriented["Varex2"], second[::-1, ::-1].T)


def test_read_once_export_and_reintegrate(monkeypatch, tmp_path):
    processor, panels = processor_for(monkeypatch)
    result = processor.analyze_train(8)
    write_xrd_result(result, tmp_path)

    (oriented,) = processor.geometry.projection.project.call_args.args
    for name, rotation in (("VAREX1", 1), ("VAREX2", 3)):
        panels[name].frame.assert_called_once_with(8)
        native = panels[name].frame.return_value
        np.testing.assert_array_equal(result.panels[name].image, native)
        np.testing.assert_array_equal(
            oriented[name.title()], np.rot90(np.fliplr(native), rotation)
        )
    with Image.open(tmp_path / "VAREX_tid_8_shot.tiff") as image:
        saved = np.array(image)
    np.testing.assert_array_equal(saved, result.projected)
    lineout = pyFAI.load(str(tmp_path / "VAREX.poni")).integrate1d(
        saved,
        1500,
        unit="q_A^-1",
        error_model="poisson",
        polarization_factor=0,
        correctSolidAngle=False,
    )
    for field in ("radial", "intensity", "sigma"):
        np.testing.assert_array_equal(
            getattr(lineout, field), getattr(result.lineout, field)
        )
    with h5py.File(tmp_path / "VAREX_tid_8_shot.h5") as h5:
        np.testing.assert_array_equal(h5["cake/intensity"], result.cake.intensity)
        np.testing.assert_array_equal(h5["cake/azimuth"], result.cake.azimuthal)
        np.testing.assert_array_equal(h5["cake/q"], result.cake.radial)
        np.testing.assert_array_equal(h5["panels/VAREX1/dark_train_ids"], [1, 3])

    # Replacing a complete train with a partial result removes stale products.
    panels["VAREX2"].frame.return_value = None
    panels["VAREX2"].status.return_value = "missing_frame"
    partial = processor.analyze_train(8)
    assert partial.lineout is partial.cake is partial.projected is None
    assert processor.geometry.projection.project.call_count == 1
    write_xrd_result(partial, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir() if not p.name.startswith(".")) == [
        "VAREX.poni",
        "VAREX_1_tid_8_shot.tiff",
        "VAREX_tid_8_shot.h5",
    ]
    with h5py.File(tmp_path / "VAREX_tid_8_shot.h5") as h5:
        assert h5["panels/VAREX2"].attrs["status"] == "missing_frame"
        assert "cake" not in h5


def test_bright_cake_row_plots_on_negative_azimuth():
    intensity = np.array([[80, 80], [25, 25], [10, 10]])
    q = np.array([3, 4])
    result = SimpleNamespace(
        train_id=10,
        kind="preshot",
        proposal=6659,
        run_number=3,
        sample="Cu",
        lineout=SimpleNamespace(radial=q, intensity=np.array([80, 80])),
        cake=SimpleNamespace(
            radial=q,
            azimuthal=np.array([-60, 0, 60]),
            intensity=intensity,
            count=np.ones_like(intensity),
        ),
    )
    axes = plot_cake(result).axes[0]
    (image,) = axes.images
    event = SimpleNamespace()
    event.x, event.y = axes.transData.transform((3, -60))
    assert image.get_cursor_data(event) == 80
    event.x, event.y = axes.transData.transform((3, 60))
    assert image.get_cursor_data(event) == 10
    np.testing.assert_array_equal(image.get_extent(), [2.5, 4.5, -90, 90])
