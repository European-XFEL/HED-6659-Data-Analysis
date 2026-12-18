import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import h5py
import numpy as np
import pytest
import xarray as xr

damnit_context = pytest.importorskip("damnit.context")
if not hasattr(damnit_context, "Group"):
    pytest.skip("DAMNIT with Group support is required", allow_module_level=True)

from dipole_groups import xrd

from dipole_analysis.damnit.online import VAREXCells
from dipole_analysis.xrd.result import PanelFrame, XRDResult


@pytest.fixture
def context():
    ctx = damnit_context.ContextFile.from_str(
        "from dipole_groups import VAREX\n"
        "detector = VAREX(calibration_file='geometry.toml')"
    )
    ctx.check()
    return ctx


def _measurement(train_id, kind, scale):
    pixels = np.arange(6, dtype=float).reshape(2, 3) + train_id
    panels = {
        "VAREX1": PanelFrame(pixels, (1, 2), "available"),
        "VAREX2": (
            PanelFrame(None, (2, 3, 4), "missing_frame")
            if scale is None
            else PanelFrame((pixels + 12).T, (2, 3, 4), "available")
        ),
    }
    projected = lineout = cake = None
    if scale is not None:
        projected = np.pad(
            np.array([[0, np.nan, 2], [4, 5, 6]]) * scale,
            ((1, 2), (2, 1)),
            constant_values=np.nan,
        )
        q = np.array([3.0, 3.5, 4.0])
        intensity = np.array([1.0, 5.0, 2.0]) * scale
        lineout = SimpleNamespace(
            radial=q,
            intensity=intensity,
            sigma=intensity / 10,
            count=np.array([0, 8, 2]),
        )
        cake = SimpleNamespace(
            radial=q + 0.1,
            azimuthal=np.array([-30.0, 30.0]),
            intensity=pixels,
            count=np.ones_like(pixels),
        )
    return XRDResult(
        proposal=6659,
        run_number=12,
        train_id=train_id,
        kind=kind,
        sample=f"foil-{train_id}",
        panels=panels,
        poni=SimpleNamespace(as_dict=lambda: {"dist": 1.0, "wavelength": 0.5e-10}),
        projected=projected,
        lineout=lineout,
        cake=cake,
    )


def _execute(context, monkeypatch, *results):
    measurements = {r.train_id: r for r in results}
    processor = Mock()
    processor.trains = {r.train_id: r.kind for r in results}
    processor.analyze_train.side_effect = measurements.__getitem__
    monkeypatch.setattr(xrd, "_processor", lambda run, file: processor)
    monkeypatch.setattr(xrd, "shot_trains", lambda run: list(processor.trains.items()))
    run = SimpleNamespace(instrument_sources={"HED_EXP_VAREX/CAM/1:daqOutput"})
    return context.execute(run, 12, 6659, {}), processor


def _label(result):
    return f"{result.kind} (tid={result.train_id})"


def test_varex_shot_and_preshot_columns(context, monkeypatch, tmp_path):
    preshot = _measurement(100, "preshot", 1.0)
    shot = _measurement(110, "shot", 0.6)
    shot.projected[1, 2] = 9
    # Avoid a perfect rescaling so that the residual visibly retains both signs.
    shot.lineout.intensity[:] = [1.3, 2.5, 0.7]
    results = [preshot, shot]
    computed, processor = _execute(context, monkeypatch, *results)
    assert not computed.errors
    assert processor.analyze_train.call_args_list == [call(100), call(110)]
    fragment = computed.save(tmp_path, 6659, 12)
    columns = context.vars_to_dict()
    assert "detector.selection" not in columns
    assert columns["detector.dataset"]["title"] == "XRD/Dataset"
    assert columns["detector.lineout"]["title"] == "XRD/lineout"
    assert columns["detector.projection"]["title"] == "XRD/Projection"

    for result in results:
        for i in (1, 2):
            name = f"detector.varex{i}_{result.kind}"
            assert columns[name]["title"] == f"XRD/VAREX{i}/{result.kind}"
            with xr.open_dataarray(fragment, engine="h5netcdf", group=name) as image:
                assert image.dims == ("y", "x")
                assert image.exposure.item() == _label(result)
                assert image.train_id.item() == result.train_id
                np.testing.assert_array_equal(image, result.panels[f"VAREX{i}"].image)
        name = f"detector.cake_{result.kind}"
        assert columns[name]["title"] == f"XRD/cake/{result.kind}"
        with xr.open_dataarray(fragment, engine="h5netcdf", group=name) as cake:
            assert cake.dims == ("azimuth", "q")
            assert cake.exposure.item() == _label(result)
            assert cake.q.attrs["units"] == "Å⁻¹"
            assert cake.azimuth.attrs["units"] == "degree"
            np.testing.assert_array_equal(cake.q, result.cake.radial)
            np.testing.assert_array_equal(cake.azimuth, result.cake.azimuthal)
            np.testing.assert_array_equal(cake, result.cake.intensity)
            np.testing.assert_array_equal(cake["count"], result.cake.count)

    with xr.open_dataarray(
        fragment, engine="h5netcdf", group="detector.projection"
    ) as images:
        assert images.dims == ("exposure", "y", "x")
        for result in results:
            np.testing.assert_array_equal(
                images.sel(exposure=_label(result)), result.projected
            )
    with xr.open_dataset(
        fragment, engine="h5netcdf", group="detector.lineout"
    ) as curves:
        assert curves.exposure.values.tolist() == [_label(result) for result in results]
        assert curves.train_id.values.tolist() == [100, 110]
        assert curves.kind.values.tolist() == ["preshot", "shot"]
        assert curves["sample"].values.tolist() == ["foil-100", "foil-110"]
        np.testing.assert_array_equal(curves.q, shot.lineout.radial)
        for field in ("intensity", "count", "sigma"):
            assert curves[field].dims == ("exposure", "q")
            for result in results:
                np.testing.assert_array_equal(
                    curves[field].sel(exposure=_label(result)),
                    getattr(result.lineout, field),
                )

        fraction = curves.attrs["shock_fraction"]
        assert 0 < fraction < 1
        assert curves.attrs["shot_train_id"] == 110
        assert curves.attrs["preshot_train_id"] == 100
        scaled = fraction * preshot.lineout.intensity
        difference = shot.lineout.intensity - scaled
        np.testing.assert_array_equal(curves.scaled_preshot, scaled)
        np.testing.assert_array_equal(curves.difference, difference)

    with xr.open_dataset(fragment, engine="h5netcdf", group="detector.dataset") as data:
        assert data.attrs["proposal"] == 6659
        assert data.attrs["run_number"] == 12
        assert data.attrs["calibration_file"] == "geometry.toml"
        assert json.loads(data.attrs["poni"]) == {"dist": 1.0, "wavelength": 0.5e-10}
        assert data.attrs["shot_train_id"] == 110
        assert data.attrs["preshot_train_id"] == 100
        assert data.shock_fraction.item() == fraction
        assert data.exposure.values.tolist() == [_label(result) for result in results]
        assert data.train_id.values.tolist() == [100, 110]
        assert data.kind.values.tolist() == ["preshot", "shot"]
        assert data["sample"].values.tolist() == ["foil-100", "foil-110"]
        assert data.panel.values.tolist() == ["VAREX1", "VAREX2"]
        assert data.detector_source.values.tolist() == list(xrd.VAREX_SOURCES.values())
        assert data.panel_status.values.tolist() == [["available", "available"]] * 2
        assert data.dark_train_id.dtype == np.uint64
        assert data.dark_train_id.values.tolist() == [[1, 2, 0], [2, 3, 4]]
        assert data.dark_frame_count.values.tolist() == [2, 3]
        assert data.varex1_image.dims == ("exposure", "varex1_y", "varex1_x")
        assert data.varex2_image.dims == ("exposure", "varex2_y", "varex2_x")
        assert data.projected_image.dims == ("exposure", "projection_y", "projection_x")
        assert data.cake_intensity.dims == ("exposure", "azimuth", "cake_q")
        assert data.cake_count.dims == data.cake_intensity.dims
        assert data.lineout_intensity.dims == ("exposure", "q")
        np.testing.assert_array_equal(data.q, shot.lineout.radial)
        np.testing.assert_array_equal(data.cake_q, shot.cake.radial)
        np.testing.assert_array_equal(data.azimuth, shot.cake.azimuthal)
        np.testing.assert_array_equal(data.scaled_preshot, scaled)
        np.testing.assert_array_equal(data.difference, difference)
        for result in results:
            frame = data.sel(exposure=_label(result))
            np.testing.assert_array_equal(frame.varex1_image, result.panels["VAREX1"].image)
            np.testing.assert_array_equal(frame.varex2_image, result.panels["VAREX2"].image)
            np.testing.assert_array_equal(frame.projected_image, result.projected)
            np.testing.assert_array_equal(frame.cake_intensity, result.cake.intensity)
            np.testing.assert_array_equal(frame.cake_count, result.cake.count)
            for field in ("intensity", "count", "sigma"):
                np.testing.assert_array_equal(
                    frame[f"lineout_{field}"], getattr(result.lineout, field)
                )

    with h5py.File(fragment) as stored:
        assert "detector.selection" not in stored
        assert ".preview/detector.shock_fraction" not in stored
        assert stored["detector.shock_fraction/data"][()] == fraction
        assert stored[".reduced/detector.shock_fraction"][()] == fraction
        assert ".preview/detector.projection" not in stored
        expected_png = damnit_context.Cell(shot.projected[1:3, 2:5]).get_summary().data
        assert stored[".reduced/detector.projection"][()].tobytes() == expected_png

        preview = json.loads(stored[".preview/detector.lineout"][()].tobytes())
        traces = preview["data"]
        assert len(traces) == 8
        for trace, (result, field) in zip(
            traces[:6],
            [(r, f) for r in results for f in ("intensity", "sigma", "count")],
            strict=True,
        ):
            unscaled = result is preshot and field == "intensity"
            label = _label(result)
            assert trace["name"] == (f"unscaled {label}" if unscaled else label)
            assert trace["visible"] == ("legendonly" if unscaled else field == "intensity")
            np.testing.assert_array_equal(trace["x"], result.lineout.radial)
            np.testing.assert_array_equal(trace["y"], getattr(result.lineout, field))

        for trace, values in zip(traces[6:], (scaled, difference), strict=True):
            np.testing.assert_array_equal(trace["x"], shot.lineout.radial)
            np.testing.assert_array_equal(trace["y"], values)
        assert [trace["name"] for trace in traces[6:]] == [
            f"{fraction:.6f} × preshot (tid=100)",
            "shot − scaled preshot",
        ]
        assert all(trace["visible"] for trace in traces[6:])
        layout = preview["layout"]
        assert {key for key in layout if key.startswith("yaxis")} == {"yaxis"}
        assert layout["yaxis"]["title"]["text"] == "Intensity [counts]"
        (menu,) = layout["updatemenus"]
        assert (menu["type"], menu["active"]) == ("dropdown", 0)
        expected = (
            ("Intensity", "Intensity [counts]", [trace["visible"] for trace in traces]),
            ("Sigma", "Sigma [counts]", [False, True, False] * 2 + [False] * 2),
            ("Contributing pixels", "Contributing pixels", [False, False, True] * 2 + [False] * 2),
        )
        for button, (label, axis_title, visible) in zip(menu["buttons"], expected, strict=True):
            assert button["label"] == label
            assert button["method"] == "update"
            assert button["args"] == [
                {"visible": visible},
                {"yaxis.title.text": axis_title, "yaxis.autorange": True},
            ]


def test_preshot_columns_follow_the_fitted_exposure(context, monkeypatch):
    earlier = _measurement(100, "preshot", 2.0)
    preshot = _measurement(105, "preshot", 1.0)
    shot = _measurement(110, "shot", 0.7)
    later = _measurement(120, "preshot", 0.5)
    results, _ = _execute(context, monkeypatch, earlier, preshot, shot, later)
    assert not results.errors
    assert results.cells["detector.varex1_preshot"].data.train_id.item() == 105
    assert results.cells["detector.cake_preshot"].data.train_id.item() == 105
    assert (
        results.cells["detector.lineout"].data.attrs["preshot_train_id"] == 105
    )
    assert results.cells["detector.lineout"].data.train_id.values.tolist() == [
        100,
        105,
        110,
        120,
    ]


def test_partial_preshot_cannot_be_replaced_by_an_older_fit(
    context, monkeypatch, tmp_path
):
    earlier = _measurement(90, "preshot", 1.0)
    missing = _measurement(100, "preshot", None)
    shot = _measurement(110, "shot", 0.6)
    results, _ = _execute(context, monkeypatch, earlier, missing, shot)
    assert not results.errors
    assert results.cells["detector.varex1_preshot"].data.train_id.item() == 100
    for name in ("varex2_preshot", "cake_preshot", "shock_fraction"):
        assert results.cells[f"detector.{name}"].data is None
    saved = results.save(tmp_path, 6659, 12)
    with xr.open_dataset(saved, engine="h5netcdf", group="detector.dataset") as data:
        assert data.train_id.values.tolist() == [90, 100, 110]
        np.testing.assert_array_equal(
            data.cake_intensity.sel(exposure=_label(earlier)), earlier.cake.intensity
        )
        partial = data.sel(exposure=_label(missing))
        assert partial.panel_status.values.tolist() == ["available", "missing_frame"]
        np.testing.assert_array_equal(partial.varex1_image, missing.panels["VAREX1"].image)
        for product in ("varex2_image", "projected_image", "cake_count", "lineout_sigma"):
            assert partial[product].isnull().all().item()
        assert "shock_fraction" not in data


@pytest.mark.parametrize("kind", ["shot", "preshot"])
def test_unpaired_run_has_only_recorded_role(context, monkeypatch, kind):
    result = _measurement(120, kind, 1.0)
    result.projected[1, 2] = 9
    measurements = (
        [_measurement(100, kind, 0.5), result] if kind == "preshot" else [result]
    )
    computed, _ = _execute(context, monkeypatch, *measurements)
    assert not computed.errors
    other = "shot" if kind == "preshot" else "preshot"
    for name in ("varex1", "varex2", "cake"):
        assert computed.cells[f"detector.{name}_{kind}"].data.train_id.item() == 120
        assert computed.cells[f"detector.{name}_{other}"].data is None
    assert computed.cells["detector.shock_fraction"].data is None
    projection = computed.cells["detector.projection"]
    expected_png = damnit_context.Cell(result.projected[1:3, 2:5]).get_summary().data
    assert projection.get_summary().data == expected_png
    lineout = computed.cells["detector.lineout"]
    assert "difference" not in lineout.data
    assert len(lineout.preview.data) == 3 * len(measurements)
    assert [trace.visible for trace in lineout.preview.data] == [True, False, False] * len(
        measurements
    )


def test_ambiguous_second_shot_is_reported(context, monkeypatch):
    computed, _ = _execute(
        context,
        monkeypatch,
        _measurement(110, "shot", 0.6),
        _measurement(120, "shot", 0.7),
    )
    assert computed.errors
    assert not any(
        cell.data is not None
        for name, cell in computed.cells.items()
        if name.startswith("detector.varex")
    )


def test_metro_varex_cells_match_offline_columns(context, monkeypatch):
    preshot = _measurement(100, "preshot", 1.0)
    shot = _measurement(110, "shot", 0.6)
    computed, _ = _execute(context, monkeypatch, preshot, shot)
    assert not computed.errors

    stream = VAREXCells()
    pairing = xrd.PreshotFit()
    updates = {}
    for measurement in (preshot, shot):
        fit = pairing.update(measurement.train_id, measurement.kind, measurement.lineout)
        updates.update(stream.update(measurement, fit))
        assert stream.update(measurement, fit) == {}
    assert stream.update(_measurement(120, "preshot", 0.7), None) == {}
    assert set(updates) == {
        f"varex.{name}"
        for name in (
            "varex1_preshot", "varex2_preshot", "cake_preshot",
            "varex1_shot", "varex2_shot", "cake_shot",
            "projection", "lineout", "shock_fraction",
        )
    }
    for name, value in updates.items():
        offline = computed.cells[name.replace("varex.", "detector.", 1)]
        if isinstance(value, damnit_context.Cell):
            xr.testing.assert_identical(value.data, offline.data)
            if name.endswith(".lineout"):
                assert value.preview.to_plotly_json() == offline.preview.to_plotly_json()
            else:
                assert value.get_summary().data == offline.get_summary().data
        elif isinstance(value, (xr.Dataset, xr.DataArray)):
            xr.testing.assert_identical(value, offline.data)
        else:
            assert value == offline.data


def test_metro_partial_preshot_replaces_unavailable_images():
    stream = VAREXCells()
    stream.update(_measurement(100, "preshot", 1.0), None)
    updates = stream.update(_measurement(105, "preshot", None), None)
    assert set(updates) == {
        "varex.varex1_preshot", "varex.varex2_preshot", "varex.cake_preshot",
    }
    for name in ("varex.varex2_preshot", "varex.cake_preshot"):
        assert updates[name].data is None
        assert updates[name].get_summary() == "Unavailable"
    shot = stream.update(_measurement(110, "shot", 0.6), None)
    assert shot["varex.lineout"].data.train_id.values.tolist() == [100, 110]
    assert "varex.shock_fraction" not in shot


def test_xrd_dataset_keeps_metadata_when_both_panels_are_missing(
    context, monkeypatch, tmp_path
):
    measurement = _measurement(100, "shot", None)
    measurement.panels.update(
        VAREX1=PanelFrame(None, (), "missing_dark"),
        VAREX2=PanelFrame(None, (), "missing_source"),
    )
    filtered = context.filter(variables=["detector.dataset"])
    computed, processor = _execute(filtered, monkeypatch, measurement)
    assert not computed.errors
    processor.analyze_train.assert_called_once_with(100)
    fragment = computed.save(tmp_path, 6659, 12)
    with xr.open_dataset(fragment, engine="h5netcdf", group="detector.dataset") as data:
        assert data.train_id.values.tolist() == [100]
        assert data.dark_train_id.shape == (2, 0)
        assert data.dark_frame_count.values.tolist() == [0, 0]
        assert data.panel_status.values.tolist() == [["missing_dark", "missing_source"]]
        assert set(data.data_vars) == {"dark_train_id", "dark_frame_count", "panel_status"}


@pytest.mark.parametrize(
    "recorded", [False, True], ids=["absent-detectors", "no-trigger"]
)
def test_damnit_varex_skips_calibration_for_empty_run(
    context, monkeypatch, tmp_path, recorded
):
    build = Mock(side_effect=AssertionError("unexpected calibration access"))
    monkeypatch.setattr(xrd, "_processor", build)
    monkeypatch.setattr(
        xrd, "shot_trains", lambda run: [] if recorded else [(100, "shot")]
    )
    run = SimpleNamespace(
        instrument_sources={"HED_EXP_VAREX/CAM/1:daqOutput"} if recorded else set()
    )
    computed = context.execute(run, 12, 6659, {})
    build.assert_not_called()
    assert not computed.errors
    assert {k for k, cell in computed.cells.items() if cell.data is not None} == {
        "start_time",
    }
    fragment = computed.save(tmp_path, 6659, 12)
    with h5py.File(fragment) as stored:
        assert not any(name.startswith("detector.") for name in stored)
