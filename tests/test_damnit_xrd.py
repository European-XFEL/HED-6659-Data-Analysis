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

from hed_6659.damnit import xrd
from hed_6659.xrd.result import PanelFrame, XRDResult


@pytest.fixture
def context():
    ctx = damnit_context.ContextFile.from_str(
        "from hed_6659.damnit import VAREX\n"
        "detector = VAREX(title='VAREX XRD', calibration_file='geometry.toml')"
    )
    ctx.check()
    return ctx


def _measurement(train_id, kind, scale):
    pixels = np.arange(6, dtype=float).reshape(2, 3) + train_id
    panels = {
        "VAREX1": PanelFrame(pixels, (1, 2), "available"),
        "VAREX2": (
            PanelFrame(None, (2, 3), "missing_frame")
            if scale is None
            else PanelFrame(pixels + 12, (2, 3), "available")
        ),
    }
    projected = lineout = cake = None
    if scale is not None:
        projected = np.array([[0, np.nan, 2], [4, 5, 6]]) * scale
        q = np.array([3.0, 3.5, 4.0])
        intensity = np.array([1.0, 5.0, 2.0]) * scale
        lineout = SimpleNamespace(
            radial=q,
            intensity=intensity,
            sigma=intensity / 10,
            count=np.array([0, 8, 2]),
        )
        cake = SimpleNamespace(
            radial=q,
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
        poni=None,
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
    # Avoid a perfect rescaling so that the residual visibly retains both signs.
    shot.lineout.intensity[:] = [1.3, 2.5, 0.7]
    results = [preshot, shot]
    computed, processor = _execute(context, monkeypatch, *results)
    assert not computed.errors
    assert processor.analyze_train.call_args_list == [call(100), call(110)]
    fragment = computed.save(tmp_path, 6659, 12)
    columns = context.vars_to_dict()

    for result in results:
        for i in (1, 2):
            name = f"detector.varex{i}_{result.kind}"
            assert columns[name]["title"] == f"VAREX XRD/VAREX {i} {result.kind}"
            with xr.open_dataarray(fragment, engine="h5netcdf", group=name) as image:
                assert image.dims == ("y", "x")
                assert image.exposure.item() == _label(result)
                assert image.train_id.item() == result.train_id
                np.testing.assert_array_equal(image, result.panels[f"VAREX{i}"].image)
        name = f"detector.cake_{result.kind}"
        assert columns[name]["title"] == f"VAREX XRD/Cake {result.kind}"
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

    with xr.open_dataset(
        fragment, engine="h5netcdf", group="detector.shock_fraction"
    ) as fitted:
        fraction = fitted.shock_fraction.item()
        assert 0 < fraction < 1
        assert fitted.attrs["shot_train_id"] == 110
        assert fitted.attrs["preshot_train_id"] == 100
        expected = {
            "shot": shot.lineout.intensity,
            "preshot": preshot.lineout.intensity,
            "scaled_preshot": fraction * preshot.lineout.intensity,
            "difference": shot.lineout.intensity - fraction * preshot.lineout.intensity,
        }
        for field, values in expected.items():
            np.testing.assert_array_equal(fitted[field], values)

    with h5py.File(fragment) as stored:
        selection = json.loads(stored["detector.selection/data"].asstr()[()])
        assert [row["train_id"] for row in selection] == [100, 110]
        assert selection[0]["panels"]["VAREX1"]["dark_train_ids"] == [1, 2]
        assert stored[".reduced/detector.shock_fraction"][()] == fraction

        # Inspect the Plotly JSON DAMNIT will actually hand to the viewer.
        preview = json.loads(stored[".preview/detector.lineout"][()].tobytes())
        assert len(preview["data"]) == 6
        for trace, (result, field) in zip(
            preview["data"],
            [(r, f) for r in results for f in ("intensity", "count", "sigma")],
            strict=True,
        ):
            assert trace["name"] == _label(result)
            np.testing.assert_array_equal(trace["x"], result.lineout.radial)
            np.testing.assert_array_equal(trace["y"], getattr(result.lineout, field))

        traces = json.loads(stored[".preview/detector.shock_fraction"][()].tobytes())[
            "data"
        ]
        assert len(traces) == 4
        for trace, values in zip(traces, expected.values(), strict=True):
            np.testing.assert_array_equal(trace["x"], shot.lineout.radial)
            np.testing.assert_array_equal(trace["y"], values)
        assert [trace["name"] for trace in traces] == [
            "shot (tid=110)",
            "unscaled preshot (tid=100)",
            f"{fraction:.6f} × preshot (tid=100)",
            "shot − scaled preshot",
        ]
        assert [trace["visible"] for trace in traces] == [True, "legendonly", True, True]
        assert [trace["yaxis"] for trace in traces] == ["y", "y", "y", "y2"]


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
        results.cells["detector.shock_fraction"].data.attrs["preshot_train_id"] == 105
    )
    assert results.cells["detector.lineout"].data.train_id.values.tolist() == [
        100,
        105,
        110,
        120,
    ]


def test_partial_preshot_cannot_be_replaced_by_an_older_fit(context, monkeypatch):
    earlier = _measurement(90, "preshot", 1.0)
    missing = _measurement(100, "preshot", None)
    shot = _measurement(110, "shot", 0.6)
    results, _ = _execute(context, monkeypatch, earlier, missing, shot)
    assert not results.errors
    assert results.cells["detector.varex1_preshot"].data.train_id.item() == 100
    for name in ("varex2_preshot", "cake_preshot", "shock_fraction"):
        assert results.cells[f"detector.{name}"].data is None
    selection = json.loads(results.cells["detector.selection"].data)
    assert selection[1]["panels"]["VAREX2"]["status"] == "missing_frame"


@pytest.mark.parametrize("kind", ["shot", "preshot"])
def test_unpaired_run_has_only_recorded_role(context, monkeypatch, kind):
    result = _measurement(120, kind, 1.0)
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
        "detector.selection",
        "start_time",
    }
    assert json.loads(computed.cells["detector.selection"].data) == []
    fragment = computed.save(tmp_path, 6659, 12)
    with h5py.File(fragment) as stored:
        assert [name for name in stored if name.startswith("detector.")] == [
            "detector.selection"
        ]
