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


def test_damnit_varex_saves_products_and_fits_once_per_train(
    context, monkeypatch, tmp_path
):
    results = {
        train_id: _measurement(train_id, kind, scale)
        for train_id, kind, scale in (
            (100, "preshot", 1.0),
            (110, "shot", 0.5),
            (120, "shot", 0.7),
            (130, "preshot", None),
            (140, "shot", 0.1),
        )
    }
    processor = Mock()
    processor.trains = {tid: result.kind for tid, result in results.items()}
    processor.analyze_train.side_effect = results.__getitem__
    build = Mock(return_value=processor)
    monkeypatch.setattr(xrd, "_processor", build)
    monkeypatch.setattr(xrd, "shot_trains", lambda run: list(processor.trains.items()))
    run = SimpleNamespace(instrument_sources={"HED_EXP_VAREX/CAM/1:daqOutput"})
    computed = context.execute(run, 12, 6659, {})
    assert not computed.errors
    build.assert_called_once()
    assert processor.analyze_train.call_args_list == [call(tid) for tid in results]
    fragment = computed.save(tmp_path, 6659, 12)

    with h5py.File(fragment) as stored:
        summary = stored[".reduced/detector.lineout"]
        assert summary.attrs["summary_type"] == "trendline"
        np.testing.assert_array_equal(summary[0], results[110].lineout.radial)
        np.testing.assert_array_equal(summary[1], results[110].lineout.intensity)

    complete = [100, 110, 120, 140]
    for variable, product, tids in (
        ("panel1", lambda r: r.panels["VAREX1"].image, list(results)),
        ("panel2", lambda r: r.panels["VAREX2"].image, complete),
        ("projection", lambda r: r.projected, complete),
    ):
        with xr.open_dataarray(
            fragment, engine="h5netcdf", group=f"detector.{variable}"
        ) as stored:
            assert stored.dims == ("trainId", "y", "x")
            assert stored.trainId.values.tolist() == tids
            assert stored.kind.values.tolist() == [results[tid].kind for tid in tids]
            assert stored["sample"].values.tolist() == [
                results[tid].sample for tid in tids
            ]
            for tid in tids:
                np.testing.assert_array_equal(
                    stored.sel(trainId=tid), product(results[tid])
                )

    for variable, dims, fields in (
        ("lineout", ("trainId", "q"), ("intensity", "sigma", "count")),
        ("cake", ("trainId", "azimuth", "q"), ("intensity", "count")),
    ):
        with xr.open_dataset(
            fragment, engine="h5netcdf", group=f"detector.{variable}"
        ) as stored:
            assert stored.trainId.values.tolist() == complete
            assert stored.intensity.attrs["units"] == "counts"
            np.testing.assert_array_equal(stored.q, results[110].lineout.radial)
            if variable == "cake":
                np.testing.assert_array_equal(
                    stored.azimuth, results[110].cake.azimuthal
                )
            for tid in complete:
                for field in fields:
                    assert stored[field].dims == dims
                    np.testing.assert_array_equal(
                        stored[field].sel(trainId=tid),
                        getattr(getattr(results[tid], variable), field),
                    )

    with xr.open_dataarray(
        fragment, engine="h5netcdf", group="detector.shock_fraction"
    ) as fitted:
        assert fitted.trainId.values.tolist() == [110, 120]
        assert fitted.preshot_train_id.values.tolist() == [100, 100]
        np.testing.assert_allclose(fitted.values, [0.5, 0.7], atol=2e-4)
    with h5py.File(fragment) as stored:
        selection = json.loads(stored["detector.selection/data"].asstr()[()])
    assert [entry["train_id"] for entry in selection] == list(results)
    partial = selection[3]
    assert partial["kind"] == "preshot" and partial["sample"] == "foil-130"
    assert partial["panels"]["VAREX2"]["status"] == "missing_frame"
    assert partial["panels"]["VAREX1"]["dark_train_ids"] == [1, 2]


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
