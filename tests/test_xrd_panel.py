import h5py
import numpy as np
import pytest
from extra_data import DataCollection
from xarray import DataArray

from dipole_analysis.xrd import panel


@pytest.fixture
def panel_run(monkeypatch, tmp_path):
    source = "HED_EXP_VAREX/CAM/1:daqOutput"
    train_ids = np.arange(100, 109, dtype=np.uint64)
    counts = np.array([0, 1, 1, 2, 1, 1, 1, 1, 1], dtype=np.uint64)
    pixels = (
        np.arange(6).reshape(2, 3)
        + np.repeat(train_ids, counts.astype(int))[:, None, None]
    )
    path = tmp_path / "panel.h5"
    with h5py.File(path, "w") as file:
        file["METADATA/dataFormatVersion"] = [b"1.2"]
        file["METADATA/dataSources/dataSourceId"] = [f"INSTRUMENT/{source}".encode()]
        file["INDEX/trainId"] = train_ids
        file["INDEX/flag"] = np.ones_like(train_ids)
        file[f"INDEX/{source}/data/first"] = counts.cumsum() - counts
        file[f"INDEX/{source}/data/count"] = counts
        file[f"INSTRUMENT/{source}/data/image/pixels"] = pixels.astype(np.uint16)

    monkeypatch.setattr(panel, "ppu_trigger", lambda run: [101])
    monkeypatch.setattr(panel, "dipole_ppu_open", lambda run: DataArray([106]))
    monkeypatch.setattr(panel, "fel_trigger", lambda run: [102, 107])
    monkeypatch.setattr(panel, "dipole_trigger", lambda run: [107])
    with DataCollection.from_paths([str(path)], is_single_run=True) as run:
        yield run


def test_dark_uses_only_recorded_unexposed_frames(panel_run):
    reader = panel.VAREX(panel_run, "VAREX1", n_dark_frames=2)
    assert panel.shot_trains(panel_run) == [(102, "preshot"), (107, "shot")]
    assert reader.dark_train_ids == (104, 105)
    assert reader.status(107) == "available"
    np.testing.assert_array_equal(reader.frame(107), np.full((2, 3), 2.5))
    for tid, status in [(100, "missing_frame"), (103, "ambiguous_frame")]:
        assert reader.status(tid) == status
        assert reader.frame(tid) is None


def test_panel_unavailable_without_a_source_or_measured_dark(panel_run, monkeypatch):
    monkeypatch.setattr(panel, "ppu_trigger", lambda run: run.train_ids)
    for name, status in [("VAREX1", "missing_dark"), ("VAREX2", "missing_source")]:
        reader = panel.VAREX(panel_run, name)
        assert reader.status(107) == status
        assert reader.dark_train_ids == ()
        assert reader.frame(107) is None
