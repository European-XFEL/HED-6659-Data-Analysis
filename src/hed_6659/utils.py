from enum import Enum
from functools import cache
from PIL import Image

import numpy as np
from extra_data import DataCollection, by_id
from extra_data.exceptions import PropertyNameError, SourceNameError


@cache
def ppu_trigger(run: DataCollection, offset: int=0) -> DataCollection:
    """Select train IDs based on PPU information from a DataCollection."""
    ppu = run["HED_XTD6_PPU/MDL/PPU_TRIGGER"]
    seq_start = ppu["trainTrigger.sequenceStart"].ndarray()
    # The trains picked are the unique values of trainTrigger.sequenceStart
    # minus the first (previous trigger before this run).
    start_train_ids = np.unique(seq_start)[1:] + offset

    # Number of trains picked per sequence
    n_trains = int(ppu["trainTrigger.numberOfTrains"].as_single_value())

    trains = []
    for train_id in start_train_ids:
        trains.extend(list(range(train_id, train_id + n_trains)))
    # return run.select_trains(by_id[trains])
    return trains


def dipole_trigger(run: DataCollection, offset: int=0) -> np.ndarray:
    """Select train IDs based on Dipole trigger information from a DataCollection."""
    if "HED_PLAYGROUND/MDL/MASTER_TIMER_DIPOLE" not in run.control_sources:
        return np.array([])

    seq_start = run["HED_PLAYGROUND/MDL/MASTER_TIMER_DIPOLE", "sequenceStart"].ndarray()
    start_train_ids = np.unique(seq_start) + offset

    tids = [tid for tid in start_train_ids if tid in run.train_ids]
    return np.array(tids)


@cache
def fel_trigger(run: DataCollection, offset: int=0) -> DataCollection:
    """Select train IDs based on Dipole trigger information from a DataCollection."""
    seq_start = run["HED_PLAYGROUND/MDL/MASTER_TIMER_PPU", "sequenceStart"].ndarray()
    start_train_ids = np.unique(seq_start) + offset

    tids = [tid for tid in start_train_ids if tid in run.train_ids]
    return np.array(tids)


class DipolePPU(Enum):
    OPEN = np.uint32(34)
    CLOSED = np.uint32(4130)


@cache
def dipole_ppu_open(run: DataCollection):
    """Get trainIds in run with dipole PPU open"""
    try:
        return (
            run["HED_HPLAS_HET/SWITCH/DIPOLE_PPU_OPEN", "hardwareStatusBitField"]
            .xarray()
            .where(lambda x: x == DipolePPU.OPEN.value, drop=True)
            .trainId
        )
    except (SourceNameError, PropertyNameError):
        return (
            run["HED_HPLAS_HET/SHUTTER/DIPOLE_PPU", "isOpened"]
            .xarray()
            .where(lambda x: x == 1, drop=True)
            .trainId
        )


def _sample_records(run, source, key, train_id):
    try:
        samples = run[source, key]
    except (SourceNameError, PropertyNameError):
        return None

    if train_id is None:
        return dict(zip(samples.train_id_coordinates(), samples.ndarray(), strict=True))
    if train_id not in samples.train_ids:
        return {}

    recorded = samples[by_id[[train_id]]].ndarray()
    return {train_id: recorded[0]} if recorded.size else {}


def _known_sample(name):
    return name is not None and name.strip().upper() not in {"", "UNKNOWN", "-"}


@cache
def sample_name(run, train_id=None):
    """Return the position-list name for a train, or sorted unique names for a run.

    On proposal 6659 the sample mover fills missing or unknown names on the
    same train. Pass the physical trigger train ID when labelling a laser shot.
    """
    names = _sample_records(
        run, "HED_PLAYGROUND/MDL/SamplePositionList_2", "actualSampleName", train_id
    )
    if train_id is not None and names and _known_sample(names[train_id]):
        return names[train_id]

    if run.is_single_run and run.run_metadata().get("proposalNumber") == 6659:
        mover_names = _sample_records(
            run, "COMP_HED_IA2_DLC/MDL/DlcSampleMover", "sampleName", train_id
        )
        if mover_names is not None:
            if names is None:
                names = {}
            for tid, name in mover_names.items():
                if _known_sample(name) and not _known_sample(names.get(tid)):
                    names[tid] = name

    if names is None:
        return "-"
    if train_id is None:
        return sorted(set(names.values()))
    return names.get(train_id, "-")


def save_tiff(array, output):
    Image.fromarray(np.nan_to_num(array)).save(output)
