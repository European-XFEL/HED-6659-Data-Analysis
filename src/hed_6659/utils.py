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


@cache
def sample_name(run, train_id=None):
    """Return the recorded name for a train, or sorted unique names for a run.

    Proposal 6659 uses the sample mover. Other proposals use the position list.
    Pass the physical trigger train ID when labelling a laser shot.
    """
    if run.is_single_run and run.run_metadata().get("proposalNumber") == 6659:
        source, key = "COMP_HED_IA2_DLC/MDL/DlcSampleMover", "sampleName"
    else:
        source, key = "HED_PLAYGROUND/MDL/SamplePositionList_2", "actualSampleName"

    try:
        samples = run[source, key]
    except (SourceNameError, PropertyNameError):
        return "-"

    if train_id is None:
        return sorted(set(samples.ndarray()))
    if train_id not in samples.train_ids:
        return "-"

    recorded = samples[by_id[[train_id]]].ndarray()
    return recorded[0] if recorded.size else "-"


def save_tiff(array, output):
    Image.fromarray(np.nan_to_num(array)).save(output)
