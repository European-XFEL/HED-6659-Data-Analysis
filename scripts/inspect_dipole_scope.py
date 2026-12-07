"""Inspect scope packing in raw DiPOLE runs using CH4 trigger edges.

Some raw storage rows hold several acquisitions. CH4 timing markers identify
populated blocks and verify that the blocks cover the indexed rows in order.
Block order supplies the mapping to acquisition tags. The markers do not carry
independent shot IDs. A match requires an exact DiPOLE trigger tag in the index.

Run `python scripts/inspect_dipole_scope.py /path/to/raw/r0028` to print CSV.
In proposal 6659 run 28, trigger 2178756140 maps to samples [20000, 30000)
of storage row 2178756120. The CH1 and CH2 columns report positive peaks in
volts as a cross-check on this assignment.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from extra_data import DataCollection
from extra_data.exceptions import PropertyNameError, SourceNameError

from hed_6659.utils import dipole_trigger

SCOPE = "HED_PLAYGROUND/SCOPE/TEXTRONIX_TEST"
OUTPUT = f"{SCOPE}:output"
FIELDS = (
    "run",
    "trigger_id",
    "status",
    "acquisition_tag",
    "storage_tag",
    "sample_start",
    "sample_count",
    "ch1_peak_v",
    "ch1_strongest_other_tag",
    "ch1_strongest_other_peak_v",
    "ch2_peak_v",
    "ch2_strongest_other_tag",
    "ch2_strongest_other_peak_v",
)


def scope_layout(ch4, points, trigger_level):
    """Return the (storage row, sample start) for each indexed acquisition."""
    ch4 = np.asarray(ch4)
    if ch4.ndim != 2 or points < 2 or ch4.shape[1] < points or ch4.shape[1] % points:
        raise ValueError(
            "CH4 storage width must be a multiple of the acquisition length"
        )
    if not np.isfinite(trigger_level):
        raise ValueError("CH4 trigger level must be finite")

    n_rows, width = ch4.shape
    blocks = ch4.reshape(n_rows, width // points, points)
    high = blocks >= trigger_level
    edges = np.count_nonzero(
        (blocks[..., :-1] < trigger_level) & high[..., 1:], axis=-1
    )
    populated = edges == 1
    lengths = populated.sum(axis=1)
    prefix = np.arange(width // points) < lengths[:, None]
    if (
        high[..., 0].any()
        or (edges > 1).any()
        or not np.array_equal(populated, high.any(axis=-1))
        or not np.array_equal(populated, prefix)
    ):
        raise ValueError(
            "CH4 populated blocks must form a prefix with one rising edge each"
        )

    layout = []
    for row in np.flatnonzero(lengths):
        count = lengths[row]
        if row != len(layout) or row + count > n_rows:
            raise ValueError(
                "CH4 groups leave a gap or overlap in indexed acquisitions"
            )
        layout.extend((int(row), block * points) for block in range(count))
    if len(layout) != n_rows:
        raise ValueError("CH4 groups do not cover every indexed acquisition")
    return layout


def _channel(run, name):
    key = run[OUTPUT, f"{name}.corrected"]
    tags = key.train_id_coordinates()
    if len(key.files) != 1 or np.any(tags[1:] <= tags[:-1]):
        raise ValueError(
            f"{name} requires one raw file with unique ordered acquisition tags"
        )
    file = key.files[0]
    # EXtra-data compacts indexed rows. Verify continuity before using their
    # array positions to reason about how consecutive acquisitions were stored.
    first, count = file.get_index(OUTPUT, name)
    present = count != 0
    if (
        not np.array_equal(file.train_ids[present], tags)
        or not np.all(count[present] == 1)
        or not np.array_equal(first[present], np.arange(len(tags)))
    ):
        raise ValueError(
            f"{name} index does not describe consecutive single-acquisition rows"
        )

    metadata = {}
    for field in ("trainId", "nr_points", "nr_frames"):
        data = run[OUTPUT, f"{name}.{field}"]
        if not np.array_equal(data.train_id_coordinates(), tags):
            raise ValueError(f"{name}.{field} has different acquisition tags")
        metadata[field] = data.ndarray()
    if not np.array_equal(metadata["trainId"], tags):
        raise ValueError(f"{name} payload train IDs differ from the raw index")
    if not np.all(metadata["nr_frames"] == 1):
        raise ValueError(f"{name} has a capture with more or fewer than one frame")
    return key, tags, metadata["nr_points"]


def _channel_peaks(key, tags, layout, points):
    peaks = []
    for storage, start in layout:
        if start == 0:
            _, waveform = key.train_from_id(int(tags[storage]))
        samples = waveform[start : start + points]
        if not np.isfinite(samples).all():
            raise ValueError(
                f"{key.key} contains nonfinite samples in a CH4-identified acquisition"
            )
        peaks.append(float(samples.max()))
    return peaks


def inspect_run(run):
    """Report exact trigger-tag matches and optical peak comparisons for a raw run."""
    number = int(run.run_metadata()["runNumber"])
    rows = [
        {"run": number, "trigger_id": int(trigger), "status": "missing"}
        for trigger in dipole_trigger(run)
    ]
    if not rows or OUTPUT not in run.instrument_sources:
        return rows

    ch4, tags, points = _channel(run, "ch4")
    optical = {}
    for channel in ("ch1", "ch2"):
        key, channel_tags, channel_points = _channel(run, channel)
        if (
            key.shape != ch4.shape
            or not np.array_equal(tags, channel_tags)
            or not np.array_equal(points, channel_points)
        ):
            raise ValueError(
                f"{channel} and CH4 have different acquisition indexes or shapes"
            )
        optical[channel] = key
    if not len(tags):
        return rows
    if (
        points.shape != tags.shape
        or points.dtype.kind not in "ui"
        or np.unique(points).size != 1
    ):
        raise ValueError("Scope channels require a stable integer acquisition length")
    points = int(points[0])

    sources = np.unique(run[SCOPE, "triggerSource"].ndarray().astype(str))
    levels = np.unique(run[SCOPE, "triggerLevel"].ndarray())
    if sources.tolist() != ["CH4"] or levels.size != 1:
        raise ValueError(
            "Scope requires CH4 as the trigger source and one trigger level"
        )
    layout = scope_layout(ch4.ndarray(), points, levels[0])
    rows_by_tag = {row["trigger_id"]: row for row in rows}
    if not rows_by_tag.keys() & set(tags):
        return rows

    for acquisition, tag in enumerate(tags):
        if tag not in rows_by_tag:
            continue
        row = rows_by_tag[tag]
        storage, start = layout[acquisition]
        row.update(
            status="matched",
            acquisition_tag=int(tag),
            storage_tag=int(tags[storage]),
            sample_start=start,
            sample_count=points,
        )
    for channel, key in optical.items():
        peaks = _channel_peaks(key, tags, layout, points)
        ranked = sorted(range(len(peaks)), key=peaks.__getitem__, reverse=True)[:2]
        for acquisition, tag in enumerate(tags):
            if tag not in rows_by_tag:
                continue
            row = rows_by_tag[tag]
            row[f"{channel}_peak_v"] = peaks[acquisition]
            other = next((index for index in ranked if index != acquisition), None)
            if other is not None:
                row[f"{channel}_strongest_other_tag"] = int(tags[other])
                row[f"{channel}_strongest_other_peak_v"] = peaks[other]
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+", help="Raw run directories")
    args = parser.parse_args(argv)
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS)
    writer.writeheader()
    failed = False
    for directory in args.directories:
        try:
            files = sorted(directory.glob("RAW-*.h5"))
            if not files:
                raise ValueError("No raw HDF5 files found")
            with DataCollection.from_paths(
                files, is_single_run=True, parallelize=False
            ) as run:
                writer.writerows(inspect_run(run))
        except (OSError, ValueError, SourceNameError, PropertyNameError) as error:
            print(f"{directory}: {error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
