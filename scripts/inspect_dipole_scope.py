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

from dipole_analysis.utils import dipole_trigger
from dipole_analysis.visar.scope import OUTPUT, decode_scope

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


def inspect_run(run):
    """Report exact trigger-tag matches and optical peak comparisons for a raw run."""
    number = int(run.run_metadata()["runNumber"])
    rows = [
        {"run": number, "trigger_id": int(trigger), "status": "missing"}
        for trigger in dipole_trigger(run)
    ]
    if not rows or OUTPUT not in run.instrument_sources:
        return rows

    channels = ("ch1", "ch2")
    scope = decode_scope(run, additional_channels=("ch2",), validate_markers=True)
    rows_by_tag = {row["trigger_id"]: row for row in rows}
    matches = rows_by_tag.keys() & set(scope.tags)
    if not matches:
        return rows

    for channel in channels:
        peaks = {}
        for tag in scope.tags:
            waveform, storage, start = scope.read(tag, channel=channel)
            if not np.isfinite(waveform).all():
                raise ValueError(
                    f"{channel} contains nonfinite samples in a CH4-identified acquisition"
                )
            peaks[tag] = float(waveform.max())
            if channel == "ch1" and tag in matches:
                rows_by_tag[tag].update(
                    status="matched",
                    acquisition_tag=int(tag),
                    storage_tag=storage,
                    sample_start=start,
                    sample_count=scope.points,
                )
        ranked = sorted(peaks, key=peaks.__getitem__, reverse=True)[:2]
        for tag in matches:
            row = rows_by_tag[tag]
            row[f"{channel}_peak_v"] = peaks[tag]
            other = next((candidate for candidate in ranked if candidate != tag), None)
            if other is not None:
                row[f"{channel}_strongest_other_tag"] = int(other)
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
