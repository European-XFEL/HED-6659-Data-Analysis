#!/usr/bin/env python3
"""Reprocess selected VISAR and VAREX runs locally or on a Slurm cluster."""

import argparse
import math
import os
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

RUNNER = Path(__file__).resolve().with_name("runner.py")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def selections(arguments):
    for arg in arguments:
        if arg.startswith("@"):
            with Path(arg[1:]).open() as source:
                yield from (line.strip() for line in source if line.strip())
        else:
            yield arg


def select_runs(arguments):
    runs = {}
    for selection in selections(arguments):
        for item in selection.split(","):
            match = re.fullmatch(r"(\d+)(?:-(\d+))?", item.strip())
            if not match:
                raise ValueError(f"invalid run selection {item!r}")
            first = int(match[1])
            last = int(match[2] or first)
            if first < 1 or last < first:
                raise ValueError(f"expected a positive, ascending range, got {item!r}")
            runs.update(dict.fromkeys(range(first, last + 1)))
    if not runs:
        raise ValueError("no runs selected")
    return list(runs)


def run_local(args, runs, logs):
    def command(run):
        cmd = [
            sys.executable,
            str(RUNNER),
            str(args.proposal),
            str(run),
            str(args.output),
        ]
        if args.config:
            cmd.extend(["--config", str(args.config)])
        return cmd

    if args.dry_run:
        for run in runs:
            print(shlex.join(command(run)))
        return 0

    # Each runner already starts separate VISAR and VAREX processes.
    env = os.environ.copy()
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        env.setdefault(key, "1")

    def process(run):
        path = logs / f"r{run:04}.log"
        print(f"Starting run {run} (log {path})", flush=True)
        cmd = command(run)
        try:
            with path.open("a") as log:
                print(datetime.now().isoformat(), shlex.join(cmd), file=log, flush=True)
                subprocess.run(
                    cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env=env
                )
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"Run {run} failed ({exc})", file=sys.stderr)
            return run
        print(f"Finished run {run}", flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        failed = [run for run in pool.map(process, runs) if run is not None]
    if failed:
        print("Failed runs:", *failed, file=sys.stderr)
        return 1
    return 0


def submit(args, runs, logs):
    # Dense indices also work for sparse or high run numbers. Keep the array
    # within 1000 tasks and let each task handle a slice of larger selections.
    size = math.ceil(len(runs) / 1000)
    tasks = math.ceil(len(runs) / size)
    sbatch = [
        "sbatch",
        f"--clusters={args.cluster}",
        f"--array=0-{tasks - 1}%{args.jobs}",
        "--cpus-per-task=2",
        f"--job-name=reprocess-p{args.proposal}",
        f"--output={logs}/slurm-%A_%a.log",
    ]
    if args.partition:
        sbatch.append(f"--partition={args.partition}")

    # Reuse the local path on each node for per-run logs and failure reporting.
    worker = [
        sys.executable,
        str(Path(__file__).resolve()),
        str(args.proposal),
        str(args.output),
        "--jobs=1",
    ]
    if args.config:
        worker.extend(["--config", str(args.config)])
    script = f"""#!/bin/bash
set -eu
runs=({" ".join(map(str, runs))})
start=$((SLURM_ARRAY_TASK_ID * {size}))
exec {shlex.join(worker)} "${{runs[@]:start:{size}}}"
"""
    if args.dry_run:
        print(shlex.join(sbatch))
        print(script, end="")
        return 0
    return subprocess.run(sbatch, input=script, text=True, check=False).returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposal", type=positive)
    parser.add_argument("output", type=Path, help="directory containing rNNNN folders")
    parser.add_argument("runs", nargs="+", help="e.g. 12 17-20 27,29 or @runs.txt")
    parser.add_argument("--config", type=Path, help="runner TOML (default for p6659)")
    parser.add_argument(
        "-j",
        "--jobs",
        type=positive,
        default=2,
        help="maximum concurrent runs (default 2)",
    )
    parser.add_argument(
        "--cluster", help="submit to this Slurm cluster instead of running locally"
    )
    parser.add_argument("--partition", help="Slurm partition on the chosen cluster")
    parser.add_argument(
        "--dry-run", action="store_true", help="preview without writing or submitting"
    )
    args = parser.parse_args(argv)
    if args.partition and not args.cluster:
        parser.error("--partition requires --cluster")
    if args.config:
        args.config = args.config.resolve()
        if not args.config.is_file():
            parser.error(f"configuration file not found: {args.config}")
    elif args.proposal != 6659:
        parser.error("--config is required outside proposal 6659")
    try:
        runs = select_runs(args.runs)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    args.output = args.output.resolve()
    logs = args.output / "logs"

    try:
        if not args.dry_run:
            logs.mkdir(parents=True, exist_ok=True)
        if args.cluster:
            return submit(args, runs, logs)
        return run_local(args, runs, logs)
    except OSError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
