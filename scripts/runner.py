#!/usr/bin/env python3
"""Process one run into OUTPUT/rNNNN/{VISAR,VAREX}."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import toml

from dipole_analysis.visar import save_visar_run
from dipole_analysis.xrd import save_xrd_run

DEFAULT_CONFIG = Path(
    "/gpfs/exfel/exp/HED/202405/p006659/usr/Shared/online-processing/config_6659.toml"
)


def process(proposal, run, output, config=DEFAULT_CONFIG):
    output = Path(output) / f"r{run:04}"
    (output / "VISAR").mkdir(parents=True, exist_ok=True)
    (output / "VAREX").mkdir(exist_ok=True)
    varex_config = toml.load(config)["VAREX"]

    with ProcessPoolExecutor(max_workers=2) as executor:
        visar = executor.submit(save_visar_run, proposal, run, config, output / "VISAR")
        varex = executor.submit(
            save_xrd_run,
            proposal,
            run,
            output=output / "VAREX",
            poni=varex_config["poni"],
            source=varex_config["calibration"],
            target=varex_config["projection"],
        )
        visar_result = visar.result()
        varex.result()
        _, failed = visar_result
        if failed:
            raise RuntimeError(f"VISAR processing failed for {', '.join(failed)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposal", type=int)
    parser.add_argument("run", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    process(args.proposal, args.run, args.output, args.config)
