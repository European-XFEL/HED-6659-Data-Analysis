"""Process a VISAR run and save the DiPOLE CH1 waveforms at 515 and 1030 nm.

From the repository root in an environment with the analysis dependencies and
access to the proposal data, run:

    PYTHONPATH=src python scripts/process_visar_dipole.py

The default run writes under output/visar-dipole-example/p011658/r0390/VISAR_2w.
Open shots.json to find the recorded camera frame and the profile files for
each physical trigger. The offset is the recorded train ID minus the trigger ID.
Matched profiles use native samples around detected pulses. Captures without a
reliably detected pulse are saved in full. Set --profile-515-window-ns START STOP
or --profile-1030-window-ns START STOP to use an inclusive window in ns on
the scope's native time axis. Pass --full-profiles to always save full captures.
The profile files and shots.json record the zero-based
source_sample_start, the retained sample_count and the source_sample_count
of the full capture.
visar.h5 contains the corrected frames and axes in the camera group, with
calibration and aligned DiPOLE measurements in its calibration and dipole
subgroups. The first available camera shot is saved as shot.png.

In Python, change to the output directory and read the products with xarray:

    import json
    from pathlib import Path
    import xarray as xr

    shot = json.loads(Path("shots.json").read_text())[0]  # 11658, run 390
    frame_id = shot["camera_recorded_id"]
    with xr.open_dataset("visar.h5", group="VISAR_2w", engine="h5netcdf") as camera:
        image = camera.image.sel(trainId=frame_id).load()
    with xr.open_dataset("visar.h5", group="VISAR_2w/dipole",
                         engine="h5netcdf", decode_timedelta=False) as dipole:
        print(dipole[["Energy", "Delay"]].sel(trainId=frame_id).load())
    profile = shot["profiles"]["515"]
    if profile["status"] == "matched":
        with xr.open_dataarray(profile["file"], engine="h5netcdf",
                               decode_timedelta=False) as waveform:
            print(waveform.time.attrs["units"], waveform.attrs["recorded_id"])
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib
from extra_data import open_run

from dipole_analysis.visar import VISAR, VISAR_DEVICES, write_visar_h5
from dipole_analysis.visar.profile_window import (
    select_profile_waveform,
    validate_profile_time_window,
)

PROPOSAL = 11658
CALIBRATION = (
    Path("/gpfs/exfel/exp/HED/202601/p011658")
    / "usr/Shared/metro/visar_calibration_values_new.toml"
)
WAVELENGTHS_NM = (515, 1030)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--proposal", type=int, default=PROPOSAL, help="default: 11658")
    parser.add_argument("--run", type=int, default=390, help="default: 390")
    parser.add_argument(
        "--camera", choices=VISAR_DEVICES, default="VISAR_2w", help="default: VISAR_2w"
    )
    parser.add_argument("--calibration", type=Path, help="proposal calibration TOML")
    parser.add_argument(
        "--full-profiles",
        action="store_true",
        help="save full scope captures for the CH1 waveforms",
    )
    for wavelength in WAVELENGTHS_NM:
        parser.add_argument(
            f"--profile-{wavelength}-window-ns",
            type=float,
            nargs=2,
            metavar=("START", "STOP"),
            help=f"native time bounds in ns for the {wavelength} nm waveform",
        )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/visar-dipole-example"),
        help="root directory for the run products",
    )
    args = parser.parse_args()
    if args.proposal != PROPOSAL and args.calibration is None:
        parser.error("--calibration is required for proposals other than 11658")
    windows_ns = {515: args.profile_515_window_ns, 1030: args.profile_1030_window_ns}
    for wavelength, window_ns in windows_ns.items():
        if window_ns is None:
            continue
        if args.full_profiles:
            parser.error(
                "--full-profiles cannot be combined with a fixed profile window"
            )
        try:
            validate_profile_time_window(window_ns)
        except ValueError as error:
            parser.error(f"--profile-{wavelength}-window-ns: {error}")

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    run = open_run(args.proposal, args.run, data="raw")
    camera = VISAR(run, args.camera, config_file=args.calibration or CALIBRATION)
    result = camera.analyze()

    # Both CH1 reads return a result for every physical trigger.
    profiles = {}
    for wavelength in WAVELENGTHS_NM:
        profiles[wavelength] = {}
        for profile in camera.dipole.profiles(wavelength, channel=1):
            if profile.waveform is not None:
                try:
                    waveform = select_profile_waveform(
                        profile.waveform,
                        crop=not args.full_profiles,
                        window_ns=windows_ns[wavelength],
                    )
                except ValueError as error:
                    parser.error(
                        f"{wavelength} nm profile for trigger "
                        f"{profile.match.trigger_id}: {error}"
                    )
                profile = replace(profile, waveform=waveform)
            profiles[wavelength][profile.match.trigger_id] = profile

    run_directory = args.output / f"p{args.proposal:06d}" / f"r{args.run:04d}"
    destination = run_directory / args.camera
    destination.mkdir(parents=True, exist_ok=True)
    write_visar_h5(result, destination / "visar.h5")

    shots = []
    for trigger_id in profiles[515]:
        frame_id = camera.shot_frames.get(trigger_id)
        shot = {
            "trigger_id": trigger_id,
            "camera_recorded_id": frame_id,
            "camera_offset": None if frame_id is None else frame_id - trigger_id,
            "profiles": {},
        }
        for wavelength in WAVELENGTHS_NM:
            profile = profiles[wavelength][trigger_id]
            match = profile.match
            provenance = {
                "trigger_id": trigger_id,
                "recorded_id": match.recorded_id,
                "offset": match.offset,
                "association_method": profile.association_method,
            }
            filename = None
            waveform = profile.waveform
            if waveform is not None:
                provenance.update(
                    source_sample_start=waveform.attrs["source_sample_start"],
                    source_sample_count=waveform.attrs["source_sample_count"],
                    sample_count=waveform.size,
                )
                filename = f"ch1_{wavelength}nm_{trigger_id}.nc"
                waveform.assign_attrs(provenance).to_netcdf(
                    destination / filename, engine="h5netcdf"
                )
            shot["profiles"][wavelength] = {
                **provenance,
                "status": match.status,
                "candidate_ids": match.candidate_ids,
                "file": filename,
            }
        shots.append(shot)

    first_frame = next(iter(camera.shot_frames.values()), None)
    if first_frame is not None:
        fig, ax = plt.subplots(figsize=(9, 5))
        try:
            camera.plot(first_frame, ax=ax, fig=fig, file_path=destination / "shot.png")
        finally:
            plt.close(fig)

    report_path = destination / "shots.json"
    report_path.write_text(json.dumps(shots, indent=2) + "\n", encoding="utf-8")
    print(f"Saved VISAR and DiPOLE products in {destination}")


if __name__ == "__main__":
    main()
