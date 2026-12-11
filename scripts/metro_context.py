#!/usr/bin/env python3
"""Live HED streak-camera, DiPOLE, VISAR breakout and VAREX XRD views.

Set HED_METRO_PROPOSAL=6659 for the KEPLER2 and two-detector VAREX setup.
The file runner automatically selects the recorded camera channel. Replay
one run at a time.

    extra-metropc-run scripts/metro_context.py --proposal 11658 390 --raw-only

Set HED_METRO_REPLAY_RUN to record the run number in shot metadata.
Proposal 6659 requires it because the arm-3 recording offset depends on the run.
Live processing uses the DAQ run number to keep references inside each run.
If the workers lack OpenCV, shot frames use pixel coordinates and the camera
info view reports that calibration was skipped. For calibrated processing,
run the workers with the analysis environment using --popenrunner PYTHON.
Set camera_windows to a mapping of camera names to sequences of OffsetWindow
objects to select a different camera setup or recorded train ID offsets.
Set sample_source to override the proposal's Karabo sample-name property.

VISAR/shotSummary reports every finalized trigger and its camera associations.
The Metro event that publishes a shot can follow the physical trigger by
several trains. Read triggerTrainId and trainIdOffset for shot provenance.
VISAR/breakout and VISAR/shockTimes update when a shock is confirmed. Use
shotSummary to check a trigger with missing or ambiguous evidence.
Open info/VISAR in Metro's display.value with scaling disabled for the
full-width shot summary. Set info/VISAR/font_size_pt to change the 24 pt
default on the next shot. On proposal 11658, the DiPOLE profile traces retain
their native time axes and update only for matched shots. The CH1 shot traces
are recorded at trigger +10 (515 nm) and trigger +1 (1030 nm).
The 515 nm view shows the complete capture for comparison with the scope.
Use each scope's matchStatus to check its trigger and recorded train IDs.

On proposal 6659, VAREX/preshot and VAREX/shot show dark-corrected native
detector images, the virtual-detector projection, the q/azimuth cake and
the q lineout (intensity, count and sigma). VAREX/shockFraction fits the shot
against the preceding preshot. VAREX/scaledPreshot and VAREX/difference give
the fitted contribution and signed residual. VAREX/shotVsScaledPreshot
overlays the shot and fitted preshot lineouts. Live integration runs in the
background. Use each role's runNumber and trainId to identify its exposure
when the result arrives. The matching shot's info/VISAR panel shows the
VAREX detector status and preshot scale. Each detector uses up to 30 earlier
dark frames in the current run. An early exposure can therefore differ from an offline
analysis that includes later dark frames. File replay keeps queued reducer
outputs when an integration takes longer than Metro's live transfer deadline.

For r1111, the first 200 trains contain both VAREX exposures and all the
streak-camera controls. Metro 1.5.1's file reader requires those controls
on each selected train. Use analysis workers with the XRD dependencies and
allow time for the first HEXRD projection to initialize.

    HED_METRO_PROPOSAL=6659 HED_METRO_REPLAY_RUN=1111 \
        OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        extra-metropc-run scripts/metro_context.py --proposal 6659 1111 \
        --raw-only --by-index :200 --loop --rate 1 --pool 2 --readahead 1 --procahead 1 \
        --popenrunner "$PWD/.venv/bin/python"

The Metro 1.5.1 file reader needs a following train to dispatch an exposure.
"""

# Metro injects its context decorator into this script.
# ruff: noqa: F821

import sys
from os import environ
from pathlib import Path

# The frontend can load the view definitions directly from this checkout.
source_dir = str(Path(ctx.path).expanduser().resolve().parent.parent / "src")
sys.path.insert(0, source_dir)
try:
    from hed_6659.metro.profiles import ProfileScope
    from hed_6659.metro.visar import (
        DIPOLE_DELAY,
        DIPOLE_ENERGY,
        DIPOLE_TRIGGER,
        FEL_TRIGGER,
        streak_views,
    )
finally:
    sys.path.remove(source_dir)

proposal = 11658
replay_run = None
if "HED_METRO_PROPOSAL" in environ:
    proposal = int(environ["HED_METRO_PROPOSAL"])
if "HED_METRO_REPLAY_RUN" in environ:
    replay_run = int(environ["HED_METRO_REPLAY_RUN"])
camera_windows = None
sample_source = None
replay = "replay" in ctx.features or replay_run is not None
camera_channel = "daqOutput" if replay else "output"
calibration = {
    6659: "/gpfs/exfel/exp/HED/202405/p006659/usr/Shared/online-processing/config_6659.toml",
    11658: "/gpfs/exfel/exp/HED/202601/p011658/usr/Shared/metro/visar_calibration_values_new.toml",
}

if replay and proposal == 6659 and (replay_run is None or replay_run <= 0):
    raise ValueError("Set HED_METRO_REPLAY_RUN to the recorded run number for 6659")

profiles = (ProfileScope(515, crop=False), ProfileScope(1030)) if proposal == 11658 else ()
streak_views(
    proposal,
    calibration[proposal],
    channel=camera_channel,
    replay_run=replay_run,
    replay=replay,
    camera_windows=camera_windows,
    sample_source=sample_source,
    profiles=profiles,
)
if proposal == 6659:
    from hed_6659.metro.xrd import VAREX

    VAREX(calibration[proposal], replay_run=replay_run)


@View.Scalar(name="triggerFEL")
def ppu_trigger(sequence_start: FEL_TRIGGER, tid: "internal#train_id"):
    if sequence_start == tid:
        return int(tid)


@View.Scalar(name="triggerDipole")
def dpu_trigger(sequence_start: DIPOLE_TRIGGER, tid: "internal#train_id"):
    if sequence_start == tid:
        return int(tid)


@View.Scalar(name="dipoleEnergy")
def dipole_energy(energy: DIPOLE_ENERGY):
    return float(energy)


@View.Scalar(name="dipoleDelay")
def dipole_delay(delay: DIPOLE_DELAY):
    return float(delay)
