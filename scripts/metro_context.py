#!/usr/bin/env python3
"""Live HED streak-camera, DiPOLE, VISAR breakout and VAREX XRD views.

Set proposal to 6659 for the KEPLER2 and two-detector VAREX setup. To replay
a single run, set camera_channel = 'daqOutput' and replay_run to its number.
For example, replay_run = 390 with proposal = 11658 can be run with
`extra-metropc-run scripts/metro_context.py --proposal 11658 390`.
Live processing uses the DAQ run number to keep references inside each run.
Set camera_windows to a mapping of camera names to sequences of OffsetWindow
objects to select a different camera setup or recorded train ID offsets.
Set sample_source to override the proposal's Karabo sample-name property.

VISAR/shotSummary reports every finalized trigger and its camera associations.
The Metro event that publishes a shot can follow the physical trigger by
several trains. Read triggerTrainId and trainIdOffset for shot provenance.
VISAR/breakout and VISAR/shockTimes update when a shock is confirmed. Use
shotSummary to check a trigger with missing or ambiguous evidence.

On proposal 6659, VAREX/preshot and VAREX/shot show dark-corrected native
detector images, the virtual-detector projection, the q/azimuth cake and
the q lineout (intensity, count and sigma). VAREX/shockFraction fits the shot
against the preceding preshot. VAREX/scaledPreshot and VAREX/difference give
the fitted contribution and signed residual. Live integration runs in the
background. Use each role's runNumber and trainId to identify its exposure
when the result arrives. Each detector uses up to 30 earlier dark frames in
the current run. An early exposure can therefore differ from an offline
analysis that includes later dark frames. File replay keeps queued reducer
outputs when an integration takes longer than Metro's live transfer deadline.

For r1111, the first 200 trains contain both VAREX exposures and all the
streak-camera controls. Metro 1.5.1's file reader requires those controls
on each selected train. Set proposal = 6659, replay_run = 1111 and
camera_channel = 'daqOutput', then run:
    extra-metropc-run scripts/metro_context.py --proposal 6659 1111 \
        --raw-only --by-index :200 --rate 2.5 --pool 2 --readahead 1 --procahead 1
The Metro 1.5.1 file reader needs a following train to dispatch an exposure.
"""

# Metro injects its context decorator into this script.
# ruff: noqa: F821

from hed_6659.metro.profiles import ProfileScope
from hed_6659.metro.visar import (
    DIPOLE_DELAY,
    DIPOLE_ENERGY,
    DIPOLE_TRIGGER,
    FEL_TRIGGER,
    streak_views,
)

proposal = 11658
camera_channel = "output"
replay_run = None
camera_windows = None
sample_source = None
calibration = {
    6659: "/gpfs/exfel/exp/HED/202405/p006659/usr/Shared/online-processing/config_6659.toml",
    11658: "/gpfs/exfel/exp/HED/202601/p011658/usr/Shared/metro/visar_calibration_values_new.toml",
}
streak_views(
    proposal,
    calibration[proposal],
    channel=camera_channel,
    replay_run=replay_run,
    camera_windows=camera_windows,
    sample_source=sample_source,
)
if proposal == 11658:
    ProfileScope(515)
    ProfileScope(1030)
elif proposal == 6659:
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
