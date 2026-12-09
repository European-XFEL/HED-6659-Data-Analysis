#!/usr/bin/env python3
"""Live HED streak-camera, DiPOLE, and VISAR breakout views.

Set proposal to 6659 for the older KEPLER2 setup. To replay a single run,
set camera_channel = 'daqOutput' and replay_run to the recorded run number.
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
