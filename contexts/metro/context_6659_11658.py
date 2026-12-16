"""Live HED streak-camera, DiPOLE, VISAR breakout and VAREX XRD views.

Set the Metro parameter instrument_setup to 6659 for KEPLER2 and VAREX,
or 11658 for the two DiPOLE scopes. These values identify instrument
configurations. Set proposal for the recorded VAREX metadata in file replay.
Set calibration_file and sample_source when using different calibrations or
Karabo sample metadata. These startup settings apply when the context loads.
The file runner automatically selects the recorded camera channel. Replay
one run at a time.

    extra-metropc-run context_6659_11658.py --proposal 11658 390 --raw-only

Set the replay_run parameter to record the run number in shot metadata.
The 6659 setup requires it because the arm-3 recording offset depends on the run.
Live processing uses the DAQ run number to keep references inside each run.
If the workers lack OpenCV, shot frames use pixel coordinates and the camera
info view reports that calibration was skipped. For calibrated processing,
run the workers with the analysis environment using --popenrunner PYTHON.
To override the camera setup or recorded train ID offsets, set camera_windows
to a mapping of camera names to lists of dipole_views.visar.offset_window
declarations.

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

For the 6659 setup, set varex_direct to true at startup to read both live
VAREX cameras on :output. The default uses the DAQ aggregators. File replay
always uses the recorded :daqOutput channels.

On proposal 6659, VAREX/preshot and VAREX/shot show dark-corrected panel
images, the virtual-detector projection, the q/azimuth cake and the q lineout
(intensity, count and sigma). VAREX/downsample sets the pixel stride for
both panel displays only. The default is 4 along each axis. Set it to 1 for
full resolution on the next exposure. VAREX/shockFraction fits the shot
against the preceding preshot. VAREX/scaledPreshot and VAREX/difference give
the fitted contribution and signed residual. VAREX/shotVsScaledPreshot
overlays the shot and fitted preshot lineouts. Live integration runs in the
background. Use each role's runNumber and trainId to identify its exposure
when the result arrives. The matching shot's info/VISAR panel shows the
VAREX detector status and preshot scale. Each panel maintains an exponential
dark average across runs in a proposal. The first unexposed closed-shutter
frame initializes it. Later eligible frames have weight 1/30. Replay resets
the average when train IDs wrap. File replay keeps queued reducer
outputs when an integration takes longer than Metro's live transfer deadline.

For r1111, the first 200 trains contain both VAREX exposures and all the
streak-camera controls. Metro 1.5.1's file reader requires those controls
on each selected train. Use analysis workers with the XRD dependencies and
allow time for the first HEXRD projection to initialize.

In replay.yaml, set instrument_setup: 6659, proposal: 6659, and replay_run: 1111
on separate lines. Launch the file replay with the startup parameters.

    extra-metropc-run context_6659_11658.py --from-yaml replay.yaml --proposal 6659 1111 \
        --raw-only --by-index :200 --loop --rate 1 --pool 2 --readahead 1 --procahead 1 \
        --popenrunner "$PWD/.venv/bin/python"

The Metro 1.5.1 file reader needs a following train to dispatch an exposure.

Set DAMNIT/enabled in Metro to publish results using the variable names in
the DAMNIT template. Workers need the project's damnit extra installed.
The live RunManager must report ACQUIRING and valid proposal and run numbers.
Metro uses these IDs to publish to the proposal's usr/Shared/amore database.
Check DAMNIT/status for the active run and submission results. File replay
never publishes to DAMNIT.
"""

# Metro injects its context decorator into this script.
# ruff: noqa: F821

from pathlib import Path

from dipole_views.damnit import DamnitPublisher
from dipole_views.profiles import ProfileScope
from dipole_views.visar import streak_views, trigger_views

parameters(
    instrument_setup=11658,
    proposal=0,
    replay_run=0,
    calibration_file="",
    sample_source="",
)
if instrument_setup not in (6659, 11658):
    raise ValueError("Set instrument_setup to 6659 or 11658")
replay = "replay" in ctx.features
recorded_run = replay_run if replay and replay_run > 0 else None
camera_windows = None
camera_channel = "daqOutput" if replay else "output"
calibration = {
    6659: "/gpfs/exfel/exp/HED/202405/p006659/usr/Shared/online-processing/config_6659.toml",
    11658: "/gpfs/exfel/exp/HED/202601/p011658/usr/Shared/metro/visar_calibration_values_new.toml",
}

if replay and instrument_setup == 6659 and recorded_run is None:
    raise ValueError("Set replay_run to the recorded run number for the 6659 setup")

context_dir = Path(ctx.path).expanduser().resolve().parent
calibration_path = context_dir / (calibration_file or calibration[instrument_setup])
profiles = (
    (ProfileScope(515, crop=False), ProfileScope(1030))
    if instrument_setup == 11658
    else ()
)
visar = streak_views(
    instrument_setup,
    calibration_path,
    channel=camera_channel,
    replay_run=recorded_run,
    replay=replay,
    camera_windows=camera_windows,
    sample_source=sample_source or None,
    profiles=profiles,
)
if instrument_setup == 6659:
    from dipole_views.xrd import VAREX

    parameters(varex_direct=False)
    VAREX(
        calibration_path,
        direct=varex_direct,
        replay_run=recorded_run,
        proposal=(proposal if replay else 0) or instrument_setup,
    )

if not replay:
    DamnitPublisher(visar.cameras)

trigger_views()
