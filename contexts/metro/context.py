"""HED Metro context for KEPLER1, VISAR_1w, VISAR_2w and two VAREX panels.

Live operation follows the DAQ proposal and run. View <camera>/shot and
VAREX/shot for DiPOLE exposures. View <camera>/preshot and VAREX/preshot
for PPU master preshots, including sequences without a DiPOLE shot.
Check info/VISAR for the exposure type and train.

The cameras trigger on the X-ray pulse but can record later train IDs.
Each camera updates once per preshot from the next 20 trains. VISAR_2w can
also tag the master train alone. The offsets in info/VISAR are differences
between each recorded train ID and the master train ID.
Unmatched cameras keep their previous images. Set show_preshots to false
at startup to disable VISAR preshot views and preshot summaries.

DAMNIT/enabled defaults to false.
When enabled, Metro uses the proposal and run recorded while the DAQ reports
ACQUIRING. Queued writes and VAREX integrations can finish after the DAQ stops
and still go to the original run in usr/Shared/amore. Check DAMNIT/status
for the run and column names in the latest submission.

VAREX/downsample sets the pixel stride for both shot and preshot panel
displays. The default is 4 along each axis. Set it to 1 for full resolution
on the next exposure. Analysis and DAMNIT always use the full panels.

Each panel keeps a running dark across runs in the same proposal, including
between acquisitions. The first unexposed frame with the DiPOLE shutter
closed initializes it. Later eligible frames update it with weight 1/30.
After a restart or reload, allow at least one such frame before the shot.
The dark count and dark_train_ids describe up to 30 recent updates.
VAREX/darkStatus shows the shutter readbacks, whether each panel has a
frame on this train and the last train that updated its dark. VAREX uses
isOpened first and falls back to the switch if that readback is unavailable.

For a preshot with no closed-shutter dark, each panel can use earlier
open-shutter frames from this acquisition outside the X-ray sequence.
VAREX/triggerStatus identifies fallback darks. The native preshot images
appear immediately while integration runs. A DiPOLE start or announcement
disables the fallback for this acquisition. DiPOLE correction and shock
fraction fitting never use these darks.

triggerFEL and triggerDipole show the sequenceStart train IDs from
MASTER_TIMER_PPU and MASTER_TIMER_DIPOLE. VAREX uses the same timers for
preshots and shots. A simultaneous start counts as a shot. Check
VAREX/triggerStatus for both timers and the last capture decisions.
If a later train arrives first, VAREX keeps the preceding darks for the
announced preshot until it arrives, another exposure or a new acquisition.
Only the panels tagged with the preshot train ID are used.
The "Late preshots recovered since reload" count in VAREX/triggerStatus
increases when those panels arrive after a later train. A pending preshot
is reported as missed when its matching window closes.

The KEPLER1 and VISAR_1w train at trigger +1 can finish processing after
later trains. Live VISAR waits up to one camera cycle (20 trains) for it
without extending the camera matching windows. VISAR/shotSummary reports
a recovered late train, a train with no streak frames or a train that never
arrived during the wait. VAREX still selects panels on the trigger train.

Metro/transferStatus counts internal timeouts going into the pool and
the reducer since context load. transfer_timeout_s defaults to 2 seconds.
Each worker applies the limit after its first view execution. A pool timeout
removes the train inputs. On a reducer timeout Metro suppresses output, so
completed VISAR shots and VAREX results wait for a later event.

Set the following Metro parameters at startup and reload after changes.
Relative TOML paths start in this context's directory.

* visar_calibration_file accepts a TOML with [global], [KEPLER1],
  [VISAR_1w] and [VISAR_2w]. Leave it empty for pixel coordinates.
* varex_calibration_file accepts a TOML with poni, calibration and projection
  under [VAREX]. Leave it empty for native panels without projection, q
  integration or preshot fitting. Both paths can point to the same TOML.
* Set varex_direct to true to read both live cameras on :output. The default
  uses :daqOutput through the varex1_da and varex2_da aggregators. Both modes
  use DAQ run control. File replay always uses recorded :daqOutput channels.
* Check the inclusive [min, max] train offsets against the DiPOLE trigger
  using each camera's matchStatus and trainIdOffset. Check sample_source
  for the setup.

For file replay, set proposal and replay_run in a Metro startup YAML file
to match the single recorded run. Replay uses recorded channels and never
publishes to DAMNIT.

    extra-metropc-run context.py --from-yaml replay.yaml \
        --proposal PROPOSAL RUN --raw-only
"""

# Metro injects ctx, parameters and the declared parameter names.
# ruff: noqa: F821

from pathlib import Path

from dipole_views.damnit import DamnitPublisher
from dipole_views.preshot import PreshotViews
from dipole_views.transfers import LiveTransfers
from dipole_views.visar import offset_window, streak_views, trigger_views
from dipole_views.xrd import MASTER_PPU, PANEL1_DA, PANEL2_DA, VAREX

parameters(
    visar_calibration_file="/gpfs/exfel/exp/HED/202601/p009316/usr/Software/tmichela/configuration/visar_calibration_11658.toml",
    varex_calibration_file="/gpfs/exfel/exp/HED/202601/p009316/usr/Software/tmichela/configuration/varex_calibration_6659.toml",
    kepler1_offsets=[0, 5],
    visar_1w_offsets=[0, 5],
    visar_2w_offsets=[0, 5],
    sample_source="HED_PLAYGROUND/MDL/SamplePositionList_2.actualSampleName",
    show_preshots=True,
    varex_direct=False,
    varex1_da=PANEL1_DA,
    varex2_da=PANEL2_DA,
)

replay = "replay" in ctx.features
if replay:
    parameters(proposal=0, replay_run=0)
    if replay_run <= 0:
        raise ValueError("Set replay_run to the recorded run number for VAREX replay")

context_dir = Path(ctx.path).expanduser().resolve().parent
visar = streak_views(
    proposal=None,
    calibration_file=context_dir / visar_calibration_file
    if visar_calibration_file
    else None,
    channel="daqOutput" if replay else "output",
    reorder_streaks=not replay,
    replay_run=replay_run if replay else None,
    camera_windows={
        "KEPLER1": [offset_window(*kepler1_offsets)],
        "VISAR_1w": [offset_window(*visar_1w_offsets)],
        "VISAR_2w": [offset_window(*visar_2w_offsets)],
    },
    sample_source=sample_source,
)
if show_preshots:
    PreshotViews(visar, sample_source)
VAREX(
    context_dir / varex_calibration_file if varex_calibration_file else None,
    replay_run=replay_run if replay else None,
    proposal=proposal if replay else 0,
    sample_source=sample_source,
    direct=varex_direct,
    show_preshots=show_preshots,
    panel1_da=varex1_da,
    panel2_da=varex2_da,
)
trigger_views(fel_trigger=MASTER_PPU)
if not replay:
    parameters(transfer_timeout_s=2.0)
    LiveTransfers(transfer_timeout_s)
    DamnitPublisher(visar.cameras)
