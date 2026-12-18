# DiPOLE analysis

`dipole_analysis` provides laser, streak camera and VAREX diffraction analysis
for HED. The experiment directories in [contexts](contexts) contain the
definitions that select what runs and what gets saved. Copy them from the
same revision as the installed library.

## Set up an experiment

From a clean checkout, install the library in DAMNIT's context Python and
the Metro worker environment. The `damnit` extra includes the dependencies
for publishing from Metro. Use the facility's Metro environment for `metropc`.

```sh
python -m pip install '.[damnit]'
```

For the copy commands below, set `DAMNIT_DIR` to the proposal's
`usr/Shared/amore` directory containing `runs.sqlite` and `METRO_DIR` to the
Metro working directory. Metro discovers the live database independently.
If either directory already has a context, merge the relevant imports and
declarations with the existing file.

```sh
cp -r contexts/damnit/{context.py,dipole_groups} "$DAMNIT_DIR/"
cp -r contexts/metro/. "$METRO_DIR/"
git rev-parse HEAD | tee "$DAMNIT_DIR/dipole_analysis.rev" "$METRO_DIR/dipole_analysis.rev"
```

Keep the copied Python files, startup YAML, calibration files and referenced
maps under version control in the experiment directories. Record local edits
and the library revision used for each processing campaign. A non-editable
installation keeps checkout edits from changing an active deployment.

### VAREX panel orientation

Standalone processing, DAMNIT and Metro use the proposal number to orient
the panels for HEXRD projection. For 6659, both panels are flipped left to
right, then VAREX1 is rotated 90° counterclockwise and VAREX2 90° clockwise.
The default for 9316 and all unlisted proposals keeps VAREX1 as recorded
and rotates VAREX2 by 180°. The individual panel images keep their native
orientation.

To include another proposal with the 6659 mounting, add its number to
`OLD_ORIENTATION_PROPOSALS` in [varex.py](src/dipole_analysis/xrd/varex.py).
The set currently contains only `6659`.

Set the recorded proposal for Metro replay. Select the matching calibration
separately, for example `varex_calibration_9316.toml` for 9316.

### DAMNIT

Edit [context.py](contexts/damnit/context.py) to select the proposal,
cameras, offsets and calibration paths. The examples cover 11658 and 6659.
For another setup, instantiate the required groups with its calibration.
Relative paths start in the database directory. The sibling
[dipole_groups](contexts/damnit/dipole_groups) files define the variables,
dependencies and processing for each group. DAMNIT supplies `damnit_ctx`
when it runs the context.

For p9316, `Metadata/Sample` shows the MyMDC sample name. The separate
`Metadata/SampleID` column (`Metadata.sample_id`) calls
`dipole_analysis.utils.run_sample_name(run)`. It reads
`COMP_HED_IA2_DLC/MDL/DlcSampleMover.actualSampleName` at the DiPOLE trigger.
Without a shot it uses FEL-only triggers, or the distinct names recorded
throughout the run if there are no triggers. XRD stores the name separately
for each exposure. A missing readback at a trigger gives `-`.

Each VISAR group selects one camera for its output. Shock detection pools
evidence for the same laser trigger from all recorded KEPLER and VISAR
cameras with a section in that group's calibration TOML. A camera can
contribute even if it has no group of its own.

### Metro

For live images with fixed trigger offsets, load [context_minimal.py](contexts/metro/context_minimal.py)
with the adjacent `dipole_views` directory. Leave `varex_offset=0` and
`visar_offset=1` for p9316. Check both `VISAR_2w/shot` and
`VISAR_2w/shotAtTrigger` because HAM can tag either train. The scalar trigger
views report timer matches even when the camera frame is missing.

The minimal context uses the p9316 VISAR calibration by default. Check
`visar_calibration_file` for a startup override before loading. The corrected
streak images show the calibrated FEL time as a vertical line when the
camera train has the required timing readbacks. The marker gives the
expected time, even during laser-only operation. VAREX shows raw pixels.
Preshots mark the start of a PPU sequence unless it coincides with a DiPOLE
shot. This context does no dark subtraction or DAMNIT publishing.

You can move or copy the whole [Metro directory](contexts/metro) to any path
visible to the frontend and workers. Keep `dipole_views` beside the context
files. It includes the camera and panel paths in `dipole_views/devices.py`.
When switching between copies, start a fresh Metro process with the new
context path so Python loads the view definitions from that copy.

The Karabo frontend can load the context without `dipole_analysis`. The
workers need the installed library. For an editable install, keep the
library's source checkout in place.

[context.py](contexts/metro/context.py) defines the HED setup with KEPLER1,
two VISAR cameras and two VAREX panels. Set the calibration TOML paths,
train offsets, sample property and DA routes at startup. Relative TOML paths
start in the context directory. Copy those files too or update their paths.

Each Metro streak camera (`KEPLER1`, `VISAR_1w`, `VISAR_2w`) has separate
`<camera>/preshot` and `<camera>/shot` images. A
`MASTER_TIMER_PPU.sequenceStart` updates `VAREX/preshot/*` and starts
matching the camera preshots, even when no DiPOLE shot follows.
The shot images, including `VAREX/shot/*`, keep the last DiPOLE exposure
until the next `MASTER_TIMER_DIPOLE.sequenceStart`. Simultaneous starts
count as a shot.

Check `info/VISAR` for the master train and each camera's recorded train
ID and offset. A camera can trigger on the X-ray pulse and label its frame
with a later train ID. Metro uses each camera's first frame in the next 20
trains. It also accepts VISAR_2w on the master train when tagged alone.
When KEPLER1 or VISAR_1w also tags that train, Metro treats those frames
as the preceding camera cycle.
An unmatched camera keeps its last preshot image. Set `show_preshots: false`
and reload to disable the VISAR preshot images and preshot summaries.
The VAREX preshot views work independently.

VAREX prefers closed-shutter darks for each panel. If none are available
and the run has only PPU master triggers, offline analysis and DAMNIT use
up to 30 unique frames from the run, excluding the master starts and every
train in the downstream PPU bursts. The selected IDs are in
`varex.dataset.dark_train_id`.

Live Metro uses only earlier frames from the same acquisition for this
fallback. It displays the corrected preshot panels immediately and reports
fallback darks in `VAREX/triggerStatus`. Projection, cake and lineout follow
when integration finishes. A DiPOLE start or announcement disables the
fallback for the rest of the acquisition. An already displayed preshot
stays visible and is excluded from fitting a later DiPOLE shot.

Reloading the same context picks up the VAREX train selection code in
`dipole_views/xrd_stream.py`. Check `VAREX/triggerStatus` for the late
preshot count since reload. A gap stays pending until the matching train
arrives, a newer exposure is captured or a new acquisition begins. Changes
to the installed `dipole_analysis` library still require fresh workers.

For the earlier 6659 or 11658 configurations, pass
[context_6659_11658.py](contexts/metro/context_6659_11658.py) to
`extra-metropc-run`. Set
`instrument_setup` and `calibration_file` for the recorded setup.

Set `DAMNIT/enabled` to true to publish live results. Metro waits for
`HED_DAQ_DATA/DM/RUN_CONTROL` to report `ACQUIRING` with positive
`proposalNumber` and `runNumber` values. It finds the proposal's
`usr/Shared/amore` database, checks its proposal number and submits to the
DAQ run. Queued writes and VAREX integrations captured during acquisition can
finish after the DAQ stops or changes runs. They keep the original proposal
and run. Keep Metro running with publishing enabled until the results arrive.
Disabling publishing cancels pending work. Publishing is off by default and
unavailable in file replay.

Check `DAMNIT/status` for the run and column names in the latest submission.
The live HED context sends DiPOLE triggers, energy and delay first. Look for
KEPLER and VISAR shot images after camera matching, then VAREX panel images
and, with calibration and usable panels, the cake, projection and lineout.
DiPOLE power and scope profiles in this setup come from offline processing.
Offline results can replace Metro values. Metro skips columns that already
have results from another source.

Keep the DAMNIT group instance and variable names in sync with the publishers
in `dipole_views/damnit*.py` and `dipole_analysis.damnit.online`. For example,
Metro writes the laser energy to `dipole_analysis.energy`.

### Publish from HedRunAnalysis at run close

Install this checkout with the `damnit` extra in the Karabo device's
analysis Python. Disable Metro's `DAMNIT/enabled` and enable
`submitToDamnit` on the HedRunAnalysis overview. This switch applies to
new DAQ requests only. The workers use the recorded run, including its
own VAREX darks, to populate the HED online columns. They mark results
as `HedRunAnalysis` and skip existing offline results. Check the analysis
log for individual submissions. Manual reprocessing only exports files.

## Reprocess standalone VISAR and VAREX files

Use the Python environment that runs [runner.py](scripts/runner.py). From the
checkout, give [reprocess.py](scripts/reprocess.py) the proposal, output root
and runs. For example, preview a batch, then run up to two runs at once locally.

```sh
python scripts/reprocess.py 6659 output 383 1109-1111 --dry-run
python scripts/reprocess.py 6659 output 383 1109-1111 --jobs 2
```

For Slurm, specify the cluster and optionally a partition. This example
submits an array to Maxwell with up to eight runs in progress. Add
`--dry-run` to inspect the submission without creating files or jobs.

```sh
python scripts/reprocess.py 6659 output 383 1109-1111 1120-1140 \
    --cluster maxwell --partition exfel --jobs 8
```

Run numbers, comma lists and inclusive ranges can be mixed. Use `@runs.txt`
for a file with one number, list or range per line. Overlaps are processed
once. For proposals other than 6659, supply `--config PATH` with the VISAR
and VAREX settings for that proposal.

Each run refreshes `output/rNNNN/{VISAR,VAREX}` in place. Files from cameras
or trains absent on the new pass can remain. Choose a fresh output root for
a clean set. DAMNIT is unaffected.

`--jobs` defaults to two runs. Each starts separate VISAR and VAREX processes.
Slurm requests two CPUs per task and groups selections above 1,000 runs into
sequential batches within the array. The compute nodes need access to the
same Python environment, checkout, working directory, calibrations and data.

The local command finishes the selection and returns a nonzero status if any
run fails, including a failed VISAR camera. Check `output/logs/rNNNN.log`
for each attempt. Slurm returns after submission. Check the array tasks
with `sacct -M maxwell -j JOB_ID` and see `output/logs/slurm-JOBID_TASKID.log`
for the run numbers and status of each task.
