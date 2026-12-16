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

### DAMNIT

Edit [context.py](contexts/damnit/context.py) to select the proposal,
cameras, offsets and calibration paths. The examples cover 11658 and 6659.
For another setup, instantiate the required groups with its calibration.
Relative paths start in the database directory. The sibling
[dipole_groups](contexts/damnit/dipole_groups) files define the variables,
dependencies and processing for each group. DAMNIT supplies `damnit_ctx`
when it runs the context.

Each VISAR group selects one camera for its output. Shock detection pools
evidence for the same laser trigger from all recorded KEPLER and VISAR
cameras with a section in that group's calibration TOML. A camera can
contribute even if it has no group of its own.

### Metro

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

For the earlier 6659 or 11658 configurations, pass
[context_6659_11658.py](contexts/metro/context_6659_11658.py) to
`extra-metropc-run`. Set
`instrument_setup` and `calibration_file` for the recorded setup.

Set `DAMNIT/enabled` to true to publish live results. Metro waits for
`HED_DAQ_DATA/DM/RUN_CONTROL` to report `ACQUIRING` with positive
`proposalNumber` and `runNumber` values. It finds the proposal's
`usr/Shared/amore` database, checks its proposal number and submits to the
DAQ run. Check `DAMNIT/status` for the active run and submission results.
Publishing is off by default and unavailable in file replay.

Keep the DAMNIT group instance and variable names in sync with the publishers
in `dipole_views/damnit*.py`. For example, Metro writes the laser energy to
`dipole_analysis.energy`.
