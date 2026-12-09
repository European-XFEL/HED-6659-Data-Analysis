"""DAMNIT context for the HED instruments on proposals 11658 and 6659.

Install this analysis package with `pip install '.[damnit]'` in DAMNIT's
context Python environment (Python 3.11 or later). Copy this file to
context.py and set `proposal` below to match the database. Choosing 6659
enables two-panel VAREX diffraction analysis and the KEPLER cameras. Its
calibration TOML supplies both HEXRD geometries and the virtual detector PONI.

On 6659, `varex.panel1`, `varex.panel2` and `varex.projection` hold
dark-subtracted images in counts indexed by (trainId, y, x). Projection gaps
are NaN. `varex.lineout` gives intensity and sigma in counts versus q in Å⁻¹.
`varex.cake` stores intensity on (trainId, azimuth, q), with azimuth in
degrees. Both integrations include the contributing pixel count per bin.
`varex.selection` records panel availability and dark train IDs for each
shot or preshot. `varex.shock_fraction` pairs each successful shot fit with
its preshot_train_id. The table shows the first available shot lineout,
or the first preshot lineout for runs with preshots alone.

The Shot cell stores each selected frame as a calibrated 2D DataArray with
its own FEL, shock breakout and laser annotations where available. When a
run has multiple shots, the cell holds one named array per recorded camera
train ID. Use the trigger_train_id coordinate (or the per-array attribute
for multiple shots) to join triggered frames to DiPOLE data. The field is
absent when the shutter alone selected the frames. The profile cells retain
the association status for each trigger and use the native time axes. The
waveforms are cropped around detected pulses by default and record the
retained sample range. Set crop_profiles=False in DiPOLE to save full captures.
Set profile_515_window_ns or profile_1030_window_ns to a pair of bounds in ns
on the scope's native time axis to save a fixed window for that scope.

The dipole_analysis instance can sit alongside an existing shutter or
trigger-mask group such as the p011658 context's dipole.open.
"""

from pathlib import Path

from hed_6659.damnit import VISAR, DiPOLE

proposal = 11658
if proposal == 6659:
    from hed_6659.damnit import VAREX

    calibration = Path(
        "/gpfs/exfel/exp/HED/202405/p006659/usr/Shared/online-processing/config_6659.toml"
    )
    varex = VAREX(title="VAREX XRD", calibration_file=calibration)
    kepler1 = VISAR(title="KEPLER 1", camera="KEPLER1", calibration_file=calibration)
    kepler2 = VISAR(title="KEPLER 2", camera="KEPLER2", calibration_file=calibration)
elif proposal == 11658:
    calibration = Path(
        "/gpfs/exfel/exp/HED/202601/p011658/usr/Shared/metro/"
        "visar_calibration_values_new.toml"
    )
    visar_2w = VISAR(title="VISAR 2w", camera="VISAR_2w", calibration_file=calibration)
else:
    raise ValueError(f"No example calibration for proposal {proposal}")

visar_1w = VISAR(title="VISAR 1w", camera="VISAR_1w", calibration_file=calibration)
sop = VISAR(title="SOP", camera="SOP", calibration_file=calibration)
dipole_analysis = DiPOLE(title="DiPOLE analysis")
