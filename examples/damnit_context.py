"""DAMNIT context for the HED instruments on proposals 11658 and 6659.

Install this analysis package with `pip install '.[damnit]'` in DAMNIT's
context Python environment (Python 3.11 or later). Copy this file to
context.py and set `proposal` below to match the database. Choosing 6659
enables two-panel VAREX diffraction analysis and the KEPLER cameras. Its
calibration TOML supplies both HEXRD geometries and the virtual detector PONI.

On 6659, VAREX has at most one shot per run. Each detector has a preshot
and a shot column with its dark-subtracted 2D image. Cake preshot and
Cake shot show the two detectors integrated on azimuth (degrees) and q
(Å⁻¹), with the contributing pixel count stored on the intensity array.
The preshot image columns use the latest FEL-only train preceding the shot,
or the latest preshot when there is no shot. Unavailable images leave empty cells.

The Projection and lineout cells retain all available exposures.
The projected-image thumbnail uses the shot or the latest usable preshot,
cropped to the detector coverage. The lineout dropdown selects intensity
(the default), sigma or contributing pixels against q. When a fit is
available, Intensity shows the shot, scaled preshot and signed difference.
The legend shows the fitted multiplier and lets you toggle individual
traces. The Shock fraction column shows the multiplier.

Download XRD/Dataset as NetCDF for the processed VAREX images, projections,
cakes, lineouts and fit in one file. It includes every exposure, its train
ID and sample, panel status, dark train IDs and calibration metadata.

The Shot cell stores each selected frame as a calibrated 2D DataArray with
its own FEL, shock breakout and laser annotations where available. When a
run has multiple shots, the cell holds one named array per recorded camera
train ID. The table thumbnail shows the first recorded shot.
Shock times saves all confirmed shock times and shows the first
available breakout in the table. Use the trigger_train_id coordinate (or
the per-array attribute for multiple shots) to join triggered frames to
DiPOLE data. The field is absent when the shutter alone selected the frames.
DAMNIT logs the frame selection for each camera.

Power and profile cells show a sparkline for one trace, stack multiple
traces in trigger order, and stay empty when no trace is available.
Profile cells retain the association status for each trigger and use the
native time axes. Waveforms are cropped around detected pulses by default
and record the retained sample range. Set crop_profiles=False in DiPOLE to
save full captures.
Set profile_515_window_ns or profile_1030_window_ns to a pair of bounds in ns
on the scope's native time axis to save a fixed window for that scope.
For proposal 11658, the 515 nm shot pulse is recorded 10 trains after the
trigger. Use the same offset as Metro to retain that capture on reprocessing.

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
    varex = VAREX(title="XRD", calibration_file=calibration)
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
dipole_analysis = DiPOLE(
    title="DiPOLE analysis",
    profile_515_train_id_offset=10 if proposal == 11658 else None,
)
