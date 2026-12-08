"""VISAR and DiPOLE variables for a DAMNIT context, using proposal 11658.

Install this analysis package with `pip install '.[damnit]'` in DAMNIT's
context Python environment (Python 3.11 or later). Copy these imports and
group instances into context.py. For another proposal, set the calibration
TOML and choose the camera names recorded there. For example, arm 2 on
proposal 6659 used KEPLER2.

The Shot cell stores each selected frame as a calibrated 2D DataArray with
its own FEL, shock breakout and laser annotations where available. When a
run has multiple shots, the cell holds one named array per recorded camera
train ID. Use the trigger_train_id coordinate (or the per-array attribute
for multiple shots) to join triggered frames to DiPOLE data. The field is
absent when the shutter alone selected the frames. The profile cells retain
the native time axes and association status for each trigger.

The dipole_analysis instance can sit alongside an existing shutter or
trigger-mask group such as the p011658 context's dipole.open.
"""

from pathlib import Path

from hed_6659.damnit import VISAR, DiPOLE

calibration = Path(
    "/gpfs/exfel/exp/HED/202601/p011658/usr/Shared/metro/"
    "visar_calibration_values_new.toml"
)

visar_2w = VISAR(title="VISAR 2w", camera="VISAR_2w", calibration_file=calibration)
visar_1w = VISAR(title="VISAR 1w", camera="VISAR_1w", calibration_file=calibration)
sop = VISAR(title="SOP", camera="SOP", calibration_file=calibration)
dipole_analysis = DiPOLE(title="DiPOLE analysis")
