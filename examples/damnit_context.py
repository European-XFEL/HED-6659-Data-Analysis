"""VISAR and DiPOLE variables for a DAMNIT context, using proposal 11658.

Install this analysis package in DAMNIT's context Python environment. Copy
these imports and group instances into context.py. For another proposal, set
the calibration TOML and choose the camera names recorded there. For example,
arm 2 on proposal 6659 used KEPLER2.

The Shot cell stores every selected frame. Its trainId is the recorded camera
ID. Use its trigger_train_id coordinate to join triggered frames to the
DiPOLE data, whose trainId is the physical laser trigger. If the shutter
alone selected the frames, the Shot cell has no trigger_train_id coordinate.
The profile cells retain the native time axes and the association status
for each trigger.

The dipole_analysis instance can sit alongside an existing shutter or
trigger-mask group such as the p011658 context's dipole.open.
"""

from pathlib import Path

from hed_6659.damnit import DiPOLEGroup, VISARGroup

calibration = Path(
    "/gpfs/exfel/exp/HED/202601/p011658/usr/Shared/metro/"
    "visar_calibration_values_new.toml"
)

visar_2w = VISARGroup(title="VISAR 2w", camera="VISAR_2w", calibration_file=calibration)
visar_1w = VISARGroup(title="VISAR 1w", camera="VISAR_1w", calibration_file=calibration)
sop = VISARGroup(title="SOP", camera="SOP", calibration_file=calibration)
dipole_analysis = DiPOLEGroup(title="DiPOLE analysis")
