"""Live HED trigger check, following the p11658 timer comparisons.

Each view uses only the current train. VAREX shows raw pixels. VISAR uses
the camera train's timing readbacks for the calibrated axes and FEL marker.
Keep dipole_views alongside this file. Workers need dipole_analysis.
For p9316, VAREX peaks on the trigger train and the streaks usually arrive
one train later. HAM can also tag the trigger train itself. Check both
VISAR_2w views. Set varex_offset=1 for the original p11658 VAREX timing.
"""

# Metro supplies View, ViewGroup and parameters and resolves data paths.
# ruff: noqa: F821

from pathlib import Path

from dipole_views.visar import (
    BUNCH_RATE,
    DIPOLE_DELAY,
    EXTRA_BUNCHES,
    StreakDisplay,
    _laser_offset,
    load_calibration,
)

parameters(
    varex_offset=0,
    visar_offset=1,
    visar_calibration_file="/gpfs/exfel/exp/HED/202601/p009316/usr/Software/EuXFEL-HED-VISAR-main/visar_calibration_values_p9316.toml",
)

DIPOLE = "HED_PLAYGROUND/MDL/MASTER_TIMER_DIPOLE.sequenceStart"
PPU = "HED_XTD6_PPU/MDL/PPU_TRIGGER.trainTrigger.sequenceStart"


@View.Scalar(name="triggerDipole")
def dipole(tid: "internal#train_id", start: DIPOLE):
    if tid == start:
        return int(tid)


@View.Scalar(name="triggerFEL")
def fel(tid: "internal#train_id", start: PPU):
    if tid == start:
        return int(tid)


@View.Scalar(name="VISAR/triggerTrainId")
def visar_trigger(tid: "internal#train_id", start: DIPOLE):
    if start > 0 and tid == int(start) + visar_offset:
        return int(start)


def streak_shot(camera, trigger="VISAR/triggerTrainId", name="shot"):
    @View.Image(name=f"{camera.camera}/{name}")
    def image(
        pixels: camera.detector,
        start: trigger,
        tid: "internal#train_id",
        sweep: camera.sweep_time = None,
        sweep_delay: camera.sweep_delay = None,
        delay: DIPOLE_DELAY = None,
        bunches: EXTRA_BUNCHES = None,
        rate: BUNCH_RATE = None,
    ):
        frame = camera.prepare_frame(pixels.squeeze(), tid, sweep, sweep_delay)
        if frame is None:
            return None
        timing = {
            "trigger_train_id": int(start),
            "train_id_offset": int(tid) - int(start),
            "dipole_delay_ns": None if delay is None else float(delay),
            "fel_offset_ns": _laser_offset(bunches, rate),
        }
        return camera._display(*camera.calibrated(frame, timing))


calibration = {}
if visar_calibration_file:
    calibration = load_calibration(
        Path(ctx.path).resolve().parent / visar_calibration_file
    )
for camera_name in ("KEPLER1", "VISAR_1w", "VISAR_2w"):
    camera = StreakDisplay(
        camera_name,
        {**calibration.get("global", {}), **calibration.get(camera_name, {})},
    )
    streak_shot(camera)
    if camera_name == "VISAR_2w":
        streak_shot(camera, "triggerDipole", "shotAtTrigger")


@View.Scalar(name="VAREX/shot/trainId")
def shot(tid: "internal#train_id", start: DIPOLE):
    if start > 0 and tid == int(start) + varex_offset:
        return int(tid)


@View.Scalar(name="VAREX/preshot/trainId")
def preshot(tid: "internal#train_id", start: PPU, shot: "VAREX/shot/trainId" = None):
    if shot is None and start > 0 and tid == int(start) + varex_offset:
        return int(tid)


class VAREX(ViewGroup):
    @View.Image(name="VAREX/shot/varex{panel}")
    def shot(pixels: "{source}", trigger: "VAREX/shot/trainId"):
        return pixels.squeeze()

    @View.Image(name="VAREX/preshot/varex{panel}")
    def preshot(pixels: "{source}", trigger: "VAREX/preshot/trainId"):
        return pixels.squeeze()


for panel in (1, 2):
    VAREX(
        panel=panel,
        source=f"HED_EXP_VAREX/CAM/{panel}:daqOutput[data.image.pixels]"
        f"@HED_DAQ_DATA/VAREX/{panel}:output",
    )
