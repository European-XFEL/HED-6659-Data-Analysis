"""Streak camera products and physical-shot association for Metro."""

# Metro interprets the annotations as data paths and injects Parameter.
# ruff: noqa: F821

from functools import lru_cache, partial
from html import escape
from pathlib import Path

import numpy as np
import toml
import xarray as xr
from metropc.context import View, ViewGroup

from ..visar import OffsetWindow
from ..visar.axes import _time_polynomial, space_axis_um, time_axis_ns
from ..visar.devices import KEPLER_CAMERAS, VISAR_DEVICES
from ..visar.image import build_dewarp_maps, correct_binned_image, correct_kepler_image
from ..visar.metro_stream import FrameEvidence, ShotStream
from ..visar.shock import ShockReference

DIPOLE_TRIGGER = "HED_PLAYGROUND/MDL/MASTER_TIMER_DIPOLE.sequenceStart"
FEL_TRIGGER = "HED_XTD6_PPU/MDL/PPU_TRIGGER.trainTrigger.sequenceStart"
FEL_TRAINS = "HED_XTD6_PPU/MDL/PPU_TRIGGER.trainTrigger.numberOfTrains"
DIPOLE_ENERGY = "APP_DIPOLE/MDL/DIPOLE_DIAGNOSTIC.energy2W"
DIPOLE_DELAY = "APP_DIPOLE/MDL/DIPOLE_TIMING.actualPosition"
EXTRA_BUNCHES = "APP_DIPOLE/MDL/DIPOLE_TIMING.addNbBunches"
BUNCH_RATE = "APP_DIPOLE/MDL/DIPOLE_TIMING.accRepRate"
RUN_NUMBER = "HED_DAQ_DATA/DM/RUN_CONTROL.runNumber"
SHUTTER = "HED_HPLAS_HET/SHUTTER/DIPOLE_PPU.isOpened"
SHUTTER_BITS = "HED_HPLAS_HET/SWITCH/DIPOLE_PPU_OPEN.hardwareStatusBitField"
SWEEP_SPEED = {1: 50, 2: 20, 3: 10, 4: 5, 5: 1, 6: 100}
BUNCH_SPACING_NS = {"4.5 MHz": 2.215385e-07 * 1e9, "2.25 MHz": 4.430769e-07 * 1e9}


def _text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def _laser_offset(extra_bunches, rate):
    if extra_bunches in (None, 0):
        return 0.0
    return extra_bunches * BUNCH_SPACING_NS.get(_text(rate), np.nan)


def _shutter_open(is_open, bits):
    if bits in (34, 4130):
        return bits == 34
    if is_open in (True, False):
        return bool(is_open)
    return None


@lru_cache(maxsize=8)
def _dewarp(map_path, shape):
    return build_dewarp_maps(np.loadtxt(map_path, delimiter=","), shape)


def _display(image, downsample, *, time=None, space=None, breakout=None):
    downsample = max(1, downsample)
    attrs = image.attrs.copy()
    vlines = {}
    fel = attrs.get("fel_ns")
    if time is not None and fel is not None and np.isfinite(fel):
        vlines[fel] = f"FEL ({fel:.3f} ns)"
    if time is not None and breakout is not None:
        vlines[breakout] = f"VISAR breakout ({breakout:.3f} ns)"
        attrs["breakout_ns"] = breakout
    if vlines:
        attrs["vlines"] = vlines
    dims = (
        "Distance [um]" if space is not None else "Row [px]",
        "Time [ns]" if time is not None else "Column [px]",
    )
    rows = np.arange(image.shape[0]) if space is None else space
    cols = np.arange(image.shape[1]) if time is None else time
    return xr.DataArray(
        image.values[::downsample, ::downsample],
        dims=dims,
        coords={dims[0]: rows[::downsample], dims[1]: cols[::downsample]},
        attrs=attrs,
    )


class StreakCamera(ViewGroup):
    """Pool correction and display views for one proposal-specific camera."""

    downsample: Parameter = 4
    rot90: Parameter = 1
    fliplr: Parameter = False
    flipud: Parameter = False

    def __init__(self, camera, calibration, *, channel="output"):
        config = VISAR_DEVICES[camera]
        source, key = config["detector"]
        detector = f"{source.rsplit(':', 1)[0]}:{channel}[{key}]"
        self.camera = camera
        self.calibration = calibration
        self.fliplr = camera in ("VISAR_1w", "VISAR_2w")
        arm = {"arm": config["arm"]} if "arm" in config else {}
        super().__init__(
            prefix=f"{camera}/",
            detector=detector,
            control=config["ctrl"],
            timing=config["trigger"],
            **arm,
        )

    def _calibration(self, name, sweep):
        return self.calibration.get(name, {}).get(f"{sweep}ns")

    @View.Image(name="{prefix}rawData")
    def raw(self, image: "{detector}"):
        if np.ndim(image) == 2:
            data = np.rot90(image, self.rot90)
            if self.flipud:
                data = np.flipud(data)
            return np.fliplr(data) if self.fliplr else data

    @View.Scalar(name="{prefix}sweepTime")
    def sweep_time(
        speed: "{control}.sweepSpeed" = None,
        time_range: "{control}.timeRange" = None,
    ):
        if time_range is not None:
            value, sep, unit = _text(time_range).partition(" ")
            if sep and unit.strip() == "ns" and value.isdecimal():
                return int(value)
        return SWEEP_SPEED.get(speed)

    @View.Scalar(name="{prefix}sweepDelay")
    def sweep_delay(
        self,
        sweep: "{prefix}sweepTime",
        actual_delay: "{timing}.actualDelay" = None,
        actual_position: "{timing}.actualPosition" = None,
    ):
        reference = self._calibration("positionTrigger_ref", sweep)
        actual = actual_position if actual_delay is None else actual_delay
        if reference is not None and actual is not None:
            value = float(actual - reference)
            if np.isfinite(value):
                return value

    @View.Compute(name="{prefix}frame", hidden=True, skip_empty=False)
    def frame(
        self,
        image: "{detector}",
        tid: "internal#train_id",
        sweep: "{prefix}sweepTime" = None,
        sweep_delay: "{prefix}sweepDelay" = None,
        arm: "view#[by-index]{prefix}armSettings*" = None,
    ):
        # Camera observations remain eligible for matching even if calibration
        # is missing, so a second observation can still make a shot ambiguous.
        if np.ndim(image) != 2 or not image.size:
            return None
        corrected = True
        calibration_issue = None
        if self.camera in KEPLER_CAMERAS:
            filename = self._calibration("transformationMaps", sweep)
            directory = self.calibration.get("dirTransformationMaps")
            if filename is not None and directory is not None:
                path = Path(directory) / filename
                try:
                    maps = _dewarp(path, image.shape)
                except OSError as exc:
                    calibration_issue = str(exc)
                else:
                    image = correct_kepler_image(image, *maps)
            else:
                calibration_issue = "No transformation map for this sweep"
            corrected = calibration_issue is None
        else:
            image = correct_binned_image(image)
        return xr.DataArray(
            image,
            attrs={
                **(arm[0] if arm else {}),
                "recorded_train_id": int(tid),
                "sweep_ns": sweep,
                "sweep_delay_ns": sweep_delay,
                "corrected": corrected,
                "calibration_issue": calibration_issue,
            },
        )

    def calibrated(self, image, timing):
        """Calibrate with frame-local sweep data and trigger-local laser delay."""
        attrs = image.attrs.copy()
        attrs.update(timing)
        image = image.assign_attrs(attrs)
        sweep = attrs["sweep_ns"]
        coefficients = self._calibration("timeAxisPolynomial", sweep)
        drive_pixel = self._calibration("pixDipole_0ns", sweep)
        delay = attrs.get("dipole_delay_ns")
        sweep_delay = attrs["sweep_delay_ns"]
        fel_offset = attrs.get("fel_offset_ns", 0.0)
        time = None
        if (
            attrs["corrected"]
            and coefficients is not None
            and drive_pixel is not None
            and delay is not None
            and sweep_delay is not None
            and np.isfinite([delay, sweep_delay, fel_offset]).all()
        ):
            time = time_axis_ns(
                image.shape[1],
                coefficients,
                dipole_zero_pixel=drive_pixel,
                dipole_delay_ns=delay,
                sweep_delay_ns=sweep_delay,
                fel_offset_ns=fel_offset,
            )
            xray_pixel = self.calibration.get("pixXray")
            if xray_pixel is not None:
                # Match recorded VISAR's independently calibrated FEL delay.
                polynomial = _time_polynomial(coefficients)
                attrs["fel_ns"] = float(
                    polynomial(xray_pixel) - polynomial(drive_pixel) - delay
                )
                image.attrs.update(attrs)
        space = None
        if attrs["corrected"] and "dx" in self.calibration:
            space = space_axis_um(image.shape[0], self.calibration["dx"])
        return image, time, space

    @View.Image_Reduce(name="{prefix}reference")
    def reference(self, result: "VISAR/association"):
        image = result["references"].get(self.camera)
        if image is not None:
            image, time, space = self.calibrated(image, {})
            return _display(image, self.downsample, time=time, space=space)

    @View.Image_Reduce(name="{prefix}shutterFrame")
    def shutter_frame(self, result: "VISAR/association"):
        image = result["shutter_frames"].get(self.camera)
        if image is not None:
            image, time, space = self.calibrated(image, {})
            return _display(image, self.downsample, time=time, space=space)

    @View.Compute_Reduce(name="{prefix}shotData", hidden=True)
    def shot_data(self, result: "VISAR/association"):
        for shot in reversed(result["shots"]):
            evidence = shot.frames.get(self.camera)
            if evidence is not None:
                shocks = shot.shock_times_ns if len(evidence.candidates_ns) else ()
                return evidence.payload, shocks

    @View.Image_Reduce(name="{prefix}shot")
    def shot(self, data: "{prefix}shotData"):
        (image, time, space), shocks = data
        return _display(
            image,
            self.downsample,
            time=time,
            space=space,
            breakout=float(shocks[0]) if len(shocks) else None,
        )

    @View.Scalar_Reduce(name="{prefix}trainId")
    def train_id(shot: "{prefix}shot"):
        return shot.attrs["recorded_train_id"]

    @View.Scalar_Reduce(name="{prefix}trigger")
    def trigger(shot: "{prefix}shot"):
        return shot.attrs["trigger_train_id"]

    @View.Scalar_Reduce(name="{prefix}triggerTrainId")
    def trigger_id(shot: "{prefix}shot"):
        return shot.attrs["trigger_train_id"]

    @View.Scalar_Reduce(name="{prefix}trainIdOffset")
    def offset(shot: "{prefix}shot"):
        return shot.attrs["train_id_offset"]

    @View.Scalar_Reduce(name="{prefix}xrayDelay")
    def xray_delay(shot: "{prefix}shot"):
        return shot.attrs.get("fel_ns")

    @View.Scalar_Reduce(name="{prefix}matchStatus")
    def match_status(self, result: "VISAR/association"):
        matches = [shot.matches[self.camera] for shot in result["shots"]]
        if matches:
            return "<br>".join(
                f"{match.trigger_id} {match.status} {list(match.candidate_ids)}"
                for match in matches
            )

    @View.Scalar_Reduce(name="{prefix}info")
    def info(shot: "{prefix}shot"):
        attrs = shot.attrs
        rows = [
            f"Run {attrs['run_id']}",
            f"Trigger train ID {attrs['trigger_train_id']}",
            f"Recorded train ID {attrs['recorded_train_id']}",
            f"Train ID offset {attrs['train_id_offset']:+}",
        ]
        if attrs.get("sample"):
            rows.append(f"Sample {escape(attrs['sample'])}")
        if attrs.get("calibration_issue"):
            rows.append(escape(attrs["calibration_issue"]))
        for key, label, unit in (
            ("dipole_energy_j", "DiPOLE energy", "J"),
            ("dipole_delay_ns", "DiPOLE delay", "ns"),
            ("sweep_ns", "Sweep time", "ns"),
            ("sweep_delay_ns", "Sweep delay", "ns"),
            ("fel_ns", "FEL delay", "ns"),
            ("etalon_thickness_mm", "Etalon thickness", "mm"),
            ("motor_displacement_mm", "Motor displacement", "mm"),
            ("sensitivity_m_per_s", "Sensitivity", "m/s"),
            ("temporal_delay_ns", "Temporal delay", "ns"),
            ("zero_delay_position_mm", "Zero delay position", "mm"),
        ):
            if attrs.get(key) is not None:
                rows.append(f"{label} {attrs[key]:.6g} {unit}")
        breakout = attrs.get("breakout_ns")
        if breakout is not None:
            rows.append(f"VISAR breakout {breakout:.3f} ns")
            if attrs.get("fel_ns") is not None:
                rows.append(f"Breakout − FEL {breakout - attrs['fel_ns']:+.3f} ns")
        return "<br>".join(rows)


class VISARCamera(StreakCamera):
    @View.Scalar_Reduce(name="{prefix}breakout")
    def breakout(shot: "{prefix}shot"):
        return shot.attrs.get("breakout_ns")

    @View.Scalar_Reduce(name="{prefix}breakoutMinusFEL")
    def breakout_minus_fel(fel: "{prefix}xrayDelay", breakout: "{prefix}breakout"):
        return breakout - fel

    @View.Compute(name="{prefix}armSettings", hidden=True)
    def arm_settings(
        etalon_thickness: "{arm}.etalonThickness" = None,
        motor_displacement: "{arm}.motorDisplacement" = None,
        sensitivity: "{arm}.sensitivity" = None,
        temporal_delay: "{arm}.temporalDelay" = None,
        zero_delay_position: "{arm}.zeroDelayPosition" = None,
    ):
        return {
            "etalon_thickness_mm": etalon_thickness,
            "motor_displacement_mm": motor_displacement,
            "sensitivity_m_per_s": sensitivity,
            "temporal_delay_ns": temporal_delay,
            "zero_delay_position_mm": zero_delay_position,
        }


class VISARShotViews(ViewGroup):
    """Resolve shot provenance and pooled shock times in Metro's reduce stage."""

    def __init__(self, cameras, windows, *, sample_source, replay_run=None):
        self.cameras = cameras
        self.windows = windows
        self.replay_run = replay_run
        self.run_id = None
        self.last_train_id = None
        self.stream = None
        self.run_windows = None
        self.fel_sequences = {}
        self.fel_max_offset = 0
        self.references = {}
        self.new_references = {}
        self.shutter_frames = {}
        super().__init__(sample_source=sample_source)

    @staticmethod
    def _reference_key(camera, frame):
        thickness = frame.attrs.get("etalon_thickness_mm")
        return (
            camera,
            frame.attrs["sweep_ns"],
            frame.shape,
            thickness if thickness is not None and np.isfinite(thickness) else None,
        )

    def _on_unclaimed(self, camera, train_id, evidence):
        frame = evidence.payload
        if frame.attrs["shutter_open"] is True:
            self.shutter_frames[camera] = frame
            return
        if (
            frame.attrs["shutter_open"] is not False
            or frame.attrs["exposed"]
            or not frame.attrs["corrected"]
            or frame.attrs["sweep_ns"] is None
            or not frame.values.any()
        ):
            return
        key = self._reference_key(camera, frame)
        if key not in self.references:
            detector = None if camera == "SOP" else ShockReference(frame, camera=camera)
            if detector is not None and not detector.usable:
                return
            self.references[key] = train_id, detector
            self.new_references[camera] = frame

    def _analyze(self, camera, evidence, timing):
        frame = evidence.payload
        tid = frame.attrs["recorded_train_id"]
        trigger_id = timing["trigger_train_id"]
        image, time, space = self.cameras[camera].calibrated(
            frame, {**timing, "train_id_offset": tid - trigger_id}
        )
        candidates = ()
        reference = self.references.get(self._reference_key(camera, frame))
        if reference is not None and reference[0] < min(tid, trigger_id):
            image.attrs["reference_train_id"] = reference[0]
            if reference[1] is not None and time is not None:
                candidates = reference[1].candidates(image.values, time)
        return FrameEvidence(candidates_ns=candidates, payload=(image, time, space))

    @View.Compute_Reduce(name="VISAR/association", hidden=True, skip_empty=False)
    def associate(
        self,
        tid: "internal#train_id",
        frames: "view#[by-name]*/frame" = None,
        run_id: RUN_NUMBER = None,
        dipole: DIPOLE_TRIGGER = None,
        fel: FEL_TRIGGER = None,
        fel_trains: FEL_TRAINS = None,
        shutter: SHUTTER = None,
        shutter_bits: SHUTTER_BITS = None,
        delay: DIPOLE_DELAY = None,
        energy: DIPOLE_ENERGY = None,
        extra_bunches: EXTRA_BUNCHES = None,
        rate: BUNCH_RATE = None,
        sample: "{sample_source}" = None,
    ):
        tid = int(tid)
        if self.replay_run is not None:
            run_id = self.replay_run
        if (
            run_id is None
            or self.last_train_id is not None
            and tid <= self.last_train_id
        ):
            return None
        self.last_train_id = tid
        run_id = int(run_id)
        if run_id != self.run_id:
            self.run_id = run_id
            self.references.clear()
            self.run_windows = self.windows(run_id)
            self.fel_max_offset = max(
                0,
                max(
                    (
                        window.max_offset
                        for windows in self.run_windows.values()
                        for window in windows
                    ),
                    default=0,
                ),
            )
            self.fel_sequences.clear()
            self.stream = ShotStream(
                self.run_windows,
                analyze=self._analyze,
                on_unclaimed=self._on_unclaimed,
            )
        self.new_references = {}
        self.shutter_frames = {}
        shutter_open = _shutter_open(shutter, shutter_bits)
        timing = {
            "run_id": run_id,
            "dipole_delay_ns": None if delay is None else float(delay),
            "fel_offset_ns": _laser_offset(extra_bunches, rate),
        }
        trigger_id = tid if dipole == tid else None
        trigger_timing = {
            **timing,
            "trigger_train_id": trigger_id,
            "dipole_energy_j": None if energy is None else float(energy),
            "sample": None if sample is None else _text(sample),
        }
        if fel is not None:
            start = int(fel)
            self.fel_sequences[start] = start + max(1, int(fel_trains or 1)) - 1
        self.fel_sequences = {
            start: end
            for start, end in self.fel_sequences.items()
            if end + self.fel_max_offset >= tid
        }

        observations = {}
        for name, frame in (frames or {}).items():
            camera = name.split("/", 1)[0]
            if camera not in self.cameras:
                continue
            # FEL camera tags can lag the PPU exposure. Exclude the whole tag
            # window of the active FEL sequence from reference eligibility.
            windows = self.run_windows[camera]
            exposed = (
                trigger_id is not None
                or any(
                    dipole is not None
                    and int(dipole) + window.min_offset
                    <= tid
                    <= int(dipole) + window.max_offset
                    for window in windows
                )
                or any(
                    start + min(0, window.min_offset)
                    <= tid
                    <= end + max(0, window.max_offset)
                    for start, end in self.fel_sequences.items()
                    for window in windows
                )
            )
            observations[camera] = FrameEvidence(
                payload=frame.assign_attrs(
                    **timing, shutter_open=shutter_open, exposed=exposed
                ),
            )
        shots = self.stream.advance(
            tid,
            trigger_id=trigger_id,
            frames=observations,
            trigger_payload=trigger_timing,
            run_id=run_id,
        )
        if shots or self.new_references or self.shutter_frames:
            return {
                "shots": shots,
                "references": self.new_references,
                "shutter_frames": self.shutter_frames,
            }

    @View.Vector_Reduce(name="VISAR/shockTimes")
    def shocks(result: "VISAR/association"):
        if result["shots"]:
            shot = result["shots"][-1]
            if len(shot.shock_times_ns):
                return xr.DataArray(
                    shot.shock_times_ns,
                    dims=["Shock"],
                    attrs={"trigger_train_id": shot.trigger_id, "units": "ns"},
                )

    @View.Scalar_Reduce(name="VISAR/triggerTrainId")
    def shot_trigger(result: "VISAR/association"):
        if result["shots"]:
            return result["shots"][-1].trigger_id

    @View.Scalar_Reduce(name="VISAR/breakout")
    def breakout(result: "VISAR/association"):
        if result["shots"]:
            return result["shots"][-1].breakout_ns

    @View.Scalar_Reduce(name="VISAR/shotSummary")
    def shot_summary(result: "VISAR/association"):
        rows = []
        for shot in result["shots"]:
            cameras = ", ".join(
                f"{name} {match.recorded_id if match.recorded_id is not None else match.status}"
                for name, match in shot.matches.items()
            )
            confirmed = ", ".join(f"{time:.3f}" for time in shot.shock_times_ns)
            suffix = f" · confirmed shocks {confirmed} ns" if confirmed else ""
            rows.append(f"Trigger {shot.trigger_id} · {cameras}{suffix}")
        if rows:
            return "<br>".join(rows)


def proposal_windows(proposal, run_id):
    """Inclusive camera tag offsets relative to the physical DiPOLE trigger."""
    if proposal == 11658:
        offsets = {
            "KEPLER1": (1, 1),
            "VISAR_2w": (0, 1),
            "VISAR_1w": (0, 2),
            "SOP": (0, 1),
        }
    elif proposal == 6659:
        offsets = {
            "KEPLER1": (1, 5),
            "KEPLER2": (3, 4),
            "SOP": (0, 1),
            "VISAR_1w": (20, 22) if run_id > 346 else (1, 2),
        }
    else:
        raise ValueError(f"Unsupported HED proposal {proposal}")
    return {camera: (OffsetWindow(*limits),) for camera, limits in offsets.items()}


def streak_views(
    proposal,
    calibration_file,
    *,
    channel="output",
    replay_run=None,
    camera_windows=None,
    sample_source=None,
):
    """Install the calibrated streak cameras and shot views for a proposal.

    `camera_windows` replaces the proposal defaults with a mapping from camera
    name to a sequence of inclusive ``OffsetWindow`` objects. For a new
    proposal, supply both `camera_windows` and `sample_source` along with the
    correct calibration TOML. `sample_source` is a Karabo property path.
    """
    if camera_windows is None:
        windows = partial(proposal_windows, proposal)
    else:
        configured = {name: tuple(limits) for name, limits in camera_windows.items()}

        def windows(_run_id):
            return configured

    if sample_source is None:
        sample_source = {
            6659: "COMP_HED_IA2_DLC/MDL/DlcSampleMover.sampleName",
            11658: "HED_PLAYGROUND/MDL/SamplePositionList_2.actualSampleName",
        }.get(proposal)
        if sample_source is None:
            raise ValueError(f"Set sample_source for HED proposal {proposal}")
    config = toml.load(calibration_file)
    cameras = {
        camera: (VISARCamera if camera != "SOP" else StreakCamera)(
            camera, {**config["global"], **config[camera]}, channel=channel
        )
        for camera in windows(0)
    }
    return VISARShotViews(
        cameras,
        windows,
        sample_source=sample_source,
        replay_run=replay_run,
    )
