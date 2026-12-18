"""Streak camera products and physical-shot association for Metro."""

# Metro interprets the annotations as data paths and injects Parameter.
# ruff: noqa: F821

from functools import lru_cache, partial
from html import escape
from numbers import Integral
from pathlib import Path

import numpy as np
import xarray as xr
from metropc.context import View, ViewGroup

from .daq import ACQUISITION, RUN_NUMBER
from .devices import VISAR_DEVICES
from .shot_summary import render_preshot, render_shot, render_varex
from .transfers import TRANSFER_TIMEOUT

DIPOLE_TRIGGER = "HED_PLAYGROUND/MDL/MASTER_TIMER_DIPOLE.sequenceStart"
EARLY_STREAK = "view#[by-name]VISAR/earlyStreak*"
FEL_TRIGGER = "HED_XTD6_PPU/MDL/PPU_TRIGGER.trainTrigger.sequenceStart"
FEL_TRAINS = "HED_XTD6_PPU/MDL/PPU_TRIGGER.trainTrigger.numberOfTrains"
DIPOLE_ENERGY = "APP_DIPOLE/MDL/DIPOLE_DIAGNOSTIC.energy2W"
DIPOLE_DELAY = "APP_DIPOLE/MDL/DIPOLE_TIMING.actualPosition"
EXTRA_BUNCHES = "APP_DIPOLE/MDL/DIPOLE_TIMING.addNbBunches"
BUNCH_RATE = "APP_DIPOLE/MDL/DIPOLE_TIMING.accRepRate"
SHUTTER = "HED_HPLAS_HET/SHUTTER/DIPOLE_PPU.isOpened"
SHUTTER_BITS = "HED_HPLAS_HET/SWITCH/DIPOLE_PPU_OPEN.hardwareStatusBitField"
STREAK_PERIOD_TRAINS = 20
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
    from dipole_analysis.visar.image import build_dewarp_maps

    return build_dewarp_maps(np.loadtxt(map_path, delimiter=","), shape)


class StreakDisplay(ViewGroup):
    """Camera geometry and calibrated axes shared by both trigger strategies."""

    downsample: Parameter = 4

    def __init__(self, camera, calibration, *, channel="output"):
        config = VISAR_DEVICES[camera]
        source, key = config["detector"]
        self.detector = f"{source.rsplit(':', 1)[0]}:{channel}[{key}]"
        self.camera = camera
        self.calibration = calibration
        self.fliplr = camera in ("VISAR_1w", "VISAR_2w")
        arm = {"arm": config["arm"]} if "arm" in config else {}
        super().__init__(
            prefix=f"{camera}/",
            detector=self.detector,
            control=config["ctrl"],
            timing=config["trigger"],
            **arm,
        )

    def _calibration(self, name, sweep):
        return self.calibration.get(name, {}).get(f"{sweep}ns")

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

    def prepare_frame(self, image, tid, sweep, sweep_delay, arm=None):
        # Camera observations remain eligible for matching even if calibration
        # is missing, so a second observation can still make a shot ambiguous.
        if np.ndim(image) != 2 or not image.size:
            return None
        calibration_issue = None
        try:
            image = self._correct(image, sweep)
        except ModuleNotFoundError as exc:
            if exc.name != "cv2":
                raise
            calibration_issue = "OpenCV is unavailable in the Metro worker"
        except OSError as exc:
            calibration_issue = str(exc)
        return xr.DataArray(
            image,
            attrs={
                **(arm[0] if arm else {}),
                "recorded_train_id": int(tid),
                "sweep_ns": sweep,
                "sweep_delay_ns": sweep_delay,
                "corrected": calibration_issue is None,
                "calibration_issue": calibration_issue,
            },
        )

    def _correct(self, image, sweep):
        from dipole_analysis.visar.devices import KEPLER_CAMERAS
        from dipole_analysis.visar.image import (
            correct_binned_image,
            correct_kepler_image,
        )

        if self.camera not in KEPLER_CAMERAS:
            return correct_binned_image(image)
        filename = self._calibration("transformationMaps", sweep)
        directory = self.calibration.get("dirTransformationMaps")
        if filename is None or directory is None:
            raise FileNotFoundError("No transformation map for this sweep")
        maps = _dewarp(Path(directory) / filename, image.shape)
        return correct_kepler_image(image, *maps)

    def calibrated(self, image, timing):
        """Calibrate with frame-local sweep data and trigger-local laser delay."""
        from dipole_analysis.visar.axes import (
            _time_polynomial,
            space_axis_um,
            time_axis_ns,
        )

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

    def _display(self, image, time, space, *, breakout=None):
        from dipole_analysis.visar.devices import KEPLER_CAMERAS

        downsample = max(1, self.downsample)
        attrs = image.attrs.copy()
        vlines = {}
        fel = attrs.get("fel_ns")
        if time is not None and fel is not None and np.isfinite(fel):
            vlines[fel] = f"FEL ({fel:.3f} ns)"
        if time is not None and breakout is not None:
            # Metro anchors every vertical-line label at the top of the image.
            first_row = vlines.get(breakout, "") + "\n" if vlines else ""
            vlines[breakout] = f"{first_row}VISAR breakout ({breakout:.3f} ns)"
            attrs["breakout_ns"] = breakout
        if vlines:
            attrs["vlines"] = vlines
        dims = (
            "Distance [um]" if space is not None else "Row [px]",
            "Time [ns]" if time is not None else "Column [px]",
        )
        rows = np.arange(image.shape[0]) if space is None else space
        cols = np.arange(image.shape[1]) if time is None else time
        pixels = image.values
        if self.camera in KEPLER_CAMERAS and attrs["corrected"]:
            from dipole_analysis.visar.image import _nonzero_slices

            # Crop only the display, keeping the full grid for shock detection.
            y, x = _nonzero_slices(pixels)
            pixels, rows, cols = pixels[y, x], rows[y], cols[x]
        return xr.DataArray(
            pixels[::downsample, ::downsample],
            dims=dims,
            coords={dims[0]: rows[::downsample], dims[1]: cols[::downsample]},
            attrs=attrs,
        )


class StreakCamera(StreakDisplay):
    rot90: Parameter = 1
    fliplr: Parameter = False
    flipud: Parameter = False

    @View.Image(name="{prefix}rawData")
    def raw(self, image: "{detector}"):
        if np.ndim(image) == 2:
            data = np.rot90(image, self.rot90)
            if self.flipud:
                data = np.flipud(data)
            return np.fliplr(data) if self.fliplr else data

    @View.Compute(name="{prefix}frame", hidden=True, skip_empty=False)
    def frame(
        self,
        image: "{detector}",
        tid: "internal#train_id",
        sweep: "{prefix}sweepTime" = None,
        sweep_delay: "{prefix}sweepDelay" = None,
        arm: "view#[by-index]{prefix}armSettings*" = None,
    ):
        return self.prepare_frame(image, tid, sweep, sweep_delay, arm)

    @View.Image_Reduce(name="{prefix}reference")
    def reference(self, result: "VISAR/association"):
        image = result["references"].get(self.camera)
        if image is not None:
            return self._display(*self.calibrated(image, {}))

    @View.Image_Reduce(name="{prefix}shutterFrame")
    def shutter_frame(self, result: "VISAR/association"):
        image = result["shutter_frames"].get(self.camera)
        if image is not None:
            return self._display(*self.calibrated(image, {}))

    @View.Compute_Reduce(name="{prefix}shotData", hidden=True)
    def shot_data(self, result: "VISAR/association"):
        for shot in reversed(result["shots"]):
            evidence = shot.frames.get(self.camera)
            if evidence is not None:
                shocks = shot.shock_times_ns if len(evidence.candidates_ns) else ()
                return evidence.payload, shocks

    @View.Image_Reduce(name="{prefix}shot")
    def shot(self, data: "{prefix}shotData"):
        payload, shocks = data
        breakout = float(shocks[0]) if len(shocks) else None
        return self._display(*payload, breakout=breakout)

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
            f"Trigger train ID {attrs['trigger_train_id']}",
            f"Recorded train ID {attrs['recorded_train_id']}",
            f"Train ID offset {attrs['train_id_offset']:+}",
        ]
        if attrs["run_id"] is not None:
            rows.insert(0, f"Run {attrs['run_id']}")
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

    font_size_pt: Parameter = 24

    def __init__(
        self,
        cameras,
        windows,
        *,
        profiles,
        sample_source,
        replay_run=None,
        replay=False,
        reorder_streaks=False,
    ):
        self.cameras = cameras
        self.windows = windows
        self.profile_offsets = {profile.scope: profile.offsets for profile in profiles}
        self.replay_run = replay_run
        self.replay = replay or replay_run is not None
        self.run_id = None
        self.last_train_id = None
        self.last_sequence_id = None
        self.early_frames = None
        self.reorder_streaks = reorder_streaks
        self.streak_buffer = {}
        self.offset_train = None
        self.offset_status = None
        self.pending_shots = ()
        self.stream = None
        self.profile_streams = {}
        self.run_windows = None
        self.fel_sequences = {}
        self.fel_max_offset = 0
        self.references = {}
        self.new_references = {}
        self.shutter_frames = {}
        self.summary = None
        self.varex_summary = {}
        super().__init__(prefix="info/VISAR/", sample_source=sample_source)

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
        from dipole_analysis.visar.shock import ShockReference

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
        from dipole_analysis.visar.metro_stream import FrameEvidence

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

    @View.Compute_Reduce(name="VISAR/earlyStreak", hidden=True)
    def early_streak(
        self,
        tid: "internal#train_id",
        dipole: DIPOLE_TRIGGER,
        frames: "view#[by-name]*/frame",
    ):
        # PATIENT releases trains in first-input order. A streak camera can
        # introduce T+1 before either VAREX panel has introduced T.
        if (
            not self.replay
            and frames
            and dipole > 0
            and tid == int(dipole) + 1
            and (self.last_train_id is None or self.last_train_id < dipole)
        ):
            return True

    @View.Compute_Reduce(name="VISAR/association", hidden=True, skip_empty=False)
    def associate(
        self,
        tid: "internal#train_id",
        sequence_id: "internal#sequence_id" = None,
        frames: "view#[by-name]*/frame" = None,
        waveforms: "view#[by-name]DiPOLE/*/waveform" = None,
        run_id: RUN_NUMBER = None,
        daq: ACQUISITION = None,
        early: "VISAR/earlyStreak" = None,
        timeout: TRANSFER_TIMEOUT = None,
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
        from dipole_analysis.visar import OffsetWindow
        from dipole_analysis.visar.metro_stream import FrameEvidence, ShotStream

        tid = int(tid)
        if self.replay_run is not None:
            run_id = self.replay_run
        if self.replay and sequence_id is not None:
            # The file runner advances sequence IDs even when train IDs wrap.
            if (
                self.last_sequence_id is not None
                and sequence_id <= self.last_sequence_id
            ):
                return None
            self.last_sequence_id = sequence_id
        if run_id is None:
            if not self.replay:
                return None
            run_id = self.run_id
        if early:
            self.early_frames = (run_id, tid, frames, waveforms)
            return None
        rewind = self.last_train_id is not None and tid < self.last_train_id
        if tid == self.last_train_id or (rewind and not self.replay):
            return None
        run_id = None if run_id is None else int(run_id)
        daq_snapshot = (daq or {}).get("DAQ/acquisition")
        acquisition = daq_snapshot.acquisition if daq_snapshot else None
        new_acquisition = acquisition is not None and tid == acquisition[2]
        if new_acquisition:
            self.early_frames = None
        if self.stream is None or run_id != self.run_id or rewind or new_acquisition:
            self.run_id = run_id
            self.last_train_id = None
            self.streak_buffer.clear()
            self.offset_train = None
            self.offset_status = None
            self.pending_shots = ()
            self.references.clear()
            self.summary = None
            self.varex_summary.clear()
            self.run_windows = {
                camera: tuple(OffsetWindow(**spec) for spec in specs)
                for camera, specs in self.windows(run_id).items()
            }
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
            # Scope readout delays must not hold up the camera outputs.
            self.profile_streams = {
                scope: ShotStream({scope: (OffsetWindow(*limits),)})
                for scope, limits in self.profile_offsets.items()
            }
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
        # A streak arriving ahead of earlier trains must not expire their
        # FEL exposure exclusions before those frames can be classified.
        through = tid if self.last_train_id is None else self.last_train_id
        self.fel_sequences = {
            start: end
            for start, end in self.fel_sequences.items()
            if end + self.fel_max_offset >= through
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
        shots, profile_shots = (), {}
        for train in self._ordered_streaks(
            tid, observations, waveforms, trigger_id, trigger_timing
        ):
            more_shots, more_profiles = self._advance(*train)
            shots += more_shots
            profile_shots.update(more_profiles)
            if self.early_frames is None:
                continue
            early_run, early_tid, early_frames, early_waveforms = self.early_frames
            if run_id != early_run or self.last_train_id >= early_tid - 1:
                self.early_frames = None
            if (
                run_id == early_run
                and self.last_train_id == trigger_id == early_tid - 1
            ):
                # The trigger may follow several other trains in the same
                # PATIENT batch. Only release the frames on their own trigger.
                observations = {
                    name.split("/", 1)[0]: FrameEvidence(
                        payload=frame.assign_attrs(
                            **timing, exposed=True, shutter_open=shutter_open
                        )
                    )
                    for name, frame in early_frames.items()
                    if name.split("/", 1)[0] in self.cameras
                }
                more_shots, more_profiles = self._advance(
                    early_tid, observations, early_waveforms
                )
                shots += more_shots
                profile_shots.update(more_profiles)

        # Metro runs reduce on late events, then suppresses the entire output.
        # Keep finalized shots until an event can carry them to subscribers.
        shots = self.pending_shots + shots
        self.pending_shots = shots if timeout else ()
        if timeout:
            return None
        if shots or profile_shots or self.new_references or self.shutter_frames:
            return {
                "shots": shots,
                "profile_shots": profile_shots,
                "references": self.new_references,
                "shutter_frames": self.shutter_frames,
            }

    def _ordered_streaks(self, tid, frames, waveforms, trigger_id, timing):
        train = tid, frames, waveforms, trigger_id, timing
        if not self.reorder_streaks:
            yield train
            return

        # A worker correcting KEPLER1 can finish after several trains without
        # streak data. Advancing even once past T+1 loses both offset cameras.
        # Only store VISAR inputs, never the VAREX panels or the whole event.
        pending = self.streak_buffer
        pending.setdefault(tid, train)
        latest = max(pending)
        while pending:
            first = min(pending)
            _, images, _, trigger, _ = pending[first]
            if self.early_frames is not None:
                early_run, early_tid, *_ = self.early_frames
                if (
                    early_run == self.run_id
                    and first > early_tid - 1
                    and latest < early_tid + STREAK_PERIOD_TRAINS
                    and trigger_id is None
                ):
                    return
            expected = self.offset_train
            if expected is not None:
                if first > expected:
                    # Bound the wait to one camera cycle. This does not change
                    # the configured range of eligible camera train IDs.
                    if latest < expected + STREAK_PERIOD_TRAINS and trigger_id is None:
                        return
                    self.offset_status = (
                        expected - 1,
                        f"Train {expected} did not arrive",
                    )
                elif not images:
                    self.offset_status = (
                        expected - 1,
                        f"Train {expected} had no streak frames",
                    )
                elif latest > expected:
                    self.offset_status = (
                        expected - 1,
                        f"Late train {expected} recovered",
                    )
                self.offset_train = None
            elif (
                first == latest
                and images
                and trigger is None
                and self.last_train_id is not None
                and first > self.last_train_id + 1
            ):
                # PATIENT can deliver the next HAM train before the rest of
                # the current batch. Leave it queued until the gap closes.
                return
            yield pending.pop(first)
            # If T+1 came first, the caller has already released it on T.
            if (
                trigger is not None
                and self.last_train_id == trigger
                and any(
                    window.min_offset <= 1 <= window.max_offset
                    for windows in self.run_windows.values()
                    for window in windows
                )
            ):
                self.offset_train = trigger + 1

    def _advance(self, tid, frames, waveforms, trigger_id=None, trigger_timing=None):
        from dipole_analysis.visar.metro_stream import FrameEvidence

        self.last_train_id = tid
        shots = self.stream.advance(
            tid,
            trigger_id=trigger_id,
            frames=frames,
            trigger_payload=trigger_timing,
            run_id=self.run_id,
        )
        profile_shots = {}
        for scope, stream in self.profile_streams.items():
            waveform = (waveforms or {}).get(f"{scope}/waveform")
            captures = (
                {} if waveform is None else {scope: FrameEvidence(payload=waveform)}
            )
            matches = stream.advance(
                tid, trigger_id=trigger_id, frames=captures, run_id=self.run_id
            )
            if matches:
                profile_shots[scope] = matches[-1]
        return shots, profile_shots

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
    def shot_summary(self, result: "VISAR/association"):
        rows = []
        for shot in result["shots"]:
            cameras = ", ".join(
                f"{name} {match.recorded_id if match.recorded_id is not None else match.status}"
                for name, match in shot.matches.items()
            )
            confirmed = ", ".join(f"{time:.3f}" for time in shot.shock_times_ns)
            suffix = f" · confirmed shocks {confirmed} ns" if confirmed else ""
            if self.offset_status and self.offset_status[0] == shot.trigger_id:
                suffix += f" · {self.offset_status[1]}"
            rows.append(f"Trigger {shot.trigger_id} · {cameras}{suffix}")
        if rows:
            return "<br>".join(rows)

    @View.Scalar_Reduce(name="info/VISAR", skip_empty=False)
    def shot_info(
        self,
        result: "VISAR/association" = None,
        xrd: "view#[by-name]VAREX/shotInfo*" = None,
        preshot: "view#[by-name]VISAR/preshotData*" = None,
    ):
        updated = bool(result and result["shots"])
        if updated:
            shot = result["shots"][-1]
            self.summary = (
                shot.trigger_id,
                render_shot(shot, font_size_pt=self.font_size_pt),
            )
        elif preshot:
            preview = preshot["VISAR/preshotData"]
            tid = preview.timing["trigger_train_id"]
            if self.summary is None or tid >= self.summary[0]:
                self.summary = (
                    tid,
                    render_preshot(preview.timing, preview.status, self.font_size_pt),
                )
                updated = True
        if self.summary is None and not xrd:
            return None

        visible_id = self.summary[0] if self.summary is not None else 0
        info = (xrd or {}).get("VAREX/shotInfo")
        if (
            info is not None
            and info["run_number"] == self.run_id
            and info["train_id"] >= visible_id
        ):
            self.varex_summary[info["train_id"]] = info
            updated |= info["train_id"] == visible_id
        if self.summary is not None and updated:
            self.varex_summary = {
                tid: data
                for tid, data in self.varex_summary.items()
                if tid >= visible_id
            }
            info = self.varex_summary.get(visible_id)
            html = self.summary[1]
            if info is not None:
                html += render_varex(info, font_size_pt=self.font_size_pt)
            return html


def trigger_views(*, fel_trigger=FEL_TRIGGER):
    """Expose the physical triggers and DiPOLE readbacks in Metro."""

    @View.Scalar(name="triggerFEL")
    def ppu_trigger(sequence_start: fel_trigger, tid: "internal#train_id"):
        if sequence_start == tid:
            return int(tid)

    @View.Scalar(name="triggerDipole")
    def dpu_trigger(sequence_start: DIPOLE_TRIGGER, tid: "internal#train_id"):
        if sequence_start == tid:
            return int(tid)

    @View.Scalar(name="dipoleEnergy")
    def dipole_energy(energy: DIPOLE_ENERGY):
        return float(energy)

    @View.Scalar(name="dipoleDelay")
    def dipole_delay(delay: DIPOLE_DELAY):
        return float(delay)


def offset_window(min_offset, max_offset, *, first_trigger=None, last_trigger=None):
    """Declare a train offset window without importing the worker library."""
    for value in (min_offset, max_offset):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError("Train offsets must be integers")
    if min_offset > max_offset:
        raise ValueError("min_offset must be less than or equal to max_offset")
    return {
        "min_offset": min_offset,
        "max_offset": max_offset,
        "first_trigger": first_trigger,
        "last_trigger": last_trigger,
    }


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
    return {camera: (offset_window(*limits),) for camera, limits in offsets.items()}


def load_calibration(calibration_file):
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import toml

        return toml.load(calibration_file)

    with open(calibration_file, "rb") as file:
        return tomllib.load(file)


def streak_views(
    proposal,
    calibration_file,
    *,
    channel="output",
    replay_run=None,
    replay=False,
    camera_windows=None,
    sample_source=None,
    profiles=(),
    reorder_streaks=False,
):
    """Install the calibrated streak cameras and shot views for a proposal.

    `camera_windows` replaces the proposal defaults with a mapping from camera
    name to a sequence of inclusive ``offset_window`` declarations. For a new
    proposal, pass None for `proposal` and supply both `camera_windows` and
    the Karabo property path `sample_source`. With `calibration_file=None`,
    frames use pixel coordinates.
    Set `replay` for a single recorded run without a DAQ run number.
    Pass instantiated DiPOLE `profiles` to associate their traces with shots.
    Set `reorder_streaks` for live camera trains that can overtake a batch.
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
    config = (
        load_calibration(calibration_file) if calibration_file is not None else None
    )
    cameras = {
        camera: (VISARCamera if camera != "SOP" else StreakCamera)(
            camera,
            {} if config is None else {**config["global"], **config[camera]},
            channel=channel,
        )
        for camera in windows(0)
    }
    return VISARShotViews(
        cameras,
        windows,
        profiles=profiles,
        sample_source=sample_source,
        replay_run=replay_run,
        replay=replay,
        reorder_streaks=reorder_streaks,
    )
