"""Metro views for the two-panel VAREX setup at HED."""

# Metro resolves the annotations as detector, control and view paths.
# ruff: noqa: F821

import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from weakref import finalize

import numpy as np
import xarray as xr
from metropc.context import View, ViewGroup

from .daq import ACQUISITION, PROPOSAL_NUMBER, RUN_NUMBER
from .devices import VAREX_SOURCES
from .transfers import TRANSFER_TIMEOUT
from .visar import (
    DIPOLE_TRIGGER,
    EARLY_STREAK,
    FEL_TRAINS,
    FEL_TRIGGER,
    SHUTTER,
    SHUTTER_BITS,
    _shutter_open,
    _text,
)

MASTER_PPU = "HED_PLAYGROUND/MDL/MASTER_TIMER_PPU.sequenceStart"
SAMPLE = "COMP_HED_IA2_DLC/MDL/DlcSampleMover.sampleName"
PANEL1_DA = "HED_DAQ_DATA/VAREX/1:output"
PANEL2_DA = "HED_DAQ_DATA/VAREX/2:output"
_Q = "q [Å⁻¹]"
_AZIMUTH = "Azimuth [°]"
_PIXELS = ("Row [px]", "Column [px]")
log = logging.getLogger(__name__)


def _varex_shutter_open(is_open, bits):
    # The live switch can stay at 34 while the recorded shutter reports closed.
    if is_open in (True, False):
        return bool(is_open)
    return _shutter_open(None, bits)


def _attrs(result):
    return {
        "proposal": result.proposal,
        "train_id": result.train_id,
        "run_number": result.run_number,
        "kind": result.kind,
        "sample": result.sample,
    }


def _panel_status(result):
    fallback = getattr(result, "fallback_panels", ())
    return ", ".join(
        f"{name} {panel.status} ({len(panel.dark_train_ids)} "
        f"{'fallback ' if name in fallback else ''}darks)"
        for name, panel in result.panels.items()
    )


def _panel_image(result, detector, downsample):
    panel = result.panels[detector]
    if panel.image is not None:
        step = max(1, downsample)
        return xr.DataArray(
            panel.image[::step, ::step],
            dims=_PIXELS,
            coords={
                dim: np.arange(0, size, step)
                for dim, size in zip(_PIXELS, panel.image.shape)
            },
            name=detector,
            attrs={
                **_attrs(result),
                "units": "counts",
                "dark_train_ids": panel.dark_train_ids,
            },
        )


def _curve(values, q, name, attrs, units="counts"):
    # The Metro client transports dimension names but drops coordinate attributes.
    return xr.DataArray(
        values,
        dims=_Q,
        coords={_Q: q},
        name=name,
        attrs={**attrs, "units": units},
    )


def _cake_image(result, field, name, units):
    cake = result.cake
    if cake is not None:
        return xr.DataArray(
            getattr(cake, field),
            dims=(_AZIMUTH, _Q),
            coords={_AZIMUTH: cake.azimuthal, _Q: cake.radial},
            name=name,
            attrs={**_attrs(result), "units": units},
        )


class _ExposureViews(ViewGroup):
    """Select and display products belonging to one physical exposure role."""

    def __init__(self, kind, varex):
        self.kind = kind
        self.varex = varex
        self.last_preview = -1
        super().__init__(prefix=f"VAREX/{kind}/")

    @View.Compute_Reduce(name="{prefix}measurement", hidden=True)
    def measurement(self, analysis: "VAREX/analysis"):
        result, _ = analysis
        if result.kind == self.kind:
            return result

    @View.Compute_Reduce(name="{prefix}panelData", hidden=True, skip_empty=False)
    def panel_data(
        self, result: "{prefix}measurement" = None, timeout: TRANSFER_TIMEOUT = None
    ):
        if self.kind != "preshot" or self.varex.replay_run is not None:
            return result
        # A fallback preshot can be displayed before its integration finishes.
        # Don't publish it twice or overwrite it with an older queued result.
        if self.varex.previews and not timeout:
            preview = self.varex.previews.popleft()
            self.last_preview = preview.train_id
            return preview
        if result is not None and result.train_id > self.last_preview:
            return result

    @View.Scalar_Reduce(name="{prefix}trainId")
    def train_id(result: "{prefix}panelData"):
        return result.train_id

    @View.Scalar_Reduce(name="{prefix}runNumber")
    def run_number(result: "{prefix}panelData"):
        return result.run_number

    @View.Scalar_Reduce(name="{prefix}status")
    def status(result: "{prefix}panelData"):
        return _panel_status(result)

    @View.Image_Reduce(name="{prefix}varex1")
    def varex1(self, result: "{prefix}panelData"):
        return _panel_image(result, "VAREX1", self.varex.downsample)

    @View.Image_Reduce(name="{prefix}varex2")
    def varex2(self, result: "{prefix}panelData"):
        return _panel_image(result, "VAREX2", self.varex.downsample)

    @View.Image_Reduce(name="{prefix}projection")
    def projection(result: "{prefix}measurement"):
        if result.projected is not None:
            return xr.DataArray(
                result.projected,
                dims=_PIXELS,
                name="Virtual detector",
                attrs={**_attrs(result), "units": "counts"},
            )

    @View.Image_Reduce(name="{prefix}cake")
    def cake(result: "{prefix}measurement"):
        return _cake_image(result, "intensity", "Intensity", "counts")

    @View.Image_Reduce(name="{prefix}cakeCount")
    def cake_count(result: "{prefix}measurement"):
        return _cake_image(result, "count", "Contributing pixels", "pixels")

    @View.Vector_Reduce(name="{prefix}intensity")
    def intensity(result: "{prefix}measurement"):
        line = result.lineout
        if line is not None:
            return _curve(line.intensity, line.radial, "Intensity", _attrs(result))

    @View.Vector_Reduce(name="{prefix}count")
    def count(result: "{prefix}measurement"):
        line = result.lineout
        if line is not None:
            return _curve(
                line.count, line.radial, "Contributing pixels", _attrs(result), "pixels"
            )

    @View.Vector_Reduce(name="{prefix}sigma")
    def sigma(result: "{prefix}measurement"):
        line = result.lineout
        if line is not None:
            return _curve(line.sigma, line.radial, "Sigma", _attrs(result))


class VAREX(ViewGroup):
    """Publish run-local VAREX exposures in Metro's ordered reduce stage.

    Live frames arrive via the configured DA routes or directly from the cameras. The
    reducer snapshots each exposure and publishes completed integrations on
    subsequent trains. With replay_run set, results are delivered on the
    recorded exposure's own event.
    """

    downsample: Parameter = 4

    def __init__(
        self,
        calibration_file,
        *,
        replay_run=None,
        proposal=0,
        sample_source=SAMPLE,
        direct=False,
        show_preshots=False,
        panel1_da=PANEL1_DA,
        panel2_da=PANEL2_DA,
    ):
        self.show_preshots = show_preshots
        self.replay_run = replay_run
        self.proposal = proposal
        self.last_replay_sequence = None
        self.last_daq = None
        self.late_preshots = 0
        self.preshot_status = "No preshot observed"
        self.shot_status = "No shot observed"
        self.calibration_file = calibration_file
        self.worker = None
        self.pending = deque()
        self.previews = deque()

        def panel_path(name, da):
            source = VAREX_SOURCES[name]
            if replay_run is not None:
                return f"{source}[data.image.pixels]"
            if direct:
                return f"{source.rsplit(':', 1)[0]}:output[data.image.pixels]"
            return f"{source}[data.image.pixels]@{da}"

        super().__init__(
            prefix="VAREX/",
            panel1=panel_path("VAREX1", panel1_da),
            panel2=panel_path("VAREX2", panel2_da),
            sample_source=sample_source,
        )
        _ExposureViews("preshot", self)
        _ExposureViews("shot", self)

    @cached_property
    def stream(self):
        # Only workers have the analysis dependencies. Keep the stream local
        # so a context reload also replaces the train selection code.
        from .xrd_stream import XRDStream

        return XRDStream(self.calibration_file, proposal=self.proposal)

    @View.Compute_Reduce(name="VAREX/event", hidden=True, skip_empty=False)
    def analyze(
        self,
        tid: "internal#train_id",
        context: "internal#context",
        sequence_id: "internal#sequence_id" = None,
        panel1: "{panel1}" = None,
        panel2: "{panel2}" = None,
        proposal_number: PROPOSAL_NUMBER = None,
        run_number: RUN_NUMBER = None,
        daq: ACQUISITION = None,
        early: EARLY_STREAK = None,
        timeout: TRANSFER_TIMEOUT = None,
        dipole_start: DIPOLE_TRIGGER = None,
        fel_start: MASTER_PPU = None,
        ppu_start: FEL_TRIGGER = None,
        ppu_count: FEL_TRAINS = None,
        shutter: SHUTTER = None,
        shutter_bits: SHUTTER_BITS = None,
        sample: "{sample_source}" = None,
    ):
        if self.replay_run is not None:
            # A full-size integration can queue later recorded trains for several
            # seconds. Preserve their outputs, including other instruments' views.
            context.max_transfer_time = float("inf")
            if sequence_id is not None:
                # The file runner advances sequence IDs when train IDs wrap.
                if (
                    self.last_replay_sequence is not None
                    and sequence_id <= self.last_replay_sequence
                ):
                    return None
                self.last_replay_sequence = sequence_id
                if (
                    self.stream.last_train_id is not None
                    and tid < self.stream.last_train_id
                ):
                    self.stream.reset()
                    self.preshot_status = "No preshot observed"
                    self.shot_status = "No shot observed"
        if (timeout or {}).get("Metro/transferTimeout") == "pool":
            return None
        if early and fel_start != tid:
            # Do not advance past T or use its following frame as a prior dark.
            self.shot_status = f"Waiting for shot {dipole_start} (received {tid} first)"
            return None
        run = self.replay_run if self.replay_run is not None else run_number
        daq_snapshot = (daq or {}).get("DAQ/acquisition")
        if daq_snapshot is not None:
            self.last_daq = daq_snapshot
        acquisition = daq_snapshot.acquisition if daq_snapshot else None
        previous = self.stream.last_train_id
        waiting = self.stream.waiting_for_preshot
        exposure = self.stream.capture(
            run,
            int(tid),
            proposal=self.proposal if self.replay_run is not None else proposal_number,
            new_acquisition=acquisition is not None and tid == acquisition[2],
            panel1=panel1,
            panel2=panel2,
            dipole_start=dipole_start,
            fel_start=fel_start,
            # The downstream PPU sequence only excludes exposed frames from darks.
            ppu_start=ppu_start,
            ppu_count=ppu_count,
            shutter_open=_varex_shutter_open(shutter, shutter_bits),
            sample="-" if sample is None else _text(sample),
        )
        pending_preshot = self.stream.waiting_for_preshot
        if waiting is not None and pending_preshot is None and tid != waiting:
            self.preshot_status = (
                f"Missed preshot {waiting} (no match before train {tid})"
            )
        if exposure is not None and exposure.kind == "shot":
            self.shot_status = (
                f"Run {run} captured shot {tid} · {_panel_status(exposure)}"
            )
        elif exposure is not None and exposure.kind == "preshot":
            self.preshot_status = (
                f"Run {run} captured preshot {tid} · {_panel_status(exposure)}"
            )
            if previous is not None and tid < previous:
                # DAQ ignores out-of-order events. The publisher checks the
                # proposal, run and first train against this acquisition.
                daq_snapshot = self.last_daq
                self.late_preshots += 1
                self.preshot_status += f" · arrived after train {previous}"
        elif waiting is not None and tid == waiting:
            self.preshot_status = (
                f"Rejected late preshot {tid} · run {run} · proposal {proposal_number}"
                f" · DiPOLE {dipole_start}"
            )
        elif exposure is None and (previous is None or previous < tid):
            if dipole_start == tid:
                self.shot_status = f"Skipped shot {tid} (no run number)"
            elif (
                previous is not None
                and dipole_start is not None
                and previous < dipole_start < tid
            ):
                self.shot_status = (
                    f"Missed shot {dipole_start} (train gap {previous} to {tid})"
                )
            if fel_start == tid and dipole_start != tid:
                self.preshot_status = f"Skipped preshot {tid} (no run number)"
            elif pending_preshot is not None and pending_preshot != waiting:
                self.preshot_status = (
                    f"Waiting for preshot {pending_preshot}"
                    f" (train gap {previous} to {tid})"
                )

        if self.replay_run is not None:
            if exposure is not None:
                return self.stream.analyze(exposure), None
            return None

        if exposure is not None:
            if exposure.fallback_panels:
                self.previews.append(exposure)
            if self.worker is None:
                self.worker = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="varex"
                )
                # Context reloads retire their pending jobs. An already-running
                # integration can finish using the old context's own state.
                finalize(self, self.worker.shutdown, wait=False, cancel_futures=True)
            future = self.worker.submit(self.stream.analyze, exposure)
            # The DAQ may have stopped or changed runs by the time this finishes.
            self.pending.append(
                (exposure.run_number, exposure.train_id, future, daq_snapshot)
            )

        # A late reducer still receives the exposure but Metro discards its output.
        if not timeout and self.pending and self.pending[0][2].done():
            run, tid, future, capture_daq = self.pending.popleft()
            try:
                return future.result(), capture_daq
            except Exception as exc:
                log.exception("VAREX analysis failed for run %s, train %s", run, tid)
                return f"Run {run}, train {tid}: {exc}"

    @View.Scalar_Reduce(name="VAREX/triggerStatus", skip_empty=False)
    def trigger_status(
        self,
        tid: "internal#train_id",
        _event: "VAREX/event" = None,
        run: RUN_NUMBER = None,
        ppu: MASTER_PPU = None,
        dipole: DIPOLE_TRIGGER = None,
    ):
        if self.replay_run is not None:
            run = self.replay_run
        return (
            f"Run {run} · train {tid} · Master PPU {ppu} · DiPOLE {dipole}<br>"
            f"{self.preshot_status}<br>{self.shot_status}<br>"
            f"Late preshots recovered since reload · {self.late_preshots}"
        )

    @View.Scalar_Reduce(name="VAREX/darkStatus", skip_empty=False)
    def dark_status(
        self,
        tid: "internal#train_id",
        _event: "VAREX/event" = None,
        panel1: "{panel1}" = None,
        panel2: "{panel2}" = None,
        shutter: SHUTTER = None,
        shutter_bits: SHUTTER_BITS = None,
    ):
        """Report incoming frames and the last dark update, even between shots."""
        # The optional event dependency puts this after capture on every train.
        opened = _varex_shutter_open(shutter, shutter_bits)
        state = {True: "open", False: "closed", None: "unknown"}[opened]
        rows = [
            f"Train {tid} · shutter {state} (isOpened={shutter}, switch={shutter_bits})"
        ]
        for name, frame in (("VAREX1", panel1), ("VAREX2", panel2)):
            ids = self.stream.darks[name].ids
            last = f"last dark {ids[-1]}" if ids else "no dark"
            fallback = self.stream.fallback_darks.get(name)
            if fallback is not None and fallback.ids:
                last = f"last fallback dark {fallback.ids[-1]}"
            if frame is None or not np.size(frame):
                incoming = "missing frame"
            elif np.ndim(frame) != 2:
                incoming = "invalid frame"
            else:
                incoming = "frame received"
            rows.append(f"{name} {incoming}, {last}")
        return "<br>".join(rows)

    @View.Compute_Reduce(name="VAREX/analysis", hidden=True)
    def measurement(event: "VAREX/event"):
        if not isinstance(event, str):
            analysis, _ = event
            return analysis

    @View.Scalar_Reduce(name="VAREX/analysisError")
    def analysis_error(event: "VAREX/event"):
        if isinstance(event, str):
            return event

    @View.Compute_Reduce(name="VAREX/shotInfo", hidden=True)
    def shot_info(self, analysis: "VAREX/analysis"):
        result, fit = analysis
        if result.kind == "shot" or self.show_preshots:
            return {
                **_attrs(result),
                "status": _panel_status(result),
                "preshot_train_id": fit.preshot_id if fit is not None else None,
                "multiplier": fit.fraction if fit is not None else None,
            }

    @View.Scalar_Reduce(name="VAREX/shockFraction")
    def shock_fraction(analysis: "VAREX/analysis"):
        _, fit = analysis
        if fit is not None:
            return fit.fraction

    @View.Vector_Reduce(name="VAREX/scaledPreshot")
    def scaled_preshot(analysis: "VAREX/analysis"):
        result, fit = analysis
        if fit is not None:
            return _curve(
                fit.fraction * fit.preshot.intensity,
                fit.preshot.radial,
                "Scaled preshot",
                {
                    **_attrs(result),
                    "preshot_train_id": fit.preshot_id,
                    "shot_train_id": fit.shot_id,
                    "multiplier": fit.fraction,
                },
            )

    @View.Vector_Reduce(name="VAREX/shotVsScaledPreshot")
    def shot_vs_scaled_preshot(
        shot: "VAREX/shot/intensity", scaled: "VAREX/scaledPreshot"
    ):
        return xr.concat(
            (shot, scaled),
            dim=xr.IndexVariable("Trace", ["Shot", "Scaled preshot"]),
            join="exact",
        ).assign_attrs(scaled.attrs, ylabel="Intensity [counts]")

    @View.Vector_Reduce(name="VAREX/difference")
    def difference(analysis: "VAREX/analysis", scaled: "VAREX/scaledPreshot"):
        result, _ = analysis
        return _curve(
            result.lineout.intensity - scaled.values,
            result.lineout.radial,
            "Shot − scaled preshot",
            scaled.attrs,
        )
