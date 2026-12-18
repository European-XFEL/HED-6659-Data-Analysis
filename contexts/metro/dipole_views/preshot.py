"""Display streaks with delayed train tags for HED master preshots."""

# Metro interprets annotations as train, property and view paths.
# ruff: noqa: F821

from typing import NamedTuple

from metropc.context import View, ViewGroup

from .daq import RUN_NUMBER
from .visar import (
    BUNCH_RATE,
    DIPOLE_DELAY,
    DIPOLE_TRIGGER,
    EXTRA_BUNCHES,
    STREAK_PERIOD_TRAINS,
    _laser_offset,
    _text,
)
from .xrd import MASTER_PPU


class _Preview(NamedTuple):
    timing: dict
    images: dict
    status: str


def _preshot_image(camera):
    @View.Image_Reduce(name=f"{camera}/preshot")
    def image(preview: "VISAR/preshotData"):
        return preview.images.get(camera)


class PreshotViews(ViewGroup):
    """Keep the physical preshot timing while each camera reports its own tag."""

    def __init__(self, visar, sample_source):
        self.visar = visar
        self.run = None
        self.latest = 0
        self.last_shot = 0
        self._start(0)
        super().__init__(prefix="VISAR/", sample_source=sample_source)
        for camera in visar.cameras:
            _preshot_image(camera)

    def _start(self, train_id):
        self.start = train_id
        self.timing = None
        self.frames = {}
        self.recorded = {}

    @View.Compute_Reduce(name="VISAR/preshotData", hidden=True, skip_empty=False)
    def preshot(
        self,
        tid: "internal#train_id",
        master: MASTER_PPU = None,
        dipole: DIPOLE_TRIGGER = None,
        frames: "view#[by-name]*/frame" = None,
        run: RUN_NUMBER = None,
        delay: DIPOLE_DELAY = None,
        extra_bunches: EXTRA_BUNCHES = None,
        rate: BUNCH_RATE = None,
        sample: "{sample_source}" = None,
    ):
        run = self.visar.replay_run or run
        if not run:
            return None
        tid = int(tid)
        if run != self.run or (self.visar.replay and tid < self.latest):
            if not self.visar.replay and tid < self.latest:
                return None
            self.run = run
            self.last_shot = 0
            self.latest = 0
            self._start(0)
        self.latest = max(self.latest, tid)

        # A newer exposure supersedes any incomplete preview. Ignore stale
        # timer readbacks and give simultaneous starts to DiPOLE.
        if dipole and self.last_shot < dipole <= tid:
            self.last_shot = int(dipole)
            if self.start <= self.last_shot:
                self._start(0)
        if master and max(self.start, self.last_shot) < master <= tid:
            self._start(int(master))
        offset = tid - self.start
        if not self.start or not 0 <= offset <= STREAK_PERIOD_TRAINS:
            return None

        # A camera train can beat the master train to reduce. Buffer at most
        # one frame per camera until we have the actual trigger's controls.
        for key, frame in (frames or {}).items():
            name = key.split("/", 1)[0]
            if name not in self.visar.cameras or name in self.recorded:
                continue
            # HAM can tag T alone. When the delayed cameras also tag T,
            # keep that preceding cycle together and use the next one (r143).
            if offset == 0 and frames.keys() != {"VISAR_2w/frame"}:
                continue
            old = self.frames.get(name)
            if old is None or tid < old.attrs["recorded_train_id"]:
                self.frames[name] = frame

        triggered = offset == 0 and self.timing is None
        if triggered:
            self.timing = {
                "kind": "preshot",
                "run_id": int(run),
                "trigger_train_id": tid,
                "dipole_delay_ns": None if delay is None else float(delay),
                "fel_offset_ns": _laser_offset(extra_bunches, rate),
                "sample": None if sample is None else _text(sample),
            }
        if self.timing is None or not (triggered or self.frames):
            return None

        # Emit each image once and keep only its tag for the cumulative summary.
        images = {}
        for name, frame in self.frames.items():
            tag = frame.attrs["recorded_train_id"]
            camera = self.visar.cameras[name]
            timing = {**self.timing, "train_id_offset": tag - self.start}
            images[name] = camera._display(*camera.calibrated(frame, timing))
            self.recorded[name] = tag
        self.frames.clear()
        status = []
        for name in self.visar.cameras:
            tag = self.recorded.get(name)
            if tag is None:
                status.append(f"{name} unmatched")
            else:
                status.append(f"{name} {tag} ({tag - self.start:+d})")
        return _Preview(self.timing, images, " · ".join(status))
