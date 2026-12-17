"""VISAR correction

Code to correct image deformation for the KEPLER (and others) streak cameras
used for the VISAR device at the HED instrument at European XFEL.
"""

import json
import logging
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict
from functools import cached_property, wraps
from inspect import getmembers, ismethod
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
import toml
import xarray as xr
#from extra.components import XrayPulses
from extra_data import KeyData, by_id, open_run
from extra_data.exceptions import PropertyNameError, SourceNameError
from scipy.ndimage import zoom

from .association import OffsetWindow, TrainIdMatch, _ordered_windows, match_train_ids
from .axes import _time_polynomial, space_axis_um, time_axis_ns
from .devices import BINNED_VISAR_CAMERAS, KEPLER_CAMERAS, VISAR_DEVICES
from .image import build_dewarp_maps, correct_binned_image, correct_kepler_image
from .power import power_traces
from .profiles import DipoleProfile, read_dipole_profiles
from .result import VISARResult
from .scope import read_scope
from .run_association import DIPOLE_SCALAR_KEYS, dipole_offset_windows
from .shock import ShockReference, group_shocks
from ..utils import ppu_trigger, dipole_trigger, dipole_ppu_open, save_tiff, sample_name

__all__ = ["VISAR"]


log = logging.getLogger(__name__)

_P11658_CAMERA_WINDOWS = {
    "VISAR_2w": (OffsetWindow(0, 1),),
    "VISAR_1w": (OffsetWindow(0, 2),),
}


def format_train_ids(data):
    """Format train ID data

    This function takes a 1D array, it then formats the output to show the first
    element and formats the subsequent elements to only show the changing digits
    """
    if isinstance(data, np.ndarray) and data.shape == ():
        return f'[{data.tolist()}]'
    if len(data) == 0:
        return "[]"

    max_diff = (data - data[0]).max()
    ndigits = len(str(max_diff))
    out = f"[{data[0]}"
    for value in data[1:]:
        out += f" ..{str(value)[-ndigits:]}"
    out += "]"
    return out


def _match_shot_frames(triggers, frames, offset):
    """Match ordered trigger IDs to camera frames acquired before the next shot."""
    matches = {}
    for i, trigger in enumerate(triggers):
        index = bisect_left(frames, trigger) + offset
        if index < len(frames) and (
            i + 1 == len(triggers) or frames[index] < triggers[i + 1]
        ):
            matches[trigger] = frames[index]
    return matches


def _cache(name, py_type=False):
    """Decorator to cache the result of a method in the (xarray) dataset.

    Parameters:
        name (str): The name under which the result will be cached in
    the dataset.
        py_type (bool): If True, the cached result will be converted
    to a Python type.

    The decorator checks if the result for the given name is already cached in
    the dataset. If not, it calls the decorated function to compute the result,
    caches it, and then returns it. If py_type is True, the result is converted
    to a python type before returning.

    note: the class must have a dataset object of type xarray.Dataset defined.
    """

    def decorator(func):
        @wraps(func)
        def inner(self, *args, **kwargs):
            if name not in self.dataset:
                data = func(self, *args, **kwargs)
                self.dataset[name] = data

            res = self.dataset[name]
            if py_type:
                return res.data.tolist()
            return res

        inner._is_cached = True

        return inner

    return decorator


class SaveFriend:
    """ functions to compute cached data and save Dataset to hdf5
    
    The main class must define a (xr.Dataset) dataset and a
    (extra_data.DataCollection) run object.
    """

    def _quantities(self, ignore=[]):
        """Return a list of all cache-able methods"""
        methods = getmembers(self, predicate=ismethod)
        return [
            (name, method)
            for name, method in methods
            if getattr(method, "_is_cached", False) and name not in ignore
        ]

    @cached_property
    def run_number(self):
        return self.run.run_metadata().get("runNumber", "?")

    @cached_property
    def proposal_number(self):
        return self.run.run_metadata().get("proposalNumber", "?")

    def compute(self, profile=False):
        try:
            if self.coords.trainId.size == 0:
                # nothing to compute
                return
        except AttributeError:
            if self.dataset.trainId.size == 0:
                return


        for name, quantity in self._quantities():
            t0 = perf_counter()
            quantity()
            if profile:
                log.info(f"{self.name}.{name}: {round((perf_counter()-t0)*1000, 3)}ms")

    def to_h5(self, path, group):
        self.compute()
        try:
            self.dataset.to_netcdf(
                path=path, mode="a", group=group, format="NETCDF4", engine="h5netcdf"
            )
        except Exception as ex:
            print(self.proposal_number, self.run_number)
            print(self.name)
            print(self.dataset)
            raise


class DIPOLE(SaveFriend):
    """Align DiPOLE controls and scope traces with shots or camera frames.

    Energy, delay and power traces use the exact physical trigger tag by
    default, except for the +10 power trace offset on proposals 9316 and 11658.
    For a power trace, `dipole_windows` applies to the logical
    acquisition tag after unpacking. For each control, it applies to the
    recorded control tag.
    Shutter-selected shots use the camera's recorded tag directly, as does the
    reference delay used for calibration. Reference energy is NaN.
    """

    def __init__(self, visar, run, name="DiPOLE", *, dipole_windows=None):
        self.name = name
        self.run = run
        self._dipole_windows = dipole_offset_windows(dipole_windows)
        if visar is None:
            triggers = np.asarray(dipole_trigger(run), dtype=np.uint64)
            self._trigger_ids = triggers.tolist()
            self._shot_frames = {trigger: trigger for trigger in self._trigger_ids}
            self.dataset = xr.Dataset(
                coords={
                    "trainId": triggers,
                    "type": ("trainId", ["shot"] * len(triggers)),
                }
            )
        else:
            self._trigger_ids = visar._dipole_trigger_ids
            self._shot_frames = visar.shot_frames
            self.dataset = xr.Dataset(coords=visar.coords)

    def info(self):
        print(self.format())

    def format(self, compact=False):
        """Format information about the VISAR component."""
        run_str = f'p{self.proposal_number:06}, r{self.run_number:04}'
        info_str = f"{self.name} properties for {run_str}:\n"

        if compact:
            return f"{self.name}, {run_str}"

        data = []
        for name, quantity in self._quantities():
            if name.startswith("_"):
                continue
            value = quantity()
            value = value[value.type == 'shot']
            name = value.name
            units = value.attrs.get("units", "")
            # only show a single value if it's not changing
            if len(np.unique(value)) == 1:
                value = f"{value.data[0]:.6g}"
            else:
                with np.printoptions(precision=3):
                    value = str(value.data)
            data.append((f"{name}:", value, units))

        span = max(len(e[0]) for e in data) + 1
        info_str += "\n".join(
            [f"  {name:<{span}}{value} {units}" for name, value, units in sorted(data)]
        )
        return info_str

    def _scalar(self, channel):
        source, key = DIPOLE_SCALAR_KEYS[channel]
        windows = self._dipole_windows[channel]
        try:
            data = self.run[source, key]
        except (SourceNameError, PropertyNameError):
            data = None
        recorded_ids = () if data is None else data.train_id_coordinates().tolist()

        # Match across the full run so a shot without a camera frame still claims
        # its candidates when resolving whether a scalar observation is unique.
        matches = match_train_ids(self._trigger_ids, recorded_ids, windows)
        recorded_by_frame = {
            self._shot_frames[match.trigger_id]: match.recorded_id
            for match in matches
            if match.status == "matched" and match.trigger_id in self._shot_frames
        }

        shot_method = "no_trigger"
        direct_frames = []
        if self._trigger_ids:
            shot_method = "trigger"
        elif self._shot_frames:
            shot_method = "shutter"
            direct_frames.extend(self._shot_frames.values())

        reference_method = "unavailable"
        frames = self.dataset.trainId.values.tolist()
        if channel == "dipole_delay":
            reference_method = "recorded_frame"
            direct_frames.extend(
                frame
                for frame, kind in zip(frames, self.dataset.type.values)
                if kind == "reference"
            )
        if direct_frames:
            recorded_counts = Counter(recorded_ids)
            recorded_by_frame.update(
                (frame, frame) for frame in direct_frames if recorded_counts[frame] == 1
            )

        attrs = {
            "train_id_association": json.dumps({
                "source": source,
                "key": key,
                "windows": [asdict(window) for window in windows],
                "matches": [asdict(match) for match in matches],
                "shot_method": shot_method,
                "reference_method": reference_method,
                "recorded_ids_by_frame": sorted(recorded_by_frame.items()),
            }),
        }
        values_by_id = {}
        if data is not None:
            units = data.units
            if units is not None:
                attrs["units"] = units
            selected_ids = sorted(set(recorded_by_frame.values()))
            if selected_ids:
                readouts = data[by_id[selected_ids]].xarray()
                values_by_id = dict(zip(readouts.trainId.values.tolist(), readouts.values))

        return xr.DataArray(
            [values_by_id.get(recorded_by_frame.get(frame), np.nan) for frame in frames],
            dims=["trainId"],
            coords={"trainId": self.dataset.trainId},
            attrs=attrs,
        )

    @_cache(name="Delay")
    def delay(self):
        return self._scalar("dipole_delay")

    @_cache(name="Energy")
    def energy(self):
        return self._scalar("dipole_energy")

    def profiles(
        self,
        wavelength_nm: int,
        channel: int,
        *,
        train_id_offset: int | OffsetWindow | Iterable[OffsetWindow] | None = None,
    ) -> list[DipoleProfile]:
        """Read a profile scope channel for the run's physical laser triggers.

        The default uses timestamps for channel 1 in proposal 11658 and
        train ID windows for other channels and proposals. For an exact
        train ID offset, call e.g.
        ``camera.dipole.profiles(515, 1, train_id_offset=1)`` to select the
        waveform recorded at each trigger ID plus one. Pass an ``OffsetWindow``
        or iterable of windows to search explicit bounds.

        Inspect ``profile.match.trigger_id`` for the physical shot train ID.
        For a match, ``profile.match.recorded_id`` gives the scope's recorded train ID,
        ``profile.match.offset`` gives its difference from the trigger ID,
        and ``profile.waveform`` contains the signal with its native time axis.
        ``profile.association_method`` gives the method used for each result.
        """
        return read_dipole_profiles(
            self.run, wavelength_nm, channel, train_id_offset=train_id_offset
        )

    def _power_traces(self, threshold_sigma, margin):
        if not np.isfinite(threshold_sigma) or threshold_sigma < 0:
            raise ValueError("threshold_sigma must be finite and nonnegative")
        if not np.isfinite(margin) or margin < 0:
            raise ValueError("margin must be finite and nonnegative")
        if not hasattr(self, "_scope"):
            self._scope = read_scope(self.run) if self._trigger_ids else None
        windows = self._dipole_windows.get("dipole_trace")
        if windows is None:
            offset = 10 if self.proposal_number in (9316, 11658) else 0
            windows = (OffsetWindow(offset, offset),)
        return power_traces(
            self._scope, self._trigger_ids, self._shot_frames, windows,
            self.energy(), threshold_sigma, margin,
        )

    @_cache(name="Trace")
    def _default_trace(self):
        return self._power_traces(3.0, 5)

    def trace(self, threshold_sigma: float = 3.0, margin: float = 5):
        """Return one power trace per shot row, with time in ns relative to pulse onset.

        Runs from 2026 use PROFILES_515 CH2 data.corrected. Earlier
        runs use TEXTRONIX_TEST ch1.corrected. Both use energy2W for scaling.
        A shot is associated with a logical scope acquisition before pulse
        detection. Missing acquisitions, undetected pulses and reference rows
        have no finite power samples. The durations attribute follows trainId
        order. The train_id_association attribute records the raw storage tag
        and sample slice used for each waveform.

        Threshold is measured in robust standard deviations above the median.
        Margin is the time in ns to keep on each side of the pulse. Custom
        parameters return an independent result. compute() and HDF5 exports
        use the defaults.
        """
        if threshold_sigma == 3.0 and margin == 5:
            return self._default_trace()
        return self._power_traces(threshold_sigma, margin)


class CalibrationData:
    def __init__(self, visar, config=None):
        self.visar = visar
        self.config = {} if config is None else config["global"] | config[visar.name]

    def __getitem__(self, key):
        return self.config[key]

    @property
    def dx(self):
        """Length per pixel in µm"""
        return self["dx"]

    @property
    def dipole_zero_pixel(self):
        return self["pixDipole_0ns"][f"{self.visar.sweep_time()}ns"]

    @property
    def dipole_zero(self):
        """Dipole position at 0 ns delay, 0 ns sweep delay"""
        return self.timepoint(self.dipole_zero_pixel)

    @property
    def fel_zero(self):
        """Xray position at 0 ns delay, 0 ns sweep delay"""
        return self.timepoint(self["pixXray"])

    @property
    def reference_trigger_delay(self):
        return self["positionTrigger_ref"][f"{self.visar.sweep_time()}ns"]

    @property
    def time_coefficients(self):
        return self["timeAxisPolynomial"][f"{self.visar.sweep_time()}ns"]

    @cached_property
    def timepoint(self):
        """Compute Time from pixel position in ns"""
        return _time_polynomial(self.time_coefficients)

    @cached_property
    def _dewarp_maps(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Load the selected sweep's source column and row maps once per camera."""
        try:
            tr_map_file = self["transformationMaps"][f"{self.visar.sweep_time()}ns"]
        except KeyError:
            return None  # no maps for this detector

        file_path = Path(self["dirTransformationMaps"]) / tr_map_file
        control_points = np.loadtxt(file_path, delimiter=",")
        return build_dewarp_maps(control_points, self.visar.detector.entry_shape)

    def map(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Return the dewarp maps for this camera and sweep."""
        return self._dewarp_maps

    @cached_property
    def _dataset(self):
        data = xr.Dataset(
            data_vars={
                "dx": xr.DataArray(self.dx, attrs={"units": "um"}),
                "Drive pixel t0": xr.DataArray(self.dipole_zero, attrs={"units": "ns"}),
                "FEL zero": xr.DataArray(self.fel_zero, attrs={"units": "ns"}),
                "Reference trigger delay": xr.DataArray(
                    self.reference_trigger_delay, attrs={"units": "ns"}
                ),
            }
        )
        maps = self.map()
        if maps is not None:
            data["Dewarp source"] = (["dim_0", "dim_1"], maps[0])
            data["Dewarp target"] = (["dim_0", "dim_1"], maps[1])
        return data

    def dataset(self):
        return self._dataset

    def to_h5(self, file_path, group):
        self.dataset().to_netcdf(
            path=file_path,
            mode="a",
            group=group,
            format="NETCDF4",
            engine="h5netcdf",
        )


class _StreakCamera(SaveFriend):
    def __init__(self, cameras, name):
        self._cameras = cameras
        self.run = run = cameras.run
        self.name = name
        self.visar = VISAR_DEVICES[name]

        self.sel = sel = run.select_trains(self.train_ids)
        #self.xray = XrayPulses(sel)

        if "arm" in self.visar:
            self.arm = sel[self.visar["arm"]]
        self.trigger = sel[self.visar["trigger"]]
        self.detector = sel[self.visar["detector"]]
        self.ctrl = sel[self.visar["ctrl"]]

        self.dipole = DIPOLE(self, run, dipole_windows=cameras.dipole_windows)
        self.cal = CalibrationData(self, cameras.calibration)

        self.dataset = xr.Dataset(
            coords=self.coords,
            attrs={
                "calibration": json.dumps(self.cal.config),
                "run_number": self.run_number,
                "proposal_number": self.proposal_number,
                "frame_selection": self._selection_metadata(),
            },
        )

    def _selection_metadata(self):
        windows = self._camera_windows
        if self._dipole_trigger_ids:
            method = "offset_windows" if windows is not None else "ordered_frames"
        else:
            method = "shutter" if self.shot_frames else "no_trigger"
        selection = {
            "method": method,
            "shot_frames": list(self.shot_frames.items()),
            "windows": [asdict(window) for window in windows or ()],
            "matches": [asdict(match) for match in self.frame_matches or ()],
        }
        return json.dumps(selection)

    def __repr__(self):
        return f"<{type(self).__name__} {self.name}>"

    def compute(self, profile=False):
        super().compute(profile=profile)
        if self.dataset.trainId.size:
            self.dataset["DiPOLE energy"] = self.dipole.energy()
            self.dataset["DiPOLE delay"] = self.dipole.delay()

    def analyze(self) -> VISARResult:
        """Return the complete, loaded result for this camera.

        The camera and DiPOLE datasets share recorded frame IDs and retain
        their association with physical triggers. With no selected frames,
        the result contains empty frame coordinates and selection diagnostics.
        There is no selected sweep to calibrate in that case.
        """
        self.compute()
        if self.dataset.trainId.size:
            self.dipole.compute()
            calibration = self.cal.dataset()
        else:
            calibration = xr.Dataset()

        return VISARResult(
            camera_name=self.name,
            data=self.dataset.load().copy(deep=False),
            calibration=calibration.load().copy(deep=False),
            dipole=self.dipole.dataset.load().copy(deep=False),
        )

    def frame_data(self) -> xr.Dataset:
        """Return corrected images and calibrated axes for the selected frames.

        The ``trainId`` coordinate contains recorded camera tags. The ``type``
        coordinate distinguishes shot and reference frames, and the
        ``frame_selection`` attribute records how shots were selected and
        which physical triggers were matched when available.
        ``time_axis`` and ``space_axis`` are per-frame coordinates on the
        image's column and row dimensions, respectively.

        With no selected frames, return the empty coordinates and selection
        diagnostics without reading the detector or calibrating a sweep.
        """
        if not self.coords.trainId.size:
            return self.coords.assign_attrs(self.dataset.attrs)

        return xr.Dataset(
            {"image": self.image()},
            coords={
                "time_axis": self._time_axis().rename(Time="dim_1").assign_attrs(
                    long_name="Time axis"
                ),
                "space_axis": self._space_axis().rename(Space="dim_0").assign_attrs(
                    long_name="Space axis"
                ),
            },
            attrs=self.dataset.attrs,
        )

    def _data(self, kd: KeyData) -> xr.DataArray:
        data = kd.xarray()
        data.attrs["units"] = kd.units
        return data

    def info(self):
        """Print information about the VISAR component"""
        print(f'{self.format()}\n\n{self.dipole.format()}')

    def format(self, compact=False):
        """Format information about the VISAR component."""
        run_str = f'p{self.proposal_number:06}, r{self.run_number:04}'
        info_str = f"{self.name} properties for {run_str}:\n"

        if compact:
            return f"{self.name}, {run_str}"

        data = []
        for name, quantity in self._quantities():
            if name.startswith("_"):
                continue
            # skip image data
            if name == "image":
                continue
            if name == "sweep_time":
                # special case
                data.append(("Sweep time:", f"{quantity():.6g}", "ns"))
                continue

            value = quantity()
            # only display information for shots, skip reference
            value = value[value.type == 'shot']
            name = value.name
            units = value.attrs.get("units", "")

            if name == 'Shocks' and value.size > 0:
                # display the breakout times only
                value = value[:, 0]

            # only show a single value if it's not changing
            if len(np.unique(value)) == 1:
                value = f"{value.data[0]:.6g}"
            else:
                with np.printoptions(precision=3):
                    value = str(value.data)

            data.append((f"{name}:", value, units))

        span = max(len(e[0]) for e in data) + 1
        info_str += "\n".join(
            [f"  {name:<{span}}{value} {units}" for name, value, units in sorted(data)]
        )

        def _train_ids(_type):
            return self.coords.where(self.coords.type == _type, drop=True).trainId.data

        info_str += f'\n\n  Train ID (shots): {format_train_ids(_train_ids("shot"))}'
        info_str += f'\n  Train ID (ref.): {format_train_ids(_train_ids("reference"))}'
        if self.frame_matches:
            for match in self.frame_matches:
                info_str += f"\n  Trigger {match.trigger_id}: {match.status} {list(match.candidate_ids)}"
        info_str += f"\n\n Sample ID: {', '.join(sample_name(self.run, tid) for tid in self.shot_frames)}"
        return info_str

    @_cache(name="Difference X-drive")
    def fel_delay(self):
        fel_delay = (
            self.cal.fel_zero
            - self.cal.dipole_zero
            - self.dipole.delay()
            # - self.sweep_delay()
        )

#        # add fel duration if number of pulses > 1
#        multi_pulses = (self.xray.pulse_counts() > 1).index
#        fel_delay.loc[multi_pulses] += self.xray.train_durations().loc[multi_pulses] * 1e9
        return xr.DataArray(fel_delay, dims=["trainId"], attrs={"units": "ns"})

    @_cache(name="Sweep delay")
    def sweep_delay(self):
        for key in ["actualDelay", "actualPosition"]:
            if key in self.trigger:
                break
        else:
            raise KeyError(f"sweep delay property not found in {self.trigger}")

        data = self.trigger[key].xarray()
        data.attrs["units"] = self.trigger[key].units
        return data - self.cal.reference_trigger_delay

    @_cache(name="Sweep time", py_type=True)
    def sweep_time(self):
        """Sweep window in nanosecond

        We assume the sweep time does not change over a run
        """
        sw, units = self.ctrl.run_value("timeRange").split(" ")
        return xr.DataArray(int(sw), attrs={"units": units})

    @property
    def train_ids(self):
        # return self.coords.trainId.values
        return by_id[self.coords.trainId.values]

    @cached_property
    def _recorded_frame_ids(self):
        detector = self.run[self.visar["detector"]]
        return detector.train_id_coordinates().tolist()

    @cached_property
    def _dipole_trigger_ids(self):
        return dipole_trigger(self.run).tolist()

    @cached_property
    def _camera_windows(self) -> tuple[OffsetWindow, ...] | None:
        windows = self._cameras.camera_windows.get(self.name)
        if windows is None and self.proposal_number == 11658:
            return _P11658_CAMERA_WINDOWS.get(self.name)
        return windows

    @cached_property
    def frame_matches(self) -> tuple[TrainIdMatch, ...] | None:
        """Return the offset-window association results for the DiPOLE triggers.

        Cameras without offset windows return None. With windows and no
        DiPOLE triggers, the result is empty even for shutter-selected shots.
        """
        windows = self._camera_windows
        if windows is None:
            return None
        return tuple(
            match_train_ids(self._dipole_trigger_ids, self._recorded_frame_ids, windows)
        )

    @cached_property
    def _frame_selection(self):
        frames = self._recorded_frame_ids
        triggers = self._dipole_trigger_ids
        matches = self.frame_matches
        if triggers:
            if matches is None:
                offset = int(
                    self.name == "VISAR_1w"
                    and self.proposal_number == 6659
                    and self.run_number > 346
                )
                shots = _match_shot_frames(triggers, frames, offset)
            else:
                shots = {
                    match.trigger_id: match.recorded_id
                    for match in matches
                    if match.status == "matched"
                }
        elif self.proposal_number == 6659:
            return {}, None
        else:
            # With only the shutter state, the frame train ID identifies the shot.
            open_trains = set(dipole_ppu_open(self.run).values.tolist())
            shots = {frame: frame for frame in frames if frame in open_trains}

        ppu_triggers = set(ppu_trigger(self.run))
        exposed = ppu_triggers | set(triggers) | set(shots.values())
        if matches is not None:
            # PPU-only exposures can affect reference selection without defining shots.
            ppu_only_matches = match_train_ids(
                ppu_triggers.difference(triggers),
                frames,
                self._camera_windows,
            )
            for match in (*matches, *ppu_only_matches):
                if match.status == "unconfigured":
                    return shots, None
                exposed.update(match.candidate_ids)
            # Selecting a repeated train ID would load multiple reference images.
            exposed.update(frame for frame, count in Counter(frames).items() if count > 1)

        reference = next((frame for frame in frames if frame not in exposed), None)
        return shots, reference

    @property
    def shot_frames(self):
        """Map each DiPOLE trigger (or shutter-selected train) to its camera frame."""
        return self._frame_selection[0]

    @cached_property
    def coords(self):
        """Select shot frames and the first available unexposed reference."""
        shots, reference = self._frame_selection
        frame_types = dict.fromkeys(shots.values(), "shot")
        if reference is not None:
            frame_types[reference] = "reference"
        train_ids = sorted(frame_types)
        return xr.Dataset(
            coords={
                "trainId": np.array(train_ids, dtype=np.uint64),
                "type": ("trainId", [frame_types[frame] for frame in train_ids]),
            }
        )

    @_cache(name="image")
    def image(self):
        """Return the corrected shot and reference images at their recorded train IDs."""
        data = self._correct_image(self.detector.ndarray())
        return xr.DataArray(data, dims=["trainId", "dim_0", "dim_1"])

    def _correct_image(self, image):
        return correct_binned_image(image)

    def _fel_offset_ns(self):
        """Use the maximum extra bunch count and final rate in the selected trains."""
        source = "APP_DIPOLE/MDL/DIPOLE_TIMING"
        if source not in self.sel.control_sources:
            return 0.0
        timing = self.sel[source]
        extra_bunches = timing["addNbBunches"].ndarray().max()
        rate = timing["accRepRate"].ndarray()[-1]
        if isinstance(rate, bytes):
            rate = rate.decode("ascii")
        spacing_s = {"4.5 MHz": 2.215385e-07, "2.25 MHz": 4.430769e-07}[rate]
        return extra_bunches * spacing_s * 1e9

    @_cache(name="Time axis")
    def _time_axis(self):
        frames = self.coords.trainId
        data = time_axis_ns(
            self.image().shape[-1],
            self.cal.time_coefficients,
            dipole_zero_pixel=self.cal.dipole_zero_pixel,
            dipole_delay_ns=self.dipole.delay().reindex(trainId=frames).values,
            sweep_delay_ns=self.sweep_delay().reindex(trainId=frames).values,
            fel_offset_ns=self._fel_offset_ns() if frames.size else 0.0,
        )
        return xr.DataArray(data, dims=["trainId", "Time"], attrs={"units": "ns"})

    @_cache(name="Space axis")
    def _space_axis(self):
        axis = space_axis_um(self.image().shape[-2], self.cal.dx)
        data = np.repeat(axis[None, :], self.coords.trainId.size, axis=0)
        return xr.DataArray(data, dims=["trainId", "Space"], attrs={"units": "um"})

    def plot(self, train_id, ax=None, fig=None, file_path=None):
        self.compute()
        ds = self.dataset.sel(trainId=train_id)
        data = ds.image
        type_ = ds.type.data.tolist()

        time_axis = ds["Time axis"]
        space_axis = ds["Space axis"]

        # shot or reference index in the run
        frames = self.dataset.where(self.dataset.type == type_, drop=True)
        frame_index = frames.trainId.data.tolist().index(train_id)

        if ax is None:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(9, 5))

        tid_str = f"{type_} ({frame_index + 1}/{frames.trainId.size}), tid:{train_id}"
        sample_train = train_id
        if type_ == "shot":
            sample_train = next(t for t, frame in self.shot_frames.items() if frame == train_id)
            if sample_train != train_id:
                tid_str += f", trigger:{sample_train}"
        sample_str = f"sample: {sample_name(self.run, sample_train)}"
        ax.set_title(f"{self.format(compact=True)}, {tid_str}\n{sample_str}")
        ax.set_ylabel(f'Distance [{space_axis.attrs.get("units", "?")}]')
        calibrated = bool(np.isfinite(time_axis).all())
        if calibrated:
            ax.set_xlabel(f'Time [{time_axis.attrs.get("units", "?")}]')
        else:
            ax.set_xlabel("Camera column [pixel] (time unavailable)")
            time_axis = np.arange(data.shape[-1])

        extent = [time_axis[0], time_axis[-1], space_axis[0], space_axis[-1]]
        im = ax.imshow(
            data, extent=extent, cmap="jet", vmin=0, vmax=data.mean() + 3 * data.std()
        )

        ys, xs = np.where(data > 0)
        if ys.size:
            ax.set_xlim(xmin=time_axis[xs.min()], xmax=time_axis[xs.max()])
            ax.set_ylim(ymin=-space_axis[ys.max()], ymax=-space_axis[ys.min()])
        ax.set_aspect("auto")

        # Vertical line indicating the FEL laser
        fel_delay = ds["Difference X-drive"].data.tolist()
        show_fel = calibrated and np.isfinite(fel_delay)
        if show_fel:
            ax.vlines(
                fel_delay, ymin=space_axis[0], ymax=space_axis[-1],
                linestyles="-", lw=2, color="purple", alpha=1,
            )

        # Vertical line indicating the shock breakout
        shocks = ds["Shocks"].dropna("Shock time").values if calibrated and "Shocks" in ds else np.empty(0)

        if shocks.size > 0:
            ax.vlines(
                shocks[0],
                ymin=space_axis[0],
                ymax=space_axis[-1],
                linestyles="-.",
                lw=2,
                color="yellow",
                alpha=1,
            )

        # add second xaxis on top to label fel and shock breakouts
        ax2 = ax.twiny()
        ax2.xaxis.set_ticks_position("top")

        ticks = [f'FEL: {round(fel_delay, 3)}ns'] if show_fel else []
        positions = [fel_delay] if show_fel else []
        if shocks.size > 0:
            value = round(float(shocks[0]), 3)
            ticks += [f'Breakout: {value}ns\n']
            ticks += [f"Shock {i}\n" for i, _ in enumerate(shocks[1:], start=2)]
        ax2.set_xticks([*positions, *shocks])
        ax2.set_xticklabels(ticks)
        ax2.set_xlim(ax.get_xlim())
        ax2.set_ylim(ax.get_ylim())
        ax2.set_aspect("auto")

        # add delta t fel-breakout information if shock is found
        if show_fel and shocks.size > 0:
            from matplotlib.offsetbox import AnchoredOffsetbox, TextArea
            delta = round(shocks[0] - fel_delay, 2)
            box1 = TextArea(
                fr"$\delta t$ fel-breakout: {delta}ns",
                textprops=dict(color="k")
            )
            # box = HPacker(children=[box1], align="center", pad=0, sep=5)
            anchored_box = AnchoredOffsetbox(
                loc='lower right',
                child=box1, pad=0.2,
                frameon=True,
                bbox_to_anchor=(1., 1.02),
                bbox_transform=ax.transAxes,
                borderpad=0.,
            )
            ax2.add_artist(anchored_box)

        from matplotlib.ticker import MultipleLocator

        if ys.size and (ys.min() < -400 or ys.max() > 400):
            major, minor = 400, 100
        else:
            major, minor = 200, 50

        if calibrated:
            ax.xaxis.set_major_locator(MultipleLocator(5))
            ax.xaxis.set_minor_locator(MultipleLocator(1))
        ax.yaxis.set_major_locator(MultipleLocator(major))
        ax.yaxis.set_minor_locator(MultipleLocator(minor))
        ax.grid(which="major", color="k", linestyle="--", linewidth=2, alpha=0.5)
        ax.grid(which="minor", color="k", linestyle=":", linewidth=1, alpha=1)

        try:
            fig.colorbar(im, ax=ax2)
        except Exception:
            pass
        fig.tight_layout()

        if file_path is not None:
            fig.savefig(file_path, bbox_inches="tight", format="png")

        return ax

    def to_h5(self, output=".", filename="VISAR_p{proposal:06}_r{run:04}.h5"):
        """Analyze this camera and save its result in `output`.

        `filename` accepts proposal and run format fields. See
        `write_visar_h5` for the camera, calibration and dipole groups.
        """
        from .hdf5 import write_visar_h5

        fname = filename.format(proposal=self.proposal_number, run=self.run_number)
        fpath = Path(output) / fname
        write_visar_h5(self.analyze(), fpath)
        fpath.chmod(0o777)

    def to_png(
        self,
        output=".",
        filename="p{proposal:06}_r{run:04}_{name}.png",
        plots_per_row=1,
    ):
        """Save the VISAR plots to PNG files.

        This method generates and saves plots for each train ID in the VISAR
        dataset to PNG files. The output filename can include placeholders for
        proposal and run numbers, as well as the name of the VISAR component.

        Parameters:
            output (str): The directory where the PNG files will be saved.
            filename (str): The filename format for the saved PNG files,
                            which can include placeholders for proposal, run numbers, and the name.
            plots_per_row (int): The number of plots to display per row in the saved figure.
        """
        fname = filename.format(name=self.name, proposal=self.proposal_number, run=self.run_number)
        fpath = Path(output) / fname

        self.compute()
        n_images = len(self.train_ids.value)

        import matplotlib.pyplot as plt

        rows = ceil(n_images / plots_per_row)
        cols = min(n_images, plots_per_row)

        fig, axes = plt.subplots(rows, cols, figsize=(9 * cols, 5 * rows))
        fig.subplots_adjust(hspace=0.4, wspace=0.4)

        # Flatten axes for easy indexing, even if there's only one row or column
        axes = axes.flatten() if isinstance(axes, (list, np.ndarray)) else [axes]

        for tid, ax in zip(self.train_ids.value, axes):
            self.plot(tid, ax, fig)

        # Turn off any unused subplots
        for i in range(n_images, len(axes)):
            axes[i].axis("off")

        fig.savefig(fpath, bbox_inches="tight", format="png")
        fpath.chmod(0o777)

    def save(self, output):
        output = Path(output)
        self.compute()
        if self.coords.trainId.size == 0:
            # nothing to compute
            with open(output/ f"{self.name}_p{self.proposal_number:06}_r{self.run_number:04}_NO_SHOT.txt", "w") as f:
                if self.frame_matches:
                    f.write("No camera frame could be selected for the recorded triggers.\n")
                    f.write(self.dataset.attrs["frame_selection"])
                else:
                    f.write("NO SHOT IN FOR THIS RUN")
            return

        # save info at text
        with open(output / f"{self.name}_p{self.proposal_number:06}_r{self.run_number:04}_INFO.txt", "w") as f:
            f.write(self.format())
            f.write("\n\n")
            f.write(self.dipole.format())
            f.write("\n")

        for train_id in self.coords.trainId:
            _tid = train_id.data.tolist()
            _type = train_id.type.data.tolist()

            def _save(data, path):
                data = data.squeeze()
                data = np.nan_to_num(data)
                if self.name.startswith('KEPLER'):
                    data = zoom(data, 1/4)
                save_tiff(data, path)

            # save raw frame as tiff
            raw = self.detector[by_id[[_tid]]].ndarray().squeeze()
            _save(raw, output / f"{self.name}_RAW_{_tid}_{_type}.tiff")
            # save dewarped frame as tiff
            dewarped = self.image().sel(trainId=_tid).data.squeeze()
            _save(dewarped, output / f"{self.name}_DEWARPED_{_tid}_{_type}.tiff")
            # save plot
            self.plot(_tid, file_path=output / f"{self.name}_{_tid}_{_type}.png")

        self.to_h5(output)


class _VISAR(_StreakCamera):
    @_cache(name="Zero delay")
    def zero_delay_position(self):
        return self._data(self.arm["zeroDelayPosition"])

    @_cache(name="Etalon thickness")
    def etalon_thickness(self):
        return self._data(self.arm["etalonThickness"])

    @_cache(name="Motor displacement")
    def motor_displacement(self):
        return self._data(self.arm["motorDisplacement"])

    @_cache(name="Sensitivity")
    def sensitivity(self):
        return self._data(self.arm["sensitivity"])

    @_cache(name="Temporal delay")
    def temporal_delay(self):
        return self._data(self.arm["temporalDelay"])

    def _shock_candidates(self):
        """Yield each physical shot's unclustered phase and amplitude crossings."""
        shots, reference_frame = self._frame_selection
        if not shots or reference_frame is None:
            return

        images = self.image()
        time_axes = self._time_axis()
        reference = ShockReference(
            images.sel(trainId=reference_frame).values, camera=self.name
        )
        for trigger, frame in shots.items():
            shot = images.sel(trainId=frame).values
            time = time_axes.sel(trainId=frame).values
            yield trigger, reference.candidates(shot, time)

    @_cache(name="Shocks")
    def shocks(self):
        """Return the confirmed shock times for each camera frame, in ns."""
        times = self._cameras.shock_times if self.shot_frames else {}
        by_frame = {
            frame: times[trigger]
            for trigger, frame in self.shot_frames.items()
            if trigger in times
        }
        width = max((len(row) for row in by_frame.values()), default=0)
        frames = self.coords.trainId
        data = np.full((frames.size, width), np.nan)
        for index, frame in enumerate(frames.values):
            row = by_frame.get(frame, ())
            data[index, :len(row)] = row
        return xr.DataArray(
            data, dims=["trainId", "Shock time"], coords={"trainId": frames},
            attrs={"units": "ns"},
        )


class _KEPLER(_VISAR):
    SWEEP_SPEED = {1: 50, 2: 20, 3: 10, 4: 5, 5: 1, 6: 100}

    @_cache(name="Sweep time", py_type=True)
    def sweep_time(self):
        """Sweep window in nanosecond

        We assume the sweep time does not change over a run.

        Raise ValueError if the sweep speed changes over the run.
        """
        ss = self.ctrl["sweepSpeed"].as_single_value()
        st = self.SWEEP_SPEED[int(ss)]
        return xr.DataArray(st, attrs={"units": "ns"})

    def _correct_image(self, image):
        maps = self.cal.map()
        if maps is None:
            raise ValueError(f"No dewarping map for {self.name} at {self.sweep_time()} ns")
        return correct_kepler_image(image, *maps)


_CAMERA_CLASSES = {
    **dict.fromkeys(KEPLER_CAMERAS, _KEPLER),
    **dict.fromkeys(BINNED_VISAR_CAMERAS, _VISAR),
    "SOP": _StreakCamera,
}


class _VISARRun:
    """Share corrected camera images and the per-shot breakout analysis within a run."""

    def __init__(
        self, run, config_file, *, camera_windows=None, dipole_windows=None,
        camera_names=None,
    ):
        self.run = run
        self.config_file = config_file
        self.camera_names = tuple(VISAR_DEVICES if camera_names is None else camera_names)
        unknown = set(self.camera_names) - VISAR_DEVICES.keys()
        if unknown:
            raise ValueError(f"Unknown VISAR cameras: {', '.join(sorted(unknown))}")
        self.dipole_windows = dipole_offset_windows(dipole_windows)
        self.camera_windows = {}
        for name, windows in (camera_windows or {}).items():
            if name not in VISAR_DEVICES:
                raise ValueError(f"Unknown camera in camera_windows: {name}")
            self.camera_windows[name] = _ordered_windows(windows)
        self.cameras = {}

    @cached_property
    def calibration(self):
        return toml.load(self.config_file) if self.config_file is not None else None

    def camera(self, name):
        if name not in VISAR_DEVICES:
            raise ValueError(f'name must be one of {", ".join(VISAR_DEVICES)}')
        if name not in self.cameras:
            self.cameras[name] = _CAMERA_CLASSES[name](self, name)
        return self.cameras[name]

    def recorded_camera_names(self):
        return (
            name
            for name in self.camera_names
            if VISAR_DEVICES[name]["detector"][0] in self.run.instrument_sources
        )

    @cached_property
    def shock_times(self):
        """Pool camera evidence for each laser trigger before clustering."""
        candidates = {}
        for name in self.recorded_camera_names():
            if name == "SOP" or (
                self.calibration is not None and name not in self.calibration
            ):
                continue
            try:
                for trigger, times in self.camera(name)._shock_candidates():
                    candidates.setdefault(trigger, []).extend(times)
            except (KeyError, ValueError, FileNotFoundError):
                log.warning("Cannot analyze %s for shock breakout", name, exc_info=True)
        return {trigger: group_shocks(times) for trigger, times in candidates.items()}


def save_visar_run(
    proposal, run_number, config_file, output, *, camera_windows=None,
    dipole_windows=None, camera_names=None, on_results=None,
):
    """Write products for recorded cameras using the same windows as VISAR().

    Set ``camera_names`` to select the cameras to export and pool for shock
    detection. Return the successfully exported cameras and the cameras that
    failed as two tuples of camera names. If supplied, call
    ``on_results(run, cameras)`` with a mapping of successfully exported
    cameras, even when empty, so run-level results remain available.
    """
    cameras = _VISARRun(
        open_run(proposal, run_number), config_file,
        camera_windows=camera_windows, dipole_windows=dipole_windows,
        camera_names=camera_names,
    )
    saved = []
    failed = []
    for name in cameras.recorded_camera_names():
        try:
            cameras.camera(name).save(output)
        except Exception:
            log.warning("%s processing failed", name, exc_info=True)
            failed.append(name)
        else:
            log.info("%s processed successfully", name)
            saved.append(name)

    if on_results is not None:
        on_results(cameras.run, {name: cameras.camera(name) for name in saved})
    return tuple(saved), tuple(failed)


def VISAR(run, name="KEPLER1", config_file=None, *, camera_windows=None, dipole_windows=None):
    """Create a VISAR object based on the specified device name.

    For VISAR cameras, shocks() combines phase and amplitude crossings from
    all recorded VISAR cameras for the same laser shot. With a calibration
    file, only cameras with their own section contribute. The first confirmed
    time is breakout.

    Call `camera.analyze()` to use the complete result in a notebook or pass
    it to a writer, for example::

        from dipole_analysis.visar import VISAR, write_visar_h5

        # On proposal 11658, use usr/Shared/metro/visar_calibration_values_new.toml.
        camera = VISAR(run, "VISAR_2w", config_file)
        result = camera.analyze()
        shot = result.data.image.sel(trainId=frame_id)
        write_visar_h5(result, "visar.h5")

    Parameters:
        run (DataCollection): Recorded data for one run.
        name (str): Camera name. Arm 2 is "KEPLER2" on proposal 6659 and
            "VISAR_2w" on proposal 11658. Other names are "KEPLER1" (the
            default), "VISAR_1w" and "SOP".
        config_file (str, optional): Path to the
            configuration file for the VISAR device. If provided, it will be
            used to initialize the CalibrationData.
        camera_windows (mapping, optional): OffsetWindow sequences keyed by camera
            name, including other cameras used for shock pooling. Each window
            bounds the recorded frame tag minus the DiPOLE trigger ID. For example,
            use `{"SOP": [OffsetWindow(0, 1)]}` for proposal 6659 runs 236–241.
            Proposal 11658 uses offsets 0 to +1 for VISAR_2w and 0 to +2 for
            VISAR_1w by default. Other cameras use the frame-order rule.
            An explicitly empty sequence leaves its triggers unconfigured.
            Inspect `camera.frame_matches` for candidates and match status.
        dipole_windows (mapping, optional): OffsetWindow sequences for
            `dipole_energy`, `dipole_delay` and `dipole_trace` (logical scope
            acquisition tags). Each defaults to an exact match
            at the physical trigger ID except for the +10 power trace offset
            on proposals 9316 and 11658. The camera's `dipole.energy()` and
            `dipole.delay()` expose those values at its recorded frame IDs.
            Unresolved shot measurements are NaN.

    Returns:
        _StreakCamera: An instance of the appropriate VISAR class based on the
            device name.

    Raises:
        ValueError: If the provided name is not one of the valid VISAR device
            names.
    """
    return _VISARRun(
        run, config_file, camera_windows=camera_windows, dipole_windows=dipole_windows
    ).camera(name)


if __name__ == "__main__":
    from extra_data import open_run

    r = open_run(6656, 22)
    config = "/gpfs/exfel/data/user/tmichela/tmp/visar_calibration_values_6656.toml"

    cameras = _VISARRun(r, config)
    for v in cameras.recorded_camera_names():
        vis = cameras.camera(v)
        vis.info()

        for train_id in vis.train_ids.value:
            vis.plot(train_id)
        vis.to_h5()
