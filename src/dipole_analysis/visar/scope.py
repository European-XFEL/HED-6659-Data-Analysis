"""Read the scope's logical acquisitions using their recorded train IDs."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from extra_data import DataCollection
from extra_data.exceptions import PropertyNameError, SourceNameError

SCOPE = "HED_PLAYGROUND/SCOPE/TEXTRONIX_TEST"
OUTPUT = f"{SCOPE}:output"
PROFILE_SCOPE = "HED_DIPOLE/SCOPE/PROFILES_515"
CH2_CORRECTED = (f"{PROFILE_SCOPE}:ch2.output", "data.corrected")
CH1_CORRECTED = (OUTPUT, "ch1.corrected")


def power_scope_key(run):
    """Choose by run creation year. For undated runs use CH2 if recorded."""
    date = run.run_metadata().get("creationDate")
    if date:
        return CH2_CORRECTED if int(date[:4]) >= 2026 else CH1_CORRECTED
    return (
        CH2_CORRECTED if CH2_CORRECTED[0] in run.instrument_sources else CH1_CORRECTED
    )


def scope_layout(ch4, points, trigger_level):
    """Return the (storage row, sample start) for each indexed acquisition."""
    ch4 = np.asarray(ch4)
    if (
        ch4.ndim != 2
        or not isinstance(points, (int, np.integer))
        or points < 2
        or ch4.shape[1] < points
        or ch4.shape[1] % points
    ):
        raise ValueError(
            "CH4 storage width must be a multiple of the acquisition length"
        )
    return _decode_rows(ch4, len(ch4), points, ch4.shape[1], trigger_level)


def _decode_rows(rows, n_rows, points, width, trigger_level):
    if np.asarray(trigger_level).dtype.kind not in "iuf" or not np.isfinite(
        trigger_level
    ):
        raise ValueError("CH4 trigger level must be finite")

    layout = []
    for row, waveform in enumerate(rows):
        if (
            waveform.shape != (width,)
            or waveform.dtype.kind not in "iuf"
            or not np.isfinite(waveform).all()
        ):
            raise ValueError(
                "CH4 requires finite samples with a consistent storage width"
            )
        blocks = waveform.reshape(-1, points)
        high = blocks >= trigger_level
        edges = np.count_nonzero((blocks[:, :-1] < trigger_level) & high[:, 1:], axis=1)
        populated = edges == 1
        count = int(populated.sum())
        if (
            high[:, 0].any()
            or (edges > 1).any()
            or not np.array_equal(populated, high.any(axis=1))
            or not np.array_equal(populated, np.arange(len(blocks)) < count)
        ):
            raise ValueError(
                "CH4 populated blocks must form a prefix with one rising edge each"
            )
        if count:
            if row != len(layout) or row + count > n_rows:
                raise ValueError(
                    "CH4 groups leave a gap or overlap in indexed acquisitions"
                )
            layout.extend((row, block * points) for block in range(count))
    if len(layout) != n_rows:
        raise ValueError("CH4 groups do not cover every indexed acquisition")
    return layout


@dataclass
class _Channel:
    key: object
    tags: np.ndarray
    sequences: tuple[int, ...]
    points: int
    width: int


def _dataset(key, file):
    # The channel's public shape describes the collection, while each sequence
    # stores its own HDF5 dataset. In-memory readers have no HDF5 handle.
    if hasattr(key, "hdf5_data_path"):
        return file.file[key.hdf5_data_path]
    return None


def _virtual_index(key):
    """Describe full raw-row ranges in an EXtra-data overview dataset."""
    datasets = [_dataset(key, file) for file in key.files]
    if not any(dataset is not None and dataset.is_virtual for dataset in datasets):
        return None
    if len(datasets) != 1 or datasets[0].ndim != 2:
        raise ValueError("Scope requires one two-dimensional overview per channel")
    dataset = datasets[0]
    ranges = []
    for mapping in dataset.virtual_sources():
        path = (Path(key.files[0].filename).parent / mapping.file_name).resolve()
        (first, column), (last, final_column) = mapping.vspace.get_select_bounds()
        (raw_first, raw_column), (raw_last, raw_final_column) = (
            mapping.src_space.get_select_bounds()
        )
        width = dataset.shape[1]
        if (
            mapping.dset_name != key.hdf5_data_path
            or (column, final_column) != (0, width - 1)
            or (raw_column, raw_final_column) != (0, width - 1)
            or raw_last - raw_first != last - first
            or mapping.vspace.get_select_npoints() != (last - first + 1) * width
            or mapping.src_space.get_select_npoints() != (last - first + 1) * width
        ):
            raise ValueError("Scope virtual rows do not map one-to-one to raw storage")
        ranges.append((first, last + 1, path, raw_first))

    index = {}
    expected = 0
    for first, stop, path, raw_first in sorted(ranges):
        begin, end = index.get(path, (first, first))
        if first != expected or first != end or raw_first != first - begin:
            raise ValueError("Scope virtual rows skip or reorder raw storage")
        index[path] = (begin, stop)
        expected = stop
    if expected != dataset.shape[0]:
        raise ValueError("Scope virtual rows do not cover the full dataset")
    return index


@contextmanager
def _physical_run(run, key, index):
    if index is None:
        yield run
        return
    if not index or any(not path.is_file() for path in index):
        raise ValueError("CH1 virtual dataset refers to unavailable raw files")
    with DataCollection.from_paths(
        sorted(index), is_single_run=True, parallelize=False
    ) as physical:
        raw_key = physical[CH1_CORRECTED]
        tags = key.train_id_coordinates()
        if not np.array_equal(tags, raw_key.train_id_coordinates()):
            raise ValueError(
                "Scope needs the complete physical acquisition index to decode selected rows"
            )
        for file in raw_key.files:
            first, stop = index[Path(file.filename)]
            _, raw_count = file.get_index(OUTPUT, "ch1")
            if not np.array_equal(tags[first:stop], file.train_ids[raw_count != 0]):
                raise ValueError(
                    "CH1 virtual acquisition tags differ from the raw index"
                )
        yield physical


def _channel(run, name):
    key = run[OUTPUT, f"{name}.corrected"]
    tags = key.train_id_coordinates()
    if tags.ndim != 1 or tags.dtype.kind not in "ui" or np.any(tags[1:] <= tags[:-1]):
        raise ValueError(f"{name} requires unique ordered acquisition tags")

    if len(key.shape) != 2 or key.shape[0] != len(tags):
        raise ValueError(f"{name} requires one waveform per indexed storage row")
    width = key.shape[1]

    # Validate the actual raw row indices. EXtra-data compacts indexed rows
    # and would otherwise hide skipped or duplicated storage positions.
    sequences = []
    for file in key.files:
        first, count = file.get_index(OUTPUT, name)
        present = count != 0
        indexed_tags = file.train_ids[present]
        if not len(indexed_tags):
            continue
        valid = getattr(file, "validity_flag", None)
        if (
            not np.all(count[present] == 1)
            or not np.array_equal(first[present], np.arange(len(indexed_tags)))
            or (valid is not None and not np.all(valid[present]))
        ):
            raise ValueError(
                f"{name} index does not describe consecutive single-acquisition rows"
            )
        dataset = _dataset(key, file)
        if dataset is not None and (
            dataset.is_virtual
            or dataset.ndim != 2
            or dataset.shape[1] != width
            or dataset.shape[0] < len(indexed_tags)
        ):
            raise ValueError(f"{name} requires consistent physical storage row widths")
        sequences.append(indexed_tags)
    sequences.sort(key=lambda sequence: sequence[0])
    indexed_tags = np.concatenate(sequences) if sequences else ()
    if not np.array_equal(indexed_tags, tags):
        raise ValueError(
            f"{name} needs the complete physical acquisition index to decode selected rows"
        )
    boundaries = tuple(int(i) for i in np.cumsum([len(seq) for seq in sequences]))

    if not len(tags):
        return _Channel(key, tags, boundaries, 0, width)

    metadata = {}
    for field in ("trainId", "nr_points", "nr_frames"):
        data = run[OUTPUT, f"{name}.{field}"]
        if not np.array_equal(data.train_id_coordinates(), tags):
            raise ValueError(f"{name}.{field} has different acquisition tags")
        values = data.ndarray()
        if values.shape != tags.shape or values.dtype.kind not in "ui":
            raise ValueError(f"{name}.{field} requires an integer per acquisition")
        metadata[field] = values
    if not np.array_equal(metadata["trainId"], tags):
        raise ValueError(f"{name} payload train IDs differ from the raw index")
    if not np.all(metadata["nr_frames"] == 1):
        raise ValueError(f"{name} has a capture with more or fewer than one frame")
    points = np.unique(metadata["nr_points"])
    if points.size != 1 or points[0] < 2:
        raise ValueError(f"{name} requires a stable integer acquisition length")
    points = int(points[0])
    if width < points or width % points:
        raise ValueError(
            f"{name} storage width must be a multiple of the acquisition length"
        )
    return _Channel(key, tags, boundaries, points, width)


def _require_matching_channels(reference, channel, name):
    if (
        reference.width != channel.width
        or reference.points != channel.points
        or reference.sequences != channel.sequences
        or not np.array_equal(reference.tags, channel.tags)
    ):
        raise ValueError(f"{name} and CH1 have different acquisition indexes or shapes")


def _control_value(run, key, device=SCOPE):
    values = np.unique(run[device, key].ndarray())
    if values.size != 1:
        raise ValueError(f"Scope requires one {key}")
    return values[0]


def _marker_layout(run, markers):
    source = _control_value(run, "triggerSource")
    level = _control_value(run, "triggerLevel")
    if source not in ("CH4", b"CH4"):
        raise ValueError("Scope requires CH4 as the trigger source")

    layout = []
    lower = 0
    for upper in markers.sequences:
        waveforms = (
            markers.key.train_from_id(int(tag))[1] for tag in markers.tags[lower:upper]
        )
        layout.extend(
            (lower + storage, start)
            for storage, start in _decode_rows(
                waveforms, upper - lower, markers.points, markers.width, level
            )
        )
        lower = upper
    return layout


class ScopeAcquisitions:
    """Map logical acquisitions to individual blocks within stored waveforms."""

    def __init__(self, tags, points, keys, layout):
        self.tags = tags
        self.points = points
        self.sample_rate = None
        self._keys = keys
        self._storage_by_tag = {
            int(tag): (int(tags[row]), start) for tag, (row, start) in zip(tags, layout)
        }
        self._last_row = {}

    def read(self, tag, *, channel="ch1"):
        """Return the waveform, storage train ID and starting sample for a tag."""
        storage_tag, start = self._storage_by_tag[tag]
        cached_tag, waveform = self._last_row.get(channel, (None, None))
        if storage_tag != cached_tag:
            key = self._keys[channel]
            _, waveform = key.train_from_id(storage_tag)
            if waveform.shape != (key.shape[1],):
                raise ValueError(
                    f"{channel} storage row {storage_tag} has an invalid shape"
                )
            self._last_row[channel] = (storage_tag, waveform)
        return waveform[start : start + self.points], storage_tag, start


def decode_scope(run, *, additional_channels=(), validate_markers=False):
    """Decode raw scope storage and optionally check CH4 on unpacked rows."""
    key = run[CH1_CORRECTED]
    return _decode_scope(run, key, additional_channels, validate_markers)


def _decode_scope(run, key, additional_channels, validate_markers):
    index = _virtual_index(key)
    with _physical_run(run, key, index) as physical:
        signal = _channel(physical, "ch1")
        channels = {"ch1": key}
        for name in additional_channels:
            channel = _channel(physical, name)
            _require_matching_channels(signal, channel, name)
            original = run[OUTPUT, f"{name}.corrected"]
            if index != _virtual_index(original):
                raise ValueError(f"{name} and CH1 have different virtual storage rows")
            channels[name] = original

        if len(signal.tags) and (signal.width != signal.points or validate_markers):
            markers = _channel(physical, "ch4")
            _require_matching_channels(signal, markers, "CH4")
            layout = _marker_layout(run, markers)
        else:
            layout = ((index, 0) for index in range(len(signal.tags)))
    return ScopeAcquisitions(signal.tags, signal.points, channels, layout)


class _ProfileAcquisitions:
    """CH2 stores one complete, already corrected signal per acquisition."""

    def __init__(self, key):
        self._key = key
        self.tags = key.train_id_coordinates()
        self.sample_rate = None

    def read(self, tag):
        stored_tag, samples = self._key.train_from_id(tag)
        if stored_tag != tag or samples.ndim != 1:
            raise ValueError(f"Expected one CH2 signal at train {tag}")
        return samples, tag, 0


def read_scope(run):
    """Prepare power acquisitions with the scope sample rate in Hz.

    Before 2026 the collection must include the complete CH1 acquisition
    index. A packed acquisition can start in a row under an earlier train ID.
    """
    source_key = power_scope_key(run)
    try:
        key = run[source_key]
    except (SourceNameError, PropertyNameError):
        return None
    try:
        if source_key == CH2_CORRECTED:
            scope = _ProfileAcquisitions(key)
            device = PROFILE_SCOPE
        else:
            scope = _decode_scope(run, key, (), False)
            device = SCOPE
        if len(scope.tags):
            sample_rate = _control_value(run, "samplerate", device)
            if (
                np.asarray(sample_rate).dtype.kind not in "iuf"
                or not np.isfinite(sample_rate)
                or sample_rate <= 0
            ):
                raise ValueError("Scope sample rate must be finite and positive")
            scope.sample_rate = float(sample_rate)
    except (SourceNameError, PropertyNameError) as error:
        raise ValueError(f"Scope acquisition metadata is missing: {error}") from error
    return scope
