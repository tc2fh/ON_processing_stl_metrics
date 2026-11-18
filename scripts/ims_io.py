#!/usr/bin/env python3
"""Lazy reader for Imaris (.ims, HDF5) multi-resolution volumes, without napari or Qt.

An ImsFile exposes the file's extent in um, its channels (color, color range, name) and one lazy
array per (channel, resolution level) that supports NumPy basic indexing, so it can be handed to
napari directly as one level of a multiscale layer. Imaris builds level k by binning level k - 1
2x per axis from the origin (the odd remainder is dropped; an axis may also be skipped), so level
k has a whole-number factor per axis and voxel size = level 0 voxel size * factor, NOT extent /
size. Each ImsLevel presents the virtual shape level 0 size / factor, rounded to the nearest whole
number (the smallest far-edge error), because napari derives its own factor from shape 0 / shape k;
voxels beyond the true
ImageSize attributes (Imaris also pads the stored datasets to whole chunks) read as zero.
Gzip-compressed chunks are read raw and decompressed with zlib on a thread pool (h5py holds one
global lock, so this is what makes reads parallel); decompressed chunks live in one LRU cache with
a byte budget shared by all arrays of the file. All coordinates are in napari's (z, y, x) order.
"""

from __future__ import annotations

import itertools
import os
import threading
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from types import EllipsisType

import h5py
import numpy as np

DEFAULT_CACHE_BYTES = 16 * 2**30
MAX_READ_BYTES = 16 * 2**30
Index = int | slice | EllipsisType | tuple[int | slice | EllipsisType, ...]


@dataclass(frozen=True)
class ImsChannel:
    """Display metadata of one channel.

    Attributes:
        color: (r, g, b) in 0 to 1 (white when the channel is table-colored and has no single color).
        color_range: (low, high) intensity range that Imaris maps to black and full color.
        name: Channel name, "channel N" when the file leaves it unset (Imaris writes "(name not specified)").
    """

    color: tuple[float, float, float]
    color_range: tuple[float, float]
    name: str


def read_text(attributes: h5py.AttributeManager, key: str) -> str:
    """Read an HDF5 attribute that Imaris stores as an array of single bytes (or a plain string).

    Args:
        attributes: Attributes of an HDF5 group.
        key: Attribute name.

    Returns:
        The attribute joined into one string.

    Raises:
        KeyError: If the attribute does not exist.
    """
    value = attributes[key]
    if isinstance(value, np.ndarray):
        return b"".join(value.tolist()).decode("ascii")
    return value.decode("ascii") if isinstance(value, bytes) else str(value)


class ImsLevel:
    """One channel at one resolution level as a lazy array.

    It implements the array interface napari needs (shape, dtype, ndim, size, chunks, __getitem__,
    __array__). Indexing accepts ints, slices (any step, negative values, out-of-range stops),
    Ellipsis and tuples of those, with NumPy semantics, and reads only the chunks it touches.

    Attributes:
        shape: Virtual (z, y, x) size level 0 size / factor rounded, at least true_shape; zero beyond true_shape.
        true_shape: Size in voxels stored in the file (the ImageSize attributes).
        dtype: Voxel type.
        chunks: Stored chunk shape.
        factor: Whole-number binning factor relative to level 0 per axis.
        scale: Voxel size in um per axis (level 0 voxel size * factor).
        translate: Position in um of the center of voxel (0, 0, 0).
    """

    def __init__(
        self,
        owner: ImsFile,
        dataset: h5py.Dataset,
        true_shape: tuple[int, int, int],
        factor: np.ndarray,
        voxel: np.ndarray,
    ) -> None:
        """Wrap one stored dataset.

        Args:
            owner: File that provides the lock, thread pool and chunk cache.
            dataset: The 3D (z, y, x) chunked dataset (stored size at least true_shape).
            true_shape: True image size (z, y, x).
            factor: Binning factor of this level relative to level 0 per axis.
            voxel: Level 0 voxel size in um per axis.
        """
        self.owner, self.dataset, self.true_shape = owner, dataset, true_shape
        self.factor, self.dtype, self.chunks = factor, dataset.dtype, tuple(dataset.chunks)
        self.shape = tuple(int(s) for s in np.maximum(np.floor(owner.level0_shape / factor + 0.5), true_shape))
        self.scale = voxel * factor
        self.translate = owner.extent_min + self.scale / 2
        # HDF5 gzip is a zlib stream; anything else (shuffle, checksum, other codecs) uses h5py.
        self.raw_gzip = dataset.compression == "gzip" and not (
            dataset.shuffle or dataset.fletcher32 or dataset.scaleoffset
        )
        self.id = id(self)

    @property
    def ndim(self) -> int:
        """Number of dimensions.

        Returns:
            Always 3.
        """
        return 3

    @property
    def size(self) -> int:
        """Number of voxels of the virtual shape.

        Returns:
            Product of the shape.
        """
        return int(np.prod(self.shape, dtype=np.int64))

    def __array__(self, dtype: np.dtype | None = None, copy: bool | None = None) -> np.ndarray:
        """Read the whole level (only sensible for small levels).

        Args:
            dtype: Optional output type.
            copy: Ignored; the result is always a new array.

        Returns:
            The full level as a NumPy array.

        Raises:
            ValueError: If the level is larger than MAX_READ_BYTES.
        """
        return np.asarray(self[...], dtype=dtype)

    def __getitem__(self, key: Index) -> np.ndarray:
        """Read a NumPy-style basic-indexed region.

        Args:
            key: Int, slice, Ellipsis or a tuple of those (at most one Ellipsis, at most 3 entries).

        Returns:
            New array with NumPy's result shape (axes indexed by an int are dropped).

        Raises:
            IndexError: If an int is out of range or there are too many indices.
            TypeError: If an index is not an int, slice or Ellipsis.
            ValueError: If the dense box spanned by the key is larger than MAX_READ_BYTES.
        """
        keys = list(key) if isinstance(key, tuple) else [key]
        ellipsis = [i for i, k in enumerate(keys) if k is Ellipsis]
        if len(ellipsis) > 1 or len(keys) - len(ellipsis) > 3:
            raise IndexError(f"{self.owner.path}: too many indices for a 3D array: {key!r}")
        if ellipsis:
            keys[ellipsis[0] : ellipsis[0] + 1] = [slice(None)] * (3 - len(keys) + 1)
        keys += [slice(None)] * (3 - len(keys))

        ranges, kept = [], []  # one range per axis; kept: axes that remain in the result
        for axis, (item, size) in enumerate(zip(keys, self.shape, strict=True)):
            if isinstance(item, slice):
                ranges.append(range(*item.indices(size)))
                kept.append(axis)
            else:
                index = int(item) if isinstance(item, np.integer) else item
                if not isinstance(index, int):
                    raise TypeError(f"{self.owner.path}: unsupported index {item!r}")
                if not -size <= index < size:
                    raise IndexError(
                        f"{self.owner.path}: index {index} is out of bounds for axis {axis} with size {size}"
                    )
                ranges.append(range(index % size, index % size + 1))
        result_shape = tuple(len(ranges[axis]) for axis in kept)
        if any(len(r) == 0 for r in ranges):
            return np.empty(result_shape, self.dtype)

        # Dense box [low, high) covering every requested voxel, read chunk by chunk, then strided.
        low = [min(r[0], r[-1]) for r in ranges]
        high = [max(r[0], r[-1]) + 1 for r in ranges]
        nbytes = int(np.prod([h - lo for lo, h in zip(low, high, strict=True)], dtype=np.int64)) * self.dtype.itemsize
        if nbytes > MAX_READ_BYTES:
            raise ValueError(
                f"{self.owner.path}: refusing to read a dense box of {nbytes / 2**30:.1f} GiB "
                f"(limit {MAX_READ_BYTES / 2**30:.0f} GiB); request a smaller region"
            )
        box = np.zeros([h - lo for lo, h in zip(low, high, strict=True)], self.dtype)
        stored = [min(h, t) for h, t in zip(high, self.true_shape, strict=True)]  # beyond true_shape stays zero
        if all(lo < s for lo, s in zip(low, stored, strict=True)):
            self.owner.read_box(self, low, stored, box)
        strided = box[tuple(slice(None, None, r.step) for r in ranges)]
        return strided.reshape(result_shape)


class ImsFile:
    """An open Imaris file: extent, channels and lazy per-level arrays, with a shared chunk cache.

    Attributes:
        path: The file path.
        extent_min: Image minimum corner in um (z, y, x).
        extent_max: Image maximum corner in um (z, y, x).
        channels: Display metadata per channel.
        levels: Number of resolution levels (0 is full resolution).
        level0_shape: True size of level 0 (z, y, x).
        cache_limit: Chunk cache byte budget.
    """

    def __init__(self, path: Path | str, cache_bytes: int = DEFAULT_CACHE_BYTES) -> None:
        """Open a file read-only and read all of its metadata.

        Args:
            path: Imaris .ims file.
            cache_bytes: Byte budget of the decompressed-chunk cache.

        Raises:
            OSError: If the file does not exist or is not readable HDF5.
            ValueError: If the file is HDF5 but lacks the Imaris layout or has inconsistent metadata.
        """
        self.path, self.cache_limit = Path(path), cache_bytes
        self.lock = threading.Lock()  # serializes every h5py call (h5py is not thread safe)
        self.cache_lock = threading.Lock()
        self.cache: OrderedDict[tuple[int, tuple[int, ...]], np.ndarray] = OrderedDict()
        self.cached_bytes = 0
        self.closed = False
        self.pool = ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 1), thread_name_prefix="ims")
        try:
            self.file = h5py.File(self.path, "r")
        except OSError as error:
            self.pool.shutdown()
            raise OSError(f"{self.path}: cannot open as an HDF5 file ({error})") from error
        try:
            info = self.file["DataSetInfo/Image"].attrs
            # Imaris stores x, y, z; everything here is z, y, x.
            self.extent_min = np.array([float(read_text(info, f"ExtMin{i}")) for i in (2, 1, 0)])
            self.extent_max = np.array([float(read_text(info, f"ExtMax{i}")) for i in (2, 1, 0)])
            self.levels = 0
            while f"DataSet/ResolutionLevel {self.levels}" in self.file:
                self.levels += 1
            channel_count = 0
            while f"DataSet/ResolutionLevel 0/TimePoint 0/Channel {channel_count}" in self.file:
                channel_count += 1
            if not self.levels or not channel_count:
                raise ValueError("no DataSet/ResolutionLevel N/TimePoint 0/Channel N groups")
            self.channels = []
            for channel in range(channel_count):
                attributes = self.file[f"DataSetInfo/Channel {channel}"].attrs
                name = read_text(attributes, "Name") if "Name" in attributes else ""
                name = name if name and not name.startswith("(name not specified)") else f"channel {channel}"
                # table-colored channels (such as label volumes) have no Color: show them in white
                text = read_text(attributes, "Color") if "Color" in attributes else "1 1 1"
                color = tuple(float(v) for v in text.split())
                color_range = tuple(float(v) for v in read_text(attributes, "ColorRange").split())
                if len(color) != 3 or len(color_range) != 2:
                    raise ValueError(f"channel {channel} has a malformed Color or ColorRange")
                self.channels.append(ImsChannel(color, color_range, name))
            stored = []  # per level: [(dataset, true shape)] per channel
            for level in range(self.levels):
                row = []
                for channel in range(channel_count):
                    group = self.file[f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel {channel}"]
                    shape = tuple(int(read_text(group.attrs, f"ImageSize{axis}")) for axis in "ZYX")
                    dataset = group["Data"]
                    if (
                        dataset.ndim != 3
                        or dataset.chunks is None
                        or any(s > p or s < 1 for s, p in zip(shape, dataset.shape, strict=True))
                    ):
                        raise ValueError(
                            f"level {level} channel {channel} is not a chunked 3D dataset of the stated size"
                        )
                    row.append((dataset, shape))
                if len({shape for _, shape in row}) != 1:
                    raise ValueError(f"the channels of level {level} differ in size")
                stored.append(row)
            self.level0_shape = np.array(stored[0][0][1])
            voxel = (self.extent_max - self.extent_min) / self.level0_shape
            factor = np.ones(3, dtype=np.int64)
            self.arrays = []
            for level, row in enumerate(stored):
                if level:  # Imaris bins 2x (or 1x on a skipped axis) per level; factors accumulate
                    ratio = np.array(stored[level - 1][0][1]) / np.array(row[0][1])
                    factor = factor * np.maximum(np.rint(ratio), 1).astype(np.int64)
                self.arrays.append([ImsLevel(self, dataset, shape, factor, voxel) for dataset, shape in row])
        except (KeyError, ValueError, TypeError, OSError) as error:
            self.close()
            raise ValueError(f"{self.path}: not a valid Imaris file ({type(error).__name__}: {error})") from error

    @property
    def cache_bytes(self) -> int:
        """Bytes currently held by the chunk cache.

        Returns:
            Sum of the sizes of the cached chunks.
        """
        return self.cached_bytes

    def close(self) -> None:
        """Stop the thread pool and close the file; further reads fail and reads in flight cache nothing.

        Returns:
            None.
        """
        with self.cache_lock:
            self.closed = True
        self.pool.shutdown(wait=True)
        with self.lock:
            if self.file:
                self.file.close()
        with self.cache_lock:
            self.cache.clear()
            self.cached_bytes = 0

    def level(self, channel: int, level: int) -> ImsLevel:
        """Get the lazy array of one channel at one resolution level.

        Args:
            channel: Channel index.
            level: Resolution level, 0 being full resolution.

        Returns:
            The lazy (z, y, x) array.

        Raises:
            IndexError: If the channel or level does not exist.
        """
        if not (0 <= channel < len(self.channels) and 0 <= level < self.levels):
            raise IndexError(
                f"{self.path}: no channel {channel} at level {level} "
                f"({len(self.channels)} channels, {self.levels} levels)"
            )
        return self.arrays[level][channel]

    def read_box(self, array: ImsLevel, low: list[int], high: list[int], out: np.ndarray) -> None:
        """Fill the start of out with the dense box [low, high) of an array, one chunk per thread-pool task.

        Each task takes its chunk from the cache or reads it raw under the file lock (h5py slicing
        for non-gzip chunks) and decompresses it with zlib outside the lock, so decoding runs in
        parallel. When one task fails the others are cancelled and the error is raised. Safe to
        call from several threads at once.

        Args:
            array: The level to read.
            low: Inclusive start voxel per axis.
            high: Exclusive end voxel per axis (inside the true size).
            out: Destination, at least as large as high - low; the box lands at out[:high - low].

        Raises:
            ValueError: If the file is closed.
        """
        if self.closed:
            raise ValueError(f"{self.path}: the file is closed")
        chunk = array.chunks
        grid = [range(lo // c, (hi - 1) // c + 1) for lo, hi, c in zip(low, high, chunk, strict=True)]
        indices = list(itertools.product(*grid))
        if len(indices) == 1:
            self.copy_chunk(array, indices[0], low, high, out)
            return
        futures = [self.pool.submit(self.copy_chunk, array, index, low, high, out) for index in indices]
        try:
            for future in futures:
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            wait(futures)
            raise

    def copy_chunk(
        self, array: ImsLevel, index: tuple[int, ...], low: list[int], high: list[int], out: np.ndarray
    ) -> None:
        """Get one chunk (cache, else disk), keep it in the cache and copy its part of the box into out.

        The cache evicts least recently used chunks until its byte budget holds; a chunk larger than
        the whole budget, or read while the file closes, is not cached.

        Args:
            array: The level the chunk belongs to.
            index: Chunk grid index (z, y, x).
            low: Inclusive start voxel of the requested box.
            high: Exclusive end voxel of the requested box.
            out: Destination of the requested box.
        """
        chunk, key = array.chunks, (array.id, index)
        with self.cache_lock:
            data = self.cache.get(key)
            if data is not None:
                self.cache.move_to_end(key)
        if data is None:
            offset = tuple(i * c for i, c in zip(index, chunk, strict=True))
            raw = None
            with self.lock:
                if array.raw_gzip:
                    try:
                        mask, raw = array.dataset.id.read_direct_chunk(offset)
                    except (OSError, KeyError):  # an unwritten chunk is a fill value: let h5py produce it
                        mask = 1
                    if mask:
                        raw = None
                if raw is None:
                    data = array.dataset[tuple(slice(o, o + c) for o, c in zip(offset, chunk, strict=True))]
            if raw is not None:
                data = np.frombuffer(zlib.decompress(raw), array.dtype).reshape(chunk)
            with self.cache_lock:
                if not self.closed and key not in self.cache and data.nbytes <= self.cache_limit:
                    self.cache[key] = data
                    self.cached_bytes += data.nbytes
                    while self.cached_bytes > self.cache_limit:
                        self.cached_bytes -= self.cache.popitem(last=False)[1].nbytes
        start = [max(i * c, lo) for i, c, lo in zip(index, chunk, low, strict=True)]
        stop = [min((i + 1) * c, hi) for i, c, hi in zip(index, chunk, high, strict=True)]
        out[tuple(slice(s - lo, e - lo) for s, e, lo in zip(start, stop, low, strict=True))] = data[
            tuple(slice(s - i * c, e - i * c) for s, e, i, c in zip(start, stop, index, chunk, strict=True))
        ]
