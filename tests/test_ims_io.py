"""Tests for scripts/ims_io.py on a small synthetic Imaris file (and the real one when it is present)."""

import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np
import pytest

from scripts import ims_io
from scripts.ims_io import ImsFile

# The real image is too large for the repository. It lies in the data folder: the one the environment variable
# LIVINGEYE_DATA names, otherwise the folder two levels above the repo (<data>/processing_stl/<repo>).
REAL_FILE = Path(os.environ.get("LIVINGEYE_DATA") or Path(__file__).resolve().parents[1].parent.parent)
REAL_FILE = REAL_FILE / "F29_74_1_5X_all_6um__singleViewStitch_Sbg_Dcv_imaris_p_0.ims"
CHUNKS = (8, 16, 16)
CHUNK_BYTES = 8 * 16 * 16 * 2
LEVEL0 = (45, 70, 100)  # odd z, so every binned level drops a remainder
SHUFFLED_LEVEL = 2  # stored with shuffle, which forces the h5py fallback
EXT_MIN_XYZ, VOXEL_XYZ = (10.0, 20.0, 30.0), (0.5, 0.4, 2.0)
PADDING = 7777
BRIGHT = 60000
# two bright blocks (voxel box at level 0), aligned to 8 voxels; the second lies near the far corner
BLOCKS = [((16, 32, 64), (24, 48, 80)), ((24, 56, 88), (32, 64, 96))]


def bytes_array(text: str) -> np.ndarray:
    """Encode text as an array of single bytes, the way Imaris stores its attributes.

    Args:
        text: ASCII text.

    Returns:
        Array of dtype S1, one element per character.
    """
    return np.array([bytes([c]) for c in text.encode()], dtype="S1")


def bin_level(data: np.ndarray, flags: tuple[bool, bool, bool]) -> np.ndarray:
    """Bin 2x per flagged axis from the origin as Imaris does (mean, odd remainder dropped).

    Args:
        data: 3D array.
        flags: Which axes are binned.

    Returns:
        The binned array in the dtype of data.
    """
    result = data.astype(np.float64)
    for axis, flag in enumerate(flags):
        if flag:
            keep = [slice(None)] * 3
            keep[axis] = slice(0, result.shape[axis] // 2 * 2)
            cut = result[tuple(keep)]
            shape = list(cut.shape)
            shape[axis : axis + 1] = [cut.shape[axis] // 2, 2]
            result = cut.reshape(shape).mean(axis=axis + 1)
    return np.rint(result).astype(data.dtype)


def virtual(true: np.ndarray, level: int) -> np.ndarray:
    """Pad a true level with zeros to the virtual shape round(LEVEL0 / 2 ** level) that ImsLevel presents.

    Args:
        true: True data of a level of the default synthetic file.
        level: Its resolution level.

    Returns:
        The zero-padded array.
    """
    result = np.zeros([int(s / 2**level + 0.5) for s in LEVEL0], true.dtype)
    result[tuple(slice(s) for s in true.shape)] = true
    return result


def write_ims(
    path: Path, channels: int = 2, levels: int = 3, flat_z_level: int | None = None, dtype: type = np.uint16
) -> dict[tuple[int, int], np.ndarray]:
    """Write a synthetic Imaris file and return the true data of every (level, channel).

    Level k is the real 2x binning of level k - 1 (odd sizes lose their remainder; at flat_z_level the
    z axis is not binned, as Imaris sometimes does). Datasets are padded to whole chunks with a junk
    value, gzip is level 2 (SHUFFLED_LEVEL adds shuffle), all metadata are arrays of single bytes,
    and level 0 holds noise plus the two BRIGHT blocks.

    Args:
        path: File to write.
        channels: Number of channels.
        levels: Number of resolution levels.
        flat_z_level: Level at which z is not binned, or None.
        dtype: Voxel type.

    Returns:
        True (unpadded) data per (level, channel).
    """
    rng = np.random.default_rng(0)
    truth = {}
    with h5py.File(path, "w") as file:
        info = file.create_group("DataSetInfo/Image")
        for i in range(3):
            info.attrs[f"ExtMin{i}"] = bytes_array(f"{EXT_MIN_XYZ[i]:.3f}")
            info.attrs[f"ExtMax{i}"] = bytes_array(f"{EXT_MIN_XYZ[i] + LEVEL0[2 - i] * VOXEL_XYZ[i]:.3f}")
        for channel in range(channels):
            group = file.create_group(f"DataSetInfo/Channel {channel}")
            group.attrs["Color"] = bytes_array("1.000 0.000 0.000" if channel == 0 else "0.000 1.000 0.500")
            group.attrs["ColorRange"] = bytes_array("10 3500")
            data = rng.integers(0, 2000, LEVEL0).astype(dtype)
            for lo, hi in BLOCKS:
                data[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))] = BRIGHT
            for level in range(levels):
                if level:
                    data = bin_level(data, (level != flat_z_level, True, True))
                padded = tuple(-(-s // c) * c for s, c in zip(data.shape, CHUNKS, strict=True))
                group = file.create_group(f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel {channel}")
                for axis, size in zip("ZYX", data.shape, strict=True):
                    group.attrs[f"ImageSize{axis}"] = bytes_array(str(size))
                full = np.full(padded, PADDING, dtype=dtype)
                full[tuple(slice(s) for s in data.shape)] = data
                options = {"shuffle": True} if level == SHUFFLED_LEVEL else {}
                group.create_dataset(
                    "Data", data=full, chunks=CHUNKS, compression="gzip", compression_opts=2, **options
                )
                truth[level, channel] = data
    return truth


@pytest.fixture
def truth(tmp_path: Path) -> dict[tuple[int, int], np.ndarray]:
    """Write test.ims into tmp_path and return its true data.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        True data per (level, channel).
    """
    return write_ims(tmp_path / "test.ims")


@pytest.fixture
def ims_path(tmp_path: Path, truth: dict[tuple[int, int], np.ndarray]) -> Path:
    """Locate the synthetic file written by the truth fixture.

    Args:
        tmp_path: Pytest temporary directory.
        truth: Fixture that writes the file.

    Returns:
        Path of test.ims.
    """
    return tmp_path / "test.ims"


@pytest.fixture
def ims(ims_path: Path) -> Iterator[ImsFile]:
    """Open the synthetic file with the default cache.

    Args:
        ims_path: Path of the file.

    Yields:
        The open file, closed afterwards.
    """
    opened = ImsFile(ims_path)
    yield opened
    opened.close()


SLICES = [
    (),
    ...,
    5,
    -1,
    (slice(None), 3),
    (slice(None), slice(None), -2),
    (3, slice(None), 7),
    (slice(2, 40, 3),),
    (slice(None, None, -1),),
    (slice(40, 2, -5), 4, slice(None, None, 7)),
    (slice(-1000, 1000),),
    (slice(None), slice(-1000, 5), slice(95, 1000)),
    (..., 4),
    (3, ...),
    (2, ..., 9),
    (slice(5, 5),),
    (slice(10, 2),),
    (slice(None), slice(30, 30), slice(None)),
    (..., slice(None, None, 2)),
    (slice(7, 9), slice(15, 17), slice(31, 33)),
    (slice(0, 1), slice(0, 1), slice(0, 1)),
    (slice(8, 16), slice(16, 32), slice(32, 48)),
    (slice(7, 17, 9), slice(1, 69, 17), slice(-3, None)),
    (np.int64(2), slice(3, 9)),
    (slice(None, None, -3), slice(None, None, -4), slice(None, None, -5)),
    (slice(21, 23), slice(34, 36), slice(48, 50)),  # reaches the zero-filled virtual voxels of level 1
    (-1, -1, -1),
]


@pytest.mark.parametrize("key", SLICES, ids=repr)
@pytest.mark.parametrize("level", [0, 1, 2])
def test_slicing_matches_numpy(ims, truth, key, level: int) -> None:
    """Every kind of index napari or users may issue gives exactly what NumPy gives on the virtual array.

    Level 2 uses the h5py fallback, and the voxels beyond the true size read as zeros.
    """
    for channel in (0, 1):
        array, reference = ims.level(channel, level), virtual(truth[level, channel], level)
        assert array.shape == reference.shape
        try:
            expected = reference[key]
        except IndexError:
            with pytest.raises(IndexError):
                array[key]
            continue
        result = array[key]
        assert result.shape == expected.shape and result.dtype == expected.dtype
        assert np.array_equal(result, expected)


def test_metadata_and_geometry(ims, truth) -> None:
    """Extent, channels, binning factors, virtual and true shapes, scales and translations of every level."""
    assert ims.levels == 3 and len(ims.channels) == 2
    assert np.allclose(ims.extent_min, (30.0, 20.0, 10.0))
    assert np.allclose(ims.extent_max, (30.0 + 45 * 2.0, 20.0 + 70 * 0.4, 10.0 + 100 * 0.5))
    assert ims.channels[0].color == (1.0, 0.0, 0.0) and ims.channels[1].color == (0.0, 1.0, 0.5)
    assert ims.channels[0].color_range == (10.0, 3500.0) and ims.channels[0].name == "channel 0"
    voxel = np.array([2.0, 0.4, 0.5])
    for level in range(3):
        array = ims.level(0, level)
        assert array.true_shape == truth[level, 0].shape
        assert array.shape == tuple(int(s / 2**level + 0.5) for s in LEVEL0) and array.dtype == np.uint16
        assert array.ndim == 3 and array.size == np.prod(array.shape) and array.chunks == CHUNKS
        assert (array.factor == 2**level).all()
        assert np.allclose(array.scale, voxel * 2**level)
        assert np.allclose(array.translate, ims.extent_min + voxel * 2**level / 2)
        assert np.array_equal(np.asarray(array), virtual(truth[level, 0], level))  # padding never leaks in
    assert ims.level(0, 0).raw_gzip and not ims.level(0, 2).raw_gzip


def test_levels_register_in_um(tmp_path: Path) -> None:
    """The bright blocks sit at the same place in um at every level according to scale and translate.

    The second block is near the far corner, where a wrong scale drifts the most.
    """
    write_ims(tmp_path / "deep.ims", levels=5)
    deep = ImsFile(tmp_path / "deep.ims")
    voxel = np.array([2.0, 0.4, 0.5])
    for lo, hi in BLOCKS:
        center = deep.extent_min + (np.array(lo) + np.array(hi)) / 2 * voxel
        for level in range(5):
            array = deep.level(0, level)
            data = np.asarray(array).astype(float)
            data[data < 5000] = 0  # noise is below 2000
            grid = np.indices(data.shape)
            um = np.array([array.translate[a] + grid[a] * array.scale[a] for a in range(3)])
            near = (np.abs(um - center[:, None, None, None]) <= ((np.array(hi) - lo) * voxel)[:, None, None, None]).all(
                0
            )
            weight = np.where(near, data, 0)  # only this block
            assert np.abs((um * weight).sum(axis=(1, 2, 3)) / weight.sum() - center).max() <= 0.3 * array.scale.max()
    deep.close()


def test_axis_without_binning(tmp_path: Path) -> None:
    """A level that skips an axis (factor 1) keeps that axis's voxel size and later levels accumulate correctly."""
    truth = write_ims(tmp_path / "flat.ims", levels=3, flat_z_level=1)
    flat = ImsFile(tmp_path / "flat.ims")
    assert [flat.level(0, k).factor.tolist() for k in range(3)] == [[1, 1, 1], [1, 2, 2], [2, 4, 4]]
    assert flat.level(0, 1).true_shape[0] == 45 and flat.level(0, 1).shape == (45, 35, 50)
    assert np.allclose(flat.level(0, 2).scale, np.array([2.0, 0.4, 0.5]) * [2, 4, 4])
    assert np.array_equal(flat.level(1, 1)[...], truth[1, 1])
    flat.close()


def test_a_level_size_rounded_up_still_has_the_whole_number_factor(tmp_path: Path) -> None:
    """A level whose size is ceil(previous / 2) (ratio just below 2) keeps factor 2 instead of dropping to 1."""
    path = tmp_path / "ceil.ims"
    write_ims(path)
    with h5py.File(path, "r+") as file:
        for channel in range(2):
            file[f"DataSet/ResolutionLevel 1/TimePoint 0/Channel {channel}"].attrs["ImageSizeZ"] = bytes_array("23")
    rounded = ImsFile(path)
    assert rounded.level(0, 1).factor.tolist() == [2, 2, 2] and rounded.level(0, 1).true_shape[0] == 23
    assert rounded.level(0, 2).factor.tolist() == [4, 4, 4]
    rounded.close()


def test_table_colored_channel_and_unset_name(tmp_path: Path) -> None:
    """A channel without Color (as in Imaris label volumes) is white, and Imaris' placeholder name counts as unset."""
    path = tmp_path / "table.ims"
    write_ims(path)
    with h5py.File(path, "r+") as file:
        del file["DataSetInfo/Channel 1"].attrs["Color"]
        file["DataSetInfo/Channel 1"].attrs["Name"] = bytes_array("(name not specified)")
        file["DataSetInfo/Channel 0"].attrs["Name"] = bytes_array("vessels")
    opened = ImsFile(path)
    assert opened.channels[1].color == (1.0, 1.0, 1.0) and opened.channels[1].name == "channel 1"
    assert opened.channels[0].name == "vessels"
    opened.close()


def test_wrong_indices_raise(ims) -> None:
    """Out-of-range ints, too many indices and unsupported index types raise the NumPy exceptions."""
    array = ims.level(0, 0)
    with pytest.raises(IndexError, match="out of bounds"):
        array[45]
    with pytest.raises(IndexError, match="too many"):
        array[0, 0, 0, 0]
    with pytest.raises(IndexError, match="too many"):
        array[..., ...]
    with pytest.raises(TypeError):
        array[1.5]
    with pytest.raises(IndexError):
        ims.level(2, 0)
    with pytest.raises(IndexError):
        ims.level(0, 3)


def test_bad_files_name_the_path(tmp_path: Path) -> None:
    """Missing, non-HDF5, non-Imaris and damaged files raise OSError or ValueError naming the path."""
    missing = tmp_path / "missing.ims"
    with pytest.raises(OSError, match="missing.ims"):
        ImsFile(missing)
    text = tmp_path / "text.ims"
    text.write_text("not hdf5")
    with pytest.raises(OSError, match="text.ims"):
        ImsFile(text)
    other = tmp_path / "other.ims"
    with h5py.File(other, "w") as file:
        file.create_dataset("x", data=[1])
    with pytest.raises(ValueError, match="other.ims"):
        ImsFile(other)
    for name, delete in (("no_extent", "DataSetInfo/Image"), ("no_channel", "DataSetInfo/Channel 1")):
        path = tmp_path / f"{name}.ims"
        write_ims(path)
        with h5py.File(path, "r+") as file:
            del file[delete]
        with pytest.raises(ValueError, match=f"{name}.ims"):
            ImsFile(path)
    broken = tmp_path / "broken.ims"
    write_ims(broken)
    with h5py.File(broken, "r+") as file:
        del file["DataSet/ResolutionLevel 1/TimePoint 0/Channel 0"].attrs["ImageSizeY"]
    with pytest.raises(ValueError, match="broken.ims"):
        ImsFile(broken)
    oversize = tmp_path / "oversize.ims"
    write_ims(oversize)
    with h5py.File(oversize, "r+") as file:
        file["DataSet/ResolutionLevel 0/TimePoint 0/Channel 0"].attrs["ImageSizeX"] = bytes_array("9999")
    with pytest.raises(ValueError, match="oversize.ims"):
        ImsFile(oversize)


def test_concurrent_reads(ims_path: Path, truth) -> None:
    """Many threads reading different regions of all levels at once, with a tiny evicting cache, stay correct."""
    errors = []
    with_cache = ImsFile(ims_path, cache_bytes=6 * CHUNK_BYTES)

    def work(seed: int) -> None:
        """Read random boxes and compare them to the reference, recording any failure.

        Args:
            seed: Random seed of this thread.

        Returns:
            None.
        """
        rng = np.random.default_rng(seed)
        try:
            for _ in range(40):
                level, channel = int(rng.integers(0, 3)), int(rng.integers(0, 2))
                reference = virtual(truth[level, channel], level)
                starts = (rng.integers(0, s) for s in reference.shape)
                key = tuple(slice(int(a), int(a) + int(rng.integers(1, 30))) for a in starts)
                assert np.array_equal(with_cache.level(channel, level)[key], reference[key])
        except Exception as error:  # noqa: BLE001 - report any failure from the thread
            errors.append(error)

    threads = [threading.Thread(target=work, args=(seed,)) for seed in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    with_cache.close()
    assert not errors, errors[0]


def test_cache_respects_budget_and_evicts_least_recently_used(ims_path: Path, truth) -> None:
    """The cache never exceeds its byte budget, evicts the least recently used chunk and is reused when it fits."""
    small = ImsFile(ims_path, cache_bytes=3 * CHUNK_BYTES + 5)
    array = small.level(0, 0)
    assert np.array_equal(array[...], truth[0, 0])
    assert 0 < small.cache_bytes <= small.cache_limit and len(small.cache) == 3
    small.close()
    assert small.cache_bytes == 0

    lru = ImsFile(ims_path, cache_bytes=3 * CHUNK_BYTES)
    array = lru.level(0, 0)
    for corner in ((0, 0, 0), (0, 0, 16), (0, 16, 0), (0, 0, 0), (0, 16, 16)):  # chunks A B C, touch A, then D
        array[corner]
    assert {index for _, index in lru.cache} == {(0, 0, 0), (0, 1, 0), (0, 1, 1)}  # B was least recently used
    lru.close()

    tiny = ImsFile(ims_path, cache_bytes=CHUNK_BYTES - 1)
    assert np.array_equal(tiny.level(0, 0)[...], truth[0, 0]) and tiny.cache_bytes == 0 and not tiny.cache
    tiny.close()

    roomy = ImsFile(ims_path, cache_bytes=10**9)
    array = roomy.level(0, 0)
    array[...]
    chunks = len(roomy.cache)
    assert chunks == 6 * 5 * 7 and roomy.cache_bytes == chunks * CHUNK_BYTES  # 48x80x112 padded / 8x16x16
    roomy.file.close()  # a warm read must now be served by the cache alone
    assert np.array_equal(array[...], truth[0, 0])
    roomy.pool.shutdown()


def test_gzip_chunks_are_decoded_raw_and_others_use_h5py(ims, monkeypatch) -> None:
    """Gzip chunks go through read_direct_chunk plus zlib, never h5py slicing; the shuffled level is the reverse."""
    decoded, sliced = [], []
    original_decompress, original_getitem = ims_io.zlib.decompress, h5py.Dataset.__getitem__
    monkeypatch.setattr(ims_io.zlib, "decompress", lambda raw: decoded.append(1) or original_decompress(raw))
    monkeypatch.setattr(h5py.Dataset, "__getitem__", lambda self, key: sliced.append(1) or original_getitem(self, key))
    ims.level(0, 0)[...]
    assert len(decoded) == 6 * 5 * 7 and not sliced
    decoded.clear()
    ims.level(0, 2)[...]  # 12 x 18 x 25 true size: 2 x 2 x 2 chunks
    assert not decoded and len(sliced) == 8


def test_a_failing_chunk_cancels_the_read_and_leaves_the_file_usable(ims, truth, monkeypatch) -> None:
    """When one chunk task fails the error is raised, the queued tasks are cancelled and a later read works."""
    original = ims_io.zlib.decompress
    calls = []

    def failing(raw: bytes) -> bytes:
        """Fail on the third chunk.

        Args:
            raw: Compressed chunk.

        Returns:
            The decompressed chunk.

        Raises:
            OSError: On the third call.
        """
        calls.append(1)
        number = len(calls)
        time.sleep(0.01)  # keeps the other tasks busy, so many are still queued when the error arrives
        if number == 3:
            raise OSError("bad chunk")
        return original(raw)

    monkeypatch.setattr(ims_io.zlib, "decompress", failing)
    with pytest.raises(OSError, match="bad chunk"):
        ims.level(0, 0)[...]
    time.sleep(0.5)  # a task that was not cancelled would still run now
    assert len(calls) < 100  # the 210 chunks of the read: queued tasks were cancelled, not run
    monkeypatch.undo()
    assert np.array_equal(ims.level(1, 0)[...], virtual(truth[0, 1], 0))


def test_giant_dense_reads_are_refused(ims, monkeypatch) -> None:
    """A key whose dense box exceeds the limit (also through np.asarray) raises a ValueError naming file and size."""
    monkeypatch.setattr(ims_io, "MAX_READ_BYTES", 1000)
    array = ims.level(0, 0)
    for read in (lambda: array[...], lambda: np.asarray(array), lambda: array[::10, ::10, ::10]):
        with pytest.raises(ValueError, match=r"test\.ims.*GiB"):
            read()
    assert array[0, 0, :4].shape == (4,)


def test_read_in_flight_during_close_does_not_refill_the_cache(ims_path: Path, monkeypatch) -> None:
    """A chunk decoded while the file is being closed is not put into the cleared cache."""
    opened = ImsFile(ims_path)
    inside, release = threading.Event(), threading.Event()
    original = ims_io.zlib.decompress

    def slow(raw: bytes) -> bytes:
        """Block until the test has closed the file.

        Args:
            raw: Compressed chunk.

        Returns:
            The decompressed chunk.
        """
        inside.set()
        release.wait(10)
        return original(raw)

    monkeypatch.setattr(ims_io.zlib, "decompress", slow)
    reader = threading.Thread(target=lambda: opened.level(0, 0)[0, 0, 0])
    reader.start()
    assert inside.wait(10)
    opened.close()
    release.set()
    reader.join()
    assert not opened.cache and opened.cache_bytes == 0
    with pytest.raises(ValueError, match="closed"):
        opened.level(0, 0)[0, 0, 0]


@pytest.mark.skipif(not REAL_FILE.exists(), reason="the real Imaris file is not available")
def test_real_file() -> None:
    """Real-file geometry: factors, scales, and level 1 is the 2x binning of level 0 near the far corner."""
    real = ImsFile(REAL_FILE)
    try:
        assert real.levels == 7 and len(real.channels) == 3
        fine, coarse = real.level(0, 0), real.level(0, 1)
        assert fine.dtype == coarse.dtype == np.uint16 and fine.true_shape == (1864, 5111, 11487)
        assert (coarse.factor == 2).all() and (real.level(0, 5).factor == 32).all()
        assert coarse.shape == tuple(int(s / 2 + 0.5) for s in fine.shape)
        assert np.allclose(coarse.scale, 2 * fine.scale) and np.allclose(
            fine.scale * fine.true_shape, real.extent_max - real.extent_min
        )
        size = np.array([4, 8, 8])
        for fraction in (
            (0.93, 0.6, 0.93),
            (0.93, 0.93, 0.6),
            (0.5, 0.93, 0.93),
            (0.5, 0.5, 0.93),
        ):  # tissue near far edges
            start = (np.array(coarse.true_shape) * fraction).astype(int)
            binned = coarse[tuple(slice(int(s), int(s + n)) for s, n in zip(start, size, strict=True))].astype(float)
            if binned.std() > 0:
                break
        assert binned.std() > 0
        block = fine[tuple(slice(int(2 * s), int(2 * (s + n))) for s, n in zip(start, size, strict=True))].astype(float)
        expected = block.reshape(4, 2, 8, 2, 8, 2).mean(axis=(1, 3, 5))
        assert np.abs(binned - expected).max() <= 1.0  # the same mean, up to rounding
    finally:
        real.close()
