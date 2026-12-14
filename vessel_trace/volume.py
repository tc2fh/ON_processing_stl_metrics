"""Project folder of the vessel tracing toolkit: project.json, image access in um and nerve region lookup.

A project folder (outside the repository) holds `project.json` with the keys `image` (Imaris file), `channels` (list
of {"index", "name", "stain"}), `regions` (nerve_regions.npz or null), `truth_nodes` and `truth_segments` (hand-traced
tree tables or null), `block_size_um` and `block_overlap_um`. `Project` opens the image on first use through
scripts/ims_io.py and serves boxes, point samples and region labels in um (x, y, z); image arrays are (z, y, x) and
always come with `origin` (um position (x, y, z) of the centre of voxel [0, 0, 0]) and `spacing` (um per voxel
(x, y, z)).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy import ndimage

from scripts.ims_io import ImsFile

MAX_READ_BYTES = 2 * 2**30  # largest float32 array (source or result) that read() builds
SAMPLE_GROUP = 64  # sample() reads one box per group of points whose base voxels share a 64^3 cell
EPS = 1e-6  # um tolerance when a box edge falls on a voxel centre


class Project:
    """A tracing project: its configuration, its image (opened on first use) and its nerve regions.

    Attributes:
        folder: The project folder.
        config: The parsed project.json (paths resolved against the folder).
        channels: The channel list of project.json, each {"index", "name", "stain"}.
    """

    def __init__(self, folder: Path | str) -> None:
        """Read project.json of a project folder; the image and the regions are opened on first use.

        Args:
            folder: Project folder holding project.json.

        Raises:
            ValueError: If project.json is missing, unreadable or lacks the image or channel list.
        """
        self.folder = Path(folder)
        path = self.folder / "project.json"
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"{path}: cannot read the project file ({error}); create it with create_project"
            ) from error
        if not isinstance(config, dict) or "image" not in config or not config.get("channels"):
            raise ValueError(f"{path}: the project file needs an image path and a non-empty channel list")
        for key in ("image", "regions", "truth_nodes", "truth_segments"):
            if config.get(key):
                config[key] = str((self.folder / config[key]).resolve())
        config.setdefault("block_size_um", 500.0)
        config.setdefault("block_overlap_um", 40.0)
        self.config, self.channels = config, config["channels"]
        self.lock = threading.Lock()
        self.ims: ImsFile | None = None
        self.regions_cache: dict | None = None

    @property
    def image(self) -> ImsFile:
        """The open image file (opened on first use, thread safe).

        Returns:
            The ImsFile of the project's image.

        Raises:
            ValueError: If the image cannot be opened.
        """
        with self.lock:
            if self.ims is None:
                try:
                    self.ims = ImsFile(self.config["image"])
                except OSError as error:
                    raise ValueError(f"cannot open the project image: {error}") from error
            return self.ims

    @property
    def extent(self) -> np.ndarray:
        """Low and high corner of the image in um.

        Returns:
            Array (2, 3): rows low and high, columns (x, y, z).
        """
        return np.array([self.image.extent_min[::-1], self.image.extent_max[::-1]])

    @property
    def voxel_um(self) -> np.ndarray:
        """Level 0 voxel size in um.

        Returns:
            Array (3,) (x, y, z).
        """
        return self.image.level(0, 0).scale[::-1].copy()

    @property
    def regions(self) -> dict | None:
        """The nerve region labels (loaded on first use).

        Returns:
            None without a regions file, else {"labels": uint8 (x, y, z), "voxel_size": (3,), "origin": (3,)} with
            voxel i covering [origin + i * voxel_size, origin + (i + 1) * voxel_size).
        """
        if self.regions_cache is None and self.config.get("regions"):
            with np.load(self.config["regions"]) as data:
                self.regions_cache = {
                    "labels": data["labels"],
                    "voxel_size": np.asarray(data["voxel_size"], float),
                    "origin": np.asarray(data["origin"], float) if "origin" in data else np.zeros(3),
                }
        return self.regions_cache

    def channel(self, name_or_index: str | int) -> int:
        """Image channel index of a project channel.

        Args:
            name_or_index: Channel name of project.json (such as "sma") or image channel index.

        Returns:
            The image channel index.

        Raises:
            ValueError: If no project channel has that name or index.
        """
        for entry in self.channels:
            if name_or_index in (entry["name"], entry["index"]) and not isinstance(name_or_index, bool):
                return int(entry["index"])
        known = ", ".join(f"{c['name']} ({c['index']})" for c in self.channels)
        raise ValueError(f"unknown channel {name_or_index!r}; the project has {known}")

    def read(
        self, channel: int | str, low: Sequence[float], high: Sequence[float], spacing: float | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read a box of the image in um.

        Without spacing the level 0 voxels whose centres lie in the box are returned as stored (anisotropic; a box
        thinner than a voxel gets the voxel nearest its middle). With spacing s the result is sampled on the
        isotropic lattice of whole multiples of s um inside the box, by linear interpolation from the coarsest
        pyramid level whose voxels are all <= s (level 0 when none is); samples beyond the outermost voxel centres
        take the edge value.

        Args:
            channel: Channel name or image channel index.
            low: Low corner (x, y, z) in um; the box is clipped to the image extent.
            high: High corner (x, y, z) in um.
            spacing: None for level 0 voxels, else the isotropic sample step in um.

        Returns:
            (array float32 (z, y, x), origin (x, y, z) of the centre of voxel [0, 0, 0], spacing (x, y, z)).

        Raises:
            ValueError: If the box lies outside the image, the spacing is not positive, or the read would build an
                array larger than 2 GiB.
        """
        index = self.channel(channel)
        extent = self.extent
        given = np.asarray(low, float), np.asarray(high, float)
        low, high = np.maximum(given[0], extent[0]), np.minimum(given[1], extent[1])
        if low.shape != (3,) or high.shape != (3,) or not np.all(np.isfinite(low) & np.isfinite(high) & (high >= low)):
            raise ValueError(
                f"the box {given[0].tolist()} to {given[1].tolist()} um does not overlap the image {extent.tolist()}"
            )
        if spacing is not None and not spacing > 0:
            raise ValueError(f"spacing must be positive, got {spacing}")
        level = 0
        if spacing is not None:
            for k in range(self.image.levels):
                if np.all(self.image.level(index, k).scale <= spacing + EPS):
                    level = k
        array = self.image.level(index, level)
        scale, translate = array.scale[::-1], array.translate[::-1]
        size = np.array(array.true_shape[::-1])
        if spacing is None:
            first = np.ceil((low - translate) / scale - EPS).astype(int)
            last = np.floor((high - translate) / scale + EPS).astype(int)
            middle = np.rint(((low + high) / 2 - translate) / scale).astype(int)
            first, last = np.where(last < first, middle, first), np.where(last < first, middle, last)
            first, last = np.clip(first, 0, size - 1), np.clip(last, 0, size - 1)
            check_bytes(np.prod(last - first + 1) * 4)
            data = array[tuple(slice(first[a], last[a] + 1) for a in (2, 1, 0))].astype(np.float32)
            return data, translate + first * scale, scale.copy()
        start, stop = np.ceil(low / spacing - EPS), np.floor(high / spacing + EPS)
        middle = np.rint((low + high) / 2 / spacing)
        start, stop = np.where(stop < start, middle, start), np.where(stop < start, middle, stop)
        check_bytes(np.prod(stop - start + 1) * 4)
        fractions = [
            np.clip((np.arange(start[a], stop[a] + 1) * spacing - translate[a]) / scale[a], 0, size[a] - 1)
            for a in range(3)
        ]
        first = np.array([int(np.floor(f[0])) for f in fractions])
        last = np.array([min(int(np.floor(f[-1])) + 1, size[a] - 1) for a, f in enumerate(fractions)])
        check_bytes(np.prod(last - first + 1) * 4)
        data = array[tuple(slice(first[a], last[a] + 1) for a in (2, 1, 0))].astype(np.float32)
        for a in range(3):  # separable linear interpolation, x then y then z
            axis, local = 2 - a, fractions[a] - first[a]
            lower = np.clip(np.floor(local).astype(int), 0, max(data.shape[axis] - 2, 0))
            weight = (local - lower).astype(np.float32)
            upper = np.minimum(lower + 1, data.shape[axis] - 1)
            shape = [1, 1, 1]
            shape[axis] = -1
            weight = weight.reshape(shape)
            data = np.take(data, lower, axis=axis) * (1 - weight) + np.take(data, upper, axis=axis) * weight
        return data.astype(np.float32), start * spacing, np.full(3, float(spacing))

    def sample(self, channel: int | str, points: np.ndarray) -> np.ndarray:
        """Image values at points by trilinear interpolation of level 0.

        Points between the outermost voxel centres and the image edge take the edge value.

        Args:
            channel: Channel name or image channel index.
            points: Array (n, 3) or (3,) of (x, y, z) in um.

        Returns:
            Array (n,) float64 (a scalar array for one point); nan for points outside the image or not finite.
        """
        index = self.channel(channel)
        points = np.asarray(points, float)
        flat = points.reshape(-1, 3)
        array = self.image.level(index, 0)
        scale, translate = array.scale[::-1], array.translate[::-1]
        size = np.array(array.true_shape[::-1])
        extent = self.extent
        inside = np.all(np.isfinite(flat) & (flat >= extent[0] - EPS) & (flat <= extent[1] + EPS), axis=1)
        values = np.full(len(flat), np.nan)
        if not inside.any():
            return values.reshape(points.shape[:-1])
        fraction = np.clip((flat[inside] - translate) / scale, 0, size - 1)
        base = np.clip(np.floor(fraction).astype(int), 0, np.maximum(size - 2, 0))
        cells, group = np.unique(base // SAMPLE_GROUP, axis=0, return_inverse=True)
        result = np.empty(len(fraction))
        for g in range(len(cells)):
            members = np.flatnonzero(group.ravel() == g)
            first = base[members].min(axis=0)
            last = np.minimum(base[members].max(axis=0) + 1, size - 1)
            block = array[tuple(slice(first[a], last[a] + 1) for a in (2, 1, 0))].astype(np.float64)
            local = (fraction[members] - first)[:, ::-1].T
            result[members] = ndimage.map_coordinates(block, local, order=1, mode="nearest")
        values[inside] = result
        return values.reshape(points.shape[:-1])

    def region(self, points: np.ndarray) -> np.ndarray:
        """Nerve region label of the regions voxel that contains each point.

        Args:
            points: Array (n, 3) or (3,) of (x, y, z) in um.

        Returns:
            uint8 array (n,): 0 surroundings, 1 sheath, 2 gap, 3 core; 0 without a regions file or outside its grid.
        """
        points = np.asarray(points, float)
        flat = points.reshape(-1, 3)
        labels = np.zeros(len(flat), np.uint8)
        regions = self.regions
        if regions is not None:
            grid = regions["labels"]
            with np.errstate(invalid="ignore"):
                voxel = np.floor((flat - regions["origin"]) / regions["voxel_size"])
            inside = np.all(np.isfinite(voxel) & (voxel >= 0) & (voxel < grid.shape), axis=1)
            voxel = voxel[inside].astype(int)
            labels[inside] = grid[voxel[:, 0], voxel[:, 1], voxel[:, 2]]
        return labels.reshape(points.shape[:-1])

    def close(self) -> None:
        """Close the image file; a later use opens it again.

        Returns:
            None.
        """
        with self.lock:
            if self.ims is not None:
                self.ims.close()
                self.ims = None


def check_bytes(nbytes: float) -> None:
    """Refuse a read that would build a float32 array larger than MAX_READ_BYTES.

    Args:
        nbytes: Bytes of the array to build.

    Raises:
        ValueError: Naming the size, when it is over the limit.
    """
    if nbytes > MAX_READ_BYTES:
        raise ValueError(
            f"the box would read {nbytes / 2**30:.2f} GiB (limit {MAX_READ_BYTES / 2**30:.0f} GiB); "
            "read a smaller box or give a coarser spacing"
        )


def create_project(
    folder: Path | str,
    image: Path | str,
    channels: list[dict],
    regions: Path | str | None = None,
    truth_nodes: Path | str | None = None,
    truth_segments: Path | str | None = None,
    block_size_um: float = 500.0,
    block_overlap_um: float = 40.0,
) -> Project:
    """Create a project folder with its project.json (absolute paths) and open it.

    Args:
        folder: Project folder (created when missing).
        image: Imaris image file.
        channels: List of {"index" (image channel), "name" (unique), "stain"}.
        regions: nerve_regions.npz or None.
        truth_nodes: Hand-traced tree nodes table or None.
        truth_segments: Hand-traced tree segments table or None.
        block_size_um: Edge of the work blocks in um.
        block_overlap_um: Overlap of neighbouring blocks in um.

    Returns:
        The opened Project.

    Raises:
        ValueError: If project.json already exists, a file is missing, the channel list is malformed or names a
            channel the image lacks.
    """
    folder = Path(folder)
    path = folder / "project.json"
    if path.exists():
        raise ValueError(f"{path} already exists; open it with Project or choose another folder")
    files = {"image": image, "regions": regions, "truth_nodes": truth_nodes, "truth_segments": truth_segments}
    for key, value in files.items():
        if value is not None and not Path(value).is_file():
            raise ValueError(f"{key} file {value} does not exist")
    if not channels or any(not isinstance(c, dict) or {"index", "name", "stain"} - c.keys() for c in channels):
        raise ValueError('channels must be a non-empty list of {"index", "name", "stain"}')
    names = [c["name"] for c in channels]
    if len(set(names)) != len(names) or any(not isinstance(n, str) or not n for n in names):
        raise ValueError(f"channel names must be unique non-empty strings, got {names}")
    image_file = ImsFile(image)
    try:
        count = len(image_file.channels)
    finally:
        image_file.close()
    for entry in channels:
        if not isinstance(entry["index"], int) or not 0 <= entry["index"] < count:
            raise ValueError(f"channel {entry['name']!r} has index {entry['index']!r}; the image has {count} channels")
    if not block_size_um > 0 or not 0 <= block_overlap_um < block_size_um:
        raise ValueError(
            f"need block_size_um > 0 and 0 <= block_overlap_um < block_size_um, got "
            f"{block_size_um} and {block_overlap_um}"
        )
    config = {key: None if value is None else str(Path(value).resolve()) for key, value in files.items()}
    config.update(
        channels=[dict(c) for c in channels],
        block_size_um=float(block_size_um),
        block_overlap_um=float(block_overlap_um),
    )
    folder.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    return Project(folder)
