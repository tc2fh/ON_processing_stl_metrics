"""Neuroglancer layers of the web viewer: colour tables, served meshes and the layers of flow and oxygen results.

All layers live in one global coordinate space (x, y, z) in um, the order of the network files and of the result
arrays, so nothing is reversed (napari's (z, y, x) order exists only in the napari viewers). Every data source is a
python:// source of the neuroglancer server (MeshSource, LineSource, neuroglancer.LocalVolume), which the browser
resolves relative to the page, so the viewer works unchanged behind a proxy or tunnel.

Neuroglancer meshes carry one colour per object, not per vertex, so coloured tubes and balls are grouped into objects
by value: tube_layer cuts the colour range into bins and object k holds the tubes of bin k (values beyond the range
fall into the end bins, whose colours they have anyway); hovering a tube shows that object id. For blood PO2 the bins
are 1 mmHg wide, so object k holds PO2 in [k - 1, k). Meshes appear in the 3D view only, so the same objects also carry
the tubes' centrelines, which the 2D views draw. Colour tables are linear interpolations of STOPS samples, the same in
the shaders, in the mesh colours and in the panel's colour bars, so one colour means one value everywhere.

Every builder returns Shown tuples (layer name, layer, initially visible, colour bar or None); a colour bar is
{"label", "low", "high", "table"} with the name of a colour table.
"""

from __future__ import annotations

import functools
import math
from types import SimpleNamespace

import greens
import matplotlib
import netflow
import neuroglancer
import numpy as np
from neuroglancer.chunks import encode_npz
from neuroglancer.downsample import downsample_with_averaging, downsample_with_striding

from scripts.ims_io import ImsFile
from scripts.viewer_core import (
    INFLOW_COLOR,
    NO_FLOW_COLOR,
    OUTFLOW_COLOR,
    QUANTITIES,
    VERTICES_PER_TUBE,
    contrast_limits,
    quantity_values,
    tube_mesh,
    vessel_tubes,
)

Shown = tuple[str, neuroglancer.Layer, bool, dict | None]
STOPS = 33  # colour table samples
BINS = 64  # colour groups of a tube layer whose values are not PO2
TREE_PREFIX = "whole tree "
NOT_CONVERGED = " - NOT CONVERGED"
PO2_BAR = "PO2 [mmHg]"
SOURCE_BAR = "capillary source [cm3 O2/s per cell]"
REGION_LAYER = "nerve regions"  # labels of a run with --regions (after TREE_LAYERS; only with regions)
REGION_COLOURS = {1: "#e67e22", 2: "#3498db", 3: "#e84393"}  # sheath, gap, core (0, the surroundings, is not drawn)
REGION_LEGEND = "layer whole tree nerve regions (hidden): sheath orange, gap blue, core pink"
TREE_LAYERS = ("tissue PO2 [mmHg]", "vessel PO2 [mmHg]", "territories", "capillary source", "tips")
NODE_BAR = "node pressure [mmHg]"
NAN_COLOUR = "#808080"  # objects of values that are not numbers
MAX_CHUNK_VOXELS = 2**24  # the most voxels a chunk request is answered with; the client's own stay far below
MAX_READ_VOXELS = 2**26  # the most voxels read to answer one chunk request (before downsampling)
CONTRAST_VOXELS = 2**25  # the voxels a channel's colour range is chosen from, at most (channel_range)
VISIBLE_SHARE = 0.01  # a file's colour range is used if this share of the non-zero voxels is above its low end
VISIBLE_LEVEL = 0.25  # and the 99.9th percentile reaches this fraction of the range
SILHOUETTE = 3.0  # exponent of the see-through surfaces' silhouette rendering
UM = neuroglancer.CoordinateSpace(names=["x", "y", "z"], units="um", scales=[1.0, 1.0, 1.0])
NAN_TEST = "(floatBitsToUint(v) & 0x7f800000u) == 0x7f800000u"  # isnan() is optimised away by some GLSL compilers


def served(
    source: neuroglancer.LocalVolume, transform: neuroglancer.CoordinateSpaceTransform | None = None
) -> neuroglancer.LayerDataSource:
    """Use a python:// volume as a layer's data source without its bounding box (napari draws none either); of a
    MeshSource only the meshes are used, its empty volume is never downloaded.

    Args:
        source: The volume (a MeshSource too).
        transform: Its placement, or None.

    Returns:
        The data source.
    """
    used = {"bounds": False} | ({"default": False} if isinstance(source, MeshSource) else {})
    return neuroglancer.LayerDataSource(source, transform=transform, subsources=used)


def colour_table(name: str) -> np.ndarray:
    """Sample a colour map at STOPS evenly spaced points.

    Args:
        name: "po2" (viridis without its darkest tenth, readable on black), "turbo" (turbo without its darkest tenth,
            the napari viewer's flow colours) or "diverging" (RdBu, red for negative values).

    Returns:
        (STOPS, 3) RGB values in [0, 1], first entry for the low limit.
    """
    low, colours = {"po2": (0.1, "viridis"), "turbo": (0.1, "turbo"), "diverging": (0.0, "RdBu")}[name]
    return matplotlib.colormaps[colours](np.linspace(low, 1.0, STOPS))[:, :3]


def hex_colours(rgb: np.ndarray) -> list[str]:
    """Write RGB rows as CSS hex colours.

    Args:
        rgb: (N, 3) values in [0, 1].

    Returns:
        N strings like "#1f9e89".
    """
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in np.rint(np.clip(rgb, 0.0, 1.0) * 255).astype(int)]


def lookup(table: np.ndarray, values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Colour values by linear interpolation in a colour table, clamped to the limits (as the shaders do).

    Args:
        table: (STOPS, 3) colour table.
        values: Any array of values.
        low: Value of the first colour.
        high: Value of the last colour (> low).

    Returns:
        (values.size, 3) RGB rows.
    """
    t = np.clip((np.ravel(values) - low) / (high - low), 0.0, 1.0) * (len(table) - 1)
    return np.stack([np.interp(t, np.arange(len(table)), table[:, c]) for c in range(3)], axis=1)


def image_shader(table: np.ndarray, low: float, high: float) -> str:
    """Write the shader of a float image layer: colour-table lookup, NaN (and infinite) cells transparent; the 3D
    maximum projection compares the normalised value.

    Args:
        table: (STOPS, 3) colour table.
        low: Value of the first colour.
        high: Value of the last colour (> low).

    Returns:
        GLSL source for an ImageLayer.
    """
    rows = ", ".join(f"vec3({r:.4f}, {g:.4f}, {b:.4f})" for r, g, b in table)
    last = len(table) - 1
    return (
        f"const vec3 TABLE[{len(table)}] = vec3[{len(table)}]({rows});\n"
        "void main() {\n"
        "  float v = getDataValue();\n"
        f"  if ({NAN_TEST}) {{ emitTransparent(); return; }}\n"
        f"  float t = clamp((v - {float(low)!r}) / {float(high - low)!r}, 0.0, 1.0) * {last}.0;\n"
        f"  emitIntensity(t / {last}.0);\n"
        f"  int i = int(min(floor(t), {last - 1}.0));\n"
        "  emitRGB(mix(TABLE[i], TABLE[i + 1], t - float(i)));\n"
        "}\n"
    )


class CappedVolume(neuroglancer.LocalVolume):
    """A python:// volume that serves only requests the neuroglancer client makes itself, so that a hand-made request
    cannot hold the server's memory and time: the downsampling factors must be powers of two that keep the voxels
    near-isotropic, as the client's "3d" downsampling makes them (no more anisotropic than the data or 2:1), at
    most MAX_CHUNK_VOXELS voxels are sent and at most MAX_READ_VOXELS read."""

    def checked_factor(self, start: np.ndarray, end: np.ndarray, scale_key: str, read: np.ndarray | None) -> np.ndarray:
        """Check a chunk request.

        Args:
            start: First voxel at the requested downsampling.
            end: End voxel (exclusive).
            scale_key: Downsampling factors, "f0,f1,f2".
            read: Voxels read per voxel sent along each axis, or None for the factors themselves (a LocalVolume
                reads the full-resolution block and downsamples it).

        Returns:
            The factors, (3,) int.

        Raises:
            ValueError: For a request the client would not make, or a too large one (the server answers 400).
        """
        factor = np.array(scale_key.split(","), dtype=np.int64)
        size = np.asarray(end, dtype=np.int64) - np.asarray(start, dtype=np.int64)
        if len(factor) != 3 or (factor < 1).any() or (factor & (factor - 1)).any() or (size < 1).any():
            raise ValueError("Invalid request.")
        scales = np.array(self.dimensions.scales, dtype=float)
        voxel = factor * scales
        if voxel.max() / voxel.min() > 1.01 * max(scales.max() / scales.min(), 2.0):
            raise ValueError("Invalid request.")
        read = factor if read is None else np.asarray(read, dtype=np.int64)
        if int(np.prod(size)) > MAX_CHUNK_VOXELS or int(np.prod(size)) * int(np.prod(read)) > MAX_READ_VOXELS:
            raise ValueError("Invalid request.")
        return factor

    def get_encoded_subvolume(self, data_format: str, start: np.ndarray, end: np.ndarray, scale_key: str) -> tuple:
        """Refuse a request the client would not make (checked_factor), else encode the chunk as
        neuroglancer.LocalVolume does.

        Args:
            data_format: "npz" or "jpeg" (the "raw" encoder of neuroglancer 2.41 is broken under NumPy 2).
            start: First voxel at the requested downsampling.
            end: End voxel (exclusive).
            scale_key: Downsampling factors, "f0,f1,f2".

        Returns:
            The encoded chunk and its content type.

        Raises:
            ValueError: For a refused request or another format (the server answers 400).
        """
        if data_format == "raw":
            raise ValueError("Invalid request.")
        self.checked_factor(start, end, scale_key, None)
        return super().get_encoded_subvolume(data_format, start, end, scale_key)


class MeshSource(neuroglancer.LocalVolume):
    """A python:// segmentation source that serves given triangle meshes instead of meshing its volume.

    Neuroglancer asks for the mesh of every visible segment id through the server's mesh route, which calls
    get_object_mesh. The volume (a virtual array of zeros: no memory, and never downloaded, see `served`) only spans
    the meshes' bounding box in um, because neuroglancer keeps the 2D views' slice position inside the bounds of the
    layers; it reads mesh vertices in metres relative to the volume's first voxel.
    """

    def __init__(self, meshes: dict[int, tuple[np.ndarray, np.ndarray]]) -> None:
        """Encode the meshes once.

        Args:
            meshes: Segment id (> 0) to (vertices (N, 3) in um, x y z; triangles (M, 3) vertex indices).

        Returns:
            None.
        """
        every = np.concatenate([vertices for vertices, _ in meshes.values()])
        low = np.floor(every.min(axis=0)).astype(np.int64)
        shape = tuple(int(n) for n in np.ceil(every.max(axis=0)).astype(np.int64) - low + 1)
        zeros = np.broadcast_to(np.uint32(0), shape)
        super().__init__(zeros, dimensions=UM, voxel_offset=low, volume_type="segmentation")
        self.meshes = {
            key: np.uint32(len(vertices)).tobytes()
            + ((vertices - low) * 1e-6).astype("<f4").tobytes()
            + faces.astype("<u4").tobytes()
            for key, (vertices, faces) in meshes.items()
        }

    def get_encoded_subvolume(self, data_format: str, start: np.ndarray, end: np.ndarray, scale_key: str) -> tuple:
        """Refuse every chunk request: the volume is a placeholder (its "default" subsource is off, so the client
        never asks).

        Args:
            data_format: Ignored.
            start: Ignored.
            end: Ignored.
            scale_key: Ignored.

        Returns:
            Nothing.

        Raises:
            ValueError: Always (the server answers 400).
        """
        raise ValueError("Invalid request.")

    def get_object_mesh(self, object_id: int) -> bytes:
        """Return the encoded mesh of a segment (the server's mesh route calls this on a worker thread).

        Args:
            object_id: Segment id.

        Returns:
            uint32 vertex count, float32 vertices, uint32 triangle indices, little endian.

        Raises:
            neuroglancer.local_volume.InvalidObjectIdForMesh: For an id without a mesh.
        """
        if object_id not in self.meshes:
            raise neuroglancer.local_volume.InvalidObjectIdForMesh()
        return self.meshes[object_id]


class LineSource(neuroglancer.skeleton.SkeletonSource):
    """A python:// skeleton source of given line segments: neuroglancer draws skeletons in the 2D views too (where
    they cross the slice), unlike meshes, so the centrelines show the tubes there."""

    def __init__(self, lines: dict[int, np.ndarray]) -> None:
        """Keep the segments.

        Args:
            lines: Segment id (> 0) to (N, 2, 3) start and end points in um, x y z.

        Returns:
            None.
        """
        super().__init__(UM)
        self.lines = lines

    def get_skeleton(self, object_id: int) -> neuroglancer.skeleton.Skeleton | None:
        """Return the skeleton of a segment (the server's skeleton route calls this on a worker thread).

        Args:
            object_id: Segment id.

        Returns:
            Its line segments as a skeleton, or None for an id without lines.
        """
        if object_id not in self.lines:
            return None
        ends = self.lines[object_id]
        return neuroglancer.skeleton.Skeleton(ends.reshape(-1, 3), np.arange(2 * len(ends)).reshape(-1, 2))


def tube_layer(
    start: np.ndarray, end: np.ndarray, radius: np.ndarray, values: np.ndarray, bar: dict, bins: int = BINS
) -> neuroglancer.SegmentationLayer:
    """Show tubes coloured by a value: one object per colour bin, with the tubes' meshes and centrelines.

    Args:
        start: (N, 3) tube start points, um, x y z.
        end: (N, 3) tube end points.
        radius: (N,) tube radii.
        values: (N,) value of each tube (non-finite values get the grey object bins + 1).
        bar: Its colour bar (limits and table); bin k of `bins` spans [low + (k - 1) w, low + k w), w = range / bins.
            The value each object is coloured by is recorded in bar["values"] (colour_keys), so that the colours can
            follow new limits (scripts.web_viewer.App.replace shares them among the PO2 layers).
        bins: Number of colour bins.

    Returns:
        The layer, every object shown.
    """
    vertices, faces = tube_mesh(start, end, radius, radius)
    key, by_id = colour_keys(values, bar, bins)
    bar["values"] = by_id
    meshes, lines = {}, {}
    for k in np.unique(key):
        tubes = np.flatnonzero(key == k)
        own = (tubes[:, None] * VERTICES_PER_TUBE + np.arange(VERTICES_PER_TUBE)).ravel()
        triangles = faces.reshape(len(start), -1, 3)[tubes].reshape(-1, 3)
        meshes[int(k)] = (vertices[own], np.searchsorted(own, triangles))
        lines[int(k)] = np.stack([start[tubes], end[tubes]], axis=1)
    return neuroglancer.SegmentationLayer(
        source=[served(MeshSource(meshes)), LineSource(lines)], segments=sorted(meshes), hide_segment_zero=True,
        segment_colors=key_colours(by_id, bar["table"], bar["low"], bar["high"]),
    )  # fmt: skip


def ball_layer(
    centres: np.ndarray, radius: np.ndarray, keys: np.ndarray, colours: dict[int, str], cubes: np.ndarray | None = None
) -> neuroglancer.SegmentationLayer:
    """Show points as balls (or cubes), grouped into objects by key, each object in one colour.

    Args:
        centres: (N, 3) points, um, x y z.
        radius: (N,) ball radii (half the cube side).
        keys: (N,) object id (> 0) of each point.
        colours: Object id to CSS colour.
        cubes: (N,) True where the point is drawn as a cube, or None for balls only.

    Returns:
        The layer, every object shown.
    """
    ball = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    faces = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    for _ in range(2):  # subdivide the octahedron twice and push to the sphere: 66 vertices, 128 triangles
        edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        edges, index = np.unique(edges, axis=0, return_inverse=True)
        middle = ball[edges].mean(axis=1)
        m = len(ball) + index.reshape(3, -1).T  # midpoints of edges 01, 12, 20 of each triangle
        ball = np.vstack([ball, middle / np.linalg.norm(middle, axis=1, keepdims=True)])
        a, b, c = faces.T
        faces = np.concatenate(
            [
                np.stack(t, axis=1)
                for t in (
                    (a, m[:, 0], m[:, 2]),
                    (m[:, 0], b, m[:, 1]),
                    (m[:, 2], m[:, 1], c),
                    (m[:, 0], m[:, 1], m[:, 2]),
                )
            ]
        )
    cube = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    cube_faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                           [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])  # fmt: skip
    cubes = np.zeros(len(centres), bool) if cubes is None else cubes
    meshes = {}
    for k in np.unique(keys):
        vertices, triangles, count = [], [], 0
        for shape, shape_faces, chosen in ((ball, faces, ~cubes), (cube, cube_faces, cubes)):
            points = np.flatnonzero((keys == k) & chosen)
            if points.size:
                vertices.append((centres[points, None] + radius[points, None, None] * shape).reshape(-1, 3))
                own = count + len(shape) * np.arange(points.size)[:, None, None]
                triangles.append((shape_faces[None] + own).reshape(-1, 3))
                count += len(vertices[-1])
        meshes[int(k)] = (np.concatenate(vertices), np.concatenate(triangles))
    return neuroglancer.SegmentationLayer(
        source=served(MeshSource(meshes)), segments=sorted(meshes), hide_segment_zero=True,
        segment_colors={key: colours[key] for key in meshes},
    )  # fmt: skip


def colour_keys(values: np.ndarray, bar: dict, bins: int = BINS) -> tuple[np.ndarray, dict[int, float]]:
    """Group values into colour bins: object k (1 to bins) holds [low + (k - 1) w, low + k w), w = range / bins (values
    beyond the range go to the end bins, whose colours they have anyway); object bins + 1 holds the values that are
    not finite (napari colours those too instead of failing).

    Args:
        values: (N,) values.
        bar: Colour bar (limits low < high).
        bins: Number of colour bins.

    Returns:
        (N,) object ids, and the value each occurring id is coloured by (its bin centre, NaN for bins + 1).
    """
    low, high = bar["low"], bar["high"]
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    scaled = np.where(finite, (np.where(finite, values, low) - low) / (high - low) * bins, 0.0)
    keys = np.where(finite, np.clip(np.floor(scaled), 0, bins - 1) + 1, bins + 1).astype(np.int64)
    return keys, {int(k): low + (k - 0.5) * (high - low) / bins if k <= bins else math.nan for k in np.unique(keys)}


def key_colours(by_id: dict[int, float], table: str, low: float, high: float) -> dict[int, str]:
    """Colour objects by their values (colour_keys) between limits; NaN values get NAN_COLOUR.

    Args:
        by_id: Object id to value.
        table: Colour table name.
        low: Value of the first colour.
        high: Value of the last colour (> low).

    Returns:
        Object id to CSS colour.
    """
    values = np.array(list(by_id.values()), dtype=float)
    colours = hex_colours(lookup(colour_table(table), np.nan_to_num(values), low, high))
    return {key: colour if np.isfinite(value) else NAN_COLOUR
            for (key, value), colour in zip(by_id.items(), colours, strict=True)}  # fmt: skip


def flow_layers(result: netflow.FlowResult) -> list[Shown]:
    """Build the layers of a flow result as the napari NetFlow panel shows it: one tube layer per quantity of
    QUANTITIES (only flow visible; log10 where marked; robust colour limits), the boundary nodes (cubes for pressure
    conditions, balls for flow conditions; green inflow, red outflow, grey none) and the node pressures (hidden).

    Args:
        result: The flow result (network in um).

    Returns:
        The layers, named as in the napari viewer.
    """
    net, flowing = result.network, result.flowing
    start, end = net.cnode[result.ista[flowing]], net.cnode[result.iend[flowing]]
    radius = net.diam[flowing] / 2
    values = quantity_values(result)
    shown = []
    for key, name, log in QUANTITIES:
        data = np.log10(np.maximum(values[key], 1e-12)) if log else values[key]
        low, high = contrast_limits(data)
        bar = {"label": name, "low": low, "high": high, "table": "turbo"}
        shown.append((name, tube_layer(start, end, radius, data, bar), key == "flow", bar))
    extent = float(np.ptp(net.cnode, axis=0).max())
    nodes = len(net.nodname)
    flow_in = np.bincount(result.ista[flowing], net.q[flowing], nodes) - np.bincount(
        result.iend[flowing], net.q[flowing], nodes
    )
    index = {int(name): i for i, name in enumerate(net.nodname)}
    boundary = np.array([index[int(name)] for name in net.bcnodname], dtype=np.int64)
    direction = np.where(flow_in[boundary] > 1e-9, 1, np.where(flow_in[boundary] < -1e-9, 2, 3))
    shown.append((
        "boundary nodes",
        ball_layer(net.cnode[boundary], np.full(len(boundary), 0.006 * extent), direction,
                   {1: INFLOW_COLOR, 2: OUTFLOW_COLOR, 3: NO_FLOW_COLOR}, cubes=net.bctyp == 0),
        True, None,
    ))  # fmt: skip
    active = np.unique(np.concatenate([result.ista[flowing], result.iend[flowing]]))
    low, high = contrast_limits(result.nodpress[active])
    bar = {"label": NODE_BAR, "low": low, "high": high, "table": "turbo"}
    keys, by_id = colour_keys(result.nodpress[active], bar)
    colours = key_colours(by_id, bar["table"], low, high)
    shown.append((NODE_BAR, ball_layer(net.cnode[active], np.full(len(active), 0.002 * extent), keys, colours),
                  False, bar))  # fmt: skip
    return shown


class ImsVolume(CappedVolume):
    """One channel of an Imaris file (scripts.ims_io) as a multi-resolution python:// volume, read in place.

    Neuroglancer asks for chunks at power-of-two downsampling factors of its own choosing; each request is read from
    the coarsest Imaris level whose binning factor divides the requested one and downsampled the rest of the way
    (averaging, or striding for labels), so no request reads full resolution for a coarse view. Axes are the file's
    (z, y, x); `placement` puts voxel 0 at the file's minimum corner.
    """

    def __init__(self, ims: ImsFile, channel: int, labels: bool) -> None:
        """Wrap a channel.

        Args:
            ims: The open file (the caller keeps it open while the viewer serves it).
            channel: Channel index.
            labels: Whether the channel holds integer labels (a segmentation) rather than intensities.

        Returns:
            None.
        """
        self.ims, self.channel, self.labels = ims, channel, labels
        level = ims.level(channel, 0)
        scales = [float(v) for v in level.scale]
        dimensions = neuroglancer.CoordinateSpace(names=["z", "y", "x"], units="um", scales=scales)
        super().__init__(level, dimensions=dimensions, volume_type="segmentation" if labels else "image",
                         max_downsampling=2**40, max_downsampled_size=128, chunk_layout="flat")  # fmt: skip
        self.placement = neuroglancer.CoordinateSpaceTransform(
            output_dimensions=dimensions, matrix=np.hstack([np.eye(3), (ims.extent_min / level.scale)[:, None]])
        )

    def get_encoded_subvolume(self, data_format: str, start: np.ndarray, end: np.ndarray, scale_key: str) -> tuple:
        """Read and encode one requested chunk (the server's chunk route calls this on a worker thread).

        Args:
            data_format: "npz" (the only one served).
            start: First voxel (z, y, x) at the requested downsampling.
            end: End voxel (exclusive).
            scale_key: The downsampling factors, "fz,fy,fx".

        Returns:
            The encoded chunk and its content type.

        Raises:
            ValueError: For an invalid request (the server answers 400).
        """
        factor = self.checked_factor(start, end, scale_key, np.ones(3, np.int64))  # the read is checked below
        if (np.asarray(start) < 0).any() or (end > np.ceil(np.array(self.shape) / factor)).any():
            raise ValueError("Invalid request.")
        level = max(k for k in range(self.ims.levels) if not (factor % self.ims.level(self.channel, k).factor).any())
        array = self.ims.level(self.channel, level)
        ratio = factor // array.factor
        self.checked_factor(start, end, scale_key, ratio)  # voxels read from that level
        box = array[tuple(slice(int(a * r), int(b * r)) for a, b, r in zip(start, end, ratio, strict=True))]
        if (ratio > 1).any():
            box = (downsample_with_striding if self.labels else downsample_with_averaging)(box, ratio)
        chunk = np.zeros(end - start, box.dtype)  # a level's rounded size may fall one voxel short at the far edge
        chunk[tuple(slice(0, n) for n in box.shape)] = box[tuple(slice(0, n) for n in chunk.shape)]
        if data_format == "npz":
            return encode_npz(chunk), "application/octet-stream"
        raise ValueError("Invalid data format requested.")


@functools.lru_cache(maxsize=64)
def channel_range(ims: ImsFile, channel: int) -> tuple[float, float, str]:
    """Choose a channel's colour range. The file's own ColorRange is used when it is valid and gives a visible image:
    at least VISIBLE_SHARE of the non-zero voxels lie above its low end, and the 99.9th percentile of the non-zero
    voxels reaches VISIBLE_LEVEL of the range (Imaris files often keep a range set for another view, which leaves
    the whole sample black). Otherwise the range is taken from the data, as one would set the contrast by hand: the
    1st and 99.9th percentile of the non-zero voxels (zero is the padding and the background outside the sample).
    The voxels are those of the finest level of at most CONTRAST_VOXELS voxels (coarser levels average away the
    bright, thin vessels).

    Args:
        ims: The open file.
        channel: Channel index.

    Returns:
        (low, high) intensities and where they come from: "file" or "data" (the file's range also when the level
        has no non-zero voxel or both percentiles are equal).
    """
    sizes = [int(np.prod(ims.level(channel, k).true_shape)) for k in range(ims.levels)]
    level = next((k for k in range(ims.levels) if sizes[k] <= CONTRAST_VOXELS), ims.levels - 1)
    data = np.asarray(ims.level(channel, level))
    values = data[data != 0].astype(float)
    low, high = ims.channels[channel].color_range
    if not values.size:
        return low, high, "file"
    first, top = (float(v) for v in np.percentile(values, [1.0, 99.9]))
    valid = math.isfinite(low) and math.isfinite(high) and high > low
    if valid and np.mean(values > low) >= VISIBLE_SHARE and (top - low) / (high - low) >= VISIBLE_LEVEL:
        return low, high, "file"
    return (first, top, "data") if first != top else (low, high, "file")


def ims_layers(ims: ImsFile, labels: bool) -> list[Shown]:
    """Build the layers of an Imaris file as the napari viewer shows it: one additive image layer per channel in the
    file's colour and the colour range of channel_range, or one label layer (2D views only: meshing a
    label volume would need all of it in memory). Chunks are flat (2D views read planes, not cubes: 16 times less data
    on the real files). The 3D view shows the slices: neuroglancer volume-renders from a very coarse level (blockier
    than napari's overview), so volume rendering is a switch of the panel (the shader's VOLUME_RENDERING branch keeps
    dark voxels see-through, so vessels keep their colours).

    Args:
        ims: The open file.
        labels: Whether it is a label file (its first channel is used).

    Returns:
        The layers, named "FILE: CHANNEL" or "FILE: labels".
    """
    if labels:
        volume = ImsVolume(ims, 0, labels=True)
        source = neuroglancer.LayerDataSource(volume, transform=volume.placement,
                                              subsources={"bounds": False, "meshes": False})  # fmt: skip
        return [(f"labels: {ims.path.stem}", neuroglancer.SegmentationLayer(source=source), True, None)]
    shown = []
    for channel, info in enumerate(ims.channels):
        volume = ImsVolume(ims, channel, labels=False)
        dtype = np.dtype(volume.data.dtype)
        top = float(np.iinfo(dtype).max) if dtype.kind in "iu" else float(info.color_range[1])
        colour = hex_colours(np.array([info.color]))[0]
        low, high, _ = channel_range(ims, channel)
        shader = (
            f"#uicontrol invlerp normalized(range=[{low!r}, {high!r}], window=[0, {top!r}])\n"
            f'#uicontrol vec3 color color(default="{colour}")\n'
            # in the 3D view's volume rendering dark voxels are see-through, so the vessels behind keep their colours
            "void main() {\n  float n = normalized();\n"
            "  if (VOLUME_RENDERING) { emitRGBA(vec4(color * n, n)); emitIntensity(n); } else { emitRGB(color * n); }\n"
            "}\n"
        )
        layer = neuroglancer.ImageLayer(source=served(volume, volume.placement), shader=shader, blend="additive",
                                        opacity=1.0)  # fmt: skip
        shown.append((f"{info.name}: {ims.path.stem}", layer, True, None))  # the channel first: the list cuts names
    return shown


def surface_layer(vertices: np.ndarray, faces: np.ndarray) -> neuroglancer.SegmentationLayer:
    """Show a surface mesh in see-through grey, like the napari viewer's translucent surface: silhouette rendering
    (faces turned to the viewer fade, outlines stay), not a mesh alpha below 1, which lost the WebGL context in Chrome's
    default ANGLE Direct3D 11 backend (RTX 5090, 2026-11-22).

    Args:
        vertices: (N, 3) vertices, um, x y z.
        faces: (M, 3) triangles.

    Returns:
        The layer.
    """
    return neuroglancer.SegmentationLayer(
        source=served(MeshSource({1: (vertices, faces)})),
        segments=[1],
        segment_colors={1: "#b4b4b4"},
        mesh_silhouette_rendering=SILHOUETTE,
    )


def skeleton_layer(coordinates: np.ndarray, radius: np.ndarray, parent: np.ndarray) -> tuple[neuroglancer.Layer, dict]:
    """Show an SWC skeleton as thin tubes coloured by the SWC radius, as the napari viewer does (tube radius 0.15 % of
    the skeleton's extent; each edge coloured by the mean radius of its two points).

    Args:
        coordinates: (N, 3) points, um, x y z.
        radius: (N,) SWC radius per point (NaN allowed).
        parent: (N,) parent index, negative for a root.

    Returns:
        The layer and its colour bar.
    """
    child = np.flatnonzero(parent >= 0)
    low, high = contrast_limits(radius)
    shown = np.where(np.isfinite(radius), radius, low)
    thin = np.full(len(child), 0.0015 * max(float(np.ptp(coordinates, axis=0).max()), 1.0))
    bar = {"label": "skeleton radius [um]", "low": low, "high": high, "table": "turbo"}
    values = (shown[parent[child]] + shown[child]) / 2
    return tube_layer(coordinates[parent[child]], coordinates[child], thin, values, bar), bar


def whole_tree_layers(data: dict, network: netflow.Network) -> list[Shown]:
    """Build the neuroglancer layers of a whole-tree result, one per entry of TREE_LAYERS (the last three only for a
    run with capillaries, the tips only if some tip carries flow), then REGION_LAYER for a run with nerve regions
    (labels 1 sheath, 2 gap, 3 core in REGION_COLOURS, 2D views only, as the napari viewer's hidden Labels layer).
    Tissue and vessels are visible, the others hidden. The PO2 layers share one colour bar, 0 to the inlet PO2
    (App.replace widens it to the highest inlet of all PO2 layers present, hidden ones too).

    The big arrays are served without copying: `po2` and `territory` are changed in place (cells that do not consume
    become NaN, territory indices are shifted by one so that 0 means outside), and so is `capillary_source` (NaN
    outside every territory). `data` must not be used again.

    Args:
        data: Result of scripts.oxygen_whole_tree.load that passed scripts.viewer_core.check_tree (arrays x, y, z;
            mmHg, um, nl/min, cm3 O2/s).
        network: The network the result belongs to (vessel and tip positions).

    Returns:
        The layers in TREE_LAYERS order.
    """
    summary, h = data["summary"], data["spacing"]
    inlet, ok = float(summary["options"]["inlet_po2"]), summary["converged"]
    names = [TREE_PREFIX + name + ("" if ok else NOT_CONVERGED) for name in TREE_LAYERS]
    po2 = {"label": PO2_BAR, "low": 0.0, "high": inlet, "table": "po2", "inlet": inlet}
    cells = neuroglancer.CoordinateSpace(names=["x", "y", "z"], units="um", scales=[h, h, h])
    # neuroglancer voxel i spans [i, i + 1), centred at i + 0.5: the cell centred at origin + (i + 0.5) h
    shift = neuroglancer.CoordinateSpaceTransform(
        output_dimensions=cells, matrix=np.hstack([np.eye(3), (data["origin"] / h)[:, None]])
    )

    def volume(array: np.ndarray) -> neuroglancer.LayerDataSource:
        """Serve a grid array (x, y, z) at the result's cells.

        Args:
            array: The array.

        Returns:
            The layer's data source.
        """
        return served(CappedVolume(array, dimensions=cells), shift)

    np.copyto(data["po2"], np.float32(np.nan), where=~data["tissue"])
    tissue = neuroglancer.ImageLayer(
        source=volume(data["po2"]), shader=image_shader(colour_table("po2"), 0.0, inlet), volume_rendering_mode="max"
    )
    pieces = SimpleNamespace(ax=data["piece_position"], mainseg=data["piece_segment"], pv=data["piece_po2"])
    vertices, _, values = vessel_tubes(network, pieces, np.zeros(3))
    rings = vertices[:, ::-1].reshape(len(pieces.pv), 2, -1, 3)  # vessel_tubes writes napari's (z, y, x)
    centre = rings.mean(axis=2)
    radius = np.linalg.norm(rings[:, 0, 0] - centre[:, 0], axis=1)
    tube_po2 = values.reshape(len(pieces.pv), -1).mean(axis=1)
    vessel_bar = dict(po2)
    vessels = tube_layer(centre[:, 0], centre[:, 1], radius, tube_po2, vessel_bar, bins=max(round(inlet), 1))
    shown = [(names[0], tissue, True, {**po2, "image": True}), (names[1], vessels, True, vessel_bar)]
    if "territory" in data:
        territory = data["territory"]
        territory += 1
        source = data["capillary_source"]
        source[territory == 0] = np.nan
        sample = np.abs(source[::3, ::3, ::3])  # the limits come from a sample: the full volume is large
        sample = sample[np.isfinite(sample)]
        limit = float(np.percentile(sample, 99.5)) if sample.size else 0.0
        limit = limit if limit > 0 else 1.0
        bar = {"label": SOURCE_BAR, "low": -limit, "high": limit, "table": "diverging"}
        shown += [
            (names[2], neuroglancer.SegmentationLayer(source=volume(territory.view(np.uint32))), False, None),
            (names[3], neuroglancer.ImageLayer(source=volume(source),
                                               shader=image_shader(colour_table("diverging"), -limit, limit)),
             False, bar),
        ]  # fmt: skip
        flow = data["tip_flow"]
        if flow.size and flow.max() > 0:
            # one object per tip, sized by tip flow as in the napari viewer: diameter 1.5 % of the box's longest side
            # times sqrt(flow / max flow), at least a tenth of that
            box = np.array(summary["box"]["high"]) - np.array(summary["box"]["low"])
            size = 0.0075 * box.max() * np.maximum(np.sqrt(flow / flow.max()), 0.1)
            keys = np.arange(1, len(flow) + 1)
            tip_bar = {**po2, "values": dict(zip(keys.tolist(), data["tip_po2_venous"].astype(float), strict=True))}
            colours = key_colours(tip_bar["values"], "po2", 0.0, inlet)
            tips = ball_layer(network.cnode[data["tip_node"]], size, keys, colours)
            shown.append((names[4], tips, False, tip_bar))
    if "regions" in data:
        source = served(CappedVolume(data["regions"], dimensions=cells), shift)
        source.subsources["meshes"] = False  # meshing the labels would hold the server for minutes
        regions = neuroglancer.SegmentationLayer(source=source, segments=sorted(REGION_COLOURS),
                                                 segment_colors=REGION_COLOURS, hide_segment_zero=True)  # fmt: skip
        shown.append((TREE_PREFIX + REGION_LAYER + ("" if ok else NOT_CONVERGED), regions, False, None))
    return shown


BOX_PREFIX = "box "
BOX_LAYERS = ("tissue PO2 [mmHg]", "vessel PO2 [mmHg]", "outline")


def box_layers(outcome: tuple, low: np.ndarray, inlet: float) -> list[Shown]:
    """Build the neuroglancer layers of an oxygen solve in a box, one per entry of BOX_LAYERS, all visible and named
    as the napari Oxygen panel names them (NOT_CONVERGED is appended when the solve did not converge).

    The tissue layer holds the PO2 grid in x, y, z order, NaN outside the tissue domain, in the vessel lumens and
    where PO2 is negative, as the napari layer does. The vessels are tubes coloured by blood PO2 in bins of 1 mmHg;
    the outline is the box's 12 edges as thin tubes.

    Args:
        outcome: (cut network, boundary PO2, OxygenResult, lumen mask, solve seconds) of scripts.solver_worker's
            "oxygen" job; arrays in x, y, z order, the network's origin at the box minimum.
        low: Box minimum, um, x y z.
        inlet: Inlet PO2 (mmHg), the high limit of the PO2 colour bars.

    Returns:
        The layers in BOX_LAYERS order.
    """
    cut, _, result, inside, _ = outcome
    names = [BOX_PREFIX + name + ("" if result.converged else NOT_CONVERGED) for name in BOX_LAYERS]
    po2 = {"label": PO2_BAR, "low": 0.0, "high": inlet, "table": "po2", "inlet": inlet}
    low, box = np.asarray(low, float), np.asarray(cut.box, float)
    size = box / np.asarray(cut.grid, float)
    cells = neuroglancer.CoordinateSpace(names=["x", "y", "z"], units="um", scales=[float(s) for s in size])
    domain = np.isfinite(result.po2) & ~inside
    tissue_po2 = np.where(domain & (result.po2 >= 0), result.po2, np.nan).astype(np.float32)
    # neuroglancer voxel i spans [i, i + 1), centred at i + 0.5: the cell centred at low + (i + 0.5) * size
    shift = neuroglancer.CoordinateSpaceTransform(
        output_dimensions=cells, matrix=np.hstack([np.eye(3), (low / size)[:, None]])
    )
    tissue = neuroglancer.ImageLayer(
        source=served(CappedVolume(tissue_po2, dimensions=cells), shift),
        shader=image_shader(colour_table("po2"), 0.0, inlet), volume_rendering_mode="max",
    )  # fmt: skip
    vertices, _, values = vessel_tubes(cut, result, np.zeros(3))
    rings = vertices[:, ::-1].reshape(len(result.pv), 2, -1, 3)  # vessel_tubes writes napari's (z, y, x)
    centre = rings.mean(axis=2)
    radius = np.linalg.norm(rings[:, 0, 0] - centre[:, 0], axis=1)
    tube_po2 = values.reshape(len(result.pv), -1).mean(axis=1)
    vessel_bar = dict(po2)
    bins = max(round(inlet), 1)
    vessels = tube_layer(centre[:, 0] + low, centre[:, 1] + low, radius, tube_po2, vessel_bar, bins=bins)
    corners = low + box * np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    edges = np.array([(i, i | bit) for i in range(8) for bit in (1, 2, 4) if not i & bit])
    thin = np.full(len(edges), 0.003 * box.max())
    vertices, faces = tube_mesh(corners[edges[:, 0]], corners[edges[:, 1]], thin, thin)
    outline = neuroglancer.SegmentationLayer(
        source=served(MeshSource({1: (vertices, faces)})), segments=[1], segment_colors={1: "#d0d0d0"},
    )  # fmt: skip
    return [
        (names[0], tissue, True, {**po2, "image": True}),
        (names[1], vessels, True, vessel_bar),
        (names[2], outline, True, None),
    ]


def box_summary(outcome: tuple, device: str, params: greens.SoluteParams) -> str:
    """Describe an oxygen solve in a box as the napari Oxygen panel's summary does.

    Args:
        outcome: (cut network, boundary PO2, OxygenResult, lumen mask, solve seconds) of scripts.solver_worker's
            "oxygen" job; arrays in x, y, z order.
        device: Name of the solver device, for example "cpu".
        params: Solute parameters of the run (P50, Hill exponent, tissue D*alpha).

    Returns:
        The summary's lines joined with "\n".
    """
    _, _, result, inside, seconds = outcome
    domain = np.isfinite(result.po2) & ~inside
    values = result.po2[domain]
    negative = int((values < 0).sum())
    lines = [f"converged after {result.iterations} iterations"]
    if not result.converged:
        lines = [f"NOT CONVERGED after {result.iterations} iterations: do not interpret these values"]
    lines.append(f"solve time {seconds:.1f} s on the {device}")
    lines.append(
        f"hemoglobin P50 {params.p50:g} mmHg, Hill exponent {params.fn:g}; "
        f"tissue D*alpha {params.diff:g} cm3 O2/cm/s/mmHg"
    )
    lines.append(
        f"{len(result.pt)} tissue points; {int((inside & np.isfinite(result.po2)).sum())} of them inside "
        "vessel lumens are masked (not shown, not in the statistics: the line-source model has no tissue "
        "PO2 there)"
    )
    if negative:
        lines.append(
            f"{negative} of the {values.size} remaining tissue points have a negative PO2, which is not "
            "physical (shown empty, counted in the statistics): the demand exceeds what these vessels can "
            "supply"
        )
    if values.size:
        lines.append(
            f"tissue PO2 mean {values.mean():.1f}, min {values.min():.1f}, max {values.max():.1f} mmHg; "
            f"{100 * np.mean(values < 1):.1f} % of the tissue below 1 mmHg"
        )
    else:
        lines.append("no tissue point is left outside the vessel lumens")
    lines.append(f"blood PO2 {result.pv.min():.1f} to {result.pv.max():.1f} mmHg")
    return "\n".join(lines)  # the panel lists the warnings under the summary
