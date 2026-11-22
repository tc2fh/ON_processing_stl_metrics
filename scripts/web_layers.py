"""Neuroglancer layers of the web viewer: colour tables, served meshes and the layers of a whole-tree oxygen result.

All layers live in one global coordinate space (x, y, z) in um, the order of the network files and of the result
arrays, so nothing is reversed (napari's (z, y, x) order exists only in the napari viewers). Every data source is a
python:// source of the neuroglancer server (MeshSource, neuroglancer.LocalVolume), which the browser resolves relative
to the page, so the viewer works unchanged behind a proxy or tunnel. Neuroglancer meshes carry one colour per object,
not per vertex, so the vessel tubes are grouped into objects by blood PO2: object k holds the pieces whose PO2 lies in
[k - 1, k) mmHg (ids above the colour limit share the top colour), and hovering a vessel shows that id. Meshes appear
in the 3D view only, so the same objects also carry the vessels' centrelines, which the 2D views draw. Colour tables
are linear interpolations of STOPS samples, the same in the shaders, in the mesh colours and in the panel's colour
bars, so one colour means one value everywhere.
"""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib
import netflow
import neuroglancer
import numpy as np

from scripts.viewer_core import VERTICES_PER_TUBE, vessel_tubes

STOPS = 33  # colour table samples
TREE_PREFIX = "whole tree "
NOT_CONVERGED = " - NOT CONVERGED"
PO2_BAR = "PO2 [mmHg]"
SOURCE_BAR = "capillary source [cm3 O2/s per cell]"
TREE_LAYERS = ("tissue PO2 [mmHg]", "vessel PO2 [mmHg]", "territories", "capillary source", "tips")
UM = neuroglancer.CoordinateSpace(names=["x", "y", "z"], units="um", scales=[1.0, 1.0, 1.0])
NAN_TEST = "(floatBitsToUint(v) & 0x7f800000u) == 0x7f800000u"  # isnan() is optimised away by some GLSL compilers


def colour_table(name: str) -> np.ndarray:
    """Sample a colour map at STOPS evenly spaced points.

    Args:
        name: "po2" (viridis without its darkest tenth, readable on black) or "diverging" (RdBu, red negative).

    Returns:
        (STOPS, 3) RGB values in [0, 1], first entry for the low limit.
    """
    if name == "po2":
        return matplotlib.colormaps["viridis"](np.linspace(0.1, 1.0, STOPS))[:, :3]
    return matplotlib.colormaps["RdBu"](np.linspace(0.0, 1.0, STOPS))[:, :3]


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
    """Write the shader of a float image layer: colour-table lookup, NaN (and infinite) cells transparent.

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
        f"  emitIntensity(t / {last}.0);\n"  # what the 3D maximum projection compares
        f"  int i = int(min(floor(t), {last - 1}.0));\n"
        "  emitRGB(mix(TABLE[i], TABLE[i + 1], t - float(i)));\n"
        "}\n"
    )


class MeshSource(neuroglancer.LocalVolume):
    """A python:// segmentation source that serves given triangle meshes instead of meshing its volume.

    Its volume is a single empty voxel (segment 0, hidden), so it costs nothing in the 2D views; neuroglancer asks
    for the mesh of every visible segment id through the server's mesh route, which calls get_object_mesh.
    """

    def __init__(self, meshes: dict[int, tuple[np.ndarray, np.ndarray]]) -> None:
        """Encode the meshes once.

        Args:
            meshes: Segment id (> 0) to (vertices (N, 3) in um, x y z; triangles (M, 3) vertex indices).

        Returns:
            None.
        """
        super().__init__(np.zeros((1, 1, 1), np.uint32), dimensions=UM, volume_type="segmentation")
        self.meshes = {
            key: np.uint32(len(vertices)).tobytes()
            + (vertices * 1e-6).astype("<f4").tobytes()  # neuroglancer reads mesh vertices in metres
            + faces.astype("<u4").tobytes()
            for key, (vertices, faces) in meshes.items()
        }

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
    they cross the slice), unlike meshes, so the vessels' centrelines show the vessels there."""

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


def whole_tree_layers(
    data: dict, network: netflow.Network
) -> tuple[list[tuple[str, neuroglancer.Layer, bool]], dict[str, float | None]]:
    """Build the neuroglancer layers of a whole-tree result, one per entry of TREE_LAYERS (the last three only for a
    run with capillaries, the tips only if some tip carries flow). Tissue and vessels are visible, the others hidden.

    The big arrays are served without copying: `po2` and `territory` are changed in place (cells that do not consume
    become NaN, territory indices are shifted by one so that 0 means outside), and so is `capillary_source` (NaN
    outside every territory). `data` must not be used again.

    Args:
        data: Result of scripts.oxygen_whole_tree.load that passed scripts.viewer_core.check_tree (arrays x, y, z;
            mmHg, um, nl/min, cm3 O2/s).
        network: The network the result belongs to (vessel and tip positions).

    Returns:
        The (final name, layer, initially visible) triples in TREE_LAYERS order, and the colour limits of the result:
        {"inlet": the PO2 limit, "source": the symmetric limit of the capillary source, or None without capillaries}.
    """
    summary, h = data["summary"], data["spacing"]
    inlet, ok = float(summary["options"]["inlet_po2"]), summary["converged"]
    names = [TREE_PREFIX + name + ("" if ok else NOT_CONVERGED) for name in TREE_LAYERS]
    po2_table = colour_table("po2")
    cells = neuroglancer.CoordinateSpace(names=["x", "y", "z"], units="um", scales=[h, h, h])
    # neuroglancer voxel i spans [i, i + 1), centred at i + 0.5: the cell centred at origin + (i + 0.5) h
    shift = neuroglancer.CoordinateSpaceTransform(
        output_dimensions=cells, matrix=np.hstack([np.eye(3), (data["origin"] / h)[:, None]])
    )

    def volume(array: np.ndarray, **options: object) -> neuroglancer.LayerDataSource:
        """Serve a grid array (x, y, z) at the result's cells.

        Args:
            array: The array.
            **options: Further neuroglancer.LocalVolume arguments.

        Returns:
            The layer's data source.
        """
        served = neuroglancer.LocalVolume(array, dimensions=cells, **options)
        return neuroglancer.LayerDataSource(served, transform=shift)

    np.copyto(data["po2"], np.float32(np.nan), where=~data["tissue"])
    tissue = neuroglancer.ImageLayer(
        source=volume(data["po2"]), shader=image_shader(po2_table, 0.0, inlet), volume_rendering_mode="max"
    )
    pieces = SimpleNamespace(ax=data["piece_position"], mainseg=data["piece_segment"], pv=data["piece_po2"])
    vertices, faces, values = vessel_tubes(network, pieces, np.zeros(3))
    vertices = vertices[:, ::-1]  # vessel_tubes writes napari's (z, y, x)
    tube_po2 = values.reshape(-1, VERTICES_PER_TUBE).mean(axis=1)
    bins = np.clip(np.floor(tube_po2), 0, None).astype(np.int64) + 1
    rings = vertices.reshape(len(tube_po2), 2, -1, 3).mean(axis=2)  # the centres of each tube's two rings
    meshes, lines = {}, {}
    for key in np.unique(bins):
        tubes = np.flatnonzero(bins == key)
        own = (tubes[:, None] * VERTICES_PER_TUBE + np.arange(VERTICES_PER_TUBE)).ravel()
        triangles = faces.reshape(len(tube_po2), -1, 3)[tubes].reshape(-1, 3)
        meshes[int(key)] = (vertices[own], np.searchsorted(own, triangles))
        lines[int(key)] = rings[tubes]
    ids = sorted(meshes)
    vessels = neuroglancer.SegmentationLayer(
        source=[MeshSource(meshes), LineSource(lines)], segments=ids, hide_segment_zero=True,
        segment_colors=dict(zip(ids, hex_colours(lookup(po2_table, np.array(ids) - 0.5, 0.0, inlet)), strict=True)),
    )  # fmt: skip
    layers = [(names[0], tissue, True), (names[1], vessels, True)]
    bars = {"inlet": inlet, "source": None}
    if "territory" in data:
        territory = data["territory"]
        territory += 1
        source = data["capillary_source"]
        source[territory == 0] = np.nan
        sample = np.abs(source[::3, ::3, ::3])  # the limits come from a sample: the full volume is large
        sample = sample[np.isfinite(sample)]
        limit = float(np.percentile(sample, 99.5)) if sample.size else 0.0
        bars["source"] = limit if limit > 0 else 1.0
        layers += [
            (names[2], neuroglancer.SegmentationLayer(source=volume(territory.view(np.uint32))), False),
            (names[3], neuroglancer.ImageLayer(
                source=volume(source), shader=image_shader(colour_table("diverging"), -bars["source"],
                                                           bars["source"])), False),
        ]  # fmt: skip
        flow = data["tip_flow"]
        if flow.size and flow.max() > 0:
            layers.append((names[4], tip_layer(data, network, po2_table, inlet), False))
    return layers, bars


def tip_layer(data: dict, network: netflow.Network, table: np.ndarray, inlet: float) -> neuroglancer.SegmentationLayer:
    """Show the capillary tips as small spheres, one segment per tip (id = tip index + 1), coloured by venous PO2 and
    sized by tip flow as in the napari viewer (diameter 1.5 % of the box's longest side times sqrt(flow / max flow),
    at least a tenth of that).

    Args:
        data: The whole-tree result (tip_node, tip_flow, tip_po2_venous, summary box).
        network: The network (tip positions).
        table: PO2 colour table.
        inlet: PO2 colour limit.

    Returns:
        The tips layer.
    """
    sphere = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    octahedron = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    for _ in range(2):  # subdivide twice and push to the sphere: 66 vertices, 128 triangles
        edges = np.sort(np.concatenate([octahedron[:, [0, 1]], octahedron[:, [1, 2]], octahedron[:, [2, 0]]]), axis=1)
        edges, index = np.unique(edges, axis=0, return_inverse=True)
        middle = sphere[edges].mean(axis=1)
        m = len(sphere) + index.reshape(3, -1).T  # midpoints of edges 01, 12, 20 of each triangle
        sphere = np.vstack([sphere, middle / np.linalg.norm(middle, axis=1, keepdims=True)])
        a, b, c = octahedron.T
        octahedron = np.concatenate([np.stack(t, axis=1) for t in (
            (a, m[:, 0], m[:, 2]), (m[:, 0], b, m[:, 1]), (m[:, 2], m[:, 1], c), (m[:, 0], m[:, 1], m[:, 2]))])
    box = np.array(data["summary"]["box"]["high"]) - np.array(data["summary"]["box"]["low"])
    flow = data["tip_flow"]
    radius = 0.0075 * box.max() * np.maximum(np.sqrt(flow / flow.max()), 0.1)
    centres = network.cnode[data["tip_node"]]
    meshes = {i + 1: (centres[i] + radius[i] * sphere, octahedron) for i in range(len(centres))}
    colours = hex_colours(lookup(table, np.nan_to_num(data["tip_po2_venous"], nan=0.0), 0.0, inlet))
    return neuroglancer.SegmentationLayer(
        source=MeshSource(meshes), segments=sorted(meshes), hide_segment_zero=True,
        segment_colors={key: colours[key - 1] for key in meshes},
    )  # fmt: skip
