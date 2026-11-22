"""Tests for scripts/web_layers.py: colour tables and lookups, the image shader, the served meshes and lines, and the
tube, ball, flow, surface and skeleton layers. No neuroglancer server or browser is started.
"""

from __future__ import annotations

import re
from pathlib import Path

import h5py
import matplotlib
import netflow
import neuroglancer
import numpy as np
import pytest

import scripts.web_layers as w
from scripts.ims_io import ImsFile
from scripts.viewer_core import QUANTITIES, VERTICES_PER_TUBE
from tests.test_ims_io import write_ims

ROOT = Path(__file__).resolve().parents[1]


def decoded(source: w.MeshSource, key: int) -> tuple[np.ndarray, np.ndarray]:
    """Decode a MeshSource mesh into vertices in um (x y z) and triangle vertex indices."""
    data = source.meshes[key]
    count = int(np.frombuffer(data[:4], "<u4")[0])
    vertices = np.frombuffer(data[4:4 + 12 * count], "<f4").reshape(-1, 3)
    triangles = np.frombuffer(data[4 + 12 * count:], "<u4").reshape(-1, 3)
    return vertices / 1e-6 + source.voxel_offset, triangles


def test_colour_table() -> None:
    """Every table is (STOPS, 3) in [0, 1]; "po2" spans viridis from 0.1 to 1.0; unknown names raise KeyError."""
    for name in ("po2", "turbo", "diverging"):
        table = w.colour_table(name)
        assert table.shape == (w.STOPS, 3)
        assert table.min() >= 0.0 and table.max() <= 1.0
    viridis = matplotlib.colormaps["viridis"]
    np.testing.assert_allclose(w.colour_table("po2")[0], viridis(0.1)[:3])
    np.testing.assert_allclose(w.colour_table("po2")[-1], viridis(1.0)[:3])
    with pytest.raises(KeyError):
        w.colour_table("unknown")


def test_lookup() -> None:
    """Values below/above the limits clamp to the end rows, a midpoint averages two rows, shapes flatten."""
    table = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    rows = w.lookup(table, np.array([-1.0, 0.0, 1.5, 3.0, 4.0]), 0.0, 3.0)
    assert rows.shape == (5, 3)
    np.testing.assert_allclose(rows[0], table[0])
    np.testing.assert_allclose(rows[1], table[0])
    np.testing.assert_allclose(rows[2], (table[1] + table[2]) / 2)
    np.testing.assert_allclose(rows[3], table[-1])
    np.testing.assert_allclose(rows[4], table[-1])
    values = np.arange(6, dtype=float)
    assert w.lookup(table, values, 0.0, 3.0).shape == (6, 3)
    assert w.lookup(table, values.reshape(2, 3), 0.0, 3.0).shape == (6, 3)


def test_hex_colours() -> None:
    """RGB rows become CSS hex colours and values outside [0, 1] are clipped."""
    rgb = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 0.0, 1.0]])
    assert w.hex_colours(rgb) == ["#000000", "#ffffff", "#8000ff"]
    assert w.hex_colours(np.array([[-1.0, 0.0, 2.0], [1.0, 1.0, 1.0]])) == ["#0000ff", "#ffffff"]


def test_image_shader() -> None:
    """The limits use GLSL float literals, the shader tests NaN by bits, emits intensity and declares a STOPS table."""
    shader = w.image_shader(w.colour_table("turbo"), 0.0, 75.0)
    assert re.search(r"(?:\(v - |/ )\d+(?=[,)])", shader) is None
    assert w.NAN_TEST in shader
    assert "emitIntensity" in shader
    assert f"TABLE[{w.STOPS}]" in shader
    assert shader.count("vec3(") == w.STOPS


def test_mesh_source() -> None:
    """Encoded meshes decode back to their vertices and faces, the volume spans them, unknown ids raise."""
    first = (np.array([[0.25, -1.5, 2.75], [3.5, 0.5, -2.25], [1.0, 1.0, 0.0]]), np.array([[0, 1, 2]]))
    second = (np.array([[5.5, 5.5, 5.5], [6.5, 5.5, 5.5], [5.5, 6.5, 5.5]]), np.array([[0, 1, 2]]))
    source = w.MeshSource({1: first, 7: second})
    every = np.concatenate([first[0], second[0]])
    np.testing.assert_array_equal(source.voxel_offset, np.floor(every.min(axis=0)))
    assert np.all(source.voxel_offset + np.array(source.shape) - 1 >= np.ceil(every.max(axis=0)))
    for key, (vertices, faces) in ((1, first), (7, second)):
        mesh_vertices, triangles = decoded(source, key)
        np.testing.assert_allclose(mesh_vertices, vertices, rtol=1e-6, atol=1e-5)
        np.testing.assert_array_equal(triangles, faces)
    with pytest.raises(neuroglancer.local_volume.InvalidObjectIdForMesh):
        source.get_object_mesh(3)


def test_served() -> None:
    """A MeshSource disables the default and bounds subsources; a plain volume only bounds."""
    mesh = (np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), np.array([[0, 1, 2]]))
    assert w.served(w.MeshSource({1: mesh})).to_json()["subsources"] == {"bounds": False, "default": False}
    volume = neuroglancer.LocalVolume(np.zeros((2, 2, 2), np.uint32), dimensions=w.UM, voxel_offset=[0, 0, 0],
                                      volume_type="segmentation")
    assert w.served(volume).to_json()["subsources"] == {"bounds": False}


def test_tube_layer() -> None:
    """Tubes fall into colour bins: one object per bin, with the bin's colour, mesh and centrelines."""
    low, high, bins = 0.0, 5.0, 5
    values = np.array([-2.0, 0.2, 1.2, 2.2, 3.2, 4.2, 7.0])
    keys = np.clip(np.floor(values / (high - low) * bins), 0, bins - 1).astype(np.int64) + 1
    start = np.column_stack([np.arange(7.0), np.zeros(7), np.zeros(7)])
    end = start + np.array([0.0, 1.0, 0.0])
    bar = {"label": "test", "low": low, "high": high, "table": "turbo"}
    layer = w.tube_layer(start, end, np.full(7, 0.5), values, bar, bins=bins)
    meshes, lines = layer.source[0].url, layer.source[1].url
    ids = sorted(meshes.meshes)
    assert ids == sorted(set(keys.tolist()))
    assert list(layer.segments) == ids
    assert sum(len(decoded(meshes, key)[0]) for key in ids) == 7 * VERTICES_PER_TUBE
    for key in ids:
        tubes = np.flatnonzero(keys == key)
        vertices, triangles = decoded(meshes, key)
        assert len(vertices) == len(tubes) * VERTICES_PER_TUBE
        assert triangles.max() < len(vertices)
        np.testing.assert_array_equal(lines.lines[key], np.stack([start[tubes], end[tubes]], axis=1))
    centres = low + (np.array(ids) - 0.5) * (high - low) / bins
    colours = w.hex_colours(w.lookup(w.colour_table("turbo"), centres, low, high))
    expected = {str(key): colour for key, colour in zip(ids, colours, strict=True)}
    assert layer.to_json()["segmentColors"] == expected


def test_colour_keys() -> None:
    """colour_keys bins values and colours the bins exactly as tube_layer does."""
    low, high, bins = 0.0, 5.0, 5
    values = np.array([-2.0, 0.2, 1.2, 2.2, 3.2, 4.2, 7.0])
    bar = {"label": "test", "low": low, "high": high, "table": "turbo"}
    keys, colours = w.colour_keys(values, bar, bins=bins)
    expected = np.clip(np.floor(values / (high - low) * bins), 0, bins - 1).astype(np.int64) + 1
    np.testing.assert_array_equal(keys, expected)
    assert sorted(colours) == list(range(1, bins + 1))
    start = np.column_stack([np.arange(7.0), np.zeros(7), np.zeros(7)])
    layer = w.tube_layer(start, start + np.array([0.0, 1.0, 0.0]), np.full(7, 0.5), values, bar, bins=bins)
    for key in layer.source[0].url.meshes:
        assert colours[key] == layer.to_json()["segmentColors"][str(key)]


def test_ball_layer() -> None:
    """Balls have 66 vertices at their radius, cubes 8, and triangle indices stay inside each mesh."""
    centres = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    radius = np.array([2.0, 3.0, 4.0])
    keys = np.array([1, 1, 2])
    cubes = np.array([False, False, True])
    source = w.ball_layer(centres, radius, keys, {1: "#111111", 2: "#222222"}, cubes).source[0].url
    assert sorted(source.meshes) == [1, 2]
    for key, count in ((1, 2 * 66), (2, 8)):
        vertices, triangles = decoded(source, key)
        assert len(vertices) == count
        assert triangles.max() < len(vertices)
    balls, _ = decoded(source, 1)
    for point in (0, 1):
        block = balls[point * 66:(point + 1) * 66]
        np.testing.assert_allclose(np.linalg.norm(block - centres[point], axis=1), radius[point], rtol=1e-6)
    cube, _ = decoded(source, 2)
    np.testing.assert_allclose(np.max(np.abs(cube - centres[2]), axis=1), radius[2], rtol=1e-6)


def test_flow_layers() -> None:
    """The flow result gives the QUANTITIES in order, visible flow and boundary nodes, and turbo bars."""
    network = netflow.Network.from_file(ROOT / "NetFlowV2" / "network.dat")
    shown = w.flow_layers(netflow.simulate(network, netflow.RheolParams(), solver="direct"))
    names = [name for _, name, _ in QUANTITIES] + ["boundary nodes", w.NODE_BAR]
    assert [entry[0] for entry in shown] == names
    assert [entry[2] for entry in shown] == [True] + [False] * 6 + [True, False]
    assert shown[7][3] is None
    for entry in shown[:7] + shown[8:]:
        bar = entry[3]
        assert bar["table"] == "turbo" and bar["low"] < bar["high"]


def test_surface_and_skeleton_layers() -> None:
    """The surface is one see-through object; the skeleton of a 4-point SWC has three tubes and a radius bar."""
    surface = w.surface_layer(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), np.array([[0, 1, 2]]))
    state = surface.to_json()
    assert state["segments"] == ["1"]
    assert state["meshSilhouetteRendering"] == w.SILHOUETTE and "objectAlpha" not in state
    coordinates = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    skeleton, bar = w.skeleton_layer(coordinates, np.array([1.0, np.nan, 2.0, 3.0]), np.array([-1, 0, 1, 1]))
    source = skeleton.source[0].url
    assert sum(len(decoded(source, key)[0]) for key in source.meshes) == 3 * VERTICES_PER_TUBE
    assert bar["label"] == "skeleton radius [um]"
    assert bar["low"] < bar["high"]


def test_channel_range_takes_the_percentiles_of_the_coarsest_level(tmp_path: Path) -> None:
    """channel_range is the 1st and 99.9th percentile of the coarsest true level's non-zero voxels."""
    path = tmp_path / "percentiles.ims"
    truth = write_ims(path)
    ims = ImsFile(path)
    try:
        for channel in range(len(ims.channels)):
            values = truth[ims.levels - 1, channel]
            expected = np.percentile(values[values != 0], [1.0, 99.9])
            assert w.channel_range(ims, channel) == pytest.approx(tuple(expected))
    finally:
        ims.close()


def test_channel_range_falls_back_to_the_file_range(tmp_path: Path) -> None:
    """A coarsest level without non-zero voxels falls back to the file's color_range."""
    path = tmp_path / "zeros.ims"
    write_ims(path)
    coarsest = 2
    with h5py.File(path, "r+") as file:
        file[f"DataSet/ResolutionLevel {coarsest}/TimePoint 0/Channel 1/Data"][...] = 0
    ims = ImsFile(path)
    try:
        assert ims.channels[1].color_range == (10.0, 3500.0)
        assert w.channel_range(ims, 1) == ims.channels[1].color_range
        assert w.channel_range(ims, 0) != ims.channels[0].color_range
    finally:
        ims.close()


def test_ims_layers_shaders_carry_the_data_range(tmp_path: Path) -> None:
    """Every image layer of ims_layers has the invlerp range that channel_range gives."""
    path = tmp_path / "shaders.ims"
    write_ims(path)
    ims = ImsFile(path)
    try:
        ranges = [w.channel_range(ims, channel) for channel in range(len(ims.channels))]
        shown = w.ims_layers(ims, labels=False)
        assert len(shown) == len(ranges)
        for (_, layer, _, _), (low, high) in zip(shown, ranges, strict=True):
            found = re.search(r"range=\[([^,]+), ([^\]]+)\]", layer.shader)
            assert found is not None
            assert (float(found.group(1)), float(found.group(2))) == (low, high)
            assert "window=[0, " in layer.shader
    finally:
        ims.close()
