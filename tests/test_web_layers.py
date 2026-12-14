"""Tests for scripts/web_layers.py: colour tables and lookups, the image shader, the served meshes and lines, and the
tube, ball, flow, surface and skeleton layers. No neuroglancer server or browser is started.
"""

from __future__ import annotations

import re
import types
from contextlib import closing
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
from tests.test_ims_io import bytes_array, write_ims

ROOT = Path(__file__).resolve().parents[1]


def decoded(source: w.MeshSource, key: int) -> tuple[np.ndarray, np.ndarray]:
    """Decode a MeshSource mesh into vertices in um (x y z) and triangle vertex indices."""
    data = source.meshes[key]
    count = int(np.frombuffer(data[:4], "<u4")[0])
    vertices = np.frombuffer(data[4 : 4 + 12 * count], "<f4").reshape(-1, 3)
    triangles = np.frombuffer(data[4 + 12 * count :], "<u4").reshape(-1, 3)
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
    volume = neuroglancer.LocalVolume(
        np.zeros((2, 2, 2), np.uint32), dimensions=w.UM, voxel_offset=[0, 0, 0], volume_type="segmentation"
    )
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
    keys, by_id = w.colour_keys(values, bar, bins=bins)
    expected = np.clip(np.floor(values / (high - low) * bins), 0, bins - 1).astype(np.int64) + 1
    np.testing.assert_array_equal(keys, expected)
    assert sorted(by_id) == list(range(1, bins + 1))
    colours = w.key_colours(by_id, "turbo", low, high)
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
        block = balls[point * 66 : (point + 1) * 66]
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


def test_channel_range_keeps_a_visible_file_range_else_takes_the_percentiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file's ColorRange (10 to 3500 over noise up to 2000) is kept; a range that leaves the sample black (5000 to
    65000, all noise below it) gives way to the 1st and 99.9th percentile of the non-zero voxels of the finest level of
    at most CONTRAST_VOXELS voxels; so does an invalid range (high <= low)."""
    path = tmp_path / "ranges.ims"
    truth = write_ims(path)
    w.channel_range.cache_clear()
    with closing(ImsFile(path)) as ims:
        assert w.channel_range(ims, 0) == (10.0, 3500.0, "file")
    level1 = int(np.prod(truth[1, 0].shape))
    monkeypatch.setattr(w, "CONTRAST_VOXELS", level1)  # level 0 is larger: level 1 is used
    for text in ("5000 65000", "3000 3000"):
        with h5py.File(path, "r+") as file:
            file["DataSetInfo/Channel 1"].attrs["ColorRange"] = bytes_array(text)
        with closing(ImsFile(path)) as ims:
            values = truth[1, 1][truth[1, 1] != 0]
            low, high, source = w.channel_range(ims, 1)
            assert source == "data" and (low, high) == pytest.approx(tuple(np.percentile(values, [1.0, 99.9])))


def test_channel_range_falls_back_to_the_file_range(tmp_path: Path) -> None:
    """A level without non-zero voxels keeps the file's color_range."""
    path = tmp_path / "zeros.ims"
    write_ims(path)
    with h5py.File(path, "r+") as file:
        for level in range(3):
            file[f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel 1/Data"][...] = 0
    w.channel_range.cache_clear()
    with closing(ImsFile(path)) as ims:
        assert w.channel_range(ims, 1) == (10.0, 3500.0, "file")


def test_ims_layers_shaders_carry_the_data_range(tmp_path: Path) -> None:
    """Every image layer of ims_layers has the invlerp range that channel_range gives."""
    path = tmp_path / "shaders.ims"
    write_ims(path)
    ims = ImsFile(path)
    try:
        ranges = [w.channel_range(ims, channel) for channel in range(len(ims.channels))]
        shown = w.ims_layers(ims, labels=False)
        assert len(shown) == len(ranges)
        for (_, layer, _, _), (low, high, _) in zip(shown, ranges, strict=True):
            found = re.search(r"range=\[([^,]+), ([^\]]+)\]", layer.shader)
            assert found is not None
            assert (float(found.group(1)), float(found.group(2))) == (low, high)
            assert "window=[0, " in layer.shader
    finally:
        ims.close()


def fake_box_outcome(
    *, converged: bool = True, warnings: tuple[str, ...] = (), negative: bool = True, empty: bool = False
) -> tuple:
    """Build a fake oxygen outcome without a solver: a two-segment cut, a small PO2 grid with NaN, a negative value
    and a lumen cell."""
    cut = types.SimpleNamespace(
        box=np.array([6.0, 4.0, 2.0]),
        grid=np.array([3, 2, 2]),
        nodname=np.array([1, 2, 3]),
        cnode=np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [6.0, 0.0, 0.0]]),
        segnodname=np.array([[1, 2], [2, 3]]),
        segname=np.array([1, 2]),
        diam=np.array([2.0, 2.0]),
    )
    po2 = np.full((3, 2, 2), 50.0)
    inside = np.zeros((3, 2, 2), bool)
    inside[2, 1, 1] = True  # a lumen cell of the second segment
    if negative:
        po2[1, 0, 0] = -5.0
    po2[0, 0, 0] = np.nan  # outside the tissue domain
    if empty:
        po2 = np.full((3, 2, 2), np.nan)
    result = types.SimpleNamespace(
        po2=po2,
        pt=np.zeros((40, 3)),
        pv=np.array([60.0, 40.0, 20.0]),
        ax=np.array([[1.0, 0.0, 0.0], [4.5, 0.0, 0.0], [5.5, 0.0, 0.0]]),
        mainseg=np.array([0, 1, 1]),
        converged=converged,
        iterations=7,
        warnings=list(warnings),
    )
    return (cut, np.zeros(3), result, inside, 12.3)


def test_box_layers_names_visibility_and_tissue_grid() -> None:
    """The three layers are visible, the tissue grid follows napari's mask in x, y, z order and its transform puts
    cell (0, 0, 0)'s centre at low + size / 2."""
    outcome = fake_box_outcome()
    low, inlet = np.array([-10.0, 5.0, 0.0]), 60.0
    shown = w.box_layers(outcome, low, inlet)
    assert [entry[0] for entry in shown] == [w.BOX_PREFIX + name for name in w.BOX_LAYERS]
    assert [entry[2] for entry in shown] == [True, True, True]
    bar = {"label": w.PO2_BAR, "low": 0.0, "high": inlet, "table": "po2"}
    assert all({key: entry[3][key] for key in bar} == bar for entry in shown[:2]) and shown[2][3] is None
    assert shown[0][3]["image"] and shown[1][3]["inlet"] == inlet and set(shown[1][3]["values"])
    failed = [entry[0] for entry in w.box_layers(fake_box_outcome(converged=False), low, inlet)]
    assert failed == [w.BOX_PREFIX + name + w.NOT_CONVERGED for name in w.BOX_LAYERS]
    layer = shown[0][1]
    source = layer.source[0].url
    cut, _, result, inside, _ = outcome
    domain = np.isfinite(result.po2) & ~inside
    expected = np.where(domain & (result.po2 >= 0), result.po2, np.nan)
    assert source.data.shape == tuple(cut.grid) and source.data.dtype == np.float32
    np.testing.assert_array_equal(np.isnan(source.data), np.isnan(expected))
    np.testing.assert_allclose(source.data[~np.isnan(expected)], expected[~np.isnan(expected)])
    size = np.array(cut.box) / np.array(cut.grid)
    matrix = layer.source[0].transform.matrix
    np.testing.assert_allclose(matrix[:, :3], np.eye(3))
    np.testing.assert_allclose(np.array(source.dimensions.scales) * 1e6, size)
    np.testing.assert_allclose((matrix[:, 3] + 0.5) * size, low + size / 2)
    assert layer.shader == w.image_shader(w.colour_table("po2"), 0.0, inlet)
    assert layer.to_json()["volumeRendering"] == "max"


def test_box_layers_vessels_and_outline() -> None:
    """Every vessel piece sits in exactly one mesh object with its centreline, and the outline is 12 thin tubes."""
    outcome = fake_box_outcome()
    low = np.array([10.0, 20.0, 30.0])
    shown = w.box_layers(outcome, low, 60.0)
    cut, _, result, _, _ = outcome
    meshes, lines = shown[1][1].source[0].url, shown[1][1].source[1].url
    assert sorted(meshes.meshes) == sorted(lines.lines)
    assert sum(len(decoded(meshes, key)[0]) for key in meshes.meshes) == len(result.pv) * VERTICES_PER_TUBE
    assert sum(len(lines.lines[key]) for key in lines.lines) == len(result.pv)
    vertices, _, values = w.vessel_tubes(cut, result, np.zeros(3))
    rings = vertices[:, ::-1].reshape(len(result.pv), 2, -1, 3)
    centre = rings.mean(axis=2) + low
    tube_po2 = values.reshape(len(result.pv), -1).mean(axis=1)
    keys = np.clip(np.floor(tube_po2 / 60.0 * 60), 0, 59).astype(np.int64) + 1
    for key in meshes.meshes:
        tubes = np.flatnonzero(keys == key)
        np.testing.assert_allclose(lines.lines[key], np.stack([centre[tubes, 0], centre[tubes, 1]], axis=1))
        mesh_vertices, triangles = decoded(meshes, key)
        assert len(mesh_vertices) == len(tubes) * VERTICES_PER_TUBE
        assert triangles.max() < len(mesh_vertices)
    outline = shown[2][1]
    assert outline.to_json()["segments"] == ["1"]
    assert outline.to_json()["segmentColors"] == {"1": "#d0d0d0"}
    box = np.array(cut.box)
    corners = low + box * np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    edges = np.array([(i, i | bit) for i in range(8) for bit in (1, 2, 4) if not i & bit])
    thin = np.full(len(edges), 0.003 * box.max())
    vertices, faces = w.tube_mesh(corners[edges[:, 0]], corners[edges[:, 1]], thin, thin)
    assert len(edges) == 12
    outline_vertices, outline_faces = decoded(outline.source[0].url, 1)
    np.testing.assert_allclose(outline_vertices, vertices, rtol=1e-6, atol=1e-5)
    np.testing.assert_array_equal(outline_faces, faces)


def test_box_summary_lines() -> None:
    """The summary repeats the napari lines: converged, time, parameters, counts, statistics, blood range and
    warnings."""
    params = types.SimpleNamespace(p50=37.0, fn=2.7, diff=2.0e-05)
    lines = w.box_summary(fake_box_outcome(), "cpu", params).split("\n")
    assert lines == [
        "converged after 7 iterations",
        "solve time 12.3 s on the cpu",
        "hemoglobin P50 37 mmHg, Hill exponent 2.7; tissue D*alpha 2e-05 cm3 O2/cm/s/mmHg",
        (
            "40 tissue points; 1 of them inside vessel lumens are masked (not shown, not in the statistics: "
            "the line-source model has no tissue PO2 there)"
        ),
        (
            "1 of the 10 remaining tissue points have a negative PO2, which is not physical (shown empty, "
            "counted in the statistics): the demand exceeds what these vessels can supply"
        ),
        "tissue PO2 mean 44.5, min -5.0, max 50.0 mmHg; 10.0 % of the tissue below 1 mmHg",
        "blood PO2 20.0 to 60.0 mmHg",
    ]
    lines = w.box_summary(fake_box_outcome(converged=False, warnings=("a", "b"), negative=False), "gpu", params).split(
        "\n"
    )
    assert lines[0] == "NOT CONVERGED after 7 iterations: do not interpret these values"
    assert lines[1] == "solve time 12.3 s on the gpu"
    assert not any("have a negative PO2" in line for line in lines)
    assert [line for line in lines if line.startswith("tissue PO2")] == [
        "tissue PO2 mean 50.0, min 50.0, max 50.0 mmHg; 0.0 % of the tissue below 1 mmHg"
    ]
    assert not any("solver warning" in line for line in lines)  # the panel lists them
    lines = w.box_summary(fake_box_outcome(empty=True), "cpu", params).split("\n")
    assert "no tissue point is left outside the vessel lumens" in lines
    assert not any("negative PO2" in line or "solver warning" in line for line in lines)


def test_values_that_are_not_numbers_get_their_own_grey_object() -> None:
    """NaN and infinite tube and ball values do not raise: they form object bins + 1, coloured NAN_COLOUR."""
    bar = {"label": "test", "low": 0.0, "high": 5.0, "table": "turbo"}
    values = np.array([1.0, np.nan, np.inf, -np.inf, 4.0])
    keys, by_id = w.colour_keys(values, bar, bins=5)
    assert keys.tolist() == [2, 6, 6, 6, 5] and np.isnan(by_id[6])
    assert w.key_colours(by_id, "turbo", 0.0, 5.0)[6] == w.NAN_COLOUR
    start = np.column_stack([np.arange(5.0), np.zeros(5), np.zeros(5)])
    layer = w.tube_layer(start, start + np.array([0.0, 1.0, 0.0]), np.full(5, 0.5), values, dict(bar), bins=5)
    assert layer.to_json()["segmentColors"]["6"] == w.NAN_COLOUR
    ball = w.ball_layer(start, np.ones(5), keys, w.key_colours(by_id, "turbo", 0.0, 5.0))
    assert ball.to_json()["segmentColors"]["6"] == w.NAN_COLOUR


def test_chunk_requests_are_capped_and_raw_is_refused() -> None:
    """A request for more than MAX_CHUNK_VOXELS voxels or in the raw format answers 400 (ValueError)."""
    volume = w.CappedVolume(np.broadcast_to(np.float32(0), (2**9, 2**9, 2**9)), dimensions=w.UM)
    assert volume.get_encoded_subvolume("npz", np.zeros(3, int), np.full(3, 8), "1,1,1")[1]
    with pytest.raises(ValueError):
        volume.get_encoded_subvolume("npz", np.zeros(3, int), np.full(3, 2**9), "1,1,1")
    with pytest.raises(ValueError):
        volume.get_encoded_subvolume("raw", np.zeros(3, int), np.full(3, 8), "1,1,1")


def test_imaris_chunks_refuse_hand_made_scales_and_large_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An Imaris volume serves the client's own scales and refuses a scale that is not a power of two or far from
    isotropic ("1,1024,1024" would read a whole level for a few voxels), and a request that reads more than
    MAX_READ_VOXELS voxels."""
    path = tmp_path / "scales.ims"
    write_ims(path, channels=1, levels=3)
    with closing(ImsFile(path)) as ims:
        volume = w.ImsVolume(ims, 0, labels=False)
        zero = np.zeros(3, np.int64)
        assert volume.get_encoded_subvolume("npz", zero, np.array([2, 4, 4]), "2,2,2")[1]
        for scale in ("1,1024,1024", "3,3,3", "1,1,0"):
            with pytest.raises(ValueError):
                volume.get_encoded_subvolume("npz", zero, np.ones(3, np.int64), scale)
        monkeypatch.setattr(w, "MAX_READ_VOXELS", 8)
        with pytest.raises(ValueError):
            volume.get_encoded_subvolume("npz", zero, np.array([2, 2, 4]), "1,1,1")
