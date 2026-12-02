"""Tests for scripts/recompute_tree_radii.py: the radius measure on surfaces with an exact answer, the fill along the
tree, and a round trip of the tree folder's file formats.

Every measure case also checks that skeleton radii of the old kind (skeletor's get_radius_ray, mean over 20 sphere
rays) fail the same tolerance.
"""

import sys
from pathlib import Path

import ncollpyde
import numpy as np
import pandas as pd
import pytest
import trimesh
from scipy.spatial import cKDTree
from skeletor.post.radiusextraction import get_radius_ray

from scripts import skeleton_to_csv, swc_to_netflow
from scripts.recompute_tree_radii import cut_radius, fill_along_tree, main, plane_radii

R = 10.0
TOLERANCE = 0.02  # relative, for every case with an exact answer


def tube(path: np.ndarray, rx, ry=None, caps: bool = True, roughness: float = 0.0, profile=None) -> trimesh.Trimesh:
    """Tube of 96 sections along path (M, 3) with ring semi-axes rx, ry ((M,) or scalars), flat caps, an optional
    smooth radial roughness (relative rms) and an optional polar profile (a function of the ring angle multiplying
    the radius)."""
    m, sections = len(path), 96
    rx = np.broadcast_to(np.asarray(rx, float), (m,))
    ry = rx if ry is None else np.broadcast_to(np.asarray(ry, float), (m,))
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    n1 = np.zeros_like(path)
    n1[0] = np.cross(t[0], [1.0, 0, 0] if abs(t[0, 0]) < 0.9 else [0, 1.0, 0])
    for i in range(m):  # parallel transport
        w = n1[max(i - 1, 0)] - np.dot(n1[max(i - 1, 0)], t[i]) * t[i]
        n1[i] = w / np.linalg.norm(w)
    n2 = np.cross(t, n1)
    phi = 2 * np.pi * np.arange(sections) / sections
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    scale = np.ones((m, sections)) * (1.0 if profile is None else profile(phi)[None])
    for k, shift, rate in ((2, 0.3, 0.05), (3, 1.1, 0.08), (5, 2.0, 0.03), (7, 4.0, 0.06)):
        scale += roughness / np.sqrt(2) * np.sin(k * phi[None] + shift + rate * arc[:, None])
    ring = path[:, None] + scale[..., None] * (
        rx[:, None, None] * np.cos(phi)[None, :, None] * n1[:, None]
        + ry[:, None, None] * np.sin(phi)[None, :, None] * n2[:, None]
    )
    a = np.arange(m - 1)[:, None] * sections + np.arange(sections)[None]
    b = np.arange(m - 1)[:, None] * sections + (np.arange(sections)[None] + 1) % sections
    faces = np.concatenate([np.stack([a, b, b + sections], -1), np.stack([a, b + sections, a + sections], -1)])
    vertices, faces = ring.reshape(-1, 3), faces.reshape(-1, 3)
    if caps:
        j = np.arange(sections)
        first, last = len(vertices), len(vertices) + 1
        cap0 = np.stack([np.full(sections, first), (j + 1) % sections, j], -1)
        cap1 = np.stack([np.full(sections, last), (m - 1) * sections + j, (m - 1) * sections + (j + 1) % sections], -1)
        vertices, faces = np.vstack([vertices, path[0], path[-1]]), np.vstack([faces, cap0, cap1])
    mesh = trimesh.Trimesh(vertices, faces)
    mesh.fix_normals()
    return mesh


def measure(mesh: trimesh.Trimesh, xyz: np.ndarray) -> np.ndarray:
    """The script's radius at the nodes (NaN where unmeasurable)."""
    volume = ncollpyde.Volume(mesh.vertices, mesh.faces, validate=False)
    return plane_radii(volume, np.asarray(xyz, float), 1000.0)[0]


def sphere_mean(mesh: trimesh.Trimesh, xyz: np.ndarray) -> np.ndarray:
    """The old skeleton radius: skeletor's get_radius_ray with the options the tree was made with."""
    np.random.seed(0)
    swc = pd.DataFrame({"node_id": range(len(xyz)), "parent_id": np.arange(len(xyz)) - 1,
                        "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2]})  # fmt: skip
    return np.asarray(get_radius_ray(swc, mesh=mesh, n_rays=20, fallback="knn"), float)


def check(mesh: trimesh.Trimesh, xyz: np.ndarray, truth) -> None:
    """The script's radius is within TOLERANCE of the truth at every node; the old radius is not."""
    xyz = np.asarray(xyz, float)
    ratio = measure(mesh, xyz) / truth
    assert np.all(np.abs(ratio - 1) < TOLERANCE), ratio
    assert np.abs(sphere_mean(mesh, xyz) / truth - 1).max() > TOLERANCE


Z = np.linspace(0.0, 400.0, 81)
AXIS = np.stack([0 * Z, 0 * Z, Z], 1)
NODES = AXIS[10:-10] + [0, 0, 1.3]  # between the rings of the mesh
UP = np.array([0.0, 0.0, 1.0])


def test_straight_cylinder() -> None:
    """Cylinder of radius 10: the radius is 10."""
    check(tube(AXIS, R), NODES, R)


def test_any_orientation_of_the_vessel() -> None:
    """The planes do not depend on the skeleton: a cylinder along an oblique axis reads the same."""
    axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14)
    check(tube(np.outer(Z, axis), R), np.outer(Z[10:-10] + 1.3, axis), R)


def test_skeleton_off_centre_by_30_percent_of_the_radius() -> None:
    """The equal-area radius does not depend on where inside the cross-section the node lies."""
    check(tube(AXIS, R), NODES + [0.3 * R, 0, 0], R)


def test_bent_tube() -> None:
    """Quarter torus with bend radius 6 R."""
    angle = np.linspace(0, np.pi / 2, 121)
    path = np.stack([60 * np.cos(angle), 60 * np.sin(angle), 0 * angle], 1)
    check(tube(path, R), path[10:-10], R)


def test_cone() -> None:
    """Radius tapering from 20 to 5: the radius of the perpendicular cross-section at each node."""
    radius = lambda z: 20 - 15 * z / 400
    check(tube(AXIS, radius(Z)), NODES, radius(NODES[:, 2]))


def test_elliptic_tube_gives_the_equal_area_radius_and_the_hydraulic_factor() -> None:
    """Semi-axes 10 and 20: the circle of the same area has radius sqrt(10 * 20); the circle of the same Poiseuille
    conductance is smaller by (2 * 2 / (1 + 4))^(1/4)."""
    mesh = tube(AXIS, R, 2 * R)
    check(mesh, NODES, np.sqrt(2) * R)
    volume = ncollpyde.Volume(mesh.vertices, mesh.faces, validate=False)
    assert np.allclose(plane_radii(volume, NODES[:3], 1000.0)[1], 0.8**0.25, rtol=0.01)


def test_non_convex_cut_reads_low_where_the_rays_cannot_see_all_of_it() -> None:
    """A Cassini oval with a deep waist (the documented limit): from the centre the cut is star-shaped and the radius
    exact; from 0.7 of the way out along one lobe the rays (the stored value) cannot see behind the waist and read
    5 to 15 % low; the exact cut in the chosen plane (the audit column) is exact."""
    shape = 1.02  # a / c of the oval: the waist is about a fifth of the width

    def cassini(phi: np.ndarray) -> np.ndarray:
        """Polar radius of the oval (lobes along the first ring axis), relative to R."""
        c2 = np.cos(2 * phi)
        return np.sqrt(c2 + np.sqrt(c2**2 + shape**4 - 1))

    mesh = tube(AXIS, R, profile=cassini)
    phi = 2 * np.pi * np.arange(96) / 96
    ring = R * cassini(phi)[:, None] * np.column_stack([np.cos(phi), np.sin(phi)])
    truth = np.sqrt(
        0.5 * np.abs(np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])) / np.pi
    )
    lobe = mesh.vertices[mesh.vertices[:, 2] == 0][0] * [0.7, 0.7, 0]  # 0.7 of the way out along the lobe axis
    ratio = measure(mesh, np.array([[0, 0, 201.3], [*lobe[:2], 201.3]])) / truth
    assert abs(ratio[0] - 1) < TOLERANCE
    assert 0.85 < ratio[1] < 0.95
    triangles = mesh.vertices[mesh.faces]
    point = np.array([*lobe[:2], 201.3])
    _, _, normal, _, _ = plane_radii(ncollpyde.Volume(mesh.vertices, mesh.faces, validate=False), point[None], 1000.0)
    assert abs(cut_radius(triangles, cKDTree(triangles.mean(axis=1)), point, normal[0], 40.0) / truth - 1) < 0.01


def test_neighbour_merged_at_a_neck_is_left_out_by_the_rays_but_not_by_the_cut() -> None:
    """Two parallel tubes of radius 10, 30 apart, joined along their length by a neck 0.5 wide; node on the axis of
    the first. The stored (ray) radius is that tube's own; the audit cut holds both tubes and reads about sqrt(2) R."""
    half = np.arcsin(0.25 / R)  # half the neck width seen from a tube axis
    left = np.linspace(half, 2 * np.pi - half, 128)  # first tube, around from the top of the neck to its bottom
    right = np.linspace(np.pi + half, 3 * np.pi - half, 128)  # second tube, around from the bottom of the neck
    outline = np.vstack([R * np.column_stack([np.cos(left), np.sin(left)]),
                         [30, 0] + R * np.column_stack([np.cos(right), np.sin(right)])])  # fmt: skip
    k, z = len(outline), np.linspace(0.0, 400.0, 41)
    vertices = np.concatenate([np.column_stack([outline, np.full(k, level)]) for level in z])
    a = np.arange(len(z) - 1)[:, None] * k + np.arange(k)[None]
    b = np.arange(len(z) - 1)[:, None] * k + (np.arange(k)[None] + 1) % k
    faces = np.concatenate([np.stack([a, b, b + k], -1), np.stack([a, b + k, a + k], -1)]).reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices, faces)
    mesh.fix_normals()
    point = np.array([0.0, 0.0, 201.3])
    volume = ncollpyde.Volume(mesh.vertices, mesh.faces, validate=False)
    radius, _, normal, _, _ = plane_radii(volume, point[None], 1000.0)
    assert abs(radius[0] / R - 1) < TOLERANCE
    triangles = mesh.vertices[mesh.faces]
    audit = cut_radius(triangles, cKDTree(triangles.mean(axis=1)), point, normal[0], 40.0)
    assert audit > 1.35 * R


def test_rough_tube_against_its_exact_cross_section() -> None:
    """10 % rms radial roughness; the truth is the area of the exact plane section at each node."""
    mesh = tube(AXIS, R, roughness=0.10)
    truth = []
    for point in NODES:
        segments = trimesh.intersections.mesh_plane(mesh, UP, point)  # star-shaped about the axis: fan of triangles
        area = 0.5 * np.abs(np.cross(segments[:, 0] - point, segments[:, 1] - point)[:, 2]).sum()
        truth.append(np.sqrt(area / np.pi))
    check(mesh, NODES, np.array(truth))


def test_closed_end() -> None:
    """Nodes from half a radius to two radii before a flat end are exact. Closer than a fifth of a radius a plane
    through the node shaves a sliver off the end and reads too small, which is why tree ends are not measured."""
    mesh = tube(AXIS, R)
    check(mesh, AXIS[-1] - np.outer(np.linspace(R / 2, 2 * R, 16), UP), R)
    assert measure(mesh, AXIS[-1:] - 0.05 * R * UP)[0] < (1 - TOLERANCE) * R


def test_nodes_outside_the_surface_are_not_measured() -> None:
    """A tube without caps: nodes inside, also next to the open end, are measured; nodes beyond the open end get
    NaN (not a guess) and are reported as outside (fewer than half of the rays hit an inside face)."""
    mesh = tube(AXIS, R, caps=False)
    z = np.array([390.0, 399.0, 401.0, 410.0, -1.0])
    volume = ncollpyde.Volume(mesh.vertices, mesh.faces, validate=False)
    radius, _, _, skipped, inside_share = plane_radii(volume, np.stack([0 * z, 0 * z, z], 1), 1000.0)
    assert np.all(np.abs(radius[:2] / R - 1) < TOLERANCE)
    assert skipped[1] > 0  # near the open end some planes leave the surface and are left out
    assert np.isnan(radius[2:]).all() and np.all(inside_share[2:] < 0.5) and np.all(inside_share[:2] > 0.5)


def test_y_branch() -> None:
    """Parent radius 10, daughters 8 at +/-35 degrees (union of capsules by marching cubes). From one and a half
    parent radii from the branch point on the radius is exact; closer, every cross-section takes in some of the other
    branch, so the radius is too large, but at most 1.5 times."""
    measure_module = pytest.importorskip("skimage.measure")
    angle, length, voxel = np.radians(35.0), 70.0, 0.5
    ends = [((-length, 0, 0), R), ((length * np.cos(angle), length * np.sin(angle), 0), 8.0),
            ((length * np.cos(angle), -length * np.sin(angle), 0), 8.0)]  # fmt: skip
    low = np.array([-length - 2 * R, -length * np.sin(angle) - 2 * R, -2 * R])
    axes = [np.arange(low[k], -low[k] if k else length + 2 * R, voxel) for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    distance = np.full(grid.shape[:3], np.inf, np.float32)
    for end, radius in ends:
        d = np.asarray(end, float)
        s = np.clip(grid @ d / (d @ d), 0, 1)
        distance = np.minimum(distance, np.linalg.norm(grid - s[..., None] * d, axis=-1) - radius)
    vertices, faces, _, _ = measure_module.marching_cubes(distance, 0.0, spacing=(voxel,) * 3)
    mesh = trimesh.Trimesh(vertices + low, faces)
    mesh.fix_normals()
    s = np.linspace(-60.0, 60.0, 49) + 0.1
    direction = np.where(s[:, None] < 0, [[1.0, 0, 0]], [[np.cos(angle), np.sin(angle), 0]])
    xyz = np.abs(s)[:, None] * direction * np.where(s[:, None] < 0, -1, 1)
    truth = np.where(s < 0, R, 8.0)
    ratio = measure(mesh, xyz) / truth
    far = np.abs(s) >= 1.5 * R
    assert np.all(np.abs(ratio[far] - 1) < TOLERANCE), ratio[far]
    assert np.all((ratio[~far] > 1 - TOLERANCE) & (ratio[~far] < 1.5)), ratio[~far]
    assert np.abs(sphere_mean(mesh, xyz[far]) / truth[far] - 1).max() > TOLERANCE


def test_fill_along_tree_is_linear_along_a_segment_and_constant_towards_an_end() -> None:
    """Chain 0-1-2-3-4 (unit steps) with 0 and 2 known, plus a side node 5 on node 3."""
    xyz = np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0], [4, 1, 0]], float)
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [3, 5]])
    known = np.array([True, False, True, False, False, False])
    value = np.array([10.0, np.nan, 40.0, np.nan, np.nan, np.nan])
    filled = fill_along_tree(xyz, edges, value, known)
    assert filled[1] == pytest.approx(20.0)  # one third of the way from 10 to 40
    assert np.allclose(filled[3:], 40.0)
    with pytest.raises(ValueError):
        fill_along_tree(xyz, edges, value, np.zeros(6, bool))


RAW_SWC = """# raw skeleton: a tree with a zero-length edge (nodes 3 and 4) and a separate two-node body
1 0 0 0 0 5.0 -1
2 0 40 0 0 4.5 1
3 0 80 0 0 30.0 2
4 0 80 0 0 4.0 3
5 0 120 10 0 4.2 4
6 0 160 20 0 3.9 5
7 0 120 -10 0 3.5 4
8 0 160 -20 0 3.6 7
9 0 200 -30 0 3.3 8
10 0 500 500 500 2.0 -1
11 0 510 500 500 2.0 10
"""


@pytest.fixture
def tree_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A tree folder made by swc_to_netflow.py and skeleton_to_csv.py from RAW_SWC, and a box surface around it."""
    (tmp_path / "raw.swc").write_text(RAW_SWC)
    tree = tmp_path / "tree"
    monkeypatch.setattr(sys, "argv", ["swc_to_netflow", str(tmp_path / "raw.swc"), "--output-dir", str(tree)])
    swc_to_netflow.main()
    monkeypatch.setattr(sys, "argv", ["skeleton_to_csv", str(tree / "tree.swc"), "--network", str(tree / "Network.dat"),
                                      "--output-prefix", str(tree / "tree")])  # fmt: skip
    skeleton_to_csv.main()
    surface = tmp_path / "box.stl"
    trimesh.creation.box(extents=(300, 120, 60), transform=trimesh.transformations.translation_matrix((100, 0, 0))
                         ).export(surface)  # fmt: skip
    return tree, surface


def fields(path: Path) -> list[list[str]]:
    """Lines split into fields (on commas for .csv, on whitespace otherwise)."""
    text = path.read_text(encoding="utf-8")
    return [line.split(",") if path.suffix == ".csv" else line.split() for line in text.splitlines()]


@pytest.mark.parametrize("boundary", ["keep", "recompute"])
def test_round_trip_changes_only_radii_diameters_and_boundary_flows(tree_folder, tmp_path: Path, boundary) -> None:
    """Every field of every file is byte-identical except radii and diameters (and, for "recompute", boundary
    flows and the flow tolerance); diameters are the sums of the new end radii; the old folder is untouched."""
    tree, surface = tree_folder
    before = {p.name: p.read_bytes() for p in tree.iterdir()}
    out = tmp_path / "new"
    report = main(
        [str(tree), str(surface), "--output-dir", str(out), *(["--keep-boundary-flows"] if boundary == "keep" else [])]
    )
    assert {p.name: p.read_bytes() for p in tree.iterdir()} == before
    assert sorted(p.name for p in out.iterdir()) == sorted([*before, "radii_report.json"])
    assert (out / "ContourParams.dat").read_bytes() == before["ContourParams.dat"]
    if boundary == "keep":
        assert (out / "RheolParams.dat").read_bytes() == before["RheolParams.dat"]
    changed = {  # file: columns allowed to differ, by line kind
        "tree.swc": {5},
        "tree.nodes.csv": {4} | ({9} if boundary == "recompute" else set()),
        "tree.segments.csv": {3},
    }
    for name, columns in changed.items():
        old, new = fields(tree / name), fields(out / name)
        assert len(old) == len(new)
        for a, b in zip(old, new):
            if a and not a[0].startswith("#") and a[0] != "node_id" and a[0] != "segment_id":
                assert [x for i, x in enumerate(a) if i not in columns] == [
                    x for i, x in enumerate(b) if i not in columns
                ]
            else:
                assert a == b
    old, new = fields(tree / "Network.dat"), fields(out / "Network.dat")
    nseg = int(old[6][0])
    for i, (a, b) in enumerate(zip(old, new, strict=True)):
        if 8 <= i < 8 + nseg:
            assert a[:4] + a[5:] == b[:4] + b[5:]
        elif i >= 8 + nseg + 2 + int(old[8 + nseg][0]) + 2 and boundary == "recompute":
            assert a[:2] + a[3:] == b[:2] + b[3:]
        else:
            assert a == b
    radius = {row[0]: float(row[5]) for row in fields(out / "tree.swc") if row and not row[0].startswith("#")}
    for row in new[8 : 8 + nseg]:
        assert float(row[4]) == pytest.approx(radius[row[2]] + radius[row[3]], abs=2e-6)
    assert (
        report["counts"]["nodes"] == 8 and report["counts"]["measured"] == 5 and report["counts"]["filled_leaves"] == 3
    )
    assert report["nodes"]["new_raw_radius_um"] != report["nodes"]["old_raw_radius_um"]


def test_refuses_to_write_into_the_tree_folder_or_a_full_folder_or_with_other_options(tree_folder, tmp_path) -> None:
    """The old folder is never written, an existing output is never mixed, and options must match the old run."""
    tree, surface = tree_folder
    for extra in (["--output-dir", str(tree)], ["--output-dir", str(tree / "sub")], ["--median-window", "3"]):
        with pytest.raises(SystemExit):
            main([str(tree), str(surface), *extra])
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("x")
    with pytest.raises(SystemExit):
        main([str(tree), str(surface), "--output-dir", str(tmp_path / "full")])
    assert not (tree / "sub").exists()
