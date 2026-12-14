"""Tests for scripts/recompute_tree_radii.py: the radius measure on surfaces with an exact answer, the fill along the
tree, and a round trip of the tree folder's file formats.

Every measure case also checks that skeleton radii of the old kind (skeletor's get_radius_ray, mean over 20 sphere
rays) fail the same tolerance.
"""

import sys
import warnings
from pathlib import Path

import ncollpyde
import netflow
import numpy as np
import pandas as pd
import pytest
import trimesh
from scipy.spatial import cKDTree
from skeletor.post.radiusextraction import get_radius_ray

import scripts.recompute_tree_radii as recompute
from scripts import skeleton_to_csv, swc_to_netflow
from scripts.recompute_tree_radii import (
    cut_radius,
    fill_along_tree,
    filled_counts,
    main,
    plane_radii,
    recentred_radii,
    segment_flag_counts,
    segment_radii,
    step_inside,
    stepped_node_connected,
    tip_values,
)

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
    normal = plane_radii(ncollpyde.Volume(mesh.vertices, mesh.faces, validate=False), point[None], 1000.0)[2]
    assert abs(cut_radius(triangles, cKDTree(triangles.mean(axis=1)), point, normal[0], 40.0) / truth - 1) < 0.01


def neck_mesh() -> trimesh.Trimesh:
    """Two parallel tubes of radius R along z, 30 apart (axes at x = 0 and x = 30), joined by a neck 0.5 wide."""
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
    return mesh


def test_neighbour_merged_at_a_neck_is_left_out_by_the_rays_but_not_by_the_cut() -> None:
    """Two parallel tubes of radius 10, 30 apart, joined along their length by a neck 0.5 wide; node on the axis of
    the first. The stored (ray) radius is that tube's own; the audit cut holds both tubes and reads about sqrt(2) R."""
    mesh = neck_mesh()
    point = np.array([0.0, 0.0, 201.3])
    volume = ncollpyde.Volume(mesh.vertices, mesh.faces, validate=False)
    found = plane_radii(volume, point[None], 1000.0)
    radius, normal = found[0], found[2]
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
    found = plane_radii(volume, np.stack([0 * z, 0 * z, z], 1), 1000.0)
    radius, skipped, inside_share = found[0], found[3], found[4]
    assert np.all(np.abs(radius[:2] / R - 1) < TOLERANCE)
    assert skipped[1] > 0  # near the open end some planes leave the surface and are left out
    assert np.isnan(radius[2:]).all() and np.all(inside_share[2:] < 0.5) and np.all(inside_share[:2] > 0.5)


def y_mesh() -> tuple[trimesh.Trimesh, float]:
    """Parent of radius R along -x, daughters of radius 8 at +/-35 degrees, branch point at the origin (union of
    capsules by marching cubes); returns the mesh and the daughter angle in radians."""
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
    return mesh, angle


def test_y_branch() -> None:
    """Parent radius 10, daughters 8 at +/-35 degrees (union of capsules by marching cubes). From one and a half
    parent radii from the branch point on the radius is exact; closer, every cross-section takes in some of the other
    branch, so the radius is too large, but at most 1.5 times."""
    mesh, angle = y_mesh()
    s = np.linspace(-60.0, 60.0, 49) + 0.1
    direction = np.where(s[:, None] < 0, [[1.0, 0, 0]], [[np.cos(angle), np.sin(angle), 0]])
    xyz = np.abs(s)[:, None] * direction * np.where(s[:, None] < 0, -1, 1)
    truth = np.where(s < 0, R, 8.0)
    ratio = measure(mesh, xyz) / truth
    far = np.abs(s) >= 1.5 * R
    assert np.all(np.abs(ratio[far] - 1) < TOLERANCE), ratio[far]
    assert np.all((ratio[~far] > 1 - TOLERANCE) & (ratio[~far] < 1.5)), ratio[~far]
    assert np.abs(sphere_mean(mesh, xyz[far]) / truth[far] - 1).max() > TOLERANCE


def bent_tube(bend: float) -> trimesh.Trimesh:
    """Half torus of tube radius R and bend radius `bend` in the xy plane around the origin."""
    angle = np.linspace(0, np.pi, 241)
    return tube(np.stack([bend * np.cos(angle), bend * np.sin(angle), 0 * angle], 1), R)


def volume_of(mesh: trimesh.Trimesh) -> ncollpyde.Volume:
    """The mesh as an ncollpyde volume."""
    return ncollpyde.Volume(mesh.vertices, mesh.faces, validate=False)


def test_recentring_reads_points_near_the_wall_of_a_bend() -> None:
    """Points 0.7 to 0.95 R off the axis of bends (bend radius 1.5 and 3 R), towards the outer wall, out of the bend's
    plane and diagonally: a plane through them shaves a sliver off the curved wall (0.9 R out reads under 0.8 R).
    Recentred across the vessel they read R within 2 % and settle within the moves allowed (status 0)."""
    offsets = np.array([[0, 0.7, 0], [0, 0.9, 0], [0, 0.95, 0], [0, 0, 0.9], [0, 0.54, 0.54]]) * R
    for bend in (1.5 * R, 3 * R):
        volume = volume_of(bent_tube(bend))
        points = np.array([0.0, bend, 0.0]) + offsets
        assert plane_radii(volume, points[1:2], 1000.0)[0][0] < 0.8 * R
        radius, *_, shift, status = recentred_radii(volume, points, np.tile([1.0, 0, 0], (5, 1)), 1000.0)
        assert np.all(np.abs(radius / R - 1) < TOLERANCE), (bend, radius)
        assert np.all(status == 0), status
        assert np.all(np.sum(shift * offsets, axis=1) < 0)  # moved back towards the axis
        assert np.allclose(shift[:, 0], 0)  # never along the vessel


def test_recentring_moves_only_across_the_vessel_next_to_a_junction() -> None:
    """Points 10, 15 and 20 um out along a daughter of the Y (radius 8), 0.85 radii off its axis: moved only across
    the daughter they read it within 8 %; moved freely, the 10 um point drifted into the junction and read 1.45x."""
    mesh, angle = y_mesh()
    along = np.array([np.cos(angle), np.sin(angle), 0.0])
    across = np.array([-np.sin(angle), np.cos(angle), 0.0])
    points = np.array([s * along + o * 8.0 * across for s in (10.0, 15.0, 20.0) for o in (-0.85, 0.85)])
    radius, *_, shift, status = recentred_radii(volume_of(mesh), points, np.tile(along, (6, 1)), 1000.0)
    assert np.all(np.abs(radius / 8.0 - 1) < 0.08), radius
    assert np.allclose(shift @ along, 0) and np.all(status == 0), (shift, status)


def test_recentring_brings_an_off_axis_point_to_the_axis_and_leaves_unaligned_points() -> None:
    """In a straight tube a point 0.3 R off the axis is moved onto it (within 0.05 R); a point on the axis does not
    move; a point without a direction (a branch point or a leaf) is not moved at all."""
    volume = volume_of(tube(AXIS, R))
    points = np.array([[3.0, 0.0, 201.3], [0.0, 0.0, 201.3], [3.0, 0.0, 201.3]])
    along = np.array([[0, 0, 1.0], [0, 0, 1.0], [0, 0, 0.0]])
    radius, *_, shift, status = recentred_radii(volume, points, along, 1000.0)
    assert abs(shift[0, 0] + 3.0) < 0.05 * R and np.allclose(shift[1:], 0), shift
    assert np.all(np.abs(radius / R - 1) < TOLERANCE) and np.all(status == 0), (radius, status)


def c_shaped_mesh() -> trimesh.Trimesh:
    """A C-shaped tube along z: an annular sector of radii 6 to 10, open over 60 degrees around +x."""
    t = np.radians(np.linspace(30, 330, 121))
    outline = np.vstack(
        [10 * np.column_stack([np.cos(t), np.sin(t)]), 6 * np.column_stack([np.cos(t), np.sin(t)])[::-1]]
    )
    k, z = len(outline), np.linspace(0.0, 400.0, 41)
    vertices = np.concatenate([np.column_stack([outline, np.full(k, level)]) for level in z])
    a = np.arange(len(z) - 1)[:, None] * k + np.arange(k)[None]
    b = np.arange(len(z) - 1)[:, None] * k + (np.arange(k)[None] + 1) % k
    faces = np.concatenate([np.stack([a, b, b + k], -1), np.stack([a, b + k, a + k], -1)]).reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices, faces)
    mesh.fix_normals()
    return mesh


def test_an_overshooting_move_is_damped_instead_of_losing_the_point() -> None:
    """In a C-shaped cut, from just inside its outer wall, the mean centroid lies in the empty middle of the C, so the
    full move leaves the surface. A shorter move is tried and the point is read inside the C's arm."""
    volume = volume_of(c_shaped_mesh())
    point = np.array([[-9.7, 0.0, 201.3]])
    full = point + plane_radii(volume, point, 1000.0)[5]
    assert np.isnan(plane_radii(volume, full, 1000.0)[0][0])  # the full move would leave the surface
    radius, *_, shift, status = recentred_radii(volume, point, np.array([[0, 0, 1.0]]), 1000.0)
    assert np.isfinite(radius[0]) and status[0] in (0, 1), (radius, status)
    assert 6.0 < np.linalg.norm((point + shift)[0, :2]) < 10.0  # still in the arm of the C


def test_a_point_that_converges_slowly_settles_within_the_moves_allowed() -> None:
    """In a C-shaped cut, a point just inside the inner arc moves in shrinking steps; it needs more than four moves to
    settle, and settles (status 0) within the MOVES allowed."""
    volume = volume_of(c_shaped_mesh())
    radius, *_, status = recentred_radii(volume, np.array([[-6.05, 0.0, 201.3]]), np.array([[0, 0, 1.0]]), 1000.0)
    assert np.isfinite(radius[0]) and status[0] == 0, (radius, status)


def wandering(module, readings: tuple[float, float]):
    """A stand-in for plane_radii: the real reading's other outputs, the radius readings[0] at the first call and
    readings[1] after, and a centroid 5 um off along x that never settles."""
    real = module.plane_radii
    calls = []

    def stand_in(volume, xyz, max_length):
        """See wandering."""
        found = real(volume, xyz, max_length)
        calls.append(1)
        radius = np.full(len(xyz), readings[0] if len(calls) == 1 else readings[1])
        return (radius, *found[1:5], np.tile([5.0, 0.0, 0.0], (len(xyz), 1)))

    return stand_in


def test_a_point_that_moves_further_than_its_vessel_is_wide_gets_no_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    """A point that keeps moving (8 moves of 5 um) while it reads 3 um has left its vessel: 40 um is more than
    MAX_SHIFT times its final reading, so it gets no reading (status 3)."""
    import scripts.recompute_tree_radii as module

    monkeypatch.setattr(module, "plane_radii", wandering(module, (3.0, 3.0)))
    volume = volume_of(tube(AXIS, 60.0))
    radius, *_, shift, status = module.recentred_radii(
        volume, np.array([[0.0, 0, 201.3]]), np.array([[0, 0, 1.0]]), 1000.0
    )
    assert np.isnan(radius[0]) and status[0] == 3 and np.allclose(shift, 0)


def test_the_move_limit_is_one_and_a_half_final_readings(monkeypatch: pytest.MonkeyPatch) -> None:
    """40 um of moves at a reading of 20 um is more than 1.5 readings (30 um), though less than 3: no reading."""
    import scripts.recompute_tree_radii as module

    monkeypatch.setattr(module, "plane_radii", wandering(module, (20.0, 20.0)))
    volume = volume_of(tube(AXIS, 60.0))
    radius, *_, status = module.recentred_radii(volume, np.array([[0.0, 0, 201.3]]), np.array([[0, 0, 1.0]]), 1000.0)
    assert np.isnan(radius[0]) and status[0] == 3


def test_the_move_limit_is_against_the_final_reading_not_the_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same 40 um of moves from a first reading of 3 um (a sliver) to a final reading of 30 um: within MAX_SHIFT
    times the final reading, so the reading is kept."""
    import scripts.recompute_tree_radii as module

    monkeypatch.setattr(module, "plane_radii", wandering(module, (3.0, 30.0)))
    volume = volume_of(tube(AXIS, 60.0))
    radius, *_, shift, status = module.recentred_radii(
        volume, np.array([[0.0, 0, 201.3]]), np.array([[0, 0, 1.0]]), 1000.0
    )
    assert radius[0] == 30.0 and status[0] == 1 and shift[0, 0] == pytest.approx(5.0 * module.MOVES)


def test_a_point_is_lost_only_when_every_damped_move_leaves_the_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    """A point reads, makes one move, and then every damped length of its next move ends outside the surface: it gets
    no reading and status 2 (it keeps neither its first nor its last reading), and its shift is reset to 0."""
    import scripts.recompute_tree_radii as module

    real = module.plane_radii
    calls = []

    def first_reading_then_outside(volume, xyz, max_length):
        """The real readings at the start and after the first move (with a centroid that asks for a second move);
        outside the surface (no reading) at every later position."""
        found = real(volume, xyz, max_length)
        calls.append(len(xyz))
        if len(calls) == 2:
            found = (*found[:5], np.tile([3.0, 0.0, 0.0], (len(xyz), 1)))
        if len(calls) > 2:
            found = (np.full(len(xyz), np.nan), *found[1:])
        return found

    monkeypatch.setattr(module, "plane_radii", first_reading_then_outside)
    volume = volume_of(tube(AXIS, R))
    radius, *_, shift, status = module.recentred_radii(
        volume, np.array([[6.0, 0, 201.3]]), np.array([[0, 0, 1.0]]), 1000.0
    )
    assert np.isnan(radius[0]) and status[0] == 2 and np.allclose(shift, 0)
    assert len(calls) == 2 + len(module.DAMPING)  # the first move, then every damped length of the second


def trapezoid(radii: np.ndarray) -> tuple[float, float]:
    """The trapezoid mean and the hydraulic (r^-4) mean of radii at the two ends and the points between."""
    weight = np.r_[0.5, np.ones(len(radii) - 2), 0.5]
    return float(np.sum(weight * radii) / weight.sum()), float((np.sum(weight * radii**-4.0) / weight.sum()) ** -0.25)


def test_segment_keeps_a_throat_point_that_the_full_move_loses() -> None:
    """A wide vessel (radius 30) off to one side narrows over 30 um into a thin one (radius 8); a segment runs
    off-axis through the narrowing. The long cuts into the wide part pull the full move of the throat point out of the
    thin vessel; the damped move keeps it, so the segment's hydraulic radius reads that of the true radii at its 7
    points within 2 % (without damping the throat point was lost and it read 9.47 for 9.07). The stored mean is held to
    8 %: in the offset transition the section perpendicular to the vessel is wider than the nominal radius there
    (18.1 for 13.7), which the mean feels and the r^-4 mean does not."""
    z = np.linspace(0.0, 400.0, 801)
    s = np.clip((z - 190.0) / 30.0, 0, 1)
    smooth = s * s * (3 - 2 * s)
    mesh = tube(np.stack([15 * (1 - smooth), 0 * z, z], 1), 30 - 22 * smooth)

    def radius_at(zz: np.ndarray) -> np.ndarray:
        """The vessel's radius at height zz."""
        ss = np.clip((zz - 190.0) / 30.0, 0, 1)
        return 30 - 22 * ss * ss * (3 - 2 * ss)

    xyz = np.array([[-4.0, 0, 190.0], [-4.0, 0, 250.0]])
    found = segment_radii(volume_of(mesh), xyz, np.array([[0, 1]]), radius_at(xyz[:, 2]), 5, 1.0, 1000.0)
    mean, hydraulic = trapezoid(radius_at(np.linspace(190.0, 250.0, 7)))
    assert np.all(np.isfinite(found["inside_radius"][0])) and np.all(found["inside_status"][0] != 2), found
    assert abs(found["radius"][0] / mean - 1) < 0.08, (found["radius"], mean)  # see the docstring
    assert abs(found["hydraulic"][0] / hydraulic - 1) < TOLERANCE, (found["hydraulic"], hydraulic)


def test_a_move_through_a_wall_is_refused_even_if_it_lands_inside(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two separate tubes of radius 10, 5 um apart (axes at x = 0 and 25). A first centroid that points from the first
    tube into the middle of the second would land inside the surface, but through two walls: that move and the ones
    ending in the gap are refused, a shorter one is taken, and the point stays in its own tube."""
    import scripts.recompute_tree_radii as module

    real = module.plane_radii
    calls = []

    def pointing_into_the_neighbour(volume, xyz, max_length):
        """The real readings; at the start the centroid is replaced by one pointing into the other tube."""
        found = real(volume, xyz, max_length)
        calls.append(1)
        if len(calls) == 1:
            found = (*found[:5], np.array([[20.0, 0.0, 0.0]]))
        return found

    monkeypatch.setattr(module, "plane_radii", pointing_into_the_neighbour)
    z = np.linspace(-200.0, 200.0, 81)
    both = trimesh.util.concatenate(
        [tube(np.stack([0 * z, 0 * z, z], 1), R), tube(np.stack([25 + 0 * z, 0 * z, z], 1), R)]
    )
    point = np.array([[5.0, 0.0, 1.3]])
    radius, *_, shift, status = module.recentred_radii(volume_of(both), point, np.array([[0, 0, 1.0]]), 1000.0)
    assert (point + shift)[0, 0] < R and abs(radius[0] / R - 1) < TOLERANCE and status[0] != 2, (shift, radius)


def test_segment_connects_its_points_where_they_started_not_where_they_moved() -> None:
    """A wide vessel (radius 30) off to one side narrows steeply (over 15 um) into a thin one (radius 8). Moved to the
    middle of their sections, the last point in the wide part and the first in the thin part have the narrowing's wall
    between them; where they started (on the straight line) they are connected. The segment keeps both and reads the
    hydraulic radius within 5 % (the throat point wanders more than MAX_SHIFT radii in this steep transition and is
    dropped); judged by the moved positions the wide points were lost too and it read 8.28 for 9.07."""
    z = np.linspace(0.0, 400.0, 801)

    def radius_at(zz: np.ndarray) -> np.ndarray:
        """The vessel's radius at height zz."""
        s = np.clip((zz - 190.0) / 15.0, 0, 1)
        return 30 - 22 * s * s * (3 - 2 * s)

    s = np.clip((z - 190.0) / 15.0, 0, 1)
    mesh = tube(np.stack([15 * (1 - s * s * (3 - 2 * s)), 0 * z, z], 1), radius_at(z))
    xyz = np.array([[-6.4, 0, 180.0], [-6.4, 0, 240.0]])
    found = segment_radii(volume_of(mesh), xyz, np.array([[0, 1]]), radius_at(xyz[:, 2]), 5, 1.0, 1000.0)
    hydraulic = trapezoid(radius_at(np.linspace(180.0, 240.0, 7)))[1]
    assert not found["disconnected"][0].any() and abs(found["hydraulic"][0] / hydraulic - 1) < 0.05, found


def test_a_point_just_outside_the_surface_is_stepped_inside_within_reach() -> None:
    """A point 2 um outside a tube of radius 10: with a reach of 5 um it is stepped across the vessel to the middle of
    the section behind the nearest wall and reads 10; with a reach of 1 um it stays unread (status -1)."""
    volume = volume_of(tube(AXIS, R))
    point, along = np.array([[12.0, 0.0, 201.3]]), np.array([[0, 0, 1.0]])
    radius, _, _, _, _, entry, _, status = recentred_radii(volume, point, along, 1000.0, np.array([5.0]))
    assert abs(radius[0] / R - 1) < TOLERANCE and status[0] == 0 and abs((point + entry)[0, 0]) < 1.0
    radius, *_, status = recentred_radii(volume, point, along, 1000.0, np.array([1.0]))
    assert np.isnan(radius[0]) and status[0] == -1


def test_segment_reads_a_narrowing_that_its_straight_line_misses() -> None:
    """A narrowing to 0.4 R whose centre is shifted sideways by its own radius: the straight line between the nodes
    passes outside the throat. The point there is stepped inside, and the segment's mean and hydraulic radius read
    those of the true radii at its 7 points within 2 % (without the step the hydraulic radius read 9.53 for 6.04)."""
    z = np.linspace(0.0, 400.0, 801)
    profile = lambda zz: R * (1 - 0.6 * np.exp(-(((zz - 200.0) / 15.0) ** 2)))
    side = lambda zz: profile(200.0) * np.exp(-(((zz - 200.0) / 15.0) ** 2))
    mesh = tube(np.stack([side(z), 0 * z, z], 1), profile(z))
    xyz = np.array([[0, 0, 140.0], [0, 0, 260.0]])
    found = segment_radii(volume_of(mesh), xyz, np.array([[0, 1]]), profile(xyz[:, 2]), 5, 1.0, 1000.0)
    mean, hydraulic = trapezoid(profile(np.linspace(140.0, 260.0, 7)))
    assert found["inside_stepped"][0, 2] and np.isfinite(found["inside_radius"][0, 2]), found
    assert abs(found["radius"][0] / mean - 1) < TOLERANCE, (found["radius"], mean)
    assert abs(found["hydraulic"][0] / hydraulic - 1) < TOLERANCE, (found["hydraulic"], hydraulic)


def test_recentring_keeps_a_node_in_its_own_tube_next_to_a_merged_neighbour() -> None:
    """The neck merge: nodes on the axis of the first tube and 0.7 R off it towards the neck read that tube's radius
    after recentring; the neighbour does not pull them through the neck."""
    volume = volume_of(neck_mesh())
    points = np.array([[0.0, 0.0, 201.3], [7.0, 0.0, 201.3]])
    radius, *_, shift, _ = recentred_radii(volume, points, np.tile([0, 0, 1.0], (2, 1)), 1000.0)
    assert np.all(np.abs(radius / R - 1) < TOLERANCE), radius
    assert np.all(shift[:, 0] < 10.0 - 7.0)  # still in the first tube


def test_segment_on_a_chord_that_cuts_across_a_curved_tube() -> None:
    """Nodes on the axis of a bend (bend radius 6 R) 60 degrees apart: the straight chord between them runs 0.8 R off
    the axis in the middle. Started on the chord and recentred, the segment reads R within 3 %."""
    bend, a = 6 * R, np.radians([60.0, 120.0])
    xyz = bend * np.column_stack([np.cos(a), np.sin(a), 0 * a])
    found = segment_radii(volume_of(bent_tube(bend)), xyz, np.array([[0, 1]]), np.array([R, R]), 5, 6.0, 1000.0)
    assert found["segment_rule"][0] and abs(found["radius"][0] / R - 1) < 0.03, found


def test_segment_drops_a_point_that_landed_in_a_neighbouring_vessel() -> None:
    """A bend (radius 10, bend radius 30) around a straight vessel of radius 8 through its centre; nodes on the bend 150
    degrees apart. The middle of the chord lies in the straight vessel and reads 8 there; a wall separates it from the
    segment, so it is dropped (counted as disconnected). The chord points outside both vessels are stepped into the
    bend, and the segment reads the bend (10), not the neighbour."""
    z = np.linspace(-200.0, 200.0, 81)
    both = trimesh.util.concatenate([bent_tube(3 * R), tube(np.stack([0 * z, 0 * z, z], 1), 8.0)])
    a = np.radians([15.0, 165.0])
    xyz = 3 * R * np.column_stack([np.cos(a), np.sin(a), 0 * a])
    found = segment_radii(volume_of(both), xyz, np.array([[0, 1]]), np.array([R, 1.2 * R]), 5, 6.0, 1000.0)
    assert found["disconnected"][0].sum() == 1 and found["disconnected"][0, 2] and found["segment_rule"][0], found
    assert np.isnan(found["inside_radius"][0, 2])  # the reading from the neighbour is not used
    assert abs(found["radius"][0] / R - 1) < 0.03 and np.all(found["inside_radius"][0][[0, 1, 3, 4]] > 9.5)


def test_segment_counts_its_points_from_the_other_end_when_one_end_lies_outside() -> None:
    """A segment whose start node lies 5 um beyond the closed end of a tube (as a leaf can) and whose end node is
    inside: the line from the start node to the first point crosses the end wall, but the points are connected to the
    end node, so they count and the segment reads the tube."""
    xyz = np.array([[0.0, 0.0, 405.0], [0.0, 0.0, 300.0]])
    found = segment_radii(volume_of(tube(AXIS, R)), xyz, np.array([[0, 1]]), np.array([R, R]), 5, 6.0, 1000.0)
    assert found["segment_rule"][0] and found["inside"][0] == 5, found
    assert abs(found["radius"][0] / R - 1) < TOLERANCE


def test_segment_stores_the_mean_radius_weights_the_ends_by_half_and_applies_the_floor() -> None:
    """A straight tube of radius R with end radii R and 2 R given: the stored radius is the trapezoid mean
    (0.5 R + 5 R + 0.5 * 2 R) / 6 = 1.083 R; the reported hydraulic radius is (sum of w r^-4 / sum of w)^(-1/4) with
    the same weights (1.0206 R); the floor raises a segment to it and marks it."""
    volume = volume_of(tube(AXIS, R))
    xyz = np.array([[0, 0, 100.0], [0, 0, 300.0]])
    found = segment_radii(volume, xyz, np.array([[0, 1]]), np.array([R, 2 * R]), 5, 6.0, 1000.0)
    assert found["radius"][0] == pytest.approx((0.5 * R + 5 * R + 0.5 * 2 * R) / 6, rel=0.003)
    hydraulic = ((0.5 * R**-4 + 5 * R**-4 + 0.5 * (2 * R) ** -4) / 6) ** -0.25
    assert found["hydraulic"][0] == pytest.approx(hydraulic, rel=0.003) and not found["floored"][0]
    floored = segment_radii(volume, xyz, np.array([[0, 1]]), np.array([R, 2 * R]), 5, 15.0, 1000.0)
    assert floored["radius"][0] == 15.0 and floored["hydraulic"][0] == 15.0 and floored["floored"][0]


def test_exact_cut_subtracts_holes() -> None:
    """A thick-walled pipe (outer radius 10, inner 4, the inner wall facing inwards): the cut through a point in the
    wall is the ring, radius sqrt(10^2 - 4^2) = 9.17."""
    outer = tube(AXIS, R, caps=False)
    inner = tube(AXIS, 4.0, caps=False)
    inner.invert()
    mesh = trimesh.util.concatenate([outer, inner])
    triangles = mesh.vertices[mesh.faces]
    radius = cut_radius(triangles, cKDTree(triangles.mean(axis=1)), np.array([7.0, 0, 201.3]), UP, 40.0)
    assert radius == pytest.approx(np.sqrt(100 - 16), rel=0.01)


def test_segment_of_a_cone_stores_the_mean_and_reports_the_hydraulic_mean() -> None:
    """Radius falling linearly from 12 to 8 between the nodes: the stored radius is the mean, 10, and the reported
    hydraulic radius that of the uniform tube with the same Poiseuille resistance, ((8^-3 - 12^-3) / 12)^(-1/4) =
    9.68, each within 2 %, and they differ by more than that."""
    z = np.linspace(0.0, 400.0, 161)
    mesh = tube(np.stack([0 * z, 0 * z, z], 1), 14 - 8 * z / 400)
    xyz = np.array([[0, 0, 100.0], [0, 0, 300.0]])
    found = segment_radii(volume_of(mesh), xyz, np.array([[0, 1]]), np.array([12.0, 8.0]), 5, 6.0, 1000.0)
    truth = ((8.0**-3 - 12.0**-3) / 12) ** -0.25
    assert abs(found["hydraulic"][0] / truth - 1) < TOLERANCE, (found["hydraulic"], truth)
    assert abs(found["radius"][0] / 10.0 - 1) < TOLERANCE, found["radius"]
    assert abs(10.0 / truth - 1) > TOLERANCE


def test_segment_sees_a_stenosis_that_both_ends_miss() -> None:
    """A narrowing to half the radius in the middle of an edge whose ends read R: the stored radius is the mean of
    the true profile at its 7 points and the reported hydraulic radius its resistance-equivalent radius, each within
    3 %; the hydraulic one is far below the node rule (R)."""
    z = np.linspace(0.0, 400.0, 321)
    profile = lambda zz: R * (1 - 0.5 * np.exp(-(((zz - 200.0) / 12.0) ** 2)))
    mesh = tube(np.stack([0 * z, 0 * z, z], 1), profile(z))
    ends = np.array([[0, 0, 140.0], [0, 0, 260.0]])
    found = segment_radii(volume_of(mesh), ends, np.array([[0, 1]]), profile(ends[:, 2]), 5, 6.0, 1000.0)
    at = profile(np.linspace(140.0, 260.0, 7))
    weight = np.array([0.5, 1, 1, 1, 1, 1, 0.5])
    truth = (np.sum(weight * at**-4.0) / weight.sum()) ** -0.25
    assert truth < 0.8 * R
    assert abs(found["hydraulic"][0] / truth - 1) < 0.03, (found["hydraulic"], truth)
    assert abs(found["radius"][0] / trapezoid(at)[0] - 1) < 0.03, (found["radius"], trapezoid(at))


def test_first_segment_of_a_daughter_reads_the_daughter() -> None:
    """The edge from the branch point of a Y to a node 3 parent radii out along a daughter (radius 8): the hydraulic
    radius reads the daughter within 6 % and the stored mean within 10 %, although the branch-point end reads the
    junction; the node rule, the mean of the two ends, is more than 10 % too large and further off than both."""
    mesh, angle = y_mesh()
    xyz = np.array([[0.0, 0.0, 0.0], [3 * R * np.cos(angle), 3 * R * np.sin(angle), 0.0]])
    volume = volume_of(mesh)
    ends = recentred_radii(volume, xyz, np.zeros((2, 3)), 1000.0)[0]  # a branch point and a leaf are not moved
    found = segment_radii(volume, xyz, np.array([[0, 1]]), ends, 5, 6.0, 1000.0)
    assert abs(found["hydraulic"][0] / 8.0 - 1) < 0.06 and abs(found["radius"][0] / 8.0 - 1) < 0.10, (found, ends)
    node_rule = ends.mean()
    assert node_rule > 1.10 * 8.0 and node_rule > found["radius"][0] > found["hydraulic"][0], (node_rule, found)


def test_tip_values_drop_filled_values_on_branches_with_a_measured_node() -> None:
    """The inlet branch of the hand-traced tree: leaf (copied), three measured nodes (42.24, 38.17, 39.12) and two nodes
    filled from the branch point (40.31, 43.6). The tip takes only the measured three: twice their median, 78.24 (with
    the filled ones it was 82.55). Two leaves attached directly to the branch point have no measured node: they keep
    their filled values and are counted."""
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [6, 8]])
    value = np.array([42.24, 42.24, 38.17, 39.12, 40.31, 43.6, 50.0, 30.0, 30.0])
    known = np.array([0, 1, 1, 1, 0, 0, 1, 0, 0], bool)
    out, unmeasured = tip_values(edges, value, known)
    assert np.isnan(out[[0, 4, 5]]).all() and np.allclose(out[[1, 2, 3, 6, 7, 8]], value[[1, 2, 3, 6, 7, 8]])
    assert unmeasured == 2
    finite = out[:6][np.isfinite(out[:6])]
    assert 2 * np.median(finite) == pytest.approx(78.24) and 2 * np.median(value[:6]) == pytest.approx(82.55)


def test_filled_and_segment_counts() -> None:
    """The counts of the report: why nodes have no reading, and segments with an inside reading far from both ends."""
    unmeasured = np.array([1, 1, 1, 1, 1, 0], bool)
    status = np.array([-1, -1, 2, 3, 2, 3])
    share = np.array([0.2, 0.9, 0.1, 0.9, 0.9, 0.9])
    assert filled_counts(unmeasured, status, share) == {
        "filled_outside_surface": 1,
        "filled_rays_leave_surface_in_every_plane": 1,
        "filled_lost_while_recentring": 2,
        "filled_left_their_vessel_while_recentring": 1,
    }
    inside = np.array([[10.0, 4.0, np.nan], [10.0, 12.0, 11.0], [np.nan, np.nan, np.nan], [10.0, 31.0, 10.0]])
    counts = segment_flag_counts(inside, np.array([10.0, 10.0, 10.0, 10.0]), np.array([20.0, 20.0, 20.0, 20.0]))
    assert counts == {
        "segments_inside_reading_below_half_the_smaller_end": 1,
        "segments_inside_reading_above_1_5_times_the_larger_end": 1,
    }


def test_stepped_node_must_reach_its_neighbours_without_crossing_a_wall() -> None:
    """A bend (radius 10, bend radius 30) around a straight vessel of radius 8. A node placed in the straight vessel,
    with tree neighbours on the bend, is not connected to its own vessel; a node placed just inside the bend is."""
    z = np.linspace(-200.0, 200.0, 81)
    both = trimesh.util.concatenate([bent_tube(3 * R), tube(np.stack([0 * z, 0 * z, z], 1), 8.0)])
    volume = volume_of(both)
    a = np.radians([60.0, 90.0, 120.0])
    xyz = 3 * R * np.column_stack([np.cos(a), np.sin(a), 0 * a])
    assert not stepped_node_connected(volume, xyz, 1, np.array([0.0, 2.0, 0.0]), [0, 2], 10.0, 5, 1000.0)
    assert stepped_node_connected(volume, xyz, 1, np.array([0.0, 29.0, 0.0]), [0, 2], 10.0, 5, 1000.0)


def test_the_point_towards_a_neighbour_is_stepped_inside_when_it_lies_outside() -> None:
    """A node on the axis of a straight tube with its neighbour off at 45 degrees: the first point towards it lies
    12 um off the axis, outside the surface. Stepped inside (reach 10) it is reached without crossing a wall; without
    the step (reach 1) the line to it leaves the surface."""
    volume = volume_of(tube(AXIS, R))
    xyz = np.array([[0.0, 0, 200], [72.0, 0, 272]])
    assert stepped_node_connected(volume, xyz, 0, xyz[0], [1], 10.0, 5, 1000.0)
    assert not stepped_node_connected(volume, xyz, 0, xyz[0], [1], 1.0, 5, 1000.0)


def test_mean_centroid_is_over_the_usable_planes_only() -> None:
    """Next to an open end most planes leak and are left out (179 of 200 at 5 um from the end); the centroid of a point
    3 um off the axis is the mean over the usable planes, -3 um, not a sum spread over all planes."""
    volume = volume_of(tube(AXIS, R, caps=False))
    found = plane_radii(volume, np.array([[3.0, 0.0, 395.0]]), 1000.0)
    assert found[3][0] > 100 and abs(found[5][0, 0] + 3.0) < 0.3, (found[3], found[5])


def test_step_inside_does_not_step_without_a_direction() -> None:
    """A zero direction gives no plane to search in: no step (NaN) and no division by zero."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = step_inside(volume_of(tube(AXIS, R)), np.array([[12.0, 0, 201.3], [12.0, 0, 201.3]]),
                          np.array([[0.0, 0, 0], [0.0, 0, 1]]), np.array([5.0, 5.0]), 1000.0)  # fmt: skip
    assert np.isnan(out[0]).all() and np.isfinite(out[1]).all()


def test_a_point_without_a_direction_is_not_stepped_inside() -> None:
    """Branch points and leaves have no direction: a point outside the surface without one stays unread."""
    volume = volume_of(tube(AXIS, R))
    radius, *_, status = recentred_radii(
        volume, np.array([[12.0, 0.0, 201.3]]), np.zeros((1, 3)), 1000.0, np.array([5.0])
    )
    assert np.isnan(radius[0]) and status[0] == -1


def test_segment_points_step_inside_only_within_the_smaller_end_radius() -> None:
    """A segment whose straight line runs 8 um outside a tube of radius 10, with end radii 5 and 30: the reach is the
    smaller end radius, 5, so no point is stepped inside and the segment keeps the node rule (the larger end, or
    twice the smaller, would reach the wall)."""
    xyz = np.array([[18.0, 0.0, 150.0], [18.0, 0.0, 250.0]])
    found = segment_radii(volume_of(tube(AXIS, R)), xyz, np.array([[0, 1]]), np.array([5.0, 30.0]), 5, 1.0, 1000.0)
    assert not found["inside_stepped"].any() and not found["segment_rule"][0], found
    assert found["radius"][0] == pytest.approx(17.5)


def test_three_counted_points_are_enough_for_the_segment_rule() -> None:
    """With three points inside, all counted, the segment uses them (MIN_INSIDE is 3, at least, not more than)."""
    xyz = np.array([[0.0, 0.0, 150.0], [0.0, 0.0, 250.0]])
    found = segment_radii(volume_of(tube(AXIS, R)), xyz, np.array([[0, 1]]), np.array([R, 2 * R]), 3, 1.0, 1000.0)
    assert found["inside"][0] == 3 and found["segment_rule"][0]
    assert found["radius"][0] == pytest.approx((0.5 * R + 3 * R + 0.5 * 2 * R) / 4, rel=0.003)


CONE_SWC = """# a chain along a cone (radius 30 at z = 0 to 8 at z = 400) with a side leaf at a branch point off the
# axis, a node off the line between its neighbours, and a node 1.5 um outside the surface
1 0 0 0 40 10 -1
2 0 5 0 100 10 1
3 0 -8 0 170 10 2
4 0 8 0 190 10 3
5 0 8 0 210 10 4
6 0 0 0 260 10 5
7 0 15 0 300 10 6
8 0 0 0 360 10 7
9 0 0 40 100 10 2
"""


def test_main_moves_nodes_across_their_vessel_and_audits_where_the_plane_was_chosen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """main on a cone: the branch point (off the axis) is not moved; a node off the line between its neighbours moves
    across the direction between its two neighbours (not along the one-sided edge); a node 1.5 um outside the surface is
    stepped inside, measured, and read on the comparison surface as well; the audit cut is taken at the moved node in
    its chosen plane (the cut at the node itself differs on a cone)."""
    (tmp_path / "raw.swc").write_text(CONE_SWC)
    tree = tmp_path / "tree"
    monkeypatch.setattr(sys, "argv", ["swc_to_netflow", str(tmp_path / "raw.swc"), "--output-dir", str(tree)])
    swc_to_netflow.main()
    monkeypatch.setattr(sys, "argv", ["skeleton_to_csv", str(tree / "tree.swc"), "--network", str(tree / "Network.dat"),
                                      "--output-prefix", str(tree / "tree")])  # fmt: skip
    skeleton_to_csv.main()
    z = np.linspace(0.0, 400.0, 401)
    mesh = tube(np.stack([0 * z, 0 * z, z], 1), 30 - 22 * z / 400)
    surface = tmp_path / "cone.stl"
    mesh.export(surface)
    report = main([str(tree), str(surface), "--output-dir", str(tmp_path / "new"), "--compare-surface", str(surface)])
    nodes = report["nodes"]
    out_xyz = np.loadtxt(tmp_path / "new" / "tree.swc", comments="#")[:, 2:5]
    at = lambda p: int(np.argmin(np.linalg.norm(out_xyz - p, axis=1)))
    branch, off_line, outside = at([5, 0, 100]), at([8, 0, 190]), at([15, 0, 300])
    assert nodes["measured"][branch] and nodes["recentre_shift_um"][branch] == 0.0
    volume = volume_of(mesh)
    length = float(np.linalg.norm(np.ptp(mesh.bounds, axis=0)))
    central = np.array([[16.0, 0.0, 40.0]]) / np.linalg.norm([16.0, 0.0, 40.0])
    direct = recentred_radii(volume, np.array([[8.0, 0, 190]]), central, length, np.array([10.0]))
    assert nodes["recentre_shift_um"][off_line] == pytest.approx(np.linalg.norm(direct[6][0]), abs=1e-3)
    assert nodes["measured"][outside] and nodes["stepped_inside"][outside]
    assert nodes["compare_surface_radius_um"][outside] is not None
    triangles = mesh.vertices[mesh.faces]
    centres = cKDTree(triangles.mean(axis=1))
    moved = np.array([8.0, 0, 190]) + direct[6][0]
    at_moved = cut_radius(triangles, centres, moved, direct[2][0], max(4 * direct[0][0], 50.0))
    at_node = cut_radius(triangles, centres, np.array([8.0, 0, 190]), direct[2][0], max(4 * direct[0][0], 50.0))
    assert abs(at_node / at_moved - 1) > 0.001  # the two positions give cuts 0.2 % apart here
    assert nodes["cut_radius_um"][off_line] == pytest.approx(at_moved, rel=1e-4)


SHORT_BRANCHES_SWC = """# a cone (radius 30 at z = 0 to 8 at z = 400): every terminal branch has a measured node
# and a leaf
1 0 0 0 20 10 -1
2 0 0 0 60 10 1
3 0 0 0 100 10 2
4 0 0 8 150 10 3
5 0 0 10 200 10 4
6 0 0 0 150 10 3
7 0 0 0 200 10 6
8 0 0 0 250 10 7
"""


def test_main_takes_the_boundary_flows_from_the_measured_nodes_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The leaves are filled, the other nodes measured. Tripling the filled values (the leaves) leaves the inlet tip
    diameter and every written boundary flow unchanged; taken from all values, the inlet tip of the branch leaf-node
    (median of two) would double."""
    import scripts.recompute_tree_radii as module

    (tmp_path / "raw.swc").write_text(SHORT_BRANCHES_SWC)
    tree = tmp_path / "tree"
    monkeypatch.setattr(sys, "argv", ["swc_to_netflow", str(tmp_path / "raw.swc"), "--output-dir", str(tree)])
    swc_to_netflow.main()
    monkeypatch.setattr(sys, "argv", ["skeleton_to_csv", str(tree / "tree.swc"), "--network", str(tree / "Network.dat"),
                                      "--output-prefix", str(tree / "tree")])  # fmt: skip
    skeleton_to_csv.main()
    z = np.linspace(0.0, 400.0, 401)
    surface = tmp_path / "cone.stl"
    tube(np.stack([0 * z, 0 * z, z], 1), 30 - 22 * z / 400).export(surface)
    plain = main([str(tree), str(surface), "--output-dir", str(tmp_path / "plain")])
    real = module.fill_along_tree
    monkeypatch.setattr(
        module,
        "fill_along_tree",
        lambda xyz, edges, value, known: np.where(known, 1, 3) * real(xyz, edges, value, known),
    )
    tripled = main([str(tree), str(surface), "--output-dir", str(tmp_path / "tripled")])
    assert plain["counts"]["terminal_branches_tips_from_filled_values"] == 0
    assert sum(plain["nodes"]["measured"]) == 5
    tip = [run["summary"]["inlet_tip_diameter_um"]["new"] for run in (plain, tripled)]
    assert tip[1] == pytest.approx(tip[0], rel=1e-9)
    flows = [netflow.Network.from_file(tmp_path / name / "Network.dat").bcprfl for name in ("plain", "tripled")]
    assert np.allclose(flows[0], flows[1], rtol=1e-9) and np.ptp(flows[0]) > 0


def test_main_drops_a_stepped_node_that_landed_in_another_vessel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """main gives no reading to a node stepped inside that is not connected to its neighbours (here forced by the
    check), and counts it."""
    import scripts.recompute_tree_radii as module

    (tmp_path / "raw.swc").write_text(CONE_SWC)
    tree = tmp_path / "tree"
    monkeypatch.setattr(sys, "argv", ["swc_to_netflow", str(tmp_path / "raw.swc"), "--output-dir", str(tree)])
    swc_to_netflow.main()
    monkeypatch.setattr(sys, "argv", ["skeleton_to_csv", str(tree / "tree.swc"), "--network", str(tree / "Network.dat"),
                                      "--output-prefix", str(tree / "tree")])  # fmt: skip
    skeleton_to_csv.main()
    z = np.linspace(0.0, 400.0, 401)
    surface = tmp_path / "cone.stl"
    tube(np.stack([0 * z, 0 * z, z], 1), 30 - 22 * z / 400).export(surface)
    monkeypatch.setattr(module, "stepped_node_connected", lambda *args: False)
    report = main([str(tree), str(surface), "--output-dir", str(tmp_path / "new")])
    out_xyz = np.loadtxt(tmp_path / "new" / "tree.swc", comments="#")[:, 2:5]
    outside = int(np.argmin(np.linalg.norm(out_xyz - [15, 0, 300], axis=1)))
    assert report["nodes"]["stepped_inside"][outside] and not report["nodes"]["measured"][outside]
    assert report["counts"]["filled_stepped_inside_into_another_vessel"] == 1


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


def build_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str, *options: str) -> Path:
    """A tree folder made by swc_to_netflow.py (with the options) and skeleton_to_csv.py from the raw SWC text."""
    (tmp_path / "raw.swc").write_text(raw)
    tree = tmp_path / "tree"
    monkeypatch.setattr(sys, "argv", ["swc_to_netflow", str(tmp_path / "raw.swc"), "--output-dir", str(tree), *options])
    swc_to_netflow.main()
    monkeypatch.setattr(sys, "argv", ["skeleton_to_csv", str(tree / "tree.swc"), "--network", str(tree / "Network.dat"),
                                      "--output-prefix", str(tree / "tree")])  # fmt: skip
    skeleton_to_csv.main()
    return tree


def box(extents: tuple[float, float, float], centre: tuple[float, float, float]) -> trimesh.Trimesh:
    """A box surface with the given extents around the centre (um)."""
    return trimesh.creation.box(extents=extents, transform=trimesh.transformations.translation_matrix(centre))


@pytest.fixture
def tree_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A tree folder made by swc_to_netflow.py and skeleton_to_csv.py from RAW_SWC, and a box surface around it."""
    tree = build_folder(tmp_path, monkeypatch, RAW_SWC)
    surface = tmp_path / "box.stl"
    box((300, 120, 60), (100, 0, 0)).export(surface)
    return tree, surface


def fields(path: Path) -> list[list[str]]:
    """Lines split into fields (on commas for .csv, on whitespace otherwise)."""
    text = path.read_text(encoding="utf-8")
    return [line.split(",") if path.suffix == ".csv" else line.split() for line in text.splitlines()]


@pytest.mark.parametrize("points", [0, 2, 5])
@pytest.mark.parametrize("boundary", ["keep", "recompute"])
def test_round_trip_changes_only_radii_diameters_and_boundary_flows(
    tree_folder, tmp_path: Path, boundary: str, points: int
) -> None:
    """Every field of every file is byte-identical except radii and diameters (and, for "recompute", boundary flows
    and the flow tolerance, which are those of the new radii) and the radius note in tree.swc's header; the old folder
    is untouched. With --segment-points 0 the diameters are the sums of the new end radii (the pipeline's rule); with
    2 every segment has too few points inside and falls back to that rule, and the report counts them; with 5 they are
    twice the floored segment radii of the report. By default the node radii are not median filtered."""
    tree, surface = tree_folder
    before = {p.name: p.read_bytes() for p in tree.iterdir()}
    out = tmp_path / "new"
    keep = ["--keep-boundary-flows"] if boundary == "keep" else []
    report = main([str(tree), str(surface), "--output-dir", str(out), "--segment-points", str(points), *keep])
    assert {p.name: p.read_bytes() for p in tree.iterdir()} == before
    assert sorted(p.name for p in out.iterdir()) == sorted([*before, "radii_report.json"])
    assert (out / "ContourParams.dat").read_bytes() == before["ContourParams.dat"]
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
                note = "radii from scripts/recompute_tree_radii.py (running median of 1)"
                assert " ".join(a).replace("radii median filtered", note) == " ".join(b)
    old, new = fields(tree / "Network.dat"), fields(out / "Network.dat")
    nseg = int(old[6][0])
    boundary_rows = 8 + nseg + 2 + int(old[8 + nseg][0]) + 2
    for i, (a, b) in enumerate(zip(old, new, strict=True)):
        if 8 <= i < 8 + nseg:
            assert a[:4] + a[5:] == b[:4] + b[5:]
        elif i >= boundary_rows and boundary == "recompute":
            assert a[:2] + a[3:] == b[:2] + b[3:]
        else:
            assert a == b
    flows = report["summary"]["boundary"]
    written_inflow = sum(float(row[2]) for row in new[boundary_rows:] if row and row[1] != "0" and float(row[2]) > 0)
    rheology = fields(out / "RheolParams.dat")
    if boundary == "recompute":
        assert flows["recomputed"]["inflow_nl_min"] != pytest.approx(flows["old"]["inflow_nl_min"])
        assert written_inflow == pytest.approx(flows["recomputed"]["inflow_nl_min"], rel=1e-6)
        assert float(rheology[4][1]) == pytest.approx(1e-6 * written_inflow, rel=1e-6)
    else:
        assert (out / "RheolParams.dat").read_bytes() == before["RheolParams.dat"]
        assert written_inflow == pytest.approx(flows["old"]["inflow_nl_min"], rel=1e-6)
    radius = {row[0]: float(row[5]) for row in fields(out / "tree.swc") if row and not row[0].startswith("#")}
    segment = dict(zip(report["segments"]["segment_id"], report["segments"]["radius_um"]))
    for row in new[8 : 8 + nseg]:
        expected = radius[row[2]] + radius[row[3]] if points in (0, 2) else 2 * segment[int(row[0])]
        assert float(row[4]) == pytest.approx(expected, abs=2e-6)
    counts = report["counts"]
    assert counts["segments_node_rule_too_few_readings"] == report["segments"]["rule"].count("node")
    assert counts["segments_node_rule_too_few_readings"] == (nseg if points in (0, 2) else 0)
    assert counts["nodes"] == 8 and counts["measured"] == 5 and counts["filled_leaves"] == 3
    # in a convex box the rays see the whole cut: the audit, taken where the plane was chosen, agrees
    assert counts["audit_ray_and_cut_differ_over_5_percent"] == 0
    assert report["parameters"]["new_median_window"] == 1
    stored = np.array(report["nodes"]["new_radius_um"])
    assert np.allclose(stored, np.maximum(report["nodes"]["new_raw_radius_um"], 6.0), atol=1e-5)
    assert report["nodes"]["new_raw_radius_um"] != report["nodes"]["old_raw_radius_um"]


def test_segment_ends_are_the_stored_node_radii(tree_folder, tmp_path: Path) -> None:
    """With a running median of 3 the stored node radii differ from the raw readings; the segment radius of the report
    is the trapezoid mean over the stored radii at its ends and its counted inside readings, its hydraulic radius the
    r^-4 mean over the same, both floored."""
    tree, surface = tree_folder
    report = main([str(tree), str(surface), "--output-dir", str(tmp_path / "new"), "--new-median-window", "3"])
    stored, raw = np.array(report["nodes"]["new_radius_um"]), np.array(report["nodes"]["new_raw_radius_um"])
    assert not np.allclose(stored, np.maximum(raw, 6.0))
    seg = report["segments"]
    for k, rule in enumerate(seg["rule"]):
        a, b = seg["start_node"][k] - 1, seg["end_node"][k] - 1
        inside = np.array([np.nan if r is None else r for r in seg["inside_radius_um"][k]])
        readings = np.r_[stored[a], inside[np.isfinite(inside)], stored[b]]
        weight = np.r_[0.5, np.ones(np.isfinite(inside).sum()), 0.5]
        node_rule = (stored[a] + stored[b]) / 2
        mean = np.sum(weight * readings) / weight.sum() if rule == "segment" else node_rule
        hydraulic = (np.sum(weight * readings**-4.0) / weight.sum()) ** -0.25 if rule == "segment" else node_rule
        assert seg["radius_um"][k] == pytest.approx(max(mean, 6.0), abs=1e-5)
        assert seg["hydraulic_radius_um"][k] == pytest.approx(max(hydraulic, 6.0), abs=1e-5)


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


TWO_TREES_SWC = (
    RAW_SWC.replace(
        "# raw skeleton:", "# raw skeleton, the same tree again 500 um higher with twice the radii and one"
    ).replace("separate two-node body", "separate two-node body; the copy's branch to (160, 20) goes on to (200, 30)")
    + "".join(
        f"{int(i) + 20} 0 {x} {y} {float(z) + 500} {2 * float(r)} {int(p) + 20 if p != '-1' else -1}\n"
        for i, _, x, y, z, r, p in (line.split() for line in RAW_SWC.splitlines()[1:10])
    )
    + "30 0 200 30 500 7.0 26\n"
)
# the wide copy first (its leaf (200, -30, 500)), then the first tree's leaf at the origin
TWO_INLETS = ["--inlet-xyz-um", "200", "-30", "500", "--inlet-xyz-um", "0", "0", "0"]


def two_trees(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A folder of the two different trees of TWO_TREES_SWC with TWO_INLETS, and a surface of two boxes, the one
    around the copy wider, so that the first tree (the copy) has the larger old and new inflow."""
    tree = build_folder(tmp_path, monkeypatch, TWO_TREES_SWC, *TWO_INLETS)
    surface = tmp_path / "boxes.stl"
    trimesh.util.concatenate([box((300, 120, 60), (100, 0, 0)), box((300, 200, 120), (100, 0, 500))]).export(surface)
    return tree, surface


@pytest.mark.parametrize("boundary", ["keep", "recompute"])
def test_main_rebuilds_a_folder_of_two_trees_with_their_inlets(tmp_path: Path, monkeypatch, boundary: str) -> None:
    """A folder of two trees of different sizes, tips and inflows, built with two inlet points (the second not the
    default inlet of its tree), is rebuilt with the same points: both trees are measured and kept with their boundary
    nodes, the summary gives each tree its own inlet, old and new values, and the flow tolerance is 1e-6 of the
    smaller recomputed inflow, which is the second tree's. Without the points the rebuild check refuses the folder."""
    tree, surface = two_trees(tmp_path, monkeypatch)
    with pytest.raises(SystemExit):
        main([str(tree), str(surface), "--output-dir", str(tmp_path / "without")])
    keep = ["--keep-boundary-flows"] if boundary == "keep" else []
    report = main([str(tree), str(surface), "--output-dir", str(tmp_path / "new"), *TWO_INLETS, *keep])
    old, new = (netflow.Network.from_file(folder / "Network.dat") for folder in (tree, tmp_path / "new"))
    assert np.array_equal(old.bcnodname, new.bcnodname) and np.array_equal(old.bctyp, new.bctyp)
    assert report["counts"]["nodes"] == 17 and report["counts"]["measured"] == 11
    inlets = report["summary"]["inlets"]
    assert all(set(inlet) == {"inlet_node", "inlet_xyz_um", "tip_diameter_um", "inflow_nl_min"} for inlet in inlets)
    assert [inlet["inlet_node"] for inlet in inlets] == [16, 1] and "inlet_tip_diameter_um" not in report["summary"]
    assert [inlet["inlet_xyz_um"] for inlet in inlets] == [[200, -30, 500], [0, 0, 0]]
    assert report["parameters"]["inlet_points_xyz"] == [[200, -30, 500], [0, 0, 0]]
    assert new.bcnodname[[0, 3]].tolist() == [16, 1]  # each tree's inlet row comes first among its three leaves
    # the old values are each tree's own: the inflows of the old folder, the tips of 2 x 7 and 2 x 6 um (the floor)
    assert [inlet["inflow_nl_min"]["old"] for inlet in inlets] == pytest.approx(old.bcprfl[[0, 3]].tolist())
    assert [inlet["tip_diameter_um"]["old"] for inlet in inlets] == pytest.approx([14.0, 12.0])
    qtol = netflow.RheolParams.from_file(tmp_path / "new" / "RheolParams.dat").qtol
    if boundary == "keep":
        assert np.array_equal(new.bcprfl, old.bcprfl)
    else:
        new_inflows = [inlet["inflow_nl_min"]["new"] for inlet in inlets]
        assert new_inflows == pytest.approx(new.bcprfl[[0, 3]].tolist()) and new_inflows[0] > new_inflows[1]
        assert qtol == pytest.approx(1e-6 * new_inflows[1])
        assert all(inlet["tip_diameter_um"]["new"] != inlet["tip_diameter_um"]["old"] for inlet in inlets)
    result = netflow.simulate(new, netflow.RheolParams.from_file(tmp_path / "new" / "RheolParams.dat"), solver="direct")
    assert result.converged


def refuse(argv: list[str], capsys: pytest.CaptureFixture) -> str:
    """Run main expecting a refusal; return its one-line message (the parser's error, or the exit message)."""
    with pytest.raises(SystemExit) as stop:
        main(argv)
    if stop.value.code == 2:
        return capsys.readouterr().err.strip().splitlines()[-1]
    assert isinstance(stop.value.code, str) and "\n" not in stop.value.code
    return stop.value.code


def test_a_tree_without_an_inner_node_is_refused_before_the_measurement(tmp_path, monkeypatch, capsys) -> None:
    """The kept two-node body has only leaves, so none of its radii can be measured: refused at once, by name."""
    points = ["--inlet-xyz-um", "0", "0", "0", "--inlet-xyz-um", "500", "500", "500"]
    tree = build_folder(tmp_path, monkeypatch, RAW_SWC, *points)
    monkeypatch.setattr(recompute, "recentred_radii", None)  # the measurement must not start
    message = refuse([str(tree), str(tmp_path / "none.stl"), "--output-dir", str(tmp_path / "new"), *points], capsys)
    assert message.endswith("tree 2 (inlet node 9) has no inner node, so no radius of it can be measured")


def test_a_tree_without_a_measured_node_ends_in_a_one_line_error(tmp_path, monkeypatch, capsys) -> None:
    """When no node of a tree could be measured on the surface (here the first tree's readings are taken away),
    the run ends with a message naming the tree, and nothing is written."""
    tree, surface = two_trees(tmp_path, monkeypatch)
    measure = recompute.recentred_radii

    def without_the_first_tree(volume, xyz, *rest):
        """The real measurement, with the readings of the nodes above z = 250 (the first tree) taken away."""
        out = measure(volume, xyz, *rest)
        out[0][xyz[:, 2] > 250] = np.nan
        return out

    monkeypatch.setattr(recompute, "recentred_radii", without_the_first_tree)
    message = refuse([str(tree), str(surface), "--output-dir", str(tmp_path / "new"), *TWO_INLETS], capsys)
    assert message == f"no node of tree 1 (inlet node 16) has a measured radius on {surface}"
    assert not (tmp_path / "new").exists()


def test_errors_of_the_inlet_options_are_one_line(tmp_path, monkeypatch, capsys) -> None:
    """A point within the default snap distance but beyond a given one is refused with the converter's message,
    which also shows that --snap-distance-um is passed on."""
    point = ["--inlet-xyz-um", "0", "0", "3"]
    tree = build_folder(tmp_path, monkeypatch, RAW_SWC, *point)
    argv = [str(tree), str(tmp_path / "none.stl"), "--output-dir", str(tmp_path / "new"), *point]
    message = refuse([*argv, "--snap-distance-um", "1"], capsys)
    assert "3.0 um from the nearest leaf" in message and "more than the snap distance of 1 um" in message


def test_trees_touching_at_a_node_are_refused_before_the_measurement(tmp_path, monkeypatch, capsys) -> None:
    """A second tree whose root lies on a leaf of the first cannot be matched to the raw nodes by position: refused."""
    copy = "".join(
        f"{int(i) + 20} 0 {float(x) + 200} {float(y) - 30} {z} {r} {int(p) + 20 if p != '-1' else -1}\n"
        for i, _, x, y, z, r, p in (line.split() for line in RAW_SWC.splitlines()[1:10])
    )
    points = ["--inlet-xyz-um", "0", "0", "0", "--inlet-xyz-um", "400", "-60", "0"]
    tree = build_folder(tmp_path, monkeypatch, RAW_SWC + copy, *points)
    monkeypatch.setattr(recompute, "recentred_radii", None)
    message = refuse([str(tree), str(tmp_path / "none.stl"), "--output-dir", str(tmp_path / "new"), *points], capsys)
    assert "tree.swc has node pairs at the same position: 1, e.g. at [200.0, -30.0, 0.0] um" in message


def test_pressure_outlets_give_no_outflow_range(tree_folder, tmp_path, monkeypatch) -> None:
    """With every outlet held at a pressure no boundary row carries an outflow: the summary says so (None) and gives
    the inflow; the folder is written."""
    (tmp_path / "pressure").mkdir()
    tree = build_folder(tmp_path / "pressure", monkeypatch, RAW_SWC, "--outlet-rule", "pressure")
    surface = tree_folder[1]
    report = main([str(tree), str(surface), "--output-dir", str(tmp_path / "new"), "--outlet-rule", "pressure"])
    boundary = report["summary"]["boundary"]
    assert all(boundary[name]["outlet_outflow_nl_min_min_max"] is None for name in ("old", "recomputed", "kept"))
    new = netflow.Network.from_file(tmp_path / "new" / "Network.dat")
    assert boundary["recomputed"]["inflow_nl_min"] == pytest.approx(new.bcprfl[new.bctyp != 0].sum(), rel=1e-6)


def test_fill_along_tree_fills_each_tree_and_needs_a_known_node_in_every_tree() -> None:
    """Two chains: each is filled from its own known node; a tree without a known node is refused."""
    xyz = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 5, 0], [1, 5, 0]], float)
    edges = np.array([[0, 1], [1, 2], [3, 4]])
    value = np.array([10.0, np.nan, np.nan, np.nan, 30.0])
    filled = fill_along_tree(xyz, edges, value, np.isfinite(value))
    assert np.allclose(filled, [10, 10, 10, 30, 30])
    with pytest.raises(ValueError, match="no node of a tree"):
        fill_along_tree(xyz, edges, value, np.array([True, False, False, False, False]))
