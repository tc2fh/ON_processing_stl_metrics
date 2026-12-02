#!/usr/bin/env python3
"""Recompute the radii of a NetFlow tree folder from its vessel surface and write them into a new folder.

Why: the raw radii of the skeleton (scripts/visualize_top_bodies_skeleton_hover.py) come from skeletor's
get_radius_ray with aggregate="mean", projection="sphere": the mean first-hit distance of rays cast in all
directions, about pi/2 times the radius of a tube.

Measure. The radius wanted is that of the vessel's cross-section perpendicular to its axis; for a cross-section that
is not round, the radius of the circle with the same area. From each tree node RAYS rays are cast in each of PLANES
planes through the node (normals spread evenly over a hemisphere, about 10 degrees apart). The radius of a plane is
the equal-area radius sqrt(mean d^2) of the first-hit distances d, which is exact for any cross-section that is
star-shaped around the node, also when the node is off-centre or the cross-section is elliptic. The node's radius is
the smallest over the planes: a plane that is not perpendicular to the vessel cuts a larger section. The skeleton's
own direction is not used, because it is often far off (on the hand-traced optic nerve tree the best plane is more
than 25 degrees from it at a fifth of the nodes, and there the plane perpendicular to the skeleton cuts a strip
along the vessel).

Audit. For every measured node the exact cut of the surface by the chosen plane (chained through the mesh edges; the
region holding the node, minus its holes) is reported beside the stored ray radius, with the count of nodes where the
two differ by more than 5 %. It is not stored, because a difference means one of two things. Mostly the rays are
lower because a neighbouring vessel merges with the node's vessel in that plane at a narrow neck: the rays stop at the
neck and read the vessel's own section, the cut takes both, so the rays are right (on the hand-traced tree this is
all of the 90 differing nodes, up to a cut 5 times the ray radius). Rarely the cut itself is not star-shaped around
the node (a deep waist with the node in one lobe): then the rays read up to 10 to 15 % low and the cut is right (3 of
468 sampled nodes below 0.95; the running median of the pipeline takes most of it).

A ray counts only when its first hit is an inside face of the surface (outward-wound normals); a ray that misses or
skims a mesh edge is cast again, rotated by a milliradian. A plane with a ray that does not count is left out (the ray
left through a hole or an open end of the surface). A node is not measured when no plane is left (counted as outside
the surface when fewer than half of all its rays hit an inside face, else as leaking through holes in every plane),
and tree ends (leaves) are never measured: a leaf lies at or near
the end of its vessel, where a plane through it can shave a sliver off the end and read almost 0. These nodes get
their radius by harmonic interpolation along the tree, linear in arc length between measured nodes along a segment
and constant from the last measured node towards an end; all of them are counted in the report.

Pipeline. The tree folder was made by scripts/swc_to_netflow.py from a raw SWC skeleton (named in the first line of
tree.swc) and scripts/skeleton_to_csv.py. The new radii replace the raw radii of the tree's nodes, and the same code
runs again with the same options: swc_to_netflow.swc_tree_to_network (largest tree, running median along branches,
radius floor, segment diameter = sum of the end radii, boundary conditions) and skeleton_to_csv.skeleton_tables.
Before anything is written, the old Network.dat is rebuilt from the old raw radii; if it does not match, the options
differ from those the folder was made with and the script stops.

Boundary conditions. The inflow (inlet velocity times the inlet tip area) and the Murray outlet shares depend on the
tip radii (medians over the terminal branches). By default they are derived from the new radii as the old pipeline
did, together with the flow tolerance of RheolParams.dat (1e-6 of the inflow); --keep-boundary-flows keeps the old
boundary rows and RheolParams.dat. The report gives inflow, outlet flow range and tolerance of old, recomputed and
kept side by side.

The surface is taken as the outer wall of the vessels (the hand segmentation, by the owner's decision of 2026-11-30),
so the radii are outer radii, not lumen radii. --compare-surface measures a second surface (for example a decimated
copy) and reports its radii per node without using them.

Output folder (default: the tree folder's name + "_radii2", beside it; it must not exist or be empty, and it is never
the tree folder): Network.dat, RheolParams.dat, ContourParams.dat (copied), tree.swc, tree.nodes.csv,
tree.segments.csv in the formats of the old ones, with only radii, diameters and (unless kept) the boundary flows and
flow tolerance changed, and radii_report.json (method, parameters, per-node old and new radii, counts, summary).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

import ncollpyde
import netflow
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from scripts.skeleton_to_csv import skeleton_tables
from scripts.swc_to_netflow import read_swc, swc_tree_to_network

RAYS, PLANES = 64, 200
_z = 1 - (np.arange(PLANES) + 0.5) / PLANES  # upper half of a Fibonacci sphere of 2 * PLANES points
_phi = np.pi * (1 + np.sqrt(5)) * np.arange(PLANES)
NORMALS = np.column_stack([np.sqrt(1 - _z**2) * np.cos(_phi), np.sqrt(1 - _z**2) * np.sin(_phi), _z])
RETRY_ROTATIONS = (1e-3, -2e-3)  # radians, for rays along a mesh edge
PERCENTILES = (1, 10, 50, 90, 99)


def plane_radii(
    volume: ncollpyde.Volume, xyz: np.ndarray, max_length: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Equal-area radius of each node's cross-section: the smallest over the planes of NORMALS through the node.

    A cut that is not star-shaped around the node (a deep waist with the node in one lobe) hides part of its area from
    the rays and reads low (0.90 for a Cassini oval with a waist of a fifth of its width); on the hand-traced tree 3 of
    468 sampled nodes read below 0.95 of the exact cut in the same plane.

    Args:
        volume: The surface (outward-wound triangles) as an ncollpyde volume.
        xyz: (N, 3) node positions in um.
        max_length: Ray length in um (longer than any cross-section).

    Returns:
        (N,) radius in um (NaN where no plane has all its rays counting), (N,) hydraulic factor of that cut (the
        radius of the circle with the same Poiseuille conductance as the ellipse with the cut's second area moments,
        over the equal-area radius: (2 q / (1 + q^2))^(1/4) for aspect ratio q; NaN with the radius), (N, 3) normal
        of the plane that gave the radius,
        (N,) number of planes left out because a ray did not count, and (N,) fraction of all rays whose first hit
        is an inside face (below 0.5: the node lies outside the surface; a node beyond an open end still sees some
        inside faces through the opening).
    """
    best, normal_of_best, aspect = np.full(len(xyz), np.inf), np.zeros((len(xyz), 3)), np.ones(len(xyz))
    skipped, inside_rays = np.zeros(len(xyz), int), np.zeros(len(xyz), int)
    angle = np.tile(2 * np.pi * np.arange(RAYS) / RAYS, len(xyz))
    source = np.repeat(xyz, RAYS, axis=0)
    for normal in NORMALS:
        a = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(normal, a)
        distance, inside = np.full(len(source), np.nan), np.zeros(len(source), bool)
        todo = np.arange(len(source))
        for rotation in (0.0, *RETRY_ROTATIONS):
            phi = angle[todo, None] + rotation
            hit, location, backface = volume.intersections(
                source[todo], source[todo] + max_length * (np.cos(phi) * a + np.sin(phi) * b)
            )
            hit, location = todo[hit.astype(np.int64)], np.reshape(location, (-1, 3))  # (0,) when nothing is hit
            distance[hit], inside[hit] = np.linalg.norm(location - source[hit], axis=1), backface
            todo = todo[~inside[todo]]
            if not len(todo):
                break
        inside, distance = inside.reshape(-1, RAYS), distance.reshape(-1, RAYS)
        usable = inside.all(axis=1)
        radius = np.sqrt(np.mean(np.where(inside, distance, 0.0) ** 2, axis=1))
        better = usable & (radius < best)
        best[better], normal_of_best[better] = radius[better], normal
        # second area moments of the hit polygon around its centroid: aspect ratio of the equivalent ellipse
        x, y = (distance[better] * np.cos(angle[:RAYS]), distance[better] * np.sin(angle[:RAYS]))
        x2, y2 = np.roll(x, -1, axis=1), np.roll(y, -1, axis=1)
        cross = x * y2 - x2 * y
        area = cross.sum(axis=1) / 2
        cx, cy = ((x + x2) * cross).sum(axis=1) / (6 * area), ((y + y2) * cross).sum(axis=1) / (6 * area)
        ixx = ((y**2 + y * y2 + y2**2) * cross).sum(axis=1) / 12 - area * cy**2
        iyy = ((x**2 + x * x2 + x2**2) * cross).sum(axis=1) / 12 - area * cx**2
        ixy = ((x * y2 + 2 * x * y + 2 * x2 * y2 + x2 * y) * cross).sum(axis=1) / 24 - area * cx * cy
        root = np.sqrt(((ixx - iyy) / 2) ** 2 + ixy**2)
        aspect[better] = np.sqrt(((ixx + iyy) / 2 + root) / np.maximum((ixx + iyy) / 2 - root, 1e-300))
        skipped += ~usable
        inside_rays += inside.sum(axis=1)
    hydraulic = (2 * aspect / (1 + aspect**2)) ** 0.25  # Poiseuille conductance of an ellipse vs the equal-area circle
    found = np.isfinite(best)
    return (
        np.where(found, best, np.nan),
        np.where(found, hydraulic, np.nan),
        normal_of_best,
        skipped,
        inside_rays / (RAYS * PLANES),
    )


def cut_radius(triangles: np.ndarray, centres: cKDTree, point: np.ndarray, normal: np.ndarray, reach: float) -> float:
    """Equal-area radius of the exact cut of the surface by a plane, over the region holding the point.

    The faces with a centre within `reach` of the point are cut; if the loop holding the point comes closer than
    0.7 reach to the edge of that ball, `reach` is doubled (at most four times).

    Args:
        triangles: (F, 3, 3) triangle corners in um.
        centres: KD-tree of the triangle centres.
        point: (3,) point in the plane, in um.
        normal: (3,) unit normal of the plane.
        reach: Starting radius of the ball of faces in um.

    Returns:
        sqrt(area / pi) in um of the innermost closed loop of the cut that holds the point, minus the loops nested
        directly inside it (holes); NaN when no closed loop holds the point.
    """
    for _ in range(5):
        near = centres.query_ball_point(point, reach)
        mesh = trimesh.Trimesh(triangles[near].reshape(-1, 3), np.arange(3 * len(near)).reshape(-1, 3))
        d = (mesh.vertices - point) @ normal
        edges = mesh.edges_unique
        crossing = (d[edges[:, 0]] >= 0) != (d[edges[:, 1]] >= 0)
        cut = crossing[mesh.faces_unique_edges]
        pairs = mesh.faces_unique_edges[cut.sum(axis=1) == 2][cut[cut.sum(axis=1) == 2]].reshape(-1, 2)
        used = np.unique(pairs)
        a, b = edges[used, 0], edges[used, 1]
        at = mesh.vertices[a] + (d[a] / (d[a] - d[b]))[:, None] * (mesh.vertices[b] - mesh.vertices[a]) - point
        u = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        flat = np.column_stack([at @ u, at @ np.cross(normal, u)])
        neighbours = [[] for _ in used]
        for i, j in np.searchsorted(used, pairs):
            neighbours[i].append(j)
            neighbours[j].append(i)
        loops, seen = [], np.zeros(len(used), bool)
        for start in range(len(used)):  # walk each closed chain of crossing points
            chain, previous = [start], -1
            while not seen[chain[-1]] and len(neighbours[chain[-1]]) == 2:
                seen[chain[-1]] = True
                step = [n for n in neighbours[chain[-1]] if n != previous]
                if not step:  # both neighbours are the point it came from: a degenerate two-point chain, not a loop
                    break
                previous = chain[-1]
                chain.append(step[0])
            if len(chain) > 3 and chain[-1] == start:
                loops.append(flat[chain[:-1]])
            seen[chain] = True

        def holds(loop: np.ndarray, q: np.ndarray) -> bool:
            """Even-odd test: is the 2-D point q inside the loop?"""
            x, y = loop[:, 0], loop[:, 1]
            x2, y2 = np.roll(x, -1), np.roll(y, -1)
            spans = (y > q[1]) != (y2 > q[1])
            return bool(np.sum(spans & (x + (q[1] - y) * (x2 - x) / np.where(spans, y2 - y, 1) > q[0])) % 2)

        area = lambda loop: (
            0.5 * abs(np.dot(loop[:, 0], np.roll(loop[:, 1], -1)) - np.dot(loop[:, 1], np.roll(loop[:, 0], -1)))
        )
        whole = len(near) == len(triangles)
        around = [loop for loop in loops if holds(loop, np.zeros(2))]
        if len(around) % 2 == 0:  # no loop holds the point (or it lies in a hole): maybe clipped by the ball
            if whole:
                return float("nan")
            reach *= 2
            continue
        outer = min(around, key=area)
        if np.linalg.norm(outer, axis=1).max() < 0.7 * reach or whole:
            depth = [sum(holds(other, loop[0]) for other in loops if other is not loop) for loop in loops]
            outer_depth = next(depth[k] for k, loop in enumerate(loops) if loop is outer)
            holes = [
                loop
                for k, loop in enumerate(loops)
                if loop is not outer and holds(outer, loop[0]) and depth[k] == outer_depth + 1
            ]
            return float(np.sqrt((area(outer) - sum(area(h) for h in holes)) / np.pi))
        reach *= 2
    return float("nan")


def fill_along_tree(xyz: np.ndarray, edges: np.ndarray, value: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Harmonic interpolation of the unknown values along the tree (edge weight 1 / length).

    On a run of unknown nodes between two known ones this is linear in arc length; towards an end it is constant.

    Args:
        xyz: (N, 3) node positions in um.
        edges: (E, 2) node index pairs of a connected tree.
        value: (N,) values; those of unknown nodes are ignored.
        known: (N,) True where the value is known; at least one node must be known.

    Returns:
        (N,) values, the known ones unchanged.

    Raises:
        ValueError: If no node is known.
    """
    if not known.any():
        raise ValueError("no node has a measured radius")
    if known.all():
        return value.copy()
    weight = 1.0 / np.maximum(np.linalg.norm(xyz[edges[:, 0]] - xyz[edges[:, 1]], axis=1), 1e-9)
    rows, cols = np.concatenate([edges[:, 0], edges[:, 1]]), np.concatenate([edges[:, 1], edges[:, 0]])
    adjacency = coo_matrix((np.concatenate([weight, weight]), (rows, cols)), shape=(len(xyz),) * 2).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    laplacian = (coo_matrix((degree, (range(len(xyz)), range(len(xyz))))) - adjacency).tocsr()
    unknown = np.flatnonzero(~known)
    out = value.astype(float).copy()
    rhs = -laplacian[unknown][:, np.flatnonzero(known)] @ value[known]
    out[unknown] = np.atleast_1d(spsolve(laplacian[unknown][:, unknown].tocsc(), rhs))
    return out


def main(argv: list[str] | None = None) -> dict:
    """Parse the command line, measure the radii, rebuild the tree with them and write the new folder.

    Args:
        argv: Command line arguments (None: sys.argv).

    Returns:
        The report written to radii_report.json.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tree", type=Path, help="tree folder made by swc_to_netflow.py and skeleton_to_csv.py")
    parser.add_argument("surface", type=Path, help="vessel surface (STL or any mesh trimesh reads), same um frame")
    parser.add_argument("--output-dir", type=Path, help="new folder (default: TREE_radii2 beside the tree folder)")
    parser.add_argument("--raw-swc", type=Path, help="raw SWC (default: the one named in tree.swc's first line)")
    parser.add_argument(
        "--keep-boundary-flows",
        action="store_true",
        help="keep the old boundary flows and RheolParams.dat (default: recompute them from the new radii)",
    )
    parser.add_argument(
        "--compare-surface", type=Path, help="also measure on this surface and report it per node (not used)"
    )
    parser.add_argument("--inlet-velocity-cm-s", type=float, default=3.4, help="as for swc_to_netflow.py")
    parser.add_argument("--outlet-pressure-mmhg", type=float, default=0.0, help="as for swc_to_netflow.py")
    parser.add_argument("--outlet-rule", choices=("murray", "pressure"), default="murray")
    parser.add_argument("--inlet-hematocrit", type=float, default=0.45, help="as for swc_to_netflow.py")
    parser.add_argument("--min-radius-um", type=float, default=6.0, help="as for swc_to_netflow.py")
    parser.add_argument("--median-window", type=int, default=5, help="as for swc_to_netflow.py")
    args = parser.parse_args(argv)
    tree, output = args.tree.resolve(), (args.output_dir or args.tree.parent / f"{args.tree.name}_radii2").resolve()
    if output == tree or tree in output.parents:
        parser.error("the output folder must not be the tree folder or inside it")
    if output.exists() and any(output.iterdir()):
        parser.error(f"{output} exists and is not empty; remove it or choose another --output-dir")
    swc_lines = (tree / "tree.swc").read_text(encoding="utf-8").splitlines()
    raw_path = args.raw_swc
    if raw_path is None:
        first = swc_lines[0]
        if not (first.startswith("# largest tree of ") and " converted by " in first):
            parser.error("tree.swc does not name its raw SWC in the first line; give --raw-swc")
        raw_path = Path(first[len("# largest tree of ") : first.rindex(" converted by ")])
        raw_path = raw_path if raw_path.is_absolute() or raw_path.exists() else WORKSPACE / raw_path
    options = {
        "inlet_velocity_cm_s": args.inlet_velocity_cm_s,
        "outlet_pressure_mmhg": args.outlet_pressure_mmhg,
        "inlet_hematocrit": args.inlet_hematocrit,
        "min_radius_um": args.min_radius_um,
        "median_window": args.median_window,
        "outlet_rule": args.outlet_rule,
    }

    # the old folder must come out of the old raw radii with these options
    raw_zyx, raw_radius, raw_parent = read_swc(raw_path)
    raw_xyz = raw_zyx[:, ::-1]
    old = netflow.Network.from_file(tree / "Network.dat")
    rebuilt, old_filtered, old_report = swc_tree_to_network(raw_xyz, raw_radius, raw_parent, **options)

    def same_network(net: netflow.Network, boundary_flows: bool) -> bool:
        """True if net equals the old Network.dat as written (6 decimals), boundary flows only when asked."""
        close = lambda x, y: np.shape(x) == np.shape(y) and np.allclose(x, y, rtol=0, atol=5.1e-7)
        return (
            np.array_equal(net.segnodname, old.segnodname)
            and np.array_equal(net.bcnodname, old.bcnodname)
            and np.array_equal(net.bctyp, old.bctyp)
            and close(net.cnode, old.cnode)
            and (not boundary_flows or close(net.bcprfl, old.bcprfl))
        )

    if not (same_network(rebuilt, True) and np.allclose(rebuilt.diam, old.diam, rtol=0, atol=5.1e-7)):
        parser.error(f"{tree / 'Network.dat'} is not what swc_to_netflow.py makes from {raw_path} with {options}")

    # measure at the tree's nodes (tree.swc rows = Network.dat node names)
    tree_zyx, _, tree_parent = read_swc(tree / "tree.swc")
    xyz = tree_zyx[:, ::-1]
    child = np.flatnonzero(tree_parent >= 0)
    edges = np.column_stack([child, tree_parent[child]])
    leaf = np.bincount(edges.ravel(), minlength=len(xyz)) == 1

    def measure(path: Path, audit: bool = True) -> tuple[np.ndarray, ...]:
        """plane_radii on the surface at path, plus the exact cut radius in each chosen plane (the audit).

        Args:
            path: The surface file.
            audit: Also cut the surface exactly in each chosen plane.

        Returns:
            The outputs of plane_radii followed by the (N,) exact cut radius in um (NaN at leaves, unmeasured nodes
            and without audit).
        """
        mesh = trimesh.load(path, process=False, force="mesh")
        volume = ncollpyde.Volume(np.asarray(mesh.vertices), np.asarray(mesh.faces), validate=False)
        result = plane_radii(volume, xyz, float(np.linalg.norm(np.ptp(mesh.bounds, axis=0))))
        del volume
        exact = np.full(len(xyz), np.nan)
        if not audit:
            return (*result, exact)
        triangles = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
        del mesh
        centres = cKDTree(triangles.mean(axis=1))
        for i in np.flatnonzero(np.isfinite(result[0]) & ~leaf):
            exact[i] = cut_radius(triangles, centres, xyz[i], result[2][i], max(4 * result[0][i], 50.0))
        return (*result, exact)

    ray, hydraulic, normal, skipped, inside_share, exact = measure(args.surface)
    compared = np.full(len(xyz), np.nan)
    if args.compare_surface:
        compared = measure(args.compare_surface, audit=False)[0]
    measured = ray
    known = np.isfinite(measured) & ~leaf
    if known.sum() < len(xyz) / 2:
        raise SystemExit(f"only {known.sum()} of {len(xyz)} nodes measurable: is {args.surface} wound inward?")
    new_tree_raw = fill_along_tree(xyz, edges, measured, known)

    # put them on the raw skeleton's nodes (a node merged from a zero-length edge gets the value of its position)
    distance, row = cKDTree(xyz).query(raw_xyz)
    on_tree = distance <= 1e-5
    new_raw = np.where(on_tree, new_tree_raw[row], np.nan)
    old_raw_of_tree = np.full(len(xyz), np.nan)
    np.fmax.at(old_raw_of_tree, row[on_tree], raw_radius[on_tree])
    network, new_filtered, new_report = swc_tree_to_network(raw_xyz, new_raw, raw_parent, **options)
    if not (len(np.unique(row[on_tree])) == len(xyz) and same_network(network, False)):
        raise SystemExit("the rebuilt tree differs from the old one in more than radii (a bug: please report)")

    # write: start from the old files and change only radii, diameters and (recompute) boundary flows
    output.mkdir(parents=True, exist_ok=True)
    old_bcprfl = old.bcprfl.copy()
    rheology = netflow.RheolParams.from_file(tree / "RheolParams.dat")
    old_qtol, new_qtol = rheology.qtol, 1e-6 * new_report["inlet_flow"]
    old.diam = network.diam
    if args.keep_boundary_flows:
        shutil.copyfile(tree / "RheolParams.dat", output / "RheolParams.dat")
    else:
        if not np.isclose(old_qtol, 1e-6 * old_report["inlet_flow"], rtol=1e-12):
            raise SystemExit("RheolParams.dat's flow tolerance is not 1e-6 of the inflow; use --keep-boundary-flows")
        old.bcprfl = network.bcprfl
        rheology.qtol = new_qtol
        rheology.to_file(output / "RheolParams.dat")
    old.to_file(output / "Network.dat")
    shutil.copyfile(tree / "ContourParams.dat", output / "ContourParams.dat")
    rows = [line for line in swc_lines if line.strip() and not line.startswith("#")]
    if len(rows) != len(new_filtered):
        raise SystemExit("tree.swc has a different number of nodes than Network.dat")
    patched, k = [], 0
    for line in swc_lines:
        if line.strip() and not line.startswith("#"):
            tokens = line.split(" ")
            tokens[5] = f"{new_filtered[k]:.6f}"
            line, k = " ".join(tokens), k + 1
        patched.append(line)
    (output / "tree.swc").write_text("\n".join(patched) + "\n", encoding="utf-8")
    ids = np.loadtxt(output / "tree.swc", comments="#", ndmin=2)[:, 0].astype(np.int64)
    zyx, radius, parent = read_swc(output / "tree.swc")
    tables = skeleton_tables(ids, zyx[:, ::-1], radius, parent, netflow.Network.from_file(output / "Network.dat"))
    for name, table in zip(("tree.nodes.csv", "tree.segments.csv"), tables):
        with open(output / name, "w", encoding="utf-8", newline="") as handle:
            csv.writer(handle, lineterminator="\n").writerows(table)

    # report
    old_diameter = netflow.Network.from_file(tree / "Network.dat").diam
    new_diameter = netflow.Network.from_file(output / "Network.dat").diam
    stats = lambda x: dict(zip((f"p{p}" for p in PERCENTILES), np.nanpercentile(x, PERCENTILES).round(4).tolist()))
    unmeasured = ~known & ~leaf
    report = {
        "method": "smallest ray equal-area radius sqrt(mean d^2) over planes through the node (normals over a"
        " hemisphere; the exact cut in the chosen plane is reported as an audit only); leaves and unmeasurable"
        " nodes interpolated along the tree; then"
        " swc_to_netflow's running median and floor (see the docstring of scripts/recompute_tree_radii.py)",
        "inputs": {
            "tree": str(tree),
            "surface": str(args.surface.resolve()),
            "compare_surface": str(args.compare_surface.resolve()) if args.compare_surface else None,
            "raw_swc": str(Path(raw_path).resolve()),
        },
        "surface_meaning": "outer wall of the vessels as hand-segmented (owner's decision of 2026-11-30), not the lumen",
        "parameters": {
            "rays": RAYS,
            "planes": PLANES,
            "retry_rotations_rad": list(RETRY_ROTATIONS),
            "boundary_flows": "kept" if args.keep_boundary_flows else "recomputed",
            **options,
        },
        "counts": {
            "nodes": len(xyz),
            "measured": int(known.sum()),
            "filled_from_neighbours": int((~known).sum()),
            "filled_leaves": int(leaf.sum()),
            "filled_outside_surface": int((unmeasured & (inside_share < 0.5)).sum()),
            "filled_rays_leave_surface_in_every_plane": int((unmeasured & (inside_share >= 0.5)).sum()),
            "measured_with_planes_left_out": int((known & (skipped > 0)).sum()),
            "audit_no_closed_cut_holds_the_node": int((known & ~np.isfinite(exact)).sum()),
            "audit_ray_and_cut_differ_over_5_percent": int((known & (np.abs(ray / exact - 1) > 0.05)).sum()),
            "raised_to_minimum_old": old_report["raised_to_minimum"],
            "raised_to_minimum_new": new_report["raised_to_minimum"],
        },
        "summary": {
            "new_over_old_raw_radius": stats(new_tree_raw[old_raw_of_tree > 0] / old_raw_of_tree[old_raw_of_tree > 0]),
            "old_raw_radius_zero": int(np.sum(old_raw_of_tree == 0)),
            "new_over_old_radius": stats(new_filtered / old_filtered),
            "old_diameter_um": stats(old_diameter),
            "new_diameter_um": stats(new_diameter),
            "new_over_old_diameter": stats(new_diameter / old_diameter),
            "resistance_new_over_old": stats((old_diameter / new_diameter) ** 4),
            "compare_surface_over_surface_radius": (
                stats(compared[known] / measured[known]) if args.compare_surface else None
            ),
            "ray_over_exact_radius": stats(ray[known] / exact[known]),
            "hydraulic_over_equal_area_radius": stats(hydraulic[known]),
            "conductance_hydraulic_over_equal_area": stats(hydraulic[known] ** 4),
            "boundary": {
                name: {
                    "inflow_nl_min": float(flows[flows > 0].sum()),
                    "outlet_outflow_nl_min_min_max": [float(-flows[flows < 0].max()), float(-flows[flows < 0].min())],
                    "qtol_nl_min": qtol,
                }
                for name, flows, qtol in (
                    ("old", old_bcprfl[old.bctyp != 0], old_qtol),
                    ("recomputed", network.bcprfl[network.bctyp != 0], new_qtol),
                    ("kept", old_bcprfl[old.bctyp != 0], old_qtol),
                )
            }
            | {"written": "kept" if args.keep_boundary_flows else "recomputed"},
            "inlet_tip_diameter_um": {"old": old_report["inlet_tip_diameter"], "new": new_report["inlet_tip_diameter"]},
        },
        "nodes": {
            "node_id": ids.tolist(),
            "old_raw_radius_um": old_raw_of_tree.round(6).tolist(),
            "new_raw_radius_um": new_tree_raw.round(6).tolist(),
            "measured": known.tolist(),
            "leaf": leaf.tolist(),
            "cut_radius_um": [None if not np.isfinite(r) else round(float(r), 6) for r in exact],
            "ray_radius_um": [None if not np.isfinite(r) else round(float(r), 6) for r in ray],
            "plane_normal": normal.round(4).tolist(),
            "hydraulic_radius_um": [
                None if not k else round(float(r * f), 6) for k, r, f in zip(known, measured, hydraulic)
            ],
            "compare_surface_radius_um": [None if not np.isfinite(r) else round(float(r), 6) for r in compared],
            "old_radius_um": old_filtered.round(6).tolist(),
            "new_radius_um": new_filtered.round(6).tolist(),
        },
    }
    (output / "radii_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    counts, summary = report["counts"], report["summary"]
    print(
        f"wrote {output}: {counts['measured']} of {counts['nodes']} nodes measured, "
        f"{counts['filled_from_neighbours']} filled ({counts['filled_leaves']} leaves, "
        f"{counts['filled_outside_surface']} outside the surface, "
        f"{counts['filled_rays_leave_surface_in_every_plane']} with rays leaving the surface in every plane)"
    )
    print(f"new / old radius: {summary['new_over_old_radius']}")
    print(f"resistance new / old: {summary['resistance_new_over_old']}")
    print(f"boundary: {summary['boundary']}")
    return report


if __name__ == "__main__":
    main()
