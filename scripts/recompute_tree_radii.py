#!/usr/bin/env python3
"""Recompute the radii of a NetFlow tree folder from its vessel surface and write them into a new folder.

Why: the raw radii of the skeleton (scripts/visualize_top_bodies_skeleton_hover.py) come from skeletor's
get_radius_ray with aggregate="mean", projection="sphere": the mean first-hit distance of rays cast in all
directions, about pi/2 times the radius of a tube.

Measure. The radius wanted is that of the vessel's cross-section perpendicular to its axis; for a cross-section that is
not round, the radius of the circle with the same area. From each tree node RAYS rays are cast in each of PLANES planes
through the node (normals spread evenly over a hemisphere, about 10 degrees apart). The radius of a plane is the
equal-area radius sqrt(mean d^2) of the first-hit distances d, which is exact for any cross-section that is star-shaped
around the node, also when the node is off-centre or the cross-section is elliptic. The node's radius is the smallest
over the planes: a plane that is not perpendicular to the vessel cuts a larger section. The skeleton's own direction is
not used, because it is often far off (on the hand-traced optic nerve tree the best plane is more than 25 degrees from
it at a fifth of the nodes, and there the plane perpendicular to the skeleton cuts a strip along the vessel). A point
near a curved wall can find a plane that shaves a sliver off the wall and read too small (0.4 to 0.9 of the radius in a
bend), so every measured point is first moved across its vessel towards the middle (recentred_radii): only across, never
along the vessel (its direction from the tree), because along it the point would drift towards the larger vessel next to
a junction; branch points and leaves are not moved. A move that would leave the surface (it can overshoot a thin vessel)
is retried shorter, and a point that starts just outside the surface (the straight line between two nodes leaves a
curved vessel) is first stepped inside across its vessel, so that narrow places keep their reading; a node stepped
inside must reach its tree neighbours without crossing a wall. The tree's node positions are not changed; the shift is
reported. A known limit: the moves are across the skeleton's direction, which is more than 25 degrees off the vessel's
axis at about a tenth of the hand-traced tree's nodes; there moves can wander and points in a narrowing or next to a
junction are lost or read off. A second pass with directions from the recentred positions of the neighbouring points was
tried and did not converge (the positions carry the error of the direction they were found with), so it is not used.

Other known limits of the measure. The minimum over the planes reads a little low on rough walls (10 % rms roughness at
a wavelength of one radius: -1.8 % median; 20 %: -4.9 %). And the stored radius is the equal-area radius, not the
hydraulic one: for a cut that is not round, the circle with the same Poiseuille conductance is smaller (on the
hand-traced tree by a median 1 %, conductance overstated by a median 4 %, p10 13 %). That is deliberate, because the
diameter also sets the vessel's volume and wall area in the oxygen model; the hydraulic radius is reported per node.

Segments. A segment's diameter is not taken from its two end nodes: on the hand-traced tree the vessel between two nodes
(about 90 um, three radii, apart) varies by a median factor of 1.19 and narrows where both nodes miss it. SEGMENT_POINTS
points inside each segment are measured (started on the straight line between the nodes, stepped inside if that line
left the vessel, recentred across the segment). An inside point counts only if no wall lies between it and its segment
(it can start in a neighbouring vessel where the segment curves away from its straight line). The stored diameter is
twice the mean radius along the segment: the trapezoid mean of the readings (the two end nodes at half weight, the
inside points at full weight), floored at the pipeline's minimum radius; with fewer than MIN_INSIDE counted points the
segment keeps the node rule. The mean, not the hydraulic (r^-4) mean, is stored for three reasons. (1) The oxygen
solvers use the diameter as geometry (wall resistance, exchange surface, where the vessel lies), and none of them reads
pressures; the boundary conditions written here (outlet rule murray) are flows at every tip but one, so with hematocrit
splitting off (phase separation off) the segment flows follow from conservation and do not depend on the radii; with the
pressure outlet rule, or with phase separation on, they would. (2) For geometry the r^-4 mean is the wrong average: a
segment reading 42, 41, 25, 14, 8 and 18 um would get 12 um and lose half its wall. (3) The r^-4 mean cannot be measured
reliably on this surface: it is set by single readings, and a point in a pocket or a corner of a wide vessel reads as
small as a real thin stretch (the inlet pressure of the tree moved between 113 and 158 mmHg with a handful of such
points). Pressures computed from the stored diameters therefore understate the resistance of segments with a narrow
place. The hydraulic radius, (weighted mean of r^-4)^(-1/4) over the same readings, is reported per segment as an
estimate that is dominated by single readings.

Audit. For every measured node the exact cut of the surface by the chosen plane (chained through the mesh edges; the
region holding the node, minus its holes) is reported beside the stored ray radius, with the count of nodes where the
two differ by more than 5 %. It is not stored, because a difference means one of two things. Mostly the rays are
lower because a neighbouring vessel merges with the node's vessel in that plane at a narrow neck: the rays stop at the
neck and read the vessel's own section, the cut takes both, so the rays are right (on the hand-traced tree the
differing nodes read lower, up to a cut 5 times the ray radius; the count is in the report). Rarely the cut itself
is not star-shaped around the node (a deep waist with the node in one lobe): then the rays read up to 10 to 15 % low
and the cut is right (3 of 468 sampled nodes below 0.95).

A ray counts only when its first hit is an inside face of the surface (outward-wound normals); a ray that misses or
skims a mesh edge is cast again, rotated by a milliradian. A plane with a ray that does not count is left out (the ray
left through a hole or an open end of the surface). A node is not measured when no plane is left (counted as outside the
surface when fewer than half of all its rays hit an inside face, else as leaking through holes in every plane, or as
lost when a recentring move took it out of the surface, as having left its vessel when it ended more than MAX_SHIFT
radii from its start, or as stepped into another vessel when a node stepped inside cannot reach its tree neighbours
without crossing a wall), and tree ends (leaves) are never measured: a leaf lies at or near the end of its vessel, where
a plane through it can shave a sliver off the end and read almost 0. These nodes get their radius by harmonic
interpolation along the tree, linear in arc length between measured nodes along a segment and constant from the last
measured node towards an end; all of them are counted in the report.

Pipeline. The tree folder was made by scripts/swc_to_netflow.py from a raw SWC skeleton (named in the first line of
tree.swc) and scripts/skeleton_to_csv.py. The new radii replace the raw radii of the tree's nodes, and the same code
runs again: swc_to_netflow.swc_tree_to_network (largest tree, or with --inlet-xyz-um the trees holding the inlet
points the folder was made with, one inlet each; running median along branches, radius floor, segment diameter = sum
of the end radii, boundary conditions) and skeleton_to_csv.skeleton_tables; then the segment diameters are replaced
as above (--segment-points 0 keeps the pipeline's). The new tree uses --new-median-window (default 1, no running
median: the new radii have no sphere-ray noise to smooth, and a median of 5 moves a third of the nodes by more than
10 % away from the surface). Before anything is written, the old Network.dat is rebuilt from the old raw radii with
--median-window and the other options (inlet points included); if it does not match, the script stops. It also stops
before the measurement if two nodes of tree.swc share a position (the raw nodes are matched to the tree's by position)
or a tree has only leaves (only inner nodes are measured), and after it if no node of a tree was measured.

Boundary conditions. The inflow (inlet velocity times the inlet tip area) and the Murray outlet shares depend on the tip
radii (medians over the terminal branches), taken from the measured nodes of each terminal branch only: a filled value
(the leaf, a node filled from the branch point) is used only where a branch has no measured node (counted in the
report); swc_to_netflow runs a second time with the other values dropped to give these boundary conditions. By default
they are derived from the new radii as the old pipeline did, together with the flow tolerance of RheolParams.dat (1e-6
of the inflow; with several trees of the smallest inflow); --keep-boundary-flows keeps the old boundary rows and
RheolParams.dat. The report gives inflow (summed over the trees), outlet flow range and tolerance of old, recomputed
and kept side by side (no outlet flow range when every outlet is held at a pressure), and per tree its inlet node,
tip diameter and inflow, old and new.

The surface is taken as the outer wall of the vessels (the hand segmentation, by the owner's decision of 2026-11-30),
so the radii are outer radii, not lumen radii. --compare-surface measures a second surface (for example a decimated
copy) and reports its radii per node without using them.

Output folder (default: the tree folder's name + "_radii2", beside it; it must not exist or be empty, and it is never
the tree folder): Network.dat, RheolParams.dat, ContourParams.dat (copied), tree.swc, tree.nodes.csv, tree.segments.csv
in the formats of the old ones, with only radii, diameters and (unless kept) the boundary flows and flow tolerance
changed (and the radius note in tree.swc's header), and radii_report.json (method, parameters, per-node and per-segment
readings, counts, summary). Which file holds what: the node radii are in tree.swc and tree.nodes.csv; the segment
diameters in Network.dat and tree.segments.csv (they are not the sums of the node radii); the tip diameters, and from
them the inflow and the outlet shares, come from the measured node radii of the terminal branches (see Boundary
conditions). skeleton_to_csv.py run on the new tree.swc without --network would rebuild node-rule diameters, not these.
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
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from scripts.skeleton_to_csv import skeleton_tables
from scripts.swc_to_netflow import read_swc, swc_tree_to_network

RAYS, PLANES = 64, 200
_z = 1 - (np.arange(PLANES) + 0.5) / PLANES  # upper half of a Fibonacci sphere of 2 * PLANES points
_phi = np.pi * (1 + np.sqrt(5)) * np.arange(PLANES)
NORMALS = np.column_stack([np.sqrt(1 - _z**2) * np.cos(_phi), np.sqrt(1 - _z**2) * np.sin(_phi), _z])
RETRY_ROTATIONS = (1e-3, -2e-3)  # radians, for rays along a mesh edge
MOVES, MOVE_TOLERANCE, DAMPING, MAX_SHIFT = 8, 0.05, (1.0, 0.5, 0.25, 0.125), 1.5  # recentring (recentred_radii)
SEGMENT_POINTS, MIN_INSIDE = 5, 3  # points inside a segment; fewer readings inside: the node rule
PERCENTILES = (1, 10, 50, 90, 99)


def plane_radii(
    volume: ncollpyde.Volume, xyz: np.ndarray, max_length: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
        (N,) number of planes left out because a ray did not count, (N,) fraction of all rays whose first hit
        is an inside face (below 0.5: the node lies outside the surface; a node beyond an open end still sees some
        inside faces through the opening), and (N, 3) mean over the usable planes of the centroid of the region the
        rays see in the plane, relative to the node, in um (NaN with the radius).
    """
    best, normal_of_best, aspect = np.full(len(xyz), np.inf), np.zeros((len(xyz), 3)), np.ones(len(xyz))
    centre_sum = np.zeros((len(xyz), 3))
    skipped, inside_rays = np.zeros(len(xyz), int), np.zeros(len(xyz), int)
    ray_angle = 2 * np.pi * np.arange(RAYS) / RAYS
    angle = np.tile(ray_angle, len(xyz))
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
        # area moments of the polygon of the ray hits (rows of usable planes): centroid and equivalent ellipse
        x, y = distance[usable] * np.cos(ray_angle), distance[usable] * np.sin(ray_angle)
        x2, y2 = np.roll(x, -1, axis=1), np.roll(y, -1, axis=1)
        cross = x * y2 - x2 * y
        area = cross.sum(axis=1) / 2
        cx, cy = ((x + x2) * cross).sum(axis=1) / (6 * area), ((y + y2) * cross).sum(axis=1) / (6 * area)
        centre_sum[usable] += cx[:, None] * a + cy[:, None] * b
        ixx = ((y**2 + y * y2 + y2**2) * cross).sum(axis=1) / 12 - area * cy**2
        iyy = ((x**2 + x * x2 + x2**2) * cross).sum(axis=1) / 12 - area * cx**2
        ixy = ((x * y2 + 2 * x * y + 2 * x2 * y2 + x2 * y) * cross).sum(axis=1) / 24 - area * cx * cy
        root = np.sqrt(((ixx - iyy) / 2) ** 2 + ixy**2)
        better = usable & (radius < best)
        in_usable = better[usable]
        best[better], normal_of_best[better] = radius[better], normal
        aspect[better] = np.sqrt(
            ((ixx + iyy) / 2 + root)[in_usable] / np.maximum(((ixx + iyy) / 2 - root)[in_usable], 1e-300)
        )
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
        np.where(found[:, None], centre_sum / np.maximum(PLANES - skipped, 1)[:, None], np.nan),
    )


def step_inside(
    volume: ncollpyde.Volume, xyz: np.ndarray, along: np.ndarray, reach: np.ndarray, max_length: float
) -> np.ndarray:
    """Positions inside the surface for points that lie outside it: across the vessel, at the nearest wall.

    Rays are cast from each point in the plane perpendicular to its vessel direction; the nearest wall entered within
    `reach` is crossed, and the point is placed half way between that entry and the exit on the far side, so it lies
    inside the vessel's section, not on its wall.

    Args:
        volume: The surface (outward-wound triangles) as an ncollpyde volume.
        xyz: (N, 3) points outside the surface, in um.
        along: (N, 3) unit direction of the vessel at each point.
        reach: (N,) largest distance to the wall, in um.
        max_length: Ray length in um.

    Returns:
        (N, 3) positions inside the surface (NaN where no wall is entered within reach, or `along` is 0).
    """
    directed = np.linalg.norm(along, axis=1) > 0  # without a direction there is no plane to search in: no step
    along = np.where(directed[:, None], along, [[0, 0, 1.0]])
    a = np.cross(along, np.where(np.abs(along[:, [0]]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(along, a)
    angle = 2 * np.pi * (np.arange(RAYS) + 0.5) / RAYS
    direction = (np.cos(angle)[None, :, None] * a[:, None] + np.sin(angle)[None, :, None] * b[:, None]).reshape(-1, 3)
    source = np.repeat(xyz, RAYS, axis=0)
    hit, location, backface = volume.intersections(source, source + max_length * direction)
    hit, location = hit.astype(np.int64), np.reshape(location, (-1, 3))
    entry = np.full(len(source), np.inf)
    entering = ~backface  # from outside the first wall met is an outside face
    entry[hit[entering]] = np.linalg.norm(location[entering] - source[hit[entering]], axis=1)
    entry = entry.reshape(-1, RAYS)
    best = np.argmin(entry, axis=1)
    distance = entry[np.arange(len(xyz)), best]
    out = np.full_like(np.asarray(xyz, float), np.nan)
    use = np.flatnonzero((distance <= reach) & directed)
    if not len(use):
        return out
    ray = direction.reshape(-1, RAYS, 3)[use, best[use]]
    enter = xyz[use] + (distance[use, None] + 1e-3) * ray
    hit, location, backface = volume.intersections(enter, enter + max_length * ray)
    hit, location = hit.astype(np.int64), np.reshape(location, (-1, 3))
    inner = hit[backface]
    out[use[inner]] = (enter[inner] + location[backface]) / 2
    return out


def recentred_radii(
    volume: ncollpyde.Volume,
    xyz: np.ndarray,
    along: np.ndarray,
    max_length: float,
    reach: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """plane_radii after moving each point across its vessel towards the middle.

    A point near a curved wall finds a plane that shaves a sliver off the wall and reads too small (0.4 to 0.9 of the
    radius in a bend). Each point is therefore moved by the mean centroid of plane_radii with its component along the
    vessel removed (`along`, from the tree), and measured again, until that move is under MOVE_TOLERANCE of the radius,
    at most MOVES times. Moves along the vessel are not allowed because next to a junction they drift towards the larger
    vessel; points without a direction (branch points, leaves) are not moved. (The centroid in the chosen plane alone
    does not work: in a sliver it lies next to the point.) The mean centroid leans on the long strips cut by planes
    along the vessel, so in a thin vessel the move can overshoot the far wall: a move that leaves the surface, or
    crosses a wall on its way, is retried at DAMPING fractions of its length; a point is lost (no reading) only when
    none of them stays inside. The distance moved is limited only against the final reading: a point 0.9 radii off the
    axis of a bend first reads about 0.55 to 0.7 radii and must move 0.9, while a point that ends more than MAX_SHIFT
    final radii from where it started has left its vessel (it wandered through a wide region) and gets no reading. With
    `reach`, a point that lies outside the surface (a straight line between two nodes leaves a curved vessel; the
    skeleton comes from a smaller, decimated surface) is first stepped inside across its vessel (step_inside) if a wall
    lies within reach.

    Args:
        volume: The surface (outward-wound triangles) as an ncollpyde volume.
        xyz: (N, 3) start positions in um.
        along: (N, 3) unit direction of the vessel at each point (rows of zeros: the point is not moved).
        max_length: Ray length in um.
        reach: Optional (N,) distance in um within which a point outside the surface may step inside.

    Returns:
        radius, hydraulic factor, plane normal, planes left out and inside share as for plane_radii (of the reading
        kept; the last two of the first reading), (N, 3) step inside the surface in um (0 where the point was
        inside), (N, 3) shift of the
        point in um, and (N,) status: 0 settled (moved or not), 1 still moving after MOVES moves (the last reading
        kept), 2 lost (no damped move stayed inside: no reading), 3 left its vessel (moved, after any step inside,
        more than MAX_SHIFT times its final reading: no reading), -1 no reading at the start.
    """
    xyz = np.asarray(xyz, float)
    along = np.asarray(along, float)
    first = list(plane_radii(volume, xyz, max_length))
    point = xyz.copy()
    entry = np.zeros_like(xyz)
    if reach is not None:
        outside = np.flatnonzero(~np.isfinite(first[0]) & (np.linalg.norm(along, axis=1) > 0))
        if len(outside):
            inner = step_inside(volume, xyz[outside], along[outside], np.asarray(reach, float)[outside], max_length)
            found = np.flatnonzero(np.isfinite(inner[:, 0]))
            again = plane_radii(volume, inner[found], max_length)
            read = found[np.isfinite(again[0])]
            for k in range(6):
                first[k][outside[read]] = again[k][np.isfinite(again[0])]
            point[outside[read]] = inner[read]
            entry[outside[read]] = inner[read] - xyz[outside[read]]
    radius, hydraulic, normal, centre = first[0].copy(), first[1].copy(), first[2].copy(), first[5].copy()
    status = np.where(np.isfinite(radius), 1, -1)
    moving = np.isfinite(radius) & (np.linalg.norm(along, axis=1) > 0)
    status[np.isfinite(radius) & ~moving] = 0
    for step in range(MOVES + 1):
        c = np.nan_to_num(centre)
        across = c - np.sum(c * along, axis=1, keepdims=True) * along
        settled = moving & (np.linalg.norm(across, axis=1) < MOVE_TOLERANCE * radius)
        status[settled], moving = 0, moving & ~settled
        if step == MOVES or not moving.any():
            break
        index = np.flatnonzero(moving)
        accepted = np.zeros(len(index), bool)
        for fraction in DAMPING:
            todo = np.flatnonzero(~accepted)
            if not len(todo):
                break
            trial = point[index[todo]] + fraction * across[index[todo]]
            again = plane_radii(volume, trial, max_length)
            crossed = np.zeros(len(todo), bool)
            crossed[volume.intersections(point[index[todo]], trial)[0].astype(np.int64)] = True
            ok = np.isfinite(again[0]) & ~crossed
            keep = index[todo[ok]]
            radius[keep], hydraulic[keep], normal[keep] = again[0][ok], again[1][ok], again[2][ok]
            centre[keep], point[keep] = again[5][ok], trial[ok]
            accepted[todo[ok]] = True
        gone = index[~accepted]
        radius[gone], hydraulic[gone], point[gone], status[gone], moving[gone] = np.nan, np.nan, xyz[gone], 2, False
    far = np.isfinite(radius) & (np.linalg.norm(point - xyz - entry, axis=1) > MAX_SHIFT * radius)  # after any step in
    radius[far], hydraulic[far], point[far], status[far] = np.nan, np.nan, xyz[far], 3
    return radius, hydraulic, normal, first[3], first[4], entry, point - xyz, status


def segment_radii(
    volume: ncollpyde.Volume,
    xyz: np.ndarray,
    pairs: np.ndarray,
    end_radius: np.ndarray,
    points: int,
    floor: float,
    max_length: float,
) -> dict[str, np.ndarray]:
    """Radius of each segment from cuts along it: the mean radius along it (stored), and the hydraulic one (reported).

    `points` points are placed on the straight line between the end nodes (at k / (points + 1)) and recentred across
    the segment's direction (recentred_radii; a point outside the surface is first stepped inside if a wall lies
    within the smaller end radius). A point counts only if it is connected to its own segment: the straight line
    from where it started (on the chord, or where it was stepped inside) to where the previous counted point started
    (or the start node; and, walking back, to the next counted point or the end node) crosses no wall, so a point that
    started in a neighbouring vessel is dropped. Its own moves never cross a wall (recentred_radii), and the check uses
    the start positions because after their moves two points can sit on either side of a narrowing's wall.
    The radius is the mean of the readings over the two ends (end_radius, weight 1/2, trapezoid rule) and the counted
    points inside (weight 1); the hydraulic radius, the uniform tube with the same Poiseuille resistance, is
    (weighted mean of r^-4)^(-1/4) over the same readings. With fewer than MIN_INSIDE counted points the segment falls
    back to the node rule (r_a + r_b) / 2 for both. Both are raised to `floor`.

    Args:
        volume: The surface as an ncollpyde volume.
        xyz: (N, 3) node positions in um.
        pairs: (S, 2) node indices of the segments.
        end_radius: (N,) node radii in um used at the segment ends.
        points: Number of points inside each segment, at least 1.
        floor: Smallest segment radius in um (the pipeline's minimum radius).
        max_length: Ray length in um.

    Returns:
        Arrays over the segments: "radius" (the mean radius or the node rule, floored), "hydraulic" (the hydraulic
        radius or the node rule, floored), "floored" (True where the floor applied to "radius"), "min", "max" (over
        the readings used, ends included), "inside" (counted points),
        "segment_rule" (False where the node rule was used), and over the inside points (S, points): "inside_radius"
        (NaN where not counted), "inside_status" (as recentred_radii), "inside_stepped" (stepped inside from outside
        the surface), "disconnected" (a reading that was dropped because a wall lies between it and its segment).
    """
    fraction = np.arange(1, points + 1) / (points + 1)
    start, end = xyz[pairs[:, 0]], xyz[pairs[:, 1]]
    direction = end - start
    direction = direction / np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
    where = start[:, None] + fraction[None, :, None] * (end - start)[:, None]
    reach = np.repeat(np.minimum(end_radius[pairs[:, 0]], end_radius[pairs[:, 1]]), points)
    found = recentred_radii(volume, where.reshape(-1, 3), np.repeat(direction, points, axis=0), max_length, reach)
    inside = found[0].reshape(-1, points)
    started = (where.reshape(-1, 3) + found[5]).reshape(-1, points, 3)

    def connected(order: range, anchor: np.ndarray) -> np.ndarray:
        """(S, points) True where the line from the point to the previous counted one (or the anchor) is clear."""
        ok = np.zeros(inside.shape, bool)
        previous = anchor.copy()
        for k in order:
            test = np.flatnonzero(np.isfinite(inside[:, k]))
            hit = volume.intersections(previous[test], started[test, k])[0].astype(np.int64)
            clear = np.ones(len(test), bool)
            clear[hit] = False
            ok[test[clear], k] = True
            previous[test[clear]] = started[test[clear], k]
        return ok

    linked = connected(range(points), start) | connected(range(points - 1, -1, -1), end)
    disconnected = np.isfinite(inside) & ~linked
    inside = np.where(linked, inside, np.nan)
    readings = np.column_stack([end_radius[pairs[:, 0]], inside, end_radius[pairs[:, 1]]])
    weight = np.where(np.isfinite(readings), np.r_[0.5, np.ones(points), 0.5], 0.0)
    r_ref = (np.nansum(weight * readings**-4.0, axis=1) / weight.sum(axis=1)) ** -0.25
    mean = np.nansum(weight * readings, axis=1) / weight.sum(axis=1)
    count = np.isfinite(inside).sum(axis=1)
    rule = count >= MIN_INSIDE
    node_rule = (end_radius[pairs[:, 0]] + end_radius[pairs[:, 1]]) / 2
    radius = np.where(rule, mean, node_rule)
    return {
        "radius": np.maximum(radius, floor),
        "hydraulic": np.maximum(np.where(rule, r_ref, node_rule), floor),
        "floored": radius < floor,
        "min": np.nanmin(readings, axis=1),
        "max": np.nanmax(readings, axis=1),
        "inside": count,
        "segment_rule": rule,
        "inside_radius": inside,
        "inside_status": found[7].reshape(-1, points),
        "inside_stepped": (np.linalg.norm(found[5], axis=1) > 0).reshape(-1, points),
        "disconnected": disconnected,
    }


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


def stepped_node_connected(
    volume: ncollpyde.Volume,
    xyz: np.ndarray,
    node: int,
    start: np.ndarray,
    neighbours: list[int],
    reach: float,
    points: int,
    max_length: float,
) -> bool:
    """Whether a node that was stepped inside the surface landed in its own vessel.

    The same kind of check as for segment points: the node is connected if the straight line from where it was placed
    to the first point towards one of its tree neighbours (at 1 / (points + 1) of the edge; stepped inside like a
    segment point if it lies outside) crosses no wall.

    Args:
        volume: The surface as an ncollpyde volume.
        xyz: (N, 3) node positions in um.
        node: Index of the node.
        start: (3,) where the node was placed inside the surface, in um.
        neighbours: Indices of its tree neighbours.
        reach: Largest step inside for the points towards the neighbours, in um.
        points: Number of points per segment (the first lies at 1 / (points + 1)).
        max_length: Ray length in um.

    Returns:
        True if a line to one of the neighbours' first points crosses no wall.
    """
    for other in neighbours:
        chord = xyz[other] - xyz[node]
        target = (xyz[node] + chord / (points + 1))[None]
        if not np.isfinite(plane_radii(volume, target, max_length)[0][0]):
            target = step_inside(volume, target, (chord / np.linalg.norm(chord))[None], np.array([reach]), max_length)
        if np.isfinite(target).all() and not len(volume.intersections(start[None], target)[0]):
            return True
    return False


def tip_values(edges: np.ndarray, value: np.ndarray, known: np.ndarray) -> tuple[np.ndarray, int]:
    """The node values the tip diameters, and so the inflow and the outlet shares, are taken from.

    swc_to_netflow takes a tip's diameter as twice the median of the finite values over its terminal branch (the leaf
    up to, not including, the node where the branch meets the tree). Measured values only are given there: on a
    terminal branch with a measured node the others (the leaf itself, nodes filled from neighbours) become NaN; a
    branch without one keeps its filled values.

    Args:
        edges: (E, 2) node index pairs of the tree.
        value: (N,) node values (measured or filled), in um.
        known: (N,) True where the value was measured.

    Returns:
        (N,) values for the tips (NaN where dropped), and the number of terminal branches without a measured node.
    """
    count = len(value)
    degree = np.bincount(edges.ravel(), minlength=count)
    neighbours = [[] for _ in range(count)]
    for a, b in edges:
        neighbours[a].append(b)
        neighbours[b].append(a)
    out, unmeasured = np.array(value, float), 0
    for leaf in np.flatnonzero(degree == 1):
        branch, previous, current = [leaf], -1, leaf
        while True:
            following = [n for n in neighbours[current] if n != previous]
            if not following or degree[following[0]] != 2:
                break
            previous, current = current, following[0]
            branch.append(current)
        if known[branch].any():
            out[[n for n in branch if not known[n]]] = np.nan
        else:
            unmeasured += 1
    return out, unmeasured


def filled_counts(unmeasured: np.ndarray, status: np.ndarray, inside_share: np.ndarray) -> dict[str, int]:
    """Why nodes that are not leaves have no reading.

    Args:
        unmeasured: (N,) True for nodes that are neither measured nor leaves.
        status: (N,) recentring status (see recentred_radii).
        inside_share: (N,) share of rays that hit an inside face at the start.

    Returns:
        Counts of nodes outside the surface, with rays leaving the surface in every plane, lost while recentring and
        that left their vessel while recentring.
    """
    start = unmeasured & (status == -1)
    return {
        "filled_outside_surface": int((start & (inside_share < 0.5)).sum()),
        "filled_rays_leave_surface_in_every_plane": int((start & (inside_share >= 0.5)).sum()),
        "filled_lost_while_recentring": int((unmeasured & (status == 2)).sum()),
        "filled_left_their_vessel_while_recentring": int((unmeasured & (status == 3)).sum()),
    }


def segment_flag_counts(inside: np.ndarray, end_min: np.ndarray, end_max: np.ndarray) -> dict[str, int]:
    """Segments with an inside reading far from both ends: below half the smaller, above 1.5 times the larger.

    Args:
        inside: (S, points) counted inside readings in um (NaN where none).
        end_min: (S,) smaller end radius in um.
        end_max: (S,) larger end radius in um.

    Returns:
        The two counts.
    """
    return {
        "segments_inside_reading_below_half_the_smaller_end": int(
            (np.nanmin(inside, axis=1, initial=np.inf) < 0.5 * end_min).sum()
        ),
        "segments_inside_reading_above_1_5_times_the_larger_end": int(
            (np.nanmax(inside, axis=1, initial=0.0) > 1.5 * end_max).sum()
        ),
    }


def fill_along_tree(xyz: np.ndarray, edges: np.ndarray, value: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Harmonic interpolation of the unknown values along the tree (edge weight 1 / length).

    On a run of unknown nodes between two known ones this is linear in arc length; towards an end it is constant.

    Args:
        xyz: (N, 3) node positions in um.
        edges: (E, 2) node index pairs of one or several trees.
        value: (N,) values; those of unknown nodes are ignored.
        known: (N,) True where the value is known; at least one node of every tree must be known.

    Returns:
        (N,) values, the known ones unchanged.

    Raises:
        ValueError: If no node of a tree is known.
    """
    labels = connected_components(coo_matrix((np.ones(len(edges)), tuple(edges.T)), shape=(len(xyz),) * 2))[1]
    if not np.isin(labels, labels[known]).all():
        raise ValueError("no node of a tree has a measured radius")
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
    parser.add_argument(
        "--median-window", type=int, default=5, help="running median the OLD tree was made with (rebuild check)"
    )
    parser.add_argument(
        "--new-median-window", type=int, default=1, help="running median of the new node radii (1: none)"
    )
    parser.add_argument(
        "--segment-points",
        type=int,
        default=SEGMENT_POINTS,
        help="points measured inside each segment for its diameter (0: the pipeline's node rule)",
    )
    parser.add_argument(
        "--inlet-xyz-um",
        type=float,
        nargs=3,
        action="append",
        metavar=("X", "Y", "Z"),
        help="as for swc_to_netflow.py: the inlet points the tree folder was made with (repeatable)",
    )
    parser.add_argument("--snap-distance-um", type=float, help="as for swc_to_netflow.py (needs --inlet-xyz-um)")
    args = parser.parse_args(argv)
    if args.segment_points < 0 or args.new_median_window < 1 or args.new_median_window % 2 == 0:
        parser.error("--segment-points must be >= 0 and --new-median-window an odd number >= 1")
    if args.snap_distance_um is not None and not args.inlet_xyz_um:
        parser.error("--snap-distance-um needs --inlet-xyz-um")
    tree, output = args.tree.resolve(), (args.output_dir or args.tree.parent / f"{args.tree.name}_radii2").resolve()
    if output == tree or tree in output.parents:
        parser.error("the output folder must not be the tree folder or inside it")
    if output.exists() and any(output.iterdir()):
        parser.error(f"{output} exists and is not empty; remove it or choose another --output-dir")
    swc_lines = (tree / "tree.swc").read_text(encoding="utf-8").splitlines()
    raw_path = args.raw_swc
    if raw_path is None:
        first = swc_lines[0]
        prefix = next((p for p in ("# largest tree of ", "# trees with chosen inlets of ") if first.startswith(p)), "")
        if not (prefix and " converted by " in first):
            parser.error("tree.swc does not name its raw SWC in the first line; give --raw-swc")
        raw_path = Path(first[len(prefix) : first.rindex(" converted by ")])
        raw_path = raw_path if raw_path.is_absolute() or raw_path.exists() else WORKSPACE / raw_path
    options = {
        "inlet_velocity_cm_s": args.inlet_velocity_cm_s,
        "outlet_pressure_mmhg": args.outlet_pressure_mmhg,
        "inlet_hematocrit": args.inlet_hematocrit,
        "min_radius_um": args.min_radius_um,
        "median_window": args.median_window,
        "outlet_rule": args.outlet_rule,
    }
    if args.inlet_xyz_um:
        options["inlet_points_xyz"] = args.inlet_xyz_um
    if args.snap_distance_um is not None:
        options["snap_distance_um"] = args.snap_distance_um

    # the old folder must come out of the old raw radii with these options
    try:
        raw_zyx, raw_radius, raw_parent = read_swc(raw_path)
        raw_xyz = raw_zyx[:, ::-1]
        rebuilt, old_filtered, old_report = swc_tree_to_network(raw_xyz, raw_radius, raw_parent, **options)
    except (OSError, ValueError) as err:
        parser.error(" ".join(str(err).split()))
    old = netflow.Network.from_file(tree / "Network.dat")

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

    # measure at the tree's nodes (tree.swc rows = Network.dat node names), recentred across the vessel
    tree_zyx, _, tree_parent = read_swc(tree / "tree.swc")
    xyz = tree_zyx[:, ::-1]
    child = np.flatnonzero(tree_parent >= 0)
    edges = np.column_stack([child, tree_parent[child]])
    degree = np.bincount(edges.ravel(), minlength=len(xyz))
    leaf = degree == 1
    # refuse before the measurement what is knowable now: the raw nodes are put on the tree by position, and only
    # inner nodes are measured, so every tree needs one
    duplicate = cKDTree(xyz).query_pairs(1e-5, output_type="ndarray")
    if len(duplicate):
        parser.error(
            f"tree.swc has node pairs at the same position: {len(duplicate)}, e.g. at "
            f"{xyz[duplicate[0, 0]].round(3).tolist()} um (trees touching?); this is not supported"
        )
    tree_label = connected_components(
        coo_matrix((np.ones(len(edges)), tuple(edges.T)), shape=(len(xyz),) * 2), directed=False
    )[1]
    tree_names = {  # tree label -> its name in messages, numbered as the inlet points
        tree_label[entry["inlet_node"] - 1]: f"tree {number} (inlet node {entry['inlet_node']})"
        for number, entry in enumerate(old_report["trees"], start=1)
    }
    for label, name in tree_names.items():
        if leaf[tree_label == label].all():
            parser.error(f"{name} has no inner node, so no radius of it can be measured")
    neighbours = [[] for _ in range(len(xyz))]
    for a, b in edges:
        neighbours[a].append(b)
        neighbours[b].append(a)
    node_along = np.zeros_like(xyz)  # the vessel's direction at a node of degree 2; others are not moved
    for i in np.flatnonzero(degree == 2):
        d = xyz[neighbours[i][1]] - xyz[neighbours[i][0]]
        node_along[i] = d / max(np.linalg.norm(d), 1e-12)
    mesh = trimesh.load(args.surface, process=False, force="mesh")
    volume = ncollpyde.Volume(np.asarray(mesh.vertices), np.asarray(mesh.faces), validate=False)
    max_length = float(np.linalg.norm(np.ptp(mesh.bounds, axis=0)))
    ray, hydraulic, normal, skipped, inside_share, entry, shift, status = recentred_radii(
        volume, xyz, node_along, max_length, old_filtered
    )
    measured = ray.copy()
    known = np.isfinite(measured) & ~leaf
    points = max(args.segment_points, 1)
    stray = [
        i
        for i in np.flatnonzero(known & (np.linalg.norm(entry, axis=1) > 0))
        if not stepped_node_connected(
            volume, xyz, i, xyz[i] + entry[i], neighbours[i], old_filtered[i], points, max_length
        )
    ]
    measured[stray], known[stray] = np.nan, False
    for label, name in tree_names.items():
        if not known[tree_label == label].any():
            raise SystemExit(f"no node of {name} has a measured radius on {args.surface}")
    if known.sum() < len(xyz) / 2:
        raise SystemExit(f"only {known.sum()} of {len(xyz)} nodes measurable: is {args.surface} wound inward?")
    new_tree_raw = fill_along_tree(xyz, edges, measured, known)

    # put them on the raw skeleton's nodes (a node merged from a zero-length edge gets the value of its position)
    distance, row = cKDTree(xyz).query(raw_xyz)
    on_tree = distance <= 1e-5
    new_raw = np.where(on_tree, new_tree_raw[row], np.nan)
    old_raw_of_tree = np.full(len(xyz), np.nan)
    np.fmax.at(old_raw_of_tree, row[on_tree], raw_radius[on_tree])
    new_options = options | {"median_window": args.new_median_window}
    network, new_filtered, new_report = swc_tree_to_network(raw_xyz, new_raw, raw_parent, **new_options)
    if not (len(np.unique(row[on_tree])) == len(xyz) and same_network(network, False)):
        raise SystemExit("the rebuilt tree differs from the old one in more than radii (a bug: please report)")
    # the boundary flows: the same pipeline, given the measured values only on the terminal branches
    tip_tree, tips_from_filled = tip_values(edges, new_tree_raw, known)
    tip_network, _, tip_report = swc_tree_to_network(
        raw_xyz, np.where(on_tree, tip_tree[row], np.nan), raw_parent, **new_options
    )
    if not same_network(tip_network, False):
        raise SystemExit("the tree for the tip diameters differs from the old one (a bug: please report)")
    network.bcprfl = tip_network.bcprfl
    for tree_report, tip_tree_report in zip(new_report["trees"], tip_report["trees"]):
        tree_report |= {key: tip_tree_report[key] for key in ("inlet_flow", "inlet_tip_diameter")}
    smallest_inflow = {
        name: min(t["inlet_flow"] for t in r["trees"]) for name, r in (("old", old_report), ("new", new_report))
    }

    # segment diameters from cuts along each segment (or the pipeline's node rule)
    pairs = np.asarray(network.segnodname) - 1
    length = np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=1)
    segment = None
    if args.segment_points:
        segment = segment_radii(volume, xyz, pairs, new_filtered, args.segment_points, args.min_radius_um, max_length)
        network.diam = 2 * segment["radius"]
    segment_radius = network.diam / 2
    del volume

    # audit: the exact cut in each chosen plane, through the point where that plane was chosen (after the move)
    triangles = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    del mesh
    centres = cKDTree(triangles.mean(axis=1))
    exact = np.full(len(xyz), np.nan)
    for i in np.flatnonzero(known):
        exact[i] = cut_radius(triangles, centres, xyz[i] + shift[i], normal[i], max(4 * ray[i], 50.0))
    del triangles, centres
    compared = np.full(len(xyz), np.nan)
    if args.compare_surface:
        other = trimesh.load(args.compare_surface, process=False, force="mesh")
        volume = ncollpyde.Volume(np.asarray(other.vertices), np.asarray(other.faces), validate=False)
        other_length = float(np.linalg.norm(np.ptp(other.bounds, axis=0)))
        compared = recentred_radii(volume, xyz, node_along, other_length, old_filtered)[0]
        del volume, other

    # write: start from the old files and change only radii, diameters and (recompute) boundary flows
    output.mkdir(parents=True, exist_ok=True)
    old_bcprfl = old.bcprfl.copy()
    rheology = netflow.RheolParams.from_file(tree / "RheolParams.dat")
    old_qtol, new_qtol = rheology.qtol, 1e-6 * smallest_inflow["new"]
    old.diam = network.diam
    if args.keep_boundary_flows:
        shutil.copyfile(tree / "RheolParams.dat", output / "RheolParams.dat")
    else:
        if not np.isclose(old_qtol, 1e-6 * smallest_inflow["old"], rtol=1e-12):
            raise SystemExit(
                "RheolParams.dat's flow tolerance is not 1e-6 of the (smallest) inflow; use --keep-boundary-flows"
            )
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
        if line.startswith("#"):
            line = line.replace(
                "radii median filtered",
                f"radii from scripts/recompute_tree_radii.py (running median of {args.new_median_window})",
            )
        elif line.strip():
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
    share = (length / segment_radius**4) / np.sum(length / segment_radius**4)
    stats = lambda x: dict(zip((f"p{p}" for p in PERCENTILES), np.nanpercentile(x, PERCENTILES).round(4).tolist()))
    unmeasured = ~known & ~leaf
    end_min = np.minimum(new_filtered[pairs[:, 0]], new_filtered[pairs[:, 1]])
    end_max = np.maximum(new_filtered[pairs[:, 0]], new_filtered[pairs[:, 1]])
    inlets = [  # one per tree; the new values are those of the recomputed boundary flows
        {
            "inlet_node": new_tree["inlet_node"],
            "inlet_xyz_um": np.round(new_tree["inlet_xyz"], 2).tolist(),
            "tip_diameter_um": {"old": old_tree["inlet_tip_diameter"], "new": new_tree["inlet_tip_diameter"]},
            "inflow_nl_min": {"old": old_tree["inlet_flow"], "new": new_tree["inlet_flow"]},
        }
        for old_tree, new_tree in zip(old_report["trees"], new_report["trees"])
    ]
    report = {
        "method": "node radius: smallest ray equal-area radius sqrt(mean d^2) over planes through the node"
        " (normals over a hemisphere), the node first moved across its vessel; leaves and unmeasurable nodes"
        " interpolated along the tree; swc_to_netflow with --new-median-window and its floor. Segment diameter:"
        " twice the mean radius along the segment (trapezoid over the ends and --segment-points points inside),"
        " floored; the hydraulic (r^-4) radius is reported only; the exact cut in each node's plane"
        " is an audit only (see the docstring of scripts/recompute_tree_radii.py)",
        "inputs": {
            "tree": str(tree),
            "surface": str(args.surface.resolve()),
            "compare_surface": str(args.compare_surface.resolve()) if args.compare_surface else None,
            "raw_swc": str(Path(raw_path).resolve()),
        },
        "surface_meaning": "outer wall of the vessels as hand-segmented (owner's decision of 2026-11-30), not lumen",
        "parameters": {
            "rays": RAYS,
            "planes": PLANES,
            "retry_rotations_rad": list(RETRY_ROTATIONS),
            "recentring": {
                "moves": MOVES,
                "move_tolerance": MOVE_TOLERANCE,
                "damping": list(DAMPING),
                "max_shift": MAX_SHIFT,
            },
            "segment_points": args.segment_points,
            "min_readings_inside": MIN_INSIDE,
            "new_median_window": args.new_median_window,
            "boundary_flows": "kept" if args.keep_boundary_flows else "recomputed",
            **options,
        },
        "counts": {
            "nodes": len(xyz),
            "measured": int(known.sum()),
            "filled_from_neighbours": int((~known).sum()),
            "filled_leaves": int(leaf.sum()),
            **filled_counts(unmeasured & ~np.isin(np.arange(len(xyz)), stray), status, inside_share),
            "filled_stepped_inside_into_another_vessel": len(stray),
            "terminal_branches_tips_from_filled_values": tips_from_filled,
            "measured_with_planes_left_out": int((known & (skipped > 0)).sum()),
            "audit_no_closed_cut_holds_the_node": int((known & ~np.isfinite(exact)).sum()),
            "audit_ray_and_cut_differ_over_5_percent": int((known & (np.abs(ray / exact - 1) > 0.05)).sum()),
            "recentring_nodes_moved": int((known & (np.linalg.norm(shift, axis=1) > 0)).sum()),
            "recentring_nodes_still_moving_last_kept": int((known & (status == 1)).sum()),
            "nodes_stepped_inside": int((known & (np.linalg.norm(entry, axis=1) > 0)).sum()),
            "segments": len(pairs),
            "segments_segment_rule": int(segment["segment_rule"].sum()) if segment else 0,
            "segments_node_rule_too_few_readings": int((~segment["segment_rule"]).sum()) if segment else len(pairs),
            "segment_points_not_counted": int(np.isnan(segment["inside_radius"]).sum()) if segment else 0,
            "segment_points_no_reading_at_start": int((segment["inside_status"] == -1).sum()) if segment else 0,
            "segment_points_lost_while_recentring": int((segment["inside_status"] == 2).sum()) if segment else 0,
            "segment_points_left_their_vessel": int((segment["inside_status"] == 3).sum()) if segment else 0,
            "segment_points_disconnected_from_their_segment": int(segment["disconnected"].sum()) if segment else 0,
            "segment_points_still_moving_last_kept": int((segment["inside_status"] == 1).sum()) if segment else 0,
            "segment_points_stepped_inside_and_counted": (
                int((segment["inside_stepped"] & np.isfinite(segment["inside_radius"])).sum()) if segment else 0
            ),
            "segments_floored": int(segment["floored"].sum()) if segment else 0,
            **(segment_flag_counts(segment["inside_radius"], end_min, end_max) if segment else {}),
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
                    "outlet_outflow_nl_min_min_max": (  # None: every outlet is held at a pressure
                        [float(-flows[flows < 0].max()), float(-flows[flows < 0].min())] if (flows < 0).any() else None
                    ),
                    "qtol_nl_min": qtol,
                }
                for name, flows, qtol in (
                    ("old", old_bcprfl[old.bctyp != 0], old_qtol),
                    ("recomputed", network.bcprfl[network.bctyp != 0], new_qtol),
                    ("kept", old_bcprfl[old.bctyp != 0], old_qtol),
                )
            }
            | {"written": "kept" if args.keep_boundary_flows else "recomputed"},
            **({"inlet_tip_diameter_um": inlets[0]["tip_diameter_um"]} if len(inlets) == 1 else {}),
            "inlets": inlets,
            "hydraulic_over_stored_segment_radius": (
                stats(segment["hydraulic"] / segment["radius"]) if segment else None
            ),
            "segment_over_node_rule_radius": (
                stats(segment_radius / np.maximum((new_filtered[pairs[:, 0]] + new_filtered[pairs[:, 1]]) / 2, 1e-9))
                if segment
                else None
            ),
            "largest_resistance_shares": [
                {
                    "segment_id": int(network.segname[k]),
                    "nodes": [int(pairs[k, 0]) + 1, int(pairs[k, 1]) + 1],
                    "start_xyz_um": xyz[pairs[k, 0]].round(2).tolist(),
                    "end_xyz_um": xyz[pairs[k, 1]].round(2).tolist(),
                    "length_um": round(float(length[k]), 2),
                    "radius_um": round(float(segment_radius[k]), 3),
                    "hydraulic_radius_um": round(float(segment["hydraulic"][k]), 3) if segment else None,
                    "min_reading_um": round(float(segment["min"][k]), 3) if segment else None,
                    "share_of_sum_length_over_radius4": round(float(share[k]), 5),
                }
                for k in np.argsort(-share)[:30]
            ],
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
            "recentre_shift_um": np.linalg.norm(shift, axis=1).round(4).tolist(),
            "recentre_status": status.tolist(),
            "stepped_inside": (np.linalg.norm(entry, axis=1) > 0).tolist(),
            "old_radius_um": old_filtered.round(6).tolist(),
            "new_radius_um": new_filtered.round(6).tolist(),
        },
        "segments": {
            "segment_id": np.asarray(network.segname).tolist(),
            "start_node": (pairs[:, 0] + 1).tolist(),
            "end_node": (pairs[:, 1] + 1).tolist(),
            "radius_um": (segment["radius"] if segment else segment_radius).round(6).tolist(),
            "rule": np.where(segment["segment_rule"], "segment", "node").tolist() if segment else ["node"] * len(pairs),
            "hydraulic_radius_um": segment["hydraulic"].round(6).tolist() if segment else None,
            "min_um": segment["min"].round(6).tolist() if segment else None,
            "max_um": segment["max"].round(6).tolist() if segment else None,
            "points_used": segment["inside"].tolist() if segment else None,
            "inside_radius_um": (
                [
                    [None if not np.isfinite(r) else round(float(r), 6) for r in rows]
                    for rows in segment["inside_radius"]
                ]
                if segment
                else None
            ),
            "share_of_sum_length_over_radius4": share.round(8).tolist(),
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
