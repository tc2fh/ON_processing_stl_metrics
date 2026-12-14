"""Pure geometry on image arrays for vessel tracing: tube filter, candidates, snap, radius, path, straightening.

Conventions (shared by the whole toolkit): image arrays are (z, y, x); `origin` is the um position (x, y, z) of the
centre of voxel [0, 0, 0] and `spacing` the um per voxel (x, y, z) (a single number means isotropic); points and
direction vectors are (x, y, z) in um. Nothing here reads files. Every function is deterministic. Errors a caller can
act on are ValueError.

Measures shared by several functions (point on the centre line, axis along the vessel):
- The radius is the OUTER radius of the stained vessel, wall included. In the plane across the axis, the image is
  averaged (over three planes one voxel apart along the axis) in two opposite sectors of +-SECTOR_DEG around the
  direction that has no z component, where the microscope's z blur does not widen the vessel (a vessel within about
  12 degrees of z: two half circles). On each side, going out from the point, the edge is where the profile above the
  background first falls to a fraction of its running maximum (so a brighter structure further out is ignored, and a
  hollow vessel is measured to the outer side of its wall). A fraction f is crossed by a blurred edge norm.ppf(1 - f)
  blur sigmas outside the true edge, the blur sigma being sqrt(PSF_XY_UM^2 + voxel^2 / 6); that shift is subtracted.
  Two definitions are returned:
  - radius_um, the outer wall as the hand tracing has it (the owner's decision of 2026-11-30: the clearest stained
    signal's outer edge, used as the lumen by the simulation): fraction EDGE_FRACTION (0.25, shift 0.674 sigma, about
    1.6 um), the two sides combined as the CENTRED SMALLER SIDE: the half-maximum crossings a (+h) and b (-h) give
    the offset of the tube's centre from the point, d = (a - b) / 2; each side's edge is taken from that centre
    (+h: edge - d, -h: edge + d) and the smaller kept. A point off the axis is so corrected, and a neighbour or a
    shoulder that widens one side (a dense mesh) is ignored; where the sides agree it is their mean. Where one side
    has no edge the other side's centred edge stands; where a half crossing is missing, the plain smaller side;
  - radius_half_um (half maximum): fraction 0.5, which a blurred edge crosses at the edge itself (no shift), mean of
    the two sides (a point off the axis by d still gives the radius: R - d and R + d).
  The background is the median of a full ring at 3 to 5 times (at most PROFILE_RANGE_UM) a
  first estimate: the half crossing of the all-angle profile above its minimum, for the first structure that reaches
  half of the profile's range. A side has no edge when it has no structure 3 robust standard deviations (of that
  ring) above the background or never falls to the fraction; a radius is nan when no side has one, when it comes out
  below MIN_RADIUS_UM (noise), or when
  the centre stands less than a fifth of the wall height above the background (the point is not inside a vessel;
  this rule is skipped where the point is known to lie in the vessel body, whose lumen may be dark).
  The rule is checked on blurred (2 um in x and y, 6 um in z), noisy, solid and wall-stained tubes of radius 2 to
  40 um, horizontal and 45 degrees to z, sampled like the image (2.571 x 2.571 x 6 um, resampled to 3 um): solid
  ones within 0.9 um of the truth, wall-stained ones up to 1.7 um wide; measured 2 or 4 um off the axis, within
  1 um from radius 5 up; beside a parallel tube 4 um away wall to wall, within 1.3 um. Below RESOLVED_UM blur and noise
  set the value (radius 2 um reads 2.9 to 4.6 um, below 2 um the vessel is mostly not found): it only says the
  radius is at most about RESOLVED_UM.
- The contrast is the mean centre value over that background (floored at 1 count, so a zero background stays finite).

The stain (SMA) marks the vessel wall, so a wide vessel is hollow in the image and the tube filter peaks on its walls.
Position therefore comes from the vessel body (see body): the thresholded filter response with its lumens filled, as
a depth map. Candidates are its centre lines, snap goes to the middle of it and path runs along its middle.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Sequence

import networkx as nx
import numpy as np
from scipy import ndimage, stats
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric
from skimage.morphology import reconstruction, skeletonize

PROFILE_RANGE_UM = 50.0  # radial range of a profile (the widest vessels are about 50 um across)
LUMEN_AREA_UM2 = 9000.0  # largest lumen filled in a plane (a 75 um vessel cut at 45 degrees)
LUMEN_GROW = 6  # voxels by which an image basin grows towards the wall it lies in
BEAD_DIP = 0.5  # a line whose image falls between two brighter stretches below this share of them is beaded
BASIN_NOISE = 3.0  # least depth of an image basin taken for a lumen, in pixel noise standard deviations
MIN_RADIUS_UM = 2.0  # an own radius below this is noise, not a measurement
RESOLVED_UM = 5.0  # radii measured below this only bound the true one (blur, 3 um voxels, noise): at most about 5
RADIUS_WINDOW_UM = 40.0  # arc length of the running median of the radius along a line
FAINT_SNAP_UM = 20.0  # faint trace: a waypoint moves to the largest tube response this close
FAINT_WINDOW_UM = 100.0  # faint candidates: cube in which the local 90th percentile of the response is taken
RIDGE_FLOOR = 4.0  # faint trace: a waypoint whose ridge stands less than this many pixel-noise standard deviations
# above its surroundings in the image is on nothing and is refused; nothing else is (a point test cannot tell a faint
# tube from a blob: the judgement rests with the warnings, the evidence picture and the verifier). Nearer the noise
# than the vessels, as measured on pilot4: synthetic noise under 1, real background median 2, weakest vessel point 6.5.
RIDGE_SHELL_UM = (30.0, 60.0)  # faint trace: the surroundings of a waypoint's ridge
FAINT_STANDOUT = 4.5  # faint candidates: least ratio of the response to the local 90th percentile
FAINT_CORRIDOR_UM = 60.0  # faint trace: a leg stays this close to the straight line between its waypoints
FAINT_BODY_FRACTION = 0.35  # faint trace: share of the ridge response that counts as inside the faint tube
LINE_STEP_UM = 6.0  # candidates: largest step of the centre line they return
MEET_REACH_UM = 25.0  # candidates: longest skeleton stretch of no candidate (fins, dropped pieces) between meeting ends
GAP_STEP_UM = 2.0  # largest step at which a line is sampled for its stretches outside the body
PSF_XY_UM = 2.0  # blur (Gaussian sigma) of the deconvolved image across z, as estimated for this data set
# The vessel's outer edge: where its profile falls to this fraction of its running maximum (sides combined as the
# centred smaller side). Chosen 2026-11-30 against the hand-traced SURFACE, cut by the plane across our line at the
# 218 points of the verified pilot segments that lie inside it: radius over the surface's half extent along h median
# 1.12 (quartiles 0.93 to 1.40; half maximum 0.90, the 0.1 edge 1.63). Not against tree.nodes.csv: its radii are
# skeletor's mean ray length on a sphere, about pi/2 times the surface radius (cut: 1.57 to 1.60).
EDGE_FRACTION = 0.25
SECTOR_DEG = 30.0  # half angle of the two sectors across a tilted vessel in which its radius is measured
ANGLES = 24  # angles of a radial profile or a ring
MERGE_REACH_UM = 25.0  # length over which the direction of a piece leaving a branch point is measured (the thinned
# line bends towards a side branch over the first 10 to 15 um, which a shorter reach takes for the direction)
AXIS_REACH_UM = 15.0  # snap: the local axis is that of the ridge voxels of its piece within this distance
SNAP_PRUNE_UM = 20.0  # end spurs pruned from the ridge that snap goes to (min_length_um / 2 of candidates)
SNAP_MARGIN_UM = 30.0  # margin of the box in which snap finds the ridge, beyond its search radius
FIN_RATIO = 1.5  # a skeleton voxel inside the ball of one this many times deeper is a fin (unless it bridges)
MERGE_DEG = 30.0  # pieces whose directions at a branch point are within this of a straight line are one piece
EIGEN_CHUNK = 2**20  # voxels per batch of the 3 x 3 eigen decomposition (bounds the memory of tubeness)


def _spacing3(spacing: float | Sequence[float]) -> np.ndarray:
    """Turn a spacing argument into a positive (x, y, z) vector.

    Args:
        spacing: um per voxel, one number or (x, y, z).

    Returns:
        Float array of shape (3,).

    Raises:
        ValueError: If a value is not positive or the shape is wrong.
    """
    s = np.broadcast_to(np.asarray(spacing, dtype=np.float64), (3,)).copy()
    if not np.all(s > 0):
        raise ValueError(f"spacing must be positive, got {spacing!r}")
    return s


def _sample(array: np.ndarray, origin: Sequence[float], spacing: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Trilinear interpolation of a (z, y, x) array at um points; nan outside the array.

    Args:
        array: (z, y, x) array.
        origin: um position (x, y, z) of voxel [0, 0, 0].
        spacing: um per voxel (x, y, z), shape (3,).
        points: (..., 3) points (x, y, z) in um.

    Returns:
        float64 array of shape points.shape[:-1].
    """
    points = np.asarray(points, dtype=np.float64)
    index = ((points.reshape(-1, 3) - np.asarray(origin, dtype=np.float64)) / spacing)[:, ::-1].T
    values = ndimage.map_coordinates(
        array, index, output=np.float64, order=1, mode="constant", cval=np.nan, prefilter=False
    )  # float64 output: an integer image would turn the nan outside into garbage
    return values.reshape(points.shape[:-1])


def _perpendiculars(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors that make an orthonormal frame with an axis.

    Args:
        axis: (3,) direction (x, y, z), not necessarily unit; a zero vector is treated as z.

    Returns:
        (e1, e2), each (3,), with e1 x e2 along the axis.
    """
    norm = np.linalg.norm(axis)
    t = axis / norm if norm > 0 else np.array([0.0, 0.0, 1.0])
    helper = np.eye(3)[int(np.argmin(np.abs(t)))]  # the coordinate axis least aligned with t
    e1 = helper - (helper @ t) * t
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(t, e1)


def _signed_axis(axis: np.ndarray) -> tuple[float, float, float]:
    """Normalise a direction and fix its sign so that its largest-magnitude component is positive.

    Args:
        axis: (3,) direction (x, y, z).

    Returns:
        Unit vector as a tuple of floats (zeros when the input is zero).
    """
    norm = np.linalg.norm(axis)
    if norm == 0:
        return (0.0, 0.0, 0.0)
    unit = axis / norm
    unit = unit if unit[int(np.argmax(np.abs(unit)))] > 0 else -unit
    return tuple(float(v) for v in unit)


def _z_angle(vector: np.ndarray) -> float:
    """Angle between a direction (either sign) and the z axis.

    Args:
        vector: (3,) direction (x, y, z).

    Returns:
        Degrees in 0 to 90 (90 for a zero vector).
    """
    norm = float(np.linalg.norm(vector))
    return float(np.degrees(np.arccos(min(abs(float(vector[2])) / norm, 1.0)))) if norm > 0 else 90.0


def _profile(
    image: np.ndarray,
    origin: Sequence[float],
    spacing: np.ndarray,
    point: np.ndarray,
    axis: np.ndarray,
    inside: bool = False,
) -> tuple[float, float, float]:
    """Outer radii (EDGE_FRACTION, centred smaller side; and half maximum) and contrast of a vessel at a point.

    Definitions in the module docstring.

    Args:
        image: (z, y, x) array.
        origin: um position (x, y, z) of voxel [0, 0, 0].
        spacing: um per voxel (x, y, z), shape (3,).
        point: (3,) centre (x, y, z) in um.
        axis: (3,) vessel axis (x, y, z).
        inside: The caller knows the point lies in a vessel body: the centre rule is skipped (a lumen may be dark).

    Returns:
        (radius_um, radius_half_um, contrast): a side gives no edge when it has no structure 3 robust standard
        deviations above the background or never falls to the fraction; a radius is nan when no side gives one, when
        it is below MIN_RADIUS_UM, or (unless inside) when the centre stands less than a fifth of the wall height
        above the background (the point is not inside a vessel); all nan when the point lies outside the array.
    """
    norm = float(np.linalg.norm(axis))
    t = np.asarray(axis, dtype=np.float64) / norm if norm > 0 else np.array([0.0, 0.0, 1.0])
    level = np.cross(t, [0.0, 0.0, 1.0])  # the direction across the vessel that has no z component
    tilted = float(np.linalg.norm(level)) > 0.2  # more than about 12 degrees from z
    h = level / np.linalg.norm(level) if tilted else _perpendiculars(t)[0]
    angles = np.linspace(0.0, 2 * np.pi, ANGLES, endpoint=False)
    rays = np.cos(angles)[:, None] * h + np.sin(angles)[:, None] * np.cross(t, h)  # (ANGLES, 3), angle 0 along h
    step = spacing.min() / 2
    radii = np.arange(0.0, PROFILE_RANGE_UM + step / 2, step)
    shifts = np.array([-1.0, 0.0, 1.0]) * spacing.min()  # three planes along the axis, averaged against noise
    grid = point + shifts[:, None, None, None] * t + radii[None, :, None, None] * rays[None, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        values = np.nanmean(_sample(image, origin, spacing, grid), axis=0)  # (radii, ANGLES)
        centre = float(np.nanmean(values[0]))
        if not np.isfinite(centre):
            return float("nan"), float("nan"), float("nan")
        everywhere = np.nanmean(values, axis=1)
        lifted = everywhere - np.nanmin(everywhere)
        first = _outer_edge(lifted, radii, 0.5 * np.nanmax(lifted), 0.5)[0]  # a structure of half the range, not noise
        first = first if np.isfinite(first) else PROFILE_RANGE_UM / 3
        shell = np.minimum(np.linspace(3 * first, 5 * first, 5), PROFILE_RANGE_UM)  # wide vessels: at the range
        around = _sample(image, origin, spacing, point + shell[:, None, None] * rays[None])
        background = float(np.nanmedian(around))
        spread = 1.4826 * float(np.nanmedian(np.abs(around - background)))  # robust standard deviation
        if not np.isfinite(background):
            return float("nan"), float("nan"), float("nan")
        cosine = np.cos(angles)
        # a tilted vessel: two sectors of +-SECTOR_DEG around +h and -h (no z blur there); along z: two half circles
        width = np.cos(np.radians(SECTOR_DEG)) if tilted else 0.0
        sides = [np.nanmean(values[:, sign * cosine > width], axis=1) - background for sign in (1, -1)]
    contrast = float(centre / max(background, 1.0))
    # a blurred edge falls to a fraction f of its height norm.ppf(1 - f) blur sigmas outside the true edge; the blur
    # across the vessel is the microscope's (PSF_XY_UM) and the linear resampling to these voxels
    blur = np.sqrt(PSF_XY_UM**2 + spacing.min() ** 2 / 6)
    (edge_a, height_a), (edge_b, height_b) = (_outer_edge(side, radii, 3 * spread, EDGE_FRACTION) for side in sides)
    (half_a, _), (half_b, _) = (_outer_edge(side, radii, 3 * spread, 0.5) for side in sides)
    offset = (half_a - half_b) / 2 if np.isfinite(half_a) and np.isfinite(half_b) else 0.0  # the centre towards +h
    edges = [edge_a - offset, edge_b + offset]
    value = np.nanmin(edges) if np.isfinite(edges).any() else float("nan")
    outside = not inside and centre - background < 0.2 * np.nanmax([height_a, height_b, 0.0])
    radius_um = value - float(stats.norm.ppf(1 - EDGE_FRACTION)) * blur
    half = (half_a + half_b) / 2
    return tuple(
        float("nan") if not np.isfinite(v) or v < MIN_RADIUS_UM or outside else float(v) for v in (radius_um, half)
    ) + (contrast,)


def _outer_edge(profile: np.ndarray, radii: np.ndarray, floor: float, fraction: float) -> tuple[float, float]:
    """Outer edge of the first structure met going out from the centre.

    The radius where the profile (above background) first falls to `fraction` of its running maximum, linearly
    interpolated; the running maximum must exceed floor.

    Args:
        profile: (m,) values above the background at radii.
        radii: (m,) increasing radii in um, starting at 0.
        floor: Least height of a structure.
        fraction: Level of the edge as a share of the running maximum (EDGE_FRACTION, or 0.5: half maximum).

    Returns:
        (radius in um, height of the structure: its running maximum there); (nan, nan) when there is none.
    """
    running = np.fmax.accumulate(np.nan_to_num(profile, nan=-np.inf))
    falls = np.nonzero((running > floor) & (profile <= running * fraction))[0]
    if not falls.size or falls[0] == 0:
        return float("nan"), float("nan")
    i, half = falls[0], running[falls[0]] * fraction
    edge = radii[i - 1] + (radii[i] - radii[i - 1]) * (profile[i - 1] - half) / (profile[i - 1] - profile[i])
    return float(edge), float(running[i])


def _resample(points: np.ndarray, step_um: float) -> np.ndarray:
    """Resample a polyline at even arc-length steps as close as possible to step_um, keeping both ends.

    Args:
        points: (n, 3) polyline in um.
        step_um: Wanted step in um.

    Returns:
        (m, 3) points with m = max(2, round(length / step_um) + 1).

    Raises:
        ValueError: If the polyline has zero length.
    """
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    if arc[-1] <= 0:
        raise ValueError("the path has zero length")
    count = max(2, round(float(arc[-1]) / step_um) + 1)
    at = np.linspace(0.0, arc[-1], count)
    return np.stack([np.interp(at, arc, points[:, k]) for k in range(3)], axis=1)


def _frame(
    points: np.ndarray, step_um: float, turn_um: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample a path and give it a rotation-minimising frame (double reflection, Wang et al. 2008).

    Args:
        points: (n, 3) path in um.
        step_um: Step of the resampling in um.
        turn_um: Length (Gaussian sigma, um) over which the frame's direction is smoothed along the path, so that it
            turns gradually through a kink instead of within one step (0: the path's own direction).

    Returns:
        (positions, tangents, normals, binormals), each (m, 3); normals and binormals are unit vectors
        perpendicular to the tangent that turn as little as possible along the path.

    Raises:
        ValueError: If the path has fewer than 2 points or zero length.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("points must be an (n, 3) array with n >= 2")
    x = _resample(points, step_um)
    t = np.gradient(x, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    if turn_um > 0 and len(x) > 2:
        t = ndimage.gaussian_filter1d(t, turn_um / step_um, axis=0, mode="nearest")
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    r = np.empty_like(x)
    r[0] = _perpendiculars(t[0])[0]
    for i in range(len(x) - 1):
        v1 = x[i + 1] - x[i]
        c1 = v1 @ v1
        r_left = r[i] - (2 / c1) * (v1 @ r[i]) * v1
        t_left = t[i] - (2 / c1) * (v1 @ t[i]) * v1
        v2 = t[i + 1] - t_left
        c2 = v2 @ v2
        r[i + 1] = r_left - (2 / c2) * (v2 @ r_left) * v2 if c2 > 1e-24 else r_left
    r -= np.sum(r * t, axis=1, keepdims=True) * t  # remove rounding drift
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    return x, t, r, np.cross(t, r)


def _eigenvalues(h: np.ndarray) -> np.ndarray:
    """Closed-form eigenvalues of symmetric 3 x 3 matrices (Smith 1961), ordered by magnitude.

    Args:
        h: (6, n) float64 entries (h00, h11, h22, h01, h02, h12) of n matrices.

    Returns:
        (3, n) eigenvalues l1, l2, l3 with |l1| <= |l2| <= |l3|.
    """
    q = (h[0] + h[1] + h[2]) / 3
    p = np.sqrt(((h[0] - q) ** 2 + (h[1] - q) ** 2 + (h[2] - q) ** 2 + 2 * (h[3] ** 2 + h[4] ** 2 + h[5] ** 2)) / 6)
    safe = np.where(p > 0, p, 1.0)
    b0, b1, b2 = (h[0] - q) / safe, (h[1] - q) / safe, (h[2] - q) / safe
    b3, b4, b5 = h[3] / safe, h[4] / safe, h[5] / safe
    det = b0 * (b1 * b2 - b5**2) - b3 * (b3 * b2 - b5 * b4) + b4 * (b3 * b5 - b1 * b4)
    phi = np.arccos(np.clip(det / 2, -1.0, 1.0)) / 3
    big, small = q + 2 * p * np.cos(phi), q + 2 * p * np.cos(phi + 2 * np.pi / 3)
    values = np.stack([big, small, 3 * q - big - small])
    return np.take_along_axis(values, np.argsort(np.abs(values), axis=0), axis=0)


def tubeness(
    image: np.ndarray,
    spacing: float | Sequence[float],
    scales_um: Sequence[float] = (3.0, 5.0, 9.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-scale bright-tube filter on an isotropic (z, y, x) array.

    At each scale sigma the Hessian is taken with Gaussian derivatives and scale-normalised by sigma^2; with its
    eigenvalues ordered by magnitude |l1| <= |l2| <= |l3|, the response is -l2 * (1 - |l1| / |l2|) where l2 and l3 are
    both negative (bright across the axis, little change along it; a round blob scores 0) and 0 elsewhere. It is in
    image counts, about the tube's brightness above its surroundings.

    Args:
        image: (z, y, x) array with isotropic voxels.
        spacing: um per voxel, one number or (x, y, z) with equal values.
        scales_um: Gaussian scales in um (roughly the tube radii to detect).

    Returns:
        (response, direction): float32 (z, y, x) largest response over the scales, and float32 (z, y, x, 3) unit
        tube axis (x, y, z) at the winning scale (eigenvector of l1; zero where the response is 0 or the axis is
        undefined).

    Raises:
        ValueError: If the spacing is not isotropic, the image not 3D or a scale not positive.
    """
    s = _spacing3(spacing)
    if not np.allclose(s, s[0], rtol=1e-6):
        raise ValueError(f"tubeness needs isotropic voxels, got spacing {tuple(s)}; resample the image first")
    if np.ndim(image) != 3 or not len(scales_um) or min(scales_um) <= 0:
        raise ValueError("tubeness needs a 3D image and positive scales")
    image = np.asarray(image, dtype=np.float32)
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]  # Hessian entries in array axes (z, y, x)
    best = np.zeros(image.size, np.float32)
    best_hessian = np.zeros((6, image.size), np.float32)
    for sigma in scales_um:
        hessian = np.empty((6, image.size), np.float32)
        for k, (a, b) in enumerate(pairs):
            order = [0, 0, 0]
            order[a] += 1
            order[b] += 1
            derivative = ndimage.gaussian_filter(image, sigma / s[0], order=order)
            hessian[k] = derivative.ravel() * (sigma / s[0]) ** 2
        trace = hessian[0] + hessian[1] + hessian[2]
        for start in range(0, image.size, EIGEN_CHUNK):
            part = start + np.nonzero(trace[start : start + EIGEN_CHUNK] < 0)[0]  # l2, l3 < 0 needs a negative trace
            l1, l2, l3 = _eigenvalues(hessian[:, part].astype(np.float64))
            tube = (l2 < 0) & (l3 < 0)
            response = np.where(tube, -l2 * np.clip(1 - np.abs(l1) / np.where(tube, np.abs(l2), 1.0), 0, 1), 0)
            better = response > best[part]
            best[part[better]] = response[better]
            best_hessian[:, part[better]] = hessian[:, part[better]]
    # eigenvector of l1 at the winning scale where the response is positive: the largest cross product of two rows
    # of H - l1 I
    direction = np.zeros((image.size, 3), np.float32)
    positive = np.nonzero(best > 0)[0]
    for start in range(0, len(positive), EIGEN_CHUNK):
        part = positive[start : start + EIGEN_CHUNK]
        h = best_hessian[:, part].astype(np.float64)
        rows = np.stack([h[[0, 3, 4]], h[[3, 1, 5]], h[[4, 5, 2]]], axis=0).transpose(2, 0, 1)  # (n, 3, 3)
        rows = rows - _eigenvalues(h)[0][:, None, None] * np.eye(3)
        crosses = np.stack(
            [np.cross(rows[:, 0], rows[:, 1]), np.cross(rows[:, 0], rows[:, 2]), np.cross(rows[:, 1], rows[:, 2])], 1
        )
        norms = np.linalg.norm(crosses, axis=2)
        pick = np.argmax(norms, axis=1)
        vector, length = crosses[np.arange(len(pick)), pick], norms[np.arange(len(pick)), pick]
        good = length > 1e-9 * np.abs(h).max(axis=0) ** 2
        direction[part] = np.where(good[:, None], vector / np.where(good, length, 1.0)[:, None], 0.0)[:, ::-1]
    return best.reshape(image.shape), direction.reshape(*image.shape, 3)


def _plane(normal: int) -> np.ndarray:
    """Structuring element that connects voxels only within planes normal to one array axis.

    Args:
        normal: Array axis (0 z, 1 y, 2 x) normal to the planes.

    Returns:
        (3, 3, 3) bool array, true on the in-plane 3 x 3 slice.
    """
    plane = np.zeros((3, 3, 3), bool)
    plane[tuple(slice(1, 2) if k == normal else slice(None) for k in range(3))] = True
    return plane


def _in_plane_parts(mask: np.ndarray, normal: int, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Connected parts of a mask within the planes normal to one axis, with their areas.

    Args:
        mask: (z, y, x) bool array.
        normal: Array axis normal to the planes.
        s: um per voxel (x, y, z).

    Returns:
        (labels, area_um2): label array (0 outside) and the area of every label (index 0 unused).
    """
    labels, count = ndimage.label(mask, _plane(normal))
    pixel = np.prod([s[2 - k] for k in range(3) if k != normal])
    return labels, pixel * np.bincount(labels.ravel(), minlength=count + 1)


def body(
    tube: np.ndarray,
    spacing: float | Sequence[float],
    threshold: float,
    closing_um: float = 0.0,
    image: np.ndarray | None = None,
) -> np.ndarray:
    """Depth map of the vessel body: the thresholded tube response with its lumens filled.

    Ridges of the response stay apart: two vessels side by side keep two bodies, however close (there is no closing
    by default). A lumen is what the wall encloses in the plane across the vessel:
    - holes of the mask in the planes normal to x, y or z, of at most LUMEN_AREA_UM2, are filled (a ring of wall that
      the response shows all round, as for a vessel along z);
    - with the image: the stain marks the wall, and the z blur flattens the top and bottom of the wall of a wide
      horizontal vessel into sheets that the tube filter does not see, so its response is two crescents. The image
      still shows the ring: in the planes normal to x and to y, the basins of the image (smoothed by one voxel) that
      the ring encloses (grey-level hole filling, deeper than BASIN_NOISE times the pixel noise) are grown through
      non-body voxels by up to LUMEN_GROW voxels towards the wall and kept where they then touch the body and are at
      most LUMEN_AREA_UM2: the lumen joins the crescents. Between two vessels side by side the image is open above and
      below, so no basin forms there.

    Args:
        tube: (z, y, x) filter response from tubeness.
        spacing: um per voxel (x, y, z) or one number.
        threshold: Response above which a voxel belongs to a vessel (image counts).
        closing_um: Radius of a closing ball in um applied first (0, the default: none; a closing merges neighbours).
        image: (z, y, x) image the response was computed from, for the lumens of wide horizontal vessels (None:
            those stay two crescents).

    Returns:
        float32 (z, y, x) distance in um from each body voxel to the nearest voxel outside the body (the depth inside
        the vessel, at least one voxel step), 0 outside.

    Raises:
        ValueError: If tube is not 3D, closing_um is negative or image has another shape.
    """
    s = _spacing3(spacing)
    if np.ndim(tube) != 3 or closing_um < 0 or (image is not None and np.shape(image) != np.shape(tube)):
        raise ValueError("body needs a 3D response, a non-negative closing_um and an image of the same shape")
    mask = np.asarray(tube) > threshold
    if closing_um > 0:
        reach = np.floor(closing_um / s[::-1]).astype(int)  # half size of the closing ball in voxels (z, y, x)
        grid = np.indices(2 * reach + 1)
        ball = sum(((grid[k] - reach[k]) * s[2 - k]) ** 2 for k in range(3)) <= closing_um**2
        padded = np.pad(mask, [(r, r) for r in reach])  # so that the closing does not erode at the array faces
        mask |= ndimage.binary_closing(padded, ball)[
            tuple(slice(r, r + n) for r, n in zip(reach, mask.shape, strict=True))
        ]
    if image is not None:
        smooth = ndimage.gaussian_filter(np.asarray(image, dtype=np.float32), 1.0)
        noise = 1.4826 * float(np.median(np.abs(np.asarray(image, dtype=np.float32) - smooth)))
        lumen = np.zeros_like(mask)
        for normal in (2, 1):  # planes normal to x and to y: the cross-sections of horizontal vessels
            seed = np.full_like(smooth, smooth.max())
            for k in (k for k in range(3) if k != normal):  # the border of every plane keeps its own value
                for end in (0, -1):
                    edge = tuple(end if j == k else slice(None) for j in range(3))
                    seed[edge] = smooth[edge]
            filled = reconstruction(seed, smooth, method="erosion", footprint=_plane(normal))
            grown = ndimage.binary_dilation(
                filled - smooth > BASIN_NOISE * noise, _plane(normal), LUMEN_GROW, mask=~mask
            )
            labels, area = _in_plane_parts(grown, normal, s)
            touching = np.zeros(len(area), bool)
            touching[labels[ndimage.binary_dilation(mask, _plane(normal)) & grown]] = True
            keep = touching & (area <= LUMEN_AREA_UM2)
            keep[0] = False
            lumen |= keep[labels]
        mask |= lumen
    for normal in range(3):  # holes of the mask in the planes (rings that the response shows all round)
        holes = ndimage.binary_fill_holes(mask, _plane(normal)) & ~mask
        labels, area = _in_plane_parts(holes, normal, s)
        small = area <= LUMEN_AREA_UM2
        small[0] = False
        mask |= small[labels]
    return ndimage.distance_transform_edt(mask, sampling=s[::-1]).astype(np.float32)


def _merge_through(pieces: list[list[int]], position: np.ndarray) -> list[list[int]]:
    """Join, at every branch point, the two pieces that continue each other most nearly in a straight line.

    Args:
        pieces: Node lists of skeleton pieces; pieces that meet share their end node.
        position: (n, 3) um position of every node (any fixed axis order).

    Returns:
        The node lists after joining (a joined list holds the shared node once).
    """
    ends: dict[int, list[tuple[int, int]]] = {}  # branch node -> [(piece, side 0 start / 1 end)]
    for i, nodes in enumerate(pieces):
        if len(nodes) > 1:
            for side in (0, 1):
                ends.setdefault(nodes[-side], []).append((i, side))
    link: dict[tuple[int, int], tuple[int, int]] = {}
    for node, touching in sorted(ends.items()):
        if len(touching) < 3:
            continue
        out = {}  # direction in which each piece leaves the branch point
        for i, side in touching:
            nodes = pieces[i] if side == 0 else pieces[i][::-1]
            away = np.linalg.norm(position[nodes] - position[node], axis=1)
            far = nodes[int(np.argmax(away >= min(MERGE_REACH_UM, away.max())))]
            vector = position[far] - position[node]
            out[i, side] = vector / max(float(np.linalg.norm(vector)), 1e-12)
        pairs = sorted((float(out[a] @ out[b]), a, b) for a, b in itertools.combinations(touching, 2) if a[0] != b[0])
        for cosine, a, b in pairs:
            if cosine <= -np.cos(np.radians(MERGE_DEG)) and a not in link and b not in link:
                link[a], link[b] = b, a
    merged, done = [], set()
    for first in range(len(pieces)):
        if first in done:
            continue
        start, side, seen = first, 0, {first}
        while (start, side) in link and link[start, side][0] not in seen:  # back to a free end (or round a loop)
            start, side = link[start, side][0], 1 - link[start, side][1]
            seen.add(start)
        nodes = pieces[start] if side == 0 else pieces[start][::-1]
        done.add(start)
        current, out_side = start, 1 - side
        while (current, out_side) in link and link[current, out_side][0] not in done:
            following, in_side = link[current, out_side]
            nodes = nodes + (pieces[following] if in_side == 0 else pieces[following][::-1])[1:]
            done.add(following)
            current, out_side = following, 1 - in_side
        merged.append(nodes)
    return merged


def _chain(graph: nx.Graph, start: int, first: int) -> list[int]:
    """Walk a skeleton forest from a node through its neighbour `first` until a node whose degree is not 2.

    Args:
        graph: Skeleton forest.
        start: Node where the walk begins.
        first: Neighbour of start that gives the direction.

    Returns:
        The nodes of the walk, start and the final node included.
    """
    nodes = [start, first]
    while graph.degree(nodes[-1]) == 2:
        a, b = graph.neighbors(nodes[-1])
        nodes.append(a if a != nodes[-2] else b)
    return nodes


def _centre_lines(
    depth: np.ndarray, s: np.ndarray, prune_um: float, fins: list | None = None
) -> tuple[np.ndarray, list[list[int]]]:
    """Centre lines of a vessel body: skeleton, spanning forest, spur pruning, cut at branch points, merge through.

    Args:
        depth: (z, y, x) body depth map (see body).
        s: um per voxel (x, y, z), shape (3,).
        prune_um: End spurs shorter than max(prune_um, twice the depth at their branch point) are removed.
        fins: A list to which the (m, 3) skeleton voxels (z, y, x) removed as fins are appended (None: not kept).

    Returns:
        (voxels, pieces): (n, 3) skeleton voxel indices (z, y, x) and the pieces as lists of rows of voxels. Skeleton
        voxels inside the body of a skeleton voxel at least FIN_RATIO times deeper (closer to it than its depth) are
        removed first: they are fins of the skeleton towards the rough wall of a wide vessel, not vessels.
    """
    mask = depth > 0
    skeleton = skeletonize(mask)
    # skimage's 3D thinning deletes a whole object whose cross-section is an even number of voxels wide everywhere
    # (a 2 x 2 or 4 x 4 rod vanishes); such objects are thinned again after growing them by one voxel on one side
    # of every axis, which makes every width odd (their centre line then sits up to half a voxel off)
    labels, count = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    lost = np.setdiff1d(np.arange(1, count + 1), labels[skeleton])
    if lost.size:
        skeleton |= skeletonize(ndimage.binary_dilation(np.isin(labels, lost), np.ones((2, 2, 2), bool)))
    voxels = np.argwhere(skeleton)  # (n, 3) in (z, y, x), sorted
    if len(voxels):
        position, ridge = voxels * s[::-1], depth[tuple(voxels.T)].astype(np.float64)
        fin = np.zeros(len(voxels), bool)
        for deep, inside in enumerate(cKDTree(position).query_ball_point(position, ridge)):
            inside = np.asarray(inside, dtype=int)
            fin[inside[ridge[inside] * FIN_RATIO <= ridge[deep]]] = True
        if fins is not None:
            fins.append(voxels[fin])
        voxels = voxels[~fin]
    if not len(voxels):
        return voxels, []
    lookup = np.full(depth.shape, -1, np.int64)
    lookup[tuple(voxels.T)] = np.arange(len(voxels))
    graph = nx.Graph()
    graph.add_nodes_from(range(len(voxels)))
    for offset in itertools.product((-1, 0, 1), repeat=3):
        if offset <= (0, 0, 0):  # each of the 13 remaining offsets links a pair once
            continue
        neighbour = voxels + offset
        inside = np.all((neighbour >= 0) & (neighbour < depth.shape), axis=1)
        other = np.full(len(voxels), -1, np.int64)
        other[inside] = lookup[tuple(neighbour[inside].T)]
        weight = float(np.linalg.norm(np.array(offset) * s[::-1]))
        keep = np.nonzero(other >= 0)[0]
        graph.add_weighted_edges_from(zip(keep.tolist(), other[keep].tolist(), itertools.repeat(weight)))
    graph = nx.minimum_spanning_tree(graph)  # drops the corner triangles of a 26-connected skeleton
    changed = True
    while changed:  # prune short end spurs until none is left
        changed = False
        for leaf in [n for n in graph if graph.degree(n) == 1]:
            if leaf not in graph or graph.degree(leaf) != 1:
                continue
            chain = _chain(graph, leaf, next(iter(graph.neighbors(leaf))))
            length = sum(graph.edges[a, b]["weight"] for a, b in itertools.pairwise(chain))
            if graph.degree(chain[-1]) >= 3 and length < max(prune_um, 2 * depth[tuple(voxels[chain[-1]])]):
                graph.remove_nodes_from(chain[:-1])
                changed = True
    # cut at the remaining branch points (a pruned spur leaves a point of degree 2, which is not cut)
    pieces, walked = [], set()
    for node in sorted(n for n in graph if graph.degree(n) != 2):
        if graph.degree(node) == 0:
            pieces.append([node])
        for first in sorted(graph.neighbors(node)):
            if (node, first) not in walked:
                chain = _chain(graph, node, first)
                walked.update({(node, first), (chain[-1], chain[-2])})
                pieces.append(chain)
    return voxels, _merge_through(pieces, voxels * s[::-1])


def faint_body(tube: np.ndarray, depth: np.ndarray, spacing: float | Sequence[float]) -> np.ndarray:
    """Body of the ridges that stand out against their own surroundings rather than against the block threshold (the
    body of the faint pass of candidates).

    Args:
        tube: (z, y, x) tube response.
        depth: (z, y, x) depth map of the ordinary body (its voxels and their neighbours are left out).
        spacing: um per voxel (x, y, z) or one number.

    Returns:
        float32 (z, y, x) depth map (see body) of the voxels whose response is at least FAINT_STANDOUT times the
        local 90th percentile of the response: that percentile is taken in cubes of FAINT_WINDOW_UM on a grid of half
        that step and interpolated linearly in between (the same test as for the waypoints of a faint trace).
    """
    s = _spacing3(spacing)
    step = np.maximum(np.round(FAINT_WINDOW_UM / 2 / s[::-1]).astype(int), 1)  # grid step in voxels (z, y, x)
    centres = [np.arange(0, n, k) for n, k in zip(tube.shape, step, strict=True)]
    local = np.empty([len(c) for c in centres])
    for index in itertools.product(*(range(len(c)) for c in centres)):
        window = tuple(slice(max(c[i] - k, 0), c[i] + k + 1) for c, i, k in zip(centres, index, step, strict=True))
        local[index] = np.percentile(tube[window], 90)
    position = np.meshgrid(*(np.arange(n) / k for n, k in zip(tube.shape, step, strict=True)), indexing="ij")
    reference = ndimage.map_coordinates(local, position, order=1, mode="nearest")
    ordinary = ndimage.binary_dilation(depth > 0)
    standout = np.where(ordinary, 0.0, tube / np.maximum(reference, 1e-6))
    return body(standout, s, FAINT_STANDOUT)


def faint_body_along(
    tube: np.ndarray, origin: Sequence[float], spacing: float | Sequence[float], points: Sequence[Sequence[float]]
) -> np.ndarray:
    """The faint tube's own body along a line, as a faint trace (path with tube) builds it from its waypoints.

    Args:
        tube: (z, y, x) tube response.
        origin: um position (x, y, z) of voxel [0, 0, 0].
        spacing: um per voxel (x, y, z) or one number.
        points: (k, 3) points (x, y, z) in um, k >= 1: the waypoints of a faint trace, or a whole centre line.

    Returns:
        float32 (z, y, x) depth map (see body) of the voxels within FAINT_CORRIDOR_UM of the straight legs between
        consecutive points whose response is at least FAINT_BODY_FRACTION of the median response at the points.
    """
    s, origin = _spacing3(spacing), np.asarray(origin, dtype=np.float64)
    marks = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    ridge = float(np.median(_sample(tube, origin, s, marks)))
    shape = np.array(tube.shape[::-1])
    voxels = np.clip(np.rint((marks - origin) / s), 0, shape - 1).astype(int)
    inside = np.zeros(tube.shape, bool)
    margin = int(np.ceil(FAINT_CORRIDOR_UM / s.min()))
    for a, b in itertools.pairwise(voxels if len(voxels) > 1 else np.repeat(voxels, 2, axis=0)):
        low, high = np.maximum(np.minimum(a, b) - margin, 0), np.minimum(np.maximum(a, b) + margin + 1, shape)
        box = (slice(low[2], high[2]), slice(low[1], high[1]), slice(low[0], high[0]))
        grid = np.stack(np.meshgrid(*(np.arange(low[k], high[k]) * s[k] for k in (2, 1, 0)), indexing="ij"), -1)[
            ..., ::-1
        ]
        a_um, b_um = a * s, b * s
        along = np.clip(((grid - a_um) @ (b_um - a_um)) / max((b_um - a_um) @ (b_um - a_um), 1e-12), 0, 1)
        corridor = np.linalg.norm(grid - (a_um + along[..., None] * (b_um - a_um)), axis=-1) <= FAINT_CORRIDOR_UM
        inside[box] |= corridor & (tube[box] >= FAINT_BODY_FRACTION * ridge)
    return ndimage.distance_transform_edt(inside, sampling=s[::-1]).astype(np.float32)


def candidates(
    tube: np.ndarray,
    direction: np.ndarray,
    image: np.ndarray,
    origin: Sequence[float],
    spacing: float | Sequence[float],
    threshold: float,
    min_length_um: float = 40.0,
    z_cone_deg: float = 25.0,
    depth: np.ndarray | None = None,
    faint: bool = False,
) -> list[dict]:
    """Centre lines of the connected ridges of the thresholded tube filter, as candidate vessels.

    The vessel body (see body, with the image) is thinned (skimage skeletonize); the 26-connected skeleton becomes a
    spanning forest; end spurs shorter than min_length_um / 2 or than twice the body depth at their branch point are
    pruned; the forest is cut at its remaining branch points, and at each branch point the two pieces that continue
    each other most nearly (directions over MERGE_REACH_UM within MERGE_DEG of a straight line) are joined again, so
    a blob touching a tube neither cuts the tube nor joins it, and stays its own piece. Every piece is one candidate.
    Its length is that of its voxel line smoothed by a Gaussian of 2 voxels (ends kept), which removes the staircase.
    Pieces shorter than min_length_um / 2 are always dropped. A piece between min_length_um / 2 and min_length_um is
    kept only when it is not along_z and its score is at least the 90th percentile of the scores of the pieces at
    least min_length_um long (none is kept when there is no such piece).

    With faint, a second pass does the same on the ridges that stand out against their own surroundings instead of
    the block threshold (see faint_body; thin vessels in blocks whose threshold the bright sheath sets), outside
    the ordinary body and its neighbours, with its own short-piece rule; its candidates carry "faint": True.

    Args:
        tube: (z, y, x) filter response from tubeness.
        direction: (z, y, x, 3) tube axes from tubeness (only its shape is checked: the axes of a candidate come
            from its own centre line).
        image: (z, y, x) image the filter was run on (for the contrast).
        origin: um position (x, y, z) of voxel [0, 0, 0].
        spacing: um per voxel (x, y, z) or one number.
        threshold: Filter response above which a voxel belongs to a ridge (image counts).
        min_length_um: Shortest centre line kept without condition.
        z_cone_deg: Half angle of the cone around z for along_z.
        depth: The body depth map when the caller has it already (body(tube, spacing, threshold, image=image));
            None: computed here that way.
        faint: Also run the faint pass.

    Returns:
        Dicts {"point" (the middle of the body across the line at the centre-line voxel nearest the middle of its
        length, as snap finds it), "ends" [(x, y, z), (x, y, z)],
        "length_um", "score" (mean response on the line), "contrast"
        (mean image value on the line over the median of a ring at 3 to 5 times the mean body depth on the line around
        it, floored at 1 count), "axis" (principal direction of the line, largest component positive),
        "z_angle_deg" (angle between axis and z, 0 to 90), "beaded" (the image above the ring background, sampled
        along the line, falls somewhere between two brighter stretches to under BEAD_DIP of the lesser of them: a
        chain of blobs, not a tube), "along_z" (z_angle_deg <= z_cone_deg and either shorter than 4 * min_length_um or
        beaded: the blur streaks and chains of them), "faint" (found by the faint pass), "line" (the smoothed centre
        line as [[x, y, z], ...] at even steps of at most LINE_STEP_UM, "ends" being its first and last point),
        "meets" (two lists, for end 0 and end 1, of the indices in this returned list of the other candidates of the
        same pass that end at or pass through that end's branch point: the skeleton (26-connected, the fins removed
        by _centre_lines included) leads from the end voxel to a voxel of theirs through at most MEET_REACH_UM of
        voxels of no candidate (fins, dropped pieces); so a thinner branch whose fin removal stops it short of a
        thicker vessel still names it. Empty at a free end; pieces dropped by the length rules are not named)},
        longest first, in plain Python types.

    Raises:
        ValueError: If the array shapes do not match.
    """
    s, origin = _spacing3(spacing), np.asarray(origin, dtype=np.float64)
    if tube.ndim != 3 or image.shape != tube.shape or direction.shape != (*tube.shape, 3):
        raise ValueError(f"shapes do not match: tube {tube.shape}, direction {direction.shape}, image {image.shape}")
    depth = body(tube, s, threshold, image=image) if depth is None else depth
    passes = [(depth, False), *([(faint_body(tube, depth, s), True)] if faint else [])]
    angles = np.linspace(0.0, 2 * np.pi, 12, endpoint=False)
    kept = []
    skeletons = []  # per pass: owner of every skeleton voxel, the fins included (-1: no candidate)
    for number, (depth, is_faint) in enumerate(passes):
        fins = []
        voxels, pieces = _centre_lines(depth, s, min_length_um / 2, fins)
        skeletons.append({tuple(v): -1 for v in [*voxels.tolist(), *(fins[0].tolist() if fins else [])]})
        found = []
        for chain in pieces:
            zyx = voxels[chain]
            at = tuple(zyx.T)
            voxel_line = points = origin + zyx[:, ::-1] * s
            if len(points) > 2:  # smooth the voxel staircase (it adds up to 10 % length), ends kept
                inner = ndimage.gaussian_filter1d(points, 2.0, axis=0, mode="nearest")
                points = np.concatenate([points[:1], inner[1:-1], points[-1:]])
            arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
            if len(points) < 2 or arc[-1] < min_length_um / 2:  # always dropped (single voxels included)
                continue
            middle = np.array([np.interp(arc[-1] / 2, arc, points[:, k]) for k in range(3)])
            nearest = int(np.argmin(np.linalg.norm(points - middle, axis=1)))
            axis, tangents = np.linalg.svd(points - points.mean(0))[2][0], np.gradient(points, axis=0)
            middle = _deepest(depth, origin, s, voxel_line[nearest], tangents[nearest])  # the middle, as snap finds it
            width = max(float(depth[at].mean()), float(s.min()))
            ring = []
            for i in np.unique(np.linspace(0, len(points) - 1, min(len(points), 16)).round().astype(int)):
                e1, e2 = _perpendiculars(tangents[i])
                circle = np.cos(angles)[:, None] * e1 + np.sin(angles)[:, None] * e2
                ring.append(points[i] + np.linspace(3 * width, 5 * width, 3)[:, None, None] * circle[None])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                background = float(np.nanmedian(_sample(image, origin, s, np.concatenate(ring))))
            signed = _signed_axis(axis)
            z_angle = _z_angle(np.array(signed))
            # beads, not a tube: along the line the image falls between two brighter stretches to under BEAD_DIP of them
            along = np.nan_to_num(_sample(image, origin, s, points)) - background
            before, after = np.fmax.accumulate(along), np.fmax.accumulate(along[::-1])[::-1]
            beaded = bool(np.any(along[1:-1] < BEAD_DIP * np.minimum(before, after)[1:-1]))
            count = int(np.ceil(arc[-1] / LINE_STEP_UM)) + 1  # even steps of at most LINE_STEP_UM
            line = np.stack([np.interp(np.linspace(0, arc[-1], count), arc, points[:, k]) for k in range(3)], 1)
            found.append(
                {
                    "point": tuple(float(v) for v in middle),
                    "ends": [tuple(float(v) for v in line[0]), tuple(float(v) for v in line[-1])],
                    "line": line.tolist(),
                    "_meeting": (number, [tuple(v) for v in zyx.tolist()]),  # pass, voxels (z, y, x) in order
                    "length_um": float(arc[-1]),
                    "score": float(tube[at].mean()),
                    "contrast": float(image[at].mean() / max(background, 1.0)),
                    "axis": signed,
                    "z_angle_deg": z_angle,
                    "beaded": beaded,
                    "along_z": bool((arc[-1] < 4 * min_length_um or beaded) and z_angle <= z_cone_deg),
                    "faint": is_faint,
                }
            )
        long_scores = [c["score"] for c in found if c["length_um"] >= min_length_um]
        top = np.quantile(long_scores, 0.9) if long_scores else np.inf
        kept += [c for c in found if c["length_um"] >= min_length_um or (not c["along_z"] and c["score"] >= top)]
    kept.sort(key=lambda c: (-c["length_um"], -c["score"], c["point"]))
    for j, c in enumerate(kept):
        number, chain = c["_meeting"]
        for v in chain:
            skeletons[number][v] = j
    steps = [(np.array(d) * s[::-1], d) for d in itertools.product((-1, 0, 1), repeat=3) if any(d)]
    for j, c in enumerate(kept):  # from each end through the skeleton voxels of no candidate, up to MEET_REACH_UM
        number, chain = c["_meeting"]
        owner, c["meets"] = skeletons[number], [[], []]
        for end, start in enumerate((chain[0], chain[-1])):
            reached, front, met = {start: 0.0}, [start], {owner[start]} - {-1, j}  # a shared branch point
            while front:
                v = front.pop()
                for step, d in steps:
                    w = (v[0] + d[0], v[1] + d[1], v[2] + d[2])
                    if owner.get(w, j) != -1:  # not skeleton, or its own line: not walked; another's: met
                        met |= {owner.get(w, j)} - {j}
                        continue
                    far = reached[v] + float(np.linalg.norm(step))
                    if far <= MEET_REACH_UM and far < reached.get(w, np.inf):
                        reached[w] = far
                        front.append(w)
            c["meets"][end] = sorted(met)
    for c in kept:
        del c["_meeting"]
    return kept


def _measure(
    image: np.ndarray, depth: np.ndarray, origin: np.ndarray, s: np.ndarray, point: np.ndarray, axis: np.ndarray
) -> tuple[float, float, float, float, bool]:
    """Radii, contrast and body depth of a point on a vessel.

    Args:
        image: (z, y, x) image.
        depth: (z, y, x) body depth map (see body).
        origin: um position (x, y, z) of voxel [0, 0, 0].
        s: um per voxel (x, y, z), shape (3,).
        point: (3,) point (x, y, z) in um.
        axis: (3,) vessel direction (x, y, z).

    Returns:
        (radius_um, radius_half_um, contrast, depth_um, in_body): the outer radii from the profile (see _profile)
        and by half maximum (nan when there is none; the body depth depends on the
        threshold and is not a radius); depth_um is trilinear and in_body uses the nearest voxel.
    """
    voxel = np.rint((point - origin) / s).astype(int)[::-1]
    in_body = bool(np.all((voxel >= 0) & (voxel < depth.shape)) and depth[tuple(voxel)] > 0)
    radius_um, radius_half_um, contrast = _profile(image, origin, s, point, axis, inside=in_body)
    depth_um = float(_sample(depth, origin, s, point[None])[0])
    return radius_um, radius_half_um, contrast, depth_um, in_body


def _deepest(depth: np.ndarray, origin: np.ndarray, s: np.ndarray, point: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """The middle of the vessel body across its axis near a point (a thinned line can run some um off it).

    Args:
        depth: (z, y, x) body depth map.
        origin: um position (x, y, z) of voxel [0, 0, 0].
        s: um per voxel (x, y, z), shape (3,).
        point: (3,) point (x, y, z) in um on the centre line.
        axis: (3,) direction of the vessel there.

    Returns:
        (3,) centroid of the points of the disc across the axis (radius: the depth at the point plus one voxel) whose
        depth is within half a voxel of the largest depth on the disc; the point itself when the disc has no depth.
    """
    e1, e2 = _perpendiculars(axis)
    reach = float(_sample(depth, origin, s, point[None])[0]) + s.min()
    if not np.isfinite(reach):
        return point
    grid = np.arange(-reach, reach + 1e-9, s.min() / 2)
    u, v = (a.ravel() for a in np.meshgrid(grid, grid))
    disc = point + u[np.hypot(u, v) <= reach, None] * e1 + v[np.hypot(u, v) <= reach, None] * e2
    values = np.nan_to_num(_sample(depth, origin, s, disc))
    if values.max() <= 0:
        return point
    return disc[values >= values.max() - s.min() / 2].mean(axis=0)


def snap(
    image: np.ndarray,
    depth: np.ndarray,
    origin: Sequence[float],
    spacing: float | Sequence[float],
    point: Sequence[float],
    radius_um: float = 10.0,
) -> dict:
    """Move a point to the nearest ridge of the vessel body's depth map: the middle of the vessel, not its bright wall.

    The ridge is the body's centre line as candidates finds it (skeleton with end spurs shorter than SNAP_PRUNE_UM or
    twice the depth pruned), computed in a box around the point with a margin of radius_um + SNAP_MARGIN_UM. Its local
    axis is the principal direction of the ridge voxels of its piece within AXIS_REACH_UM. From the nearest ridge voxel
    the point goes to the middle of the body across that axis (the centroid of the deepest part of the disc across
    it: a thinned line can run some um off the middle), then to sub-voxel by mean shift in that plane: the centroid of
    the image above the background (median of the samples between depth + 1 voxel and 1.5 times that) within depth +
    1 voxel, recentred until it stops. A symmetric vessel, solid or wall-stained, has its centroid on the axis; a
    centroid that wanders more than one voxel away belongs to something else and is not used.

    Args:
        image: (z, y, x) image (for the sub-voxel step, radius and contrast).
        depth: (z, y, x) body depth map from body.
        origin: um position (x, y, z) of voxel [0, 0, 0].
        spacing: um per voxel (x, y, z) or one number.
        point: (x, y, z) in um.
        radius_um: Largest distance in um to the ridge point.

    Returns:
        {"point" (x, y, z), "axis" (unit, largest component positive; zeros at a single-voxel ridge), "radius_um"
        (outer radius, see the module docstring, nan when there is none), "radius_half_um" (by half maximum),
        "contrast",
        "moved_um", "depth_um" (body depth at the point), "radius_resolved" (radius at least RESOLVED_UM; below it
        the true radius is only known to be at most about that)} in plain Python types.

    Raises:
        ValueError: If the point is not finite, the shapes differ, or no ridge point lies within radius_um.
    """
    s, origin, point = _spacing3(spacing), np.asarray(origin, dtype=np.float64), np.asarray(point, dtype=np.float64)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError(f"point must be 3 finite numbers, got {point.tolist()}")
    if depth.shape != image.shape:
        raise ValueError(f"shapes do not match: depth {depth.shape}, image {image.shape}")
    centre = (point - origin) / s
    reach = (radius_um + SNAP_MARGIN_UM) / s
    low = np.clip(np.floor(centre - reach), 0, np.array(depth.shape[::-1])).astype(int)
    high = np.clip(np.ceil(centre + reach) + 1, 0, np.array(depth.shape[::-1])).astype(int)
    box = depth[low[2] : high[2], low[1] : high[1], low[0] : high[0]]
    voxels, pieces = _centre_lines(box, s, SNAP_PRUNE_UM) if box.size else (np.zeros((0, 3), int), [])
    owner = {node: k for k, nodes in enumerate(pieces) for node in nodes}  # pruned spurs belong to no piece
    corner = origin + low * s
    ridge = corner + voxels[:, ::-1] * s
    members = np.array(sorted(owner), dtype=int)
    distance = np.linalg.norm(ridge[members] - point, axis=1) if len(members) else np.array([np.inf])
    if distance.min() > radius_um:
        raise ValueError(f"no ridge of the vessel body lies within {radius_um} um of {tuple(point.tolist())}")
    nearest = int(members[int(np.argmin(distance))])
    line = ridge[pieces[owner[nearest]]]
    near = line[np.linalg.norm(line - ridge[nearest], axis=1) <= AXIS_REACH_UM]
    axis = np.linalg.svd(near - near.mean(0))[2][0] if len(near) > 1 else np.zeros(3)
    found = _deepest(depth, origin, s, ridge[nearest], axis) if len(near) > 1 else ridge[nearest].copy()
    if len(near) > 1:  # sub-voxel: centroid of the image above background across the vessel (wall or lumen alike)
        e1, e2 = _perpendiculars(axis)
        window = float(_sample(depth, origin, s, found[None])[0]) + s.min()
        grid = np.arange(-1.5 * window, 1.5 * window + 1e-9, s.min() / 2)
        u, v = (a.ravel() for a in np.meshgrid(grid, grid))
        across, shifted = np.hypot(u, v), found.copy()
        for _ in range(50):  # mean shift: the window recentred on the centroid until it stops moving
            values = _sample(image, origin, s, shifted + u[:, None] * e1 + v[:, None] * e2)
            ring = values[(across > window) & np.isfinite(values)]
            weight = np.where(across <= window, np.clip(values - np.median(ring), 0, None), 0.0) if ring.size else 0 * u
            weight = np.nan_to_num(weight)
            if weight.sum() <= 0:
                break
            moved = (weight @ u) / weight.sum() * e1 + (weight @ v) / weight.sum() * e2
            shifted = shifted + moved
            if np.linalg.norm(shifted - found) > s.min() or np.linalg.norm(moved) < 0.01 * s.min():
                break
        if np.linalg.norm(shifted - found) <= s.min():  # a centroid farther than a voxel is not the same vessel
            found = shifted
    radius_value, radius_half, contrast, depth_um, _ = _measure(image, depth, origin, s, found, axis)
    return {
        "point": tuple(float(v) for v in found),
        "axis": _signed_axis(axis),
        "radius_um": float(radius_value),
        "contrast": contrast,
        "moved_um": float(np.linalg.norm(found - point)),
        "depth_um": depth_um,
        "radius_resolved": bool(radius_value >= RESOLVED_UM),
        "radius_half_um": float(radius_half),
    }


def radius(
    image: np.ndarray,
    origin: Sequence[float],
    spacing: float | Sequence[float],
    point: Sequence[float],
    axis: Sequence[float],
) -> float:
    """Outer vessel radius at a point (EDGE_FRACTION, centred smaller side: see the module docstring;
    radius_half_um of path and measure_line give the half-maximum reading).

    Args:
        image: (z, y, x) image.
        origin: um position (x, y, z) of voxel [0, 0, 0].
        spacing: um per voxel (x, y, z) or one number.
        point: (x, y, z) in um on the centre line.
        axis: (x, y, z) vessel direction.

    Returns:
        Radius in um; nan when there is no maximum at the centre or the point lies outside the array.
    """
    s = _spacing3(spacing)
    return _profile(image, origin, s, np.asarray(point, dtype=np.float64), np.asarray(axis, dtype=np.float64))[0]


def _running(arc: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Running median and interquartile range over RADIUS_WINDOW_UM of arc of the finite values along a line.

    Args:
        arc: (n,) arc length of the points in um.
        values: (n,) own measurements, nan where none (at least one finite).

    Returns:
        (median, iqr): (n,) each; where a window holds no value the median is interpolated linearly along the line
        (the ends take the nearest) and the iqr is nan. One failed or speckled section cannot make the median jump.
    """
    valid = np.isfinite(values)
    window = np.abs(arc[:, None] - arc[None, valid]) <= RADIUS_WINDOW_UM / 2
    median, iqr = np.full(len(arc), np.nan), np.full(len(arc), np.nan)
    for i, row in enumerate(window):
        if row.any():
            low, median[i], high = np.percentile(values[valid][row], [25, 50, 75])
            iqr[i] = high - low
    known = np.isfinite(median)
    return np.interp(arc, arc[known], median[known]), iqr


def measure_line(
    image: np.ndarray,
    depth: np.ndarray,
    origin: Sequence[float],
    spacing: float | Sequence[float],
    points: np.ndarray,
) -> dict:
    """Measures of a fixed polyline along a vessel, point by point as given (path measures its result with this).

    Args:
        image: (z, y, x) image.
        depth: (z, y, x) body depth map from body.
        origin: um position (x, y, z) of voxel [0, 0, 0].
        spacing: um per voxel (x, y, z) or one number.
        points: (n, 3) polyline in um, n >= 2, finite, with positive length.

    Returns:
        {"radius_um" (n,) (outer radius, wall included, see the module docstring: the running median of the points'
        own measurements over RADIUS_WINDOW_UM of arc; where a window holds none, linearly interpolated along the line,
        the ends taking the nearest value), "radius_point_um" (n,) (each point's own measurement, nan where none),
        "radius_half_um" (n,) (the same by half maximum, nan throughout when no point has one), "radius_spread_um"
        (n,) (interquartile range of the own measurements in the running window: how far they disagree there),
        "radius_valid" (n,) bool (the point has its own measurement), "radius_measured" (share of radius_valid),
        "radius_resolved" (n,)
        bool (the radius is at least RESOLVED_UM; below it the true radius is only known to be at most about that),
        "in_body" (n,) bool (nearest voxel inside the body), "in_body_share" (share of the length inside the body,
        with the line sampled every GAP_STEP_UM or finer, each sample standing for its own step), "longest_gap_um"
        (longest stretch of that fine sampling outside the body, 0 when none), "gap_at" ((x, y, z) at the middle of
        that stretch, None when none), "length_um", "contrast" (n,), "weakest": {"index", "contrast"}
        (lowest contrast), "tortuosity" (length over the straight distance between the two ends), "z_angle_deg"
        (angle between the end-to-end direction and z, 0 to 90), "along_z_share" (share of the length whose local
        direction lies within 25 degrees of z)}. Arrays are numpy, scalars plain floats.

    Raises:
        ValueError: If points is not a finite (n, 3) array with n >= 2 and positive length, the shapes differ, or no
            point has a radius ("no measurable tube along this path").
    """
    s, origin = _spacing3(spacing), np.asarray(origin, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.all(np.isfinite(points)):
        raise ValueError("points must be a finite (n, 3) array with n >= 2")
    if depth.shape != image.shape:
        raise ValueError(f"shapes do not match: depth {depth.shape}, image {image.shape}")
    pieces = np.diff(points, axis=0)
    steps = np.linalg.norm(pieces, axis=1)
    arc = np.concatenate([[0.0], np.cumsum(steps)])
    if arc[-1] <= 0:
        raise ValueError("the path has zero length")
    tangents = np.gradient(points, axis=0)
    measures = [_measure(image, depth, origin, s, p, t) for p, t in zip(points, tangents, strict=True)]
    radii = np.array([m[0] for m in measures])  # each point's own measurement (nan where none)
    halves = np.array([m[1] for m in measures])
    valid = np.isfinite(radii)
    if not valid.any():
        raise ValueError("no measurable tube along this path")
    filled, spread = _running(arc, radii)
    filled_half = _running(arc, halves)[0] if np.isfinite(halves).any() else halves
    contrast = np.array([m[2] for m in measures])
    in_body = np.array([m[4] for m in measures])
    weakest = int(np.nanargmin(contrast)) if np.isfinite(contrast).any() else 0
    straight = float(np.linalg.norm(points[-1] - points[0]))
    # in the body or not along the line, sampled finely: a gap shorter than the point step must show
    count = np.maximum(np.ceil(steps / GAP_STEP_UM).astype(int), 1)
    fine = np.concatenate(
        [a + np.outer(np.arange(n) / n, b - a) for a, b, n in zip(points[:-1], points[1:], count, strict=True)]
    )
    piece_um = np.repeat(steps / count, count)  # the length each fine sample stands for
    voxel = np.rint((fine - origin) / s).astype(int)[:, ::-1]
    within = np.all((voxel >= 0) & (voxel < depth.shape), axis=1)
    fine_in = np.zeros(len(fine), bool)
    fine_in[within] = depth[tuple(voxel[within].T)] > 0
    runs = np.split(np.arange(len(fine)), np.nonzero(np.diff(fine_in.astype(int)))[0] + 1)
    gaps = [run for run in runs if not fine_in[run[0]]]
    widest = max(gaps, key=lambda run: piece_um[run].sum()) if gaps else None
    gap = float(piece_um[widest].sum()) if gaps else 0.0
    gap_at = tuple(float(v) for v in fine[widest].mean(axis=0)) if gaps else None
    vertical = np.array([_z_angle(piece) <= 25.0 for piece in pieces])
    return {
        "radius_um": filled,
        "radius_point_um": radii,
        "radius_half_um": filled_half,
        "radius_spread_um": spread,
        "radius_valid": valid,
        "radius_measured": float(valid.mean()),
        "radius_resolved": filled >= RESOLVED_UM,
        "in_body": in_body,
        "in_body_share": float(piece_um[fine_in].sum() / piece_um.sum()),  # exactly 0 or 1 at the extremes, never -0 %
        "longest_gap_um": gap,
        "gap_at": gap_at,
        "length_um": float(arc[-1]),
        "contrast": contrast,
        "weakest": {"index": weakest, "contrast": float(contrast[weakest])},
        "tortuosity": float(arc[-1]) / straight if straight > 0 else float("nan"),
        "z_angle_deg": _z_angle(points[-1] - points[0]),
        "along_z_share": float(steps[vertical].sum() / arc[-1]),
    }


def _ridge_near(
    tube: np.ndarray,
    smooth: np.ndarray,
    noise: float,
    origin: np.ndarray,
    s: np.ndarray,
    point: np.ndarray,
    index: int,
) -> np.ndarray:
    """The ridge of the tube response next to a waypoint of a faint trace, refused when it lies on nothing.

    Args:
        tube: (z, y, x) tube response.
        smooth: (z, y, x) image smoothed by a Gaussian of one voxel.
        noise: The block's pixel noise (robust standard deviation of image minus smooth), in counts.
        origin: um position (x, y, z) of voxel [0, 0, 0].
        s: um per voxel (x, y, z), shape (3,).
        point: (3,) waypoint (x, y, z) in um.
        index: Number of the waypoint, for the message.

    Returns:
        (3,) um position of the voxel of largest response within FAINT_SNAP_UM of the point.

    Raises:
        ValueError: If the smoothed image at that voxel stands less than RIDGE_FLOOR pixel-noise standard deviations
            above the median of the smoothed image in a shell 30 to 60 um around it (the message gives the
            numbers): the click is on nothing. This floor does not judge whether a ridge is a vessel (a blob passes
            it too).
    """
    centre = (point - origin) / s
    shape = np.array(tube.shape[::-1])

    def ball(about: np.ndarray, inner: float, outer: float) -> tuple[tuple[slice, ...], np.ndarray, np.ndarray]:
        """Box around a voxel position (x, y, z) and the masks of distance <= outer and inner <= distance <= outer."""
        low = np.clip(np.floor(about - outer / s), 0, shape).astype(int)
        high = np.clip(np.ceil(about + outer / s) + 1, 0, shape).astype(int)
        z, y, x = ((np.arange(low[k], high[k]) - about[k]) * s[k] for k in (2, 1, 0))
        distance = np.sqrt(z[:, None, None] ** 2 + y[None, :, None] ** 2 + x[None, None, :] ** 2)
        box = (slice(low[2], high[2]), slice(low[1], high[1]), slice(low[0], high[0]))
        return box, distance <= outer, (distance >= inner) & (distance <= outer)

    box, near, _ = ball(centre, 0.0, FAINT_SNAP_UM)
    best = np.unravel_index(int(np.argmax(np.where(near, tube[box], -1))), near.shape)
    ridge = np.array(best) + np.array([b.start for b in box])  # (z, y, x)
    shell_box, _, shell = ball(ridge[::-1].astype(float), RIDGE_SHELL_UM[0], RIDGE_SHELL_UM[1])
    surroundings = float(np.median(smooth[shell_box][shell]))
    standout = (float(smooth[tuple(ridge)]) - surroundings) / max(noise, 1e-9)
    if not standout >= RIDGE_FLOOR:
        raise ValueError(
            f"waypoint {index} {tuple(np.round(point, 1).tolist())}: no ridge within {FAINT_SNAP_UM} um stands out: "
            f"the image at the strongest tube response there is {standout:.1f} pixel-noise standard deviations "
            f"({noise:.1f} counts) above its {RIDGE_SHELL_UM[0]:g} to {RIDGE_SHELL_UM[1]:g} um surroundings "
            f"(needs {RIDGE_FLOOR})"
        )
    return origin + ridge[::-1] * s


def path(
    image: np.ndarray,
    depth: np.ndarray,
    origin: Sequence[float],
    spacing: float | Sequence[float],
    waypoints: Sequence[Sequence[float]],
    step_um: float = 8.0,
    tube: np.ndarray | None = None,
) -> dict:
    """Minimal-cost path through consecutive waypoints along the middle of the vessel body, resampled and smoothed.

    The cost per um is 1 / (0.02 + depth / D), depth from body and D its 99th percentile over the body (clipped to 1):
    along the middle of the deepest vessels it is about 1, at the edge of a body or in a thin vessel higher, and
    outside the body 50, high but finite, so a path can bridge a gap and shows it (in_body). Each leg is a geodesic
    (in um, 26-connected, skimage MCP_Geometric) inside the box of its two waypoints with a margin of max(40 um, half
    the distance). The voxel route is smoothed with a Gaussian of step_um / 2 along its length (ends kept) and
    resampled at even steps as close as possible to step_um.

    Faint mode (tube given), for a vessel below the body threshold: every waypoint first moves to the ridge of the tube
    response (its largest value within FAINT_SNAP_UM). It is refused only when the image there (smoothed by one voxel)
    stands less than RIDGE_FLOOR pixel-noise standard deviations of the block above the median of a shell of
    RIDGE_SHELL_UM around it: the floor catches clicks on nothing, it does not tell a faint tube from a blob (no point
    test can), so the judgement of a faint trace rests with its warnings, its evidence picture and the verifier. The
    cost is made from the response alone, normalised by the median ridge value R of the waypoints:
    1 / (0.02 + clip(tube / R, 0, 1)), so a brighter vessel is no cheaper than the faint one, and each leg is
    confined to a corridor of FAINT_CORRIDOR_UM around its straight line. The body used for the measures (in_body,
    in_body_share, longest_gap_um, gap_at) is then the faint tube's own, faint_body_along of the moved waypoints: the
    voxels of the corridors where the response is at least FAINT_BODY_FRACTION of R; a gap is a stretch where the tube
    fades under that.

    Args:
        image: (z, y, x) image (for radius and contrast).
        depth: (z, y, x) body depth map from body.
        origin: um position (x, y, z) of voxel [0, 0, 0].
        spacing: um per voxel (x, y, z) or one number.
        waypoints: (k, 3) points (x, y, z) in um, k >= 2; the path starts at the first and ends at the last exactly.
        step_um: Spacing of the output points in um.
        tube: (z, y, x) tube response for faint mode (None: the body mode above).

    Returns:
        {"points" (n, 3), "waypoints_used" (k, 3) (the waypoints after the move to the ridge in faint mode, as given
        otherwise), "body_depth" (the (z, y, x) depth map the measures used: the faint tube's own in faint mode, depth
        otherwise; measure_line(image, body_depth, ...) of a run of the points gives them the same in_body and own
        radii, except the own radius at a new end, whose direction is then one-sided: a cut path can be measured
        again consistently)} plus every key of measure_line of those points (radius_um, radius_valid, radius_measured,
        in_body, in_body_share, length_um, contrast, weakest, tortuosity (length over the end-to-end distance),
        z_angle_deg, along_z_share).

    Raises:
        ValueError: If there are fewer than 2 waypoints, one is not finite or lies outside the array, the shapes
            differ, the path has zero length, no point has a radius ("no measurable tube along this path"), or in
            faint mode a waypoint has no ridge that stands out.
    """
    s, origin = _spacing3(spacing), np.asarray(origin, dtype=np.float64)
    marks = np.asarray(waypoints, dtype=np.float64)
    if marks.ndim != 2 or marks.shape[1] != 3 or len(marks) < 2:
        raise ValueError("waypoints must be a (k, 3) array with k >= 2")
    if depth.shape != image.shape or (tube is not None and tube.shape != image.shape):
        raise ValueError(f"shapes do not match: depth {depth.shape}, image {image.shape}")
    shape = np.array(image.shape[::-1])
    index = (marks - origin) / s
    for i, (mark, at) in enumerate(zip(marks, index, strict=True)):
        if not np.all(np.isfinite(mark)):
            raise ValueError(f"waypoint {i} {tuple(mark.tolist())} is not finite")
        if np.any(at < -0.5) or np.any(at > shape - 0.5):
            low, high = origin - s / 2, origin + (shape - 0.5) * s
            raise ValueError(
                f"waypoint {i} {tuple(mark.tolist())} lies outside the array "
                f"(low {tuple(low.tolist())}, high {tuple(high.tolist())})"
            )
    if tube is not None:
        smooth = ndimage.gaussian_filter(np.asarray(image, dtype=np.float32), 1.0)
        noise = 1.4826 * float(np.median(np.abs(np.asarray(image, dtype=np.float32) - smooth)))
        marks = np.array([_ridge_near(tube, smooth, noise, origin, s, mark, i) for i, mark in enumerate(marks)])
        ridge = float(np.median(_sample(tube, origin, s, marks)))
        index = (marks - origin) / s
    else:
        inside = depth[depth > 0]
        scale = float(np.percentile(inside, 99)) if inside.size else 1.0
    voxels = np.clip(np.rint(index), 0, shape - 1).astype(int)
    route = [marks[0]]
    for a, b in itertools.pairwise(voxels):
        reach = FAINT_CORRIDOR_UM if tube is not None else max(40.0, 0.5 * float(np.linalg.norm((b - a) * s)))
        margin = int(np.ceil(reach / s.min()))
        low, high = np.maximum(np.minimum(a, b) - margin, 0), np.minimum(np.maximum(a, b) + margin + 1, shape)
        box = (slice(low[2], high[2]), slice(low[1], high[1]), slice(low[0], high[0]))
        if tube is not None:  # the response itself inside a corridor around the straight leg
            grid = np.stack(np.meshgrid(*(np.arange(low[k], high[k]) * s[k] for k in (2, 1, 0)), indexing="ij"), -1)
            a_um, b_um = a * s, b * s
            along = np.clip(
                ((grid[..., ::-1] - a_um) @ (b_um - a_um)) / max((b_um - a_um) @ (b_um - a_um), 1e-12), 0, 1
            )
            corridor = np.linalg.norm(grid[..., ::-1] - (a_um + along[..., None] * (b_um - a_um)), axis=-1)
            corridor = corridor <= FAINT_CORRIDOR_UM
            cost = np.where(corridor, 1.0 / (0.02 + np.clip(tube[box] / ridge, 0, 1)), np.inf)
        else:
            cost = 1.0 / (0.02 + np.clip(depth[box] / scale, 0, 1))
        mcp = MCP_Geometric(cost, sampling=tuple(s[::-1]))
        start, end = tuple((a - low)[::-1].tolist()), tuple((b - low)[::-1].tolist())
        mcp.find_costs([start], [end])
        steps = np.array(mcp.traceback(end))[1:]
        route.extend(origin + (steps[:, ::-1] + low) * s)
    route[-1] = marks[-1]
    route = np.array(route)
    route = route[np.concatenate([[True], np.linalg.norm(np.diff(route, axis=0), axis=1) > 0])]
    dense = _resample(route, s.min())
    smooth = ndimage.gaussian_filter1d(dense, (step_um / 2) / s.min(), axis=0, mode="nearest")
    smooth[0], smooth[-1] = dense[0], dense[-1]
    points = _resample(smooth, step_um)
    if tube is not None:
        depth = faint_body_along(tube, origin, s, marks)
    measures = measure_line(image, depth, origin, s, points)
    return {"points": points, "waypoints_used": marks, "body_depth": depth, **measures}


def straighten(
    image: np.ndarray,
    origin: Sequence[float],
    spacing: float | Sequence[float],
    points: np.ndarray,
    half_width_um: float = 30.0,
    step_um: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """The image resampled along a path, as two planes through the path.

    Each plane is spanned by the path direction and one of two perpendicular directions that turn as little as
    possible along the path (rotation-minimising frame), the direction smoothed along the path over half_width_um / 3
    so that the planes turn gradually through a kink.

    Args:
        image: (z, y, x) image.
        origin: um position (x, y, z) of voxel [0, 0, 0].
        spacing: um per voxel (x, y, z) or one number.
        points: (n, 3) path in um, n >= 2.
        half_width_um: Half width of the planes in um.
        step_um: Sample step in um across the path and (as close as an even split of the length allows) along it.

    Returns:
        Two float32 (width, length) arrays, width = 2 * round(half_width_um / step_um) + 1, row width // 2 on the
        path, column 0 at the first point; nan outside the array.

    Raises:
        ValueError: If the path has fewer than 2 points or zero length.
    """
    s = _spacing3(spacing)
    # the frame turns over a third of the half width: at a kink the planes' columns would otherwise swing through the
    # whole turn within one step, and the far rows of neighbouring columns sample tens of um apart (vertical streaks)
    x, _, normal, binormal = _frame(points, step_um, half_width_um / 3)
    half = round(half_width_um / step_um)
    offsets = np.arange(-half, half + 1) * step_um
    first, second = (
        _sample(image, origin, s, x[None] + offsets[:, None, None] * e[None]).astype(np.float32)
        for e in (normal, binormal)
    )
    return first, second


def cross_sections(
    image: np.ndarray,
    origin: Sequence[float],
    spacing: float | Sequence[float],
    points: np.ndarray,
    count: int = 8,
    half_width_um: float = 30.0,
    step_um: float = 1.5,
) -> np.ndarray:
    """Planes perpendicular to a path at count evenly spaced positions (the middles of count equal parts).

    Args:
        image: (z, y, x) image.
        origin: um position (x, y, z) of voxel [0, 0, 0].
        spacing: um per voxel (x, y, z) or one number.
        points: (n, 3) path in um, n >= 2.
        count: Number of planes (>= 1).
        half_width_um: Half width of the planes in um.
        step_um: Sample step in um.

    Returns:
        float32 (count, w, w), w = 2 * round(half_width_um / step_um) + 1; element [k, i, j] lies at offset i along
        the first and j along the second perpendicular direction of straighten (centre w // 2 on the path); nan
        outside the array.

    Raises:
        ValueError: If count < 1, the path has fewer than 2 points or zero length.
    """
    if count < 1:
        raise ValueError(f"count must be at least 1, got {count}")
    s = _spacing3(spacing)
    x, _, normal, binormal = _frame(points, step_um)
    pick = np.rint((np.arange(count) + 0.5) / count * (len(x) - 1)).astype(int)
    half = round(half_width_um / step_um)
    offsets = np.arange(-half, half + 1) * step_um
    grid = (
        x[pick][:, None, None]
        + offsets[None, :, None, None] * normal[pick][:, None, None]
        + offsets[None, None, :, None] * binormal[pick][:, None, None]
    )
    return _sample(image, origin, s, grid).astype(np.float32)
