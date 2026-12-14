"""Network skeleton: candidate centre lines of a dense network of thin tubes (6 to 30 um wide), by ridge tracking.

Made for the endomucin mesh, where the block threshold of geometry.candidates finds only fragments. Steps:
1. Filter. The image is resampled along z by 1 / Z_STRETCH (3 um to about 5.4 um, near the native 6 um), which
   undoes the microscope's z blur for the filter: a dot (1.8 times longer in z than across) becomes round and scores
   0, and a horizontal thin tube gets a round cross-section. geometry.tubeness runs on that grid at SCALES_UM, and
   its response is divided by the local pixel noise (SNR, in pixel-noise standard deviations).
2. Tracking. Seeds are voxels whose SNR is at least SEED_SNR and is the largest across the local tube axis. From
   each seed, strongest first, a track steps one voxel at a time along the tube axis in both directions. Every step
   is re-centred on the peak of the SNR in a disc across the axis, so the line keeps to the middle of the tube, in
   depth too. A track stops where the mean SNR of its last RUN_STEPS steps falls below RUN_MIN (its weak tail is cut
   off), where it turns more than TURN_DEG within RUN_STEPS steps, where its direction crosses 45 degrees from the
   horizontal (a level tube does not turn into a z streak, nor a steep one into a level tube), or where it runs into
   an earlier track. In the last case its end is joined to that track, which makes a branch point. A track that
   comes back to its own earlier part (LOOP_STEPS) stops there, so a closed ring of tube becomes one line once round.
   Such a line (ends within LOOP_UM) is returned as two arcs, cut at its start and half way round, that meet each
   other at both ends: no piece meets itself, and the two arcs form one group.
3. Linking. A free end continues to the nearest point of another track that lies within LINK_UM ahead (within
   LINK_DEG of its direction over the last HEADING_UM) when the mean SNR along the straight gap is at
   least LINK_SNR, shortest gaps first. Two free ends that reach each other become one line; an end that reaches the
   middle of a track becomes a branch point.
4. Pieces. Lines are smoothed and split where they climb steeper than STEEP_SLOPE over STEEP_WINDOW_UM of arc. Steep
   runs shorter than STEEP_KEEP * min_length_um are dropped: they are the z streaks of blobs, and real vessels this
   steep and this short cannot be told from them; longer steep runs are kept and flagged along_z. Stretches that run
   straight along x or y (GRID_UM, GRID_OFF_UM, GRID_DEG) are the microscope's grid lines and are dropped too.
   Pieces that are weak or uneven along their length (WEAK_SNR, WEAK_SHARE, SNR_CV: chains of dots) and straight
   faint pieces along x or y (STRIPE_DEG, STRIPE_OFF_UM, STRIPE_SNR: the light-sheet stripes) are dropped. Pieces
   shorter than min_length_um / 2 are dropped. Then a connected group of pieces (linked where an end of one meets
   the other anywhere along it) shorter than min_length_um in total is dropped as a speck, and all pieces of longer
   groups are kept, whatever their own length. A kept piece without a band of its own in bright surroundings
   (inside a wide bright patch or along its edge: CONTRAST_REACH_UM, CONTRAST_PROMINENCE, CONTRAST_SURROUND) is
   flagged "low_contrast", not dropped. Every piece carries the width of the bright structure across it
   ("width_um", WIDTH_REACH_UM, WIDTH_FAR_UM) as a description.

Coordinates follow geometry: arrays (z, y, x), points (x, y, z) in um, origin = um position of voxel [0, 0, 0].
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable, Sequence

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from vessel_trace import geometry as g

# How the values were found: measured on the pilot4 caches (mesh block b23_7_9, dot block b26_7_7, three more) and
# on the synthetic network of the tests.
Z_STRETCH = 1.8  # z/xy ratio of the FWHM of small isolated dots: median 1.7 (b26_7_7), 2.25 (b23_7_9), 1.75 (b44_11_9)
SCALES_UM = (3.0, 5.0)  # filter scales; adding 9 um changed nothing on the mesh block and joined dots into tubes
NOISE_WINDOW_UM = 60.0  # cube in which the local pixel noise is measured
SEED_SNR = 1.2  # least SNR of a seed; accepted mesh tubes have median SNR 1.4 to 5 along their lines
RUN_MIN = 0.4  # with SEED_SNR 1.2 gives 17 mm of mesh lines and 9 mm of dot lines in the cells; 1.5 and 0.5: 11 and 5
RUN_STEPS = 5  # steps (about 15 um) over which RUN_MIN and TURN_DEG are judged
SNAP_VOX = 1.5  # radius (filter voxels) of the disc across the axis in which a step is re-centred
PEAK_SHARE = 0.8  # a step goes to the centroid of the disc samples above this share of their maximum (sub-voxel)
TURN_DEG = 60.0  # a track stops where it turns more than this within RUN_STEPS steps (no hairpins)
CLAIM_VOX = 2  # radius (filter voxels) around a track's points that a later track may not enter
LOOP_STEPS = 3 * CLAIM_VOX  # a track that comes within CLAIM_VOX of its own point this many steps back closed a loop
MAX_STEPS = 20000  # guard: one half of a track longer than this (60 mm on 3 um voxels) is an error
LINK_UM = 25.0  # longest gap bridged from a free end to another track
LINK_DEG = 35.0  # a bridged gap lies within this of the free end's direction
LINK_SNR = 0.5  # least mean SNR along a bridged gap
HEADING_UM = 15.0  # arc over which the direction of a free end is measured
STEEP_WINDOW_UM = 10.0  # arc over which the steepness of a line is measured
STEEP_SLOPE = 0.707  # |dz| / arc above this (45 degrees) is steep: the limit of 10 um in z within 10 um of arc
STEEP_KEEP = 4.0  # steep runs at least this many min_length_um long are kept (as for geometry.candidates' along_z)
MEET_UM = 4.5  # an end within this of another piece's line meets that piece
LOOP_UM = 15.0  # a piece whose two ends lie this close (and that is more than 4 times as long) is a closed loop
# Dot chains: a piece is dropped when more than WEAK_SHARE of its points have an SNR below WEAK_SNR, or when the
# standard deviation of its SNR is above SNR_CV times its mean. Operating points (line length in the cell of the mesh
# block b23_7_9 / of the dot block b26_7_7 / share of the confirmed mesh segments covered, xy and 3D):
# no rule 17.1 / 9.2 mm / 0.97, 0.73; WEAK_SHARE 0.4, SNR_CV 0.7 (chosen by the lead: the mesh pieces it keeps are
# the dim ones) 13.5 / 4.1 mm / 0.94, 0.73; 0.3 and 0.7: 11.6 / 2.6 mm / 0.94, 0.73; 0.4 and 0.6: 12.2 / 3.2 mm /
# 0.89, 0.63. The rule rests on that measurement only and has no synthetic test: a synthetic row of dots 12 um apart
# gives the same 48 um piece with and without it, and rows 16 or 20 um apart give no piece even without it.
WEAK_SNR = 0.6  # SNR below which a point of a piece is weak
WEAK_SHARE = 0.4  # largest share of weak points in a kept piece
SNR_CV = 0.7  # largest standard deviation of the SNR along a kept piece, over its mean
STRIPE_DEG = 10.0  # the light-sheet stripes along y (and lines along x): a piece within STRIPE_DEG of the x or y
STRIPE_OFF_UM = 4.0  # axis, straight (within STRIPE_OFF_UM of its chord in x, y) and with a mean SNR below
STRIPE_SNR = 1.2  # STRIPE_SNR is dropped: 15 pieces (0.6 mm) on the mesh, 12 (0.4 mm) on the dot block
LINE_STEP_UM = 3.0  # step of the returned lines
# "low_contrast": the line has no band of its own in bright surroundings (inside a wide bright patch, or along the
# edge of one). Per line point, base = the higher of the two minima of the horizontal across-profile within
# CONTRAST_REACH_UM on each side. "prominence" = median along the line of (line - base); flagged when it is below
# CONTRAST_PROMINENCE and the median of (base - the block's 20th percentile) is above CONTRAST_SURROUND, both in
# pixel-noise standard deviations (the second keeps faint tubes on dark ground unflagged). Fitted on the first-pass
# verdicts of one batch (pilot5, b13_11_8 and b23_7_9): prominence median 3.5 on the 31 lines rejected in the bright
# mass of b13_11_8, 14.8 and 12.1 on the confirmed lines of the two blocks; the rule flags 19 of 31 rejected, 0 of 25
# and 1 of 41 confirmed, 3 of 34 and 0 of 14 uncertain, none of 7 dismissed lines called real tubes. A warning only.
CONTRAST_REACH_UM = 25.0
CONTRAST_PROMINENCE = 5.0
CONTRAST_SURROUND = 2.0
# "width_um": the median along the line of the width of the bright structure across it, in the horizontal plane:
# per line point, the run of the across-profile (out to WIDTH_REACH_UM on each side, 1.5 um steps) that contains the
# line and stays above half of (line - far background), far background = the lower of the medians of the profile from
# WIDTH_FAR_UM to WIDTH_REACH_UM on the two sides (one side when the other leaves the block; None when both do). A
# description, not a filter. Measured on the first-pass verdicts of pilot6 (249 adopted lines, five interior blocks):
# median 19.5 um (p90 27) for confirmed lines, 25.5 for uncertain, 30 for rejected; fitted on four blocks and tested
# on the fifth, "over 30 um" chose 30 in every fold and caught 25 of 52 rejected and 29 of 115 uncertain lines at a cost
# of 1 of 48 confirmed. It is not a flag because a real tube beside a bright band or at a junction reads wide too: both
# dismissed lines the verifiers called real tubes read 33 and 48 um, and two confirmed lines 35 and 36 um.
WIDTH_REACH_UM = 80.0
WIDTH_FAR_UM = 50.0
SMOOTH_POINTS = 2.0  # Gaussian smoothing (points) of a track; without it steps of one filter voxel (5.4 um) in z made
# half of the mesh lines steep somewhere
GRID_UM = 60.0  # grid line: a stretch this long that runs straight (within GRID_OFF_UM) within GRID_DEG of the x or y
GRID_OFF_UM = 1.0  # axis; the mesh block has 0.35 mm of them at fixed x (about 11494, 11930, 11958) and y (about
GRID_DEG = 2.0  # 4070), the dot block 0.06 mm; 45 um also cut a synthetic tube curving with a radius of 170 um


def _noise(image: np.ndarray, voxel_um: np.ndarray) -> np.ndarray:
    """Local pixel noise: 1.4826 x the median of |image - image smoothed by one voxel| in cubes, interpolated.

    Args:
        image: (z, y, x) float32 image.
        voxel_um: um per voxel along (z, y, x).

    Returns:
        float32 (z, y, x) noise standard deviation, at least 1e-3.
    """
    deviation = np.abs(image - ndimage.gaussian_filter(image, 1.0))
    step = np.maximum(np.round(NOISE_WINDOW_UM / 2 / voxel_um).astype(int), 1)
    centres = [np.arange(0, n, k) for n, k in zip(image.shape, step, strict=True)]
    local = np.empty([len(c) for c in centres], np.float32)
    for index in itertools.product(*(range(len(c)) for c in centres)):
        window = tuple(slice(max(c[i] - k, 0), c[i] + k + 1) for c, i, k in zip(centres, index, step, strict=True))
        local[index] = 1.4826 * np.median(deviation[window])
    position = np.meshgrid(*(np.arange(n) / k for n, k in zip(image.shape, step, strict=True)), indexing="ij")
    return np.maximum(ndimage.map_coordinates(local, position, order=1, mode="nearest"), 1e-3).astype(np.float32)


def _track(snr: np.ndarray, direction: np.ndarray, voxel_um: np.ndarray, origin: np.ndarray) -> list[dict]:
    """Ridge tracks from the seeds, strongest first (step 2 of the module docstring).

    Args:
        snr: (z, y, x) SNR on the filter grid.
        direction: (z, y, x, 3) unit tube axis (x, y, z) on the filter grid.
        voxel_um: um per filter voxel along (z, y, x).
        origin: um position (x, y, z) of voxel [0, 0, 0] (for the error message only).

    Returns:
        Dicts {"points" (n, 3) float voxel positions (z, y, x) in order, "hits" [end 0, end 1] index of the track that
        end was joined to, or -1}. A track that comes back to its own earlier part (a closed loop of tube) stops
        there: a ring becomes one line once round, cut where it started.

    Raises:
        RuntimeError: If one half of a track takes more than MAX_STEPS steps (a guard; names the seed).
    """
    shape = np.array(snr.shape)
    axis = direction[..., ::-1]  # (z, y, x) components, matching voxel positions
    # seeds: SNR >= SEED_SNR and not below the SNR one voxel away on either side across the axis
    idx = np.argwhere(snr >= SEED_SNR)
    t = axis[tuple(idx.T)].astype(np.float64)
    helper = np.eye(3)[np.argmin(np.abs(t), axis=1)]
    e1 = helper - np.sum(helper * t, axis=1, keepdims=True) * t
    e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
    e2 = np.cross(t, e1)
    centre = snr[tuple(idx.T)]
    ridge = np.any(t != 0, axis=1)
    for e in (e1, -e1, e2, -e2):
        ridge &= centre >= ndimage.map_coordinates(snr, (idx + e).T, order=1, mode="nearest")
    seeds = idx[ridge][np.argsort(-centre[ridge], kind="stable")]
    grid = np.arange(-SNAP_VOX, SNAP_VOX + 1e-9, 0.5)
    u, v = (a.ravel() for a in np.meshgrid(grid, grid))
    inside = u**2 + v**2 <= SNAP_VOX**2 + 1e-9
    u, v = u[inside], v[inside]
    ball = np.argwhere(np.ones((2 * CLAIM_VOX + 1,) * 3, bool)) - CLAIM_VOX
    ball = ball[(ball**2).sum(1) <= CLAIM_VOX**2]
    owner = np.zeros(snr.shape, np.int32)  # 1 + index of the track that claimed a voxel
    tracks: list[dict] = []
    for seed in seeds:
        if owner[tuple(seed)]:
            continue
        number = len(tracks) + 1
        halves, hits = [], []
        visited = {tuple(w): 0 for w in (seed + ball).tolist()}  # own voxels -> signed step (seed 0, second half < 0)
        for sign in (1, -1):
            p, t = seed.astype(np.float64), sign * axis[tuple(seed)].astype(np.float64)
            points, values, turns, hit = [], [], [t], -1
            steep = abs(t[0] * voxel_um[0]) > STEEP_SLOPE * np.linalg.norm(t * voxel_um)
            while True:
                if len(values) >= MAX_STEPS:
                    at = origin + seed[::-1] * voxel_um[::-1]
                    raise RuntimeError(f"a track from the seed at {tuple(at.round(1))} um ran over {MAX_STEPS} steps")
                helper = np.eye(3)[int(np.argmin(np.abs(t)))]
                a = helper - (helper @ t) * t
                a /= np.linalg.norm(a)
                disc = p + t + u[:, None] * a + v[:, None] * np.cross(t, a)
                found = ndimage.map_coordinates(snr, disc.T, order=1, mode="constant", cval=-1.0)
                k = int(np.argmax(found))
                top = np.maximum(found - PEAK_SHARE * found[k], 0.0)  # sub-voxel: centroid of the top of the peak
                p = (top @ disc) / top.sum() if found[k] > 0 else disc[k]
                values.append(float(found[k]))
                if found[k] < 0 or (len(values) >= RUN_STEPS and np.mean(values[-RUN_STEPS:]) < RUN_MIN):
                    break  # left the array, or too weak
                cell = tuple(np.clip(np.rint(p).astype(int), 0, shape - 1))
                if owner[cell] and owner[cell] != number:
                    hit = owner[cell] - 1
                    points.append(p)
                    break
                step = sign * (len(points) + 1)
                if abs(step - visited.get(cell, step)) > LOOP_STEPS:
                    break  # back on its own earlier part: a closed loop
                f = axis[cell].astype(np.float64)
                if np.any(f):
                    t = t + np.sign(f @ t) * f
                    t /= np.linalg.norm(t)
                turns.append(t)
                if turns[max(len(turns) - 1 - RUN_STEPS, 0)] @ t < np.cos(np.radians(TURN_DEG)) or steep != (
                    abs(t[0] * voxel_um[0]) > STEEP_SLOPE * np.linalg.norm(t * voxel_um)
                ):
                    break  # a hairpin, or a turn across 45 degrees from the horizontal
                points.append(p)
                for w in (np.rint(p).astype(int) + ball).tolist():
                    visited.setdefault(tuple(w), step)
            if hit < 0:
                while points and values[len(points) - 1] < RUN_MIN:
                    points.pop()
            halves.append(points)
            hits.append(hit)
        line = np.array([*halves[1][::-1], seed.astype(np.float64), *halves[0]])
        hits = hits[::-1]
        for end in (0, 1):  # a joined end continues to the nearest point of the track it ran into
            if hits[end] >= 0:
                other = tracks[hits[end]]["points"]
                near = other[int(np.argmin(np.linalg.norm(other - line[-end], axis=1)))]
                line = np.vstack([line, near]) if end else np.vstack([near, line])
        claim = (np.rint(line).astype(int)[:, None, :] + ball[None]).reshape(-1, 3)
        claim = claim[np.all((claim >= 0) & (claim < shape), axis=1)]
        free = owner[tuple(claim.T)] == 0
        owner[tuple(claim[free].T)] = number
        tracks.append({"points": line, "hits": hits})
    return tracks


def _link(
    lines: list[np.ndarray], hits: list[list[int]], gap_snr: Callable[[np.ndarray], np.ndarray]
) -> list[np.ndarray]:
    """Bridge gaps from free ends to other lines (step 3 of the module docstring).

    Args:
        lines: Polylines (n, 3) in um.
        hits: Per line, [end 0, end 1] index of the line that end is already joined to, or -1 (a free end).
        gap_snr: Function from (m, 3) um points to their SNR.

    Returns:
        The lines after joining: a free end whose gap ends within MEET_UM of a free end of the other line is merged
        with that line into one, any other bridged end is extended to the point it reaches (a branch point).
    """
    if not lines:
        return []
    owner = np.concatenate([np.full(len(p), i) for i, p in enumerate(lines)])
    tree = cKDTree(np.concatenate(lines))
    position = tree.data
    proposals = []
    for i, p in enumerate(lines):
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        if arc[-1] < HEADING_UM:  # too short to have a direction worth following
            continue
        for end in (0, 1):
            if hits[i][end] >= 0:
                continue
            tip = p[-end]
            back = p[int(np.argmin(np.abs(arc - (arc[-1] - HEADING_UM if end else HEADING_UM))))]
            heading = (tip - back) / max(float(np.linalg.norm(tip - back)), 1e-9)
            best = None
            for k in tree.query_ball_point(tip, LINK_UM):
                j = int(owner[k])
                gap = position[k] - tip
                length = float(np.linalg.norm(gap))
                if j == i or length < 1e-6 or gap @ heading < length * np.cos(np.radians(LINK_DEG)):
                    continue
                if best is None or length < best[0]:
                    best = (length, j, k)
            if best is None:
                continue
            length, j, k = best
            steps = np.linspace(0.0, 1.0, max(int(length / 1.5), 2))[:, None]
            if float(np.mean(gap_snr(tip + steps * (position[k] - tip)))) >= LINK_SNR:
                proposals.append((length, i, end, j, position[k]))
    # accept the shortest gaps first; a target within MEET_UM of a free end of its line joins the two ends
    link: dict[tuple[int, int], tuple[int, int]] = {}
    extend: dict[tuple[int, int], np.ndarray] = {}
    for length, i, end, j, target in sorted(proposals, key=lambda r: r[0]):
        if (i, end) in link or (i, end) in extend:
            continue
        partner = [e for e in (0, 1) if np.linalg.norm(lines[j][-e] - target) <= MEET_UM and hits[j][e] < 0]
        if partner and (j, partner[0]) not in link and (j, partner[0]) not in extend:
            link[i, end], link[j, partner[0]] = (j, partner[0]), (i, end)
        else:
            extend[i, end] = target
    lines = [p.copy() for p in lines]
    for (i, end), target in extend.items():
        lines[i] = np.vstack([lines[i], target]) if end else np.vstack([target, lines[i]])
    merged, done = [], set()
    for first in range(len(lines)):
        if first in done:
            continue
        start, side, seen = first, 0, {first}
        while (start, side) in link and link[start, side][0] not in seen:  # back to a free end (or round a loop)
            start, side = link[start, side][0], 1 - link[start, side][1]
            seen.add(start)
        points = lines[start] if side == 0 else lines[start][::-1]
        done.add(start)
        current, out_side = start, 1 - side
        while (current, out_side) in link and link[current, out_side][0] not in done:
            following, in_side = link[current, out_side]
            points = np.vstack([points, lines[following] if in_side == 0 else lines[following][::-1]])
            done.add(following)
            current, out_side = following, 1 - in_side
        merged.append(points)
    return merged


def network(
    image: np.ndarray,
    origin: Sequence[float],
    spacing: float | Sequence[float],
    min_length_um: float = 40.0,
    z_cone_deg: float = 25.0,
) -> list[dict]:
    """Candidate centre lines of a dense network of thin tubes (see the module docstring for the method).

    Args:
        image: (z, y, x) image with isotropic voxels.
        origin: um position (x, y, z) of voxel [0, 0, 0].
        spacing: um per voxel, one number or (x, y, z) with equal values.
        min_length_um: Shortest piece kept without condition (pieces of half of it are kept where they meet another).
        z_cone_deg: Half angle of a cone around z in which a piece is along_z (pieces within 45 degrees of z always
            are).

    Returns:
        Dicts with the keys and meanings of geometry.candidates: "point" (middle of the line by arc length), "ends",
        "length_um", "score" (mean filter response on the line, image counts), "contrast" (mean image on the line over
        the median of a ring at 3 to 5 times the median radius around it, floored at 1 count), "axis", "z_angle_deg",
        "beaded", "along_z" (steeper than 45 degrees from the horizontal: a kept steep run, or z_angle_deg below 45
        or at most z_cone_deg; such lines cannot be told from z streak sheets and are judged from the side), "faint"
        (False), "line" (centre line [[x, y, z], ...] at even steps of at most LINE_STEP_UM, "ends" its first and last
        point), "meets" (for end 0 and end 1, the indices in the returned list of the other pieces whose line passes
        within MEET_UM of that end; empty at a free end); plus "radius_um" (per line point the outer radius by
        geometry.radius, None where it cannot be measured), "network" (True), "prominence" (median along the line of
        its height over the base, see the comment at CONTRAST_PROMINENCE, in pixel-noise standard deviations, one
        decimal; None where it cannot be measured) and "low_contrast" (no band of its own in bright surroundings: a
        warning, the piece is kept) and "width_um" (median width of the bright structure across the line at half
        height, see WIDTH_REACH_UM; one decimal; None where no far background lies in the block; a description,
        never a filter). Longest first, plain Python types.

    Raises:
        ValueError: If the image is not 3D or the spacing not isotropic.
    """
    s, origin = g._spacing3(spacing), np.asarray(origin, dtype=np.float64)
    if np.ndim(image) != 3 or not np.allclose(s, s[0], rtol=1e-6):
        raise ValueError(f"network needs a 3D image with isotropic voxels, got spacing {tuple(s)}")
    image = np.asarray(image, dtype=np.float32)
    # filter grid: z resampled by 1 / Z_STRETCH (linear interpolation, the end slices kept)
    depth = image.shape[0]
    count = max(round((depth - 1) / Z_STRETCH) + 1, 2)
    at = np.linspace(0.0, depth - 1, count)
    low = np.clip(at.astype(int), 0, max(depth - 2, 0))
    weight = (at - low)[:, None, None]
    small = image[low] * (1 - weight) + image[np.minimum(low + 1, depth - 1)] * weight
    scale = np.array([s[0], s[1], s[2] * max(depth - 1, 1) / (count - 1)])  # um per filter voxel (x, y, z)
    tube, direction = g.tubeness(small, s[0], SCALES_UM)
    snr = tube / _noise(small, scale[::-1])
    tracks = _track(snr, direction, scale[::-1], origin)
    del direction

    def sample(array: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Linear interpolation of a filter-grid array at (n, 3) um points (the nearest voxel outside)."""
        return ndimage.map_coordinates(array, ((points - origin) / scale)[:, ::-1].T, order=1, mode="nearest")

    lines = _link(
        [origin + t["points"][:, ::-1] * scale for t in tracks], [t["hits"] for t in tracks], lambda p: sample(snr, p)
    )
    pieces = []
    span = round(GRID_UM / LINE_STEP_UM)  # points in a grid test window
    for points in lines:
        if len(points) > 2:  # smooth the voxel steps, ends kept
            inner = ndimage.gaussian_filter1d(points, SMOOTH_POINTS, axis=0, mode="nearest")
            points = np.concatenate([points[:1], inner[1:-1], points[-1:]])
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        if arc[-1] < min_length_um / 2:
            continue
        arc_even = np.linspace(0.0, arc[-1], int(np.ceil(arc[-1] / LINE_STEP_UM)) + 1)
        points = np.stack([np.interp(arc_even, arc, points[:, k]) for k in range(3)], axis=1)
        window = [np.clip(arc_even + d * STEEP_WINDOW_UM / 2, 0, arc_even[-1]) for d in (-1, 1)]
        rise = np.abs(np.interp(window[1], arc_even, points[:, 2]) - np.interp(window[0], arc_even, points[:, 2]))
        kind = (rise > STEEP_SLOPE * np.maximum(window[1] - window[0], 1e-9)).astype(int)  # 0 level, 1 steep, 2 grid
        for start in range(len(points) - span):  # grid: straight in x, y and within GRID_DEG of the x or y axis
            flat = points[start : start + span + 1, :2] - points[start, :2]
            chord = float(np.linalg.norm(flat[-1]))
            unit = flat[-1] / max(chord, 1e-9)
            deviation = np.abs(flat[:, 0] * unit[1] - flat[:, 1] * unit[0]).max()
            aligned = min(abs(unit[0]), abs(unit[1])) <= np.sin(np.radians(GRID_DEG))
            if chord >= 0.9 * GRID_UM and aligned and deviation <= GRID_OFF_UM:
                kind[start : start + span + 1] = 2
        for run in np.split(np.arange(len(points)), np.nonzero(np.diff(kind))[0] + 1):
            length = arc_even[run[-1]] - arc_even[run[0]]
            steep_ok = kind[run[0]] == 1 and length >= STEEP_KEEP * min_length_um
            if length < min_length_um / 2 or not (kind[run[0]] == 0 or steep_ok):
                continue
            values = sample(snr, points[run])  # a dot chain: often weak between its dots, and uneven
            weak = np.mean(values < WEAK_SNR) > WEAK_SHARE or values.std() > SNR_CV * values.mean()
            flat = points[run][:, :2] - points[run[0], :2]  # a stripe: straight, faint, along x or y
            unit = flat[-1] / max(float(np.linalg.norm(flat[-1])), 1e-9)
            straight = np.abs(flat[:, 0] * unit[1] - flat[:, 1] * unit[0]).max() <= STRIPE_OFF_UM
            aligned = min(abs(unit[0]), abs(unit[1])) <= np.sin(np.radians(STRIPE_DEG))
            if not weak and not (straight and aligned and values.mean() < STRIPE_SNR):
                piece, gap = points[run], float(np.linalg.norm(points[run[-1]] - points[run[0]]))
                if gap <= LOOP_UM < length / 4:  # a closed loop: two arcs that meet each other at both ends
                    half = len(piece) // 2
                    bridge = np.linspace(0.0, 1.0, int(np.ceil(gap / LINE_STEP_UM)) + 1)[1:, None]
                    closing = np.vstack([piece[half:], piece[-1] + bridge * (piece[0] - piece[-1])])
                    pieces += [(piece[: half + 1], bool(kind[run[0]])), (closing, bool(kind[run[0]]))]
                else:
                    pieces.append((piece, bool(kind[run[0]])))

    def meeting(lines: list[np.ndarray]) -> list[list[list[int]]]:
        """Per line and end, the other lines that pass within MEET_UM of that end."""
        if not lines:
            return []
        owner = np.concatenate([np.full(len(p), i) for i, p in enumerate(lines)])
        tree = cKDTree(np.concatenate(lines))
        return [
            [sorted({int(owner[k]) for k in tree.query_ball_point(p[-end], MEET_UM)} - {i}) for end in (0, 1)]
            for i, p in enumerate(lines)
        ]

    kept = [(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()), (p, s)) for p, s in pieces]
    group = list(range(len(kept)))  # connected groups through meets, read in both directions (union-find)

    def root(i: int) -> int:
        """The representative of piece i's group."""
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for i, ends in enumerate(meeting([p for _, (p, _) in kept])):
        for j in ends[0] + ends[1]:
            group[root(i)] = root(j)
    total: dict[int, float] = {}
    for i, (n, _) in enumerate(kept):
        total[root(i)] = total.get(root(i), 0.0) + n
    kept = [r for i, r in enumerate(kept) if total[root(i)] >= min_length_um]  # groups shorter than this are specks
    steep = [s for _, (_, s) in sorted(kept, key=lambda r: -r[0])]
    pieces = [p for _, (p, _) in sorted(kept, key=lambda r: -r[0])]
    angles = np.linspace(0.0, 2 * np.pi, 12, endpoint=False)
    smooth = ndimage.gaussian_filter(image, 1.0)
    pixel_noise = max(1.4826 * float(np.median(np.abs(image - smooth))), 1e-6)
    dark = float(np.percentile(smooth, 20))  # the block's dark level
    reach = np.arange(3.0, CONTRAST_REACH_UM + 1e-9, 1.5)  # um out from the line on each side
    across = np.arange(-WIDTH_REACH_UM, WIDTH_REACH_UM + 1e-9, 1.5)  # um across the line (width_um)
    centre = len(across) // 2
    found = []
    for points, meets, is_steep in zip(pieces, meeting(pieces), steep, strict=True):
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        tangents = np.gradient(points, axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            radii = np.array([g.radius(image, origin, s, p, t) for p, t in zip(points, tangents, strict=True)])
            width = float(np.nanmedian(radii)) if np.isfinite(radii).any() else 2 * float(s[0])
            ring = []
            for i in np.unique(np.linspace(0, len(points) - 1, min(len(points), 16)).round().astype(int)):
                e1, e2 = g._perpendiculars(tangents[i])
                circle = np.cos(angles)[:, None] * e1 + np.sin(angles)[:, None] * e2
                ring.append(points[i] + np.linspace(3 * width, 5 * width, 3)[:, None, None] * circle[None])
            background = float(np.nanmedian(g._sample(image, origin, s, np.concatenate(ring))))
        along = np.nan_to_num(g._sample(image, origin, s, points))
        lifted = along - background
        before, after = np.fmax.accumulate(lifted), np.fmax.accumulate(lifted[::-1])[::-1]
        beaded = bool(np.any(lifted[1:-1] < g.BEAD_DIP * np.minimum(before, after)[1:-1]))
        axis = g._signed_axis(np.linalg.svd(points - points.mean(0))[2][0])
        z_angle = g._z_angle(np.array(axis))
        # own band: the line stands above the higher of the two minima of its horizontal across-profile
        level = np.cross(tangents, [0.0, 0.0, 1.0])
        level[np.linalg.norm(level, axis=1) < 1e-9] = [1.0, 0.0, 0.0]
        level /= np.linalg.norm(level, axis=1, keepdims=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sides = [
                np.nanmin(
                    g._sample(smooth, origin, s, points[:, None] + sign * reach[None, :, None] * level[:, None]), 1
                )
                for sign in (1, -1)
            ]
            base = np.fmax(*sides)
            above = g._sample(smooth, origin, s, points) - base
            measured = bool(np.isfinite(above).any())
            prominence = round(float(np.nanmedian(above)) / pixel_noise, 1) if measured else None
            low_contrast = measured and bool(
                np.nanmedian(above) < CONTRAST_PROMINENCE * pixel_noise
                and np.nanmedian(base) - dark > CONTRAST_SURROUND * pixel_noise
            )
            # width of the bright structure across the line: the run above half height that holds the line
            profile = g._sample(smooth, origin, s, points[:, None] + across[None, :, None] * level[:, None])
            outer = np.abs(across) >= WIDTH_FAR_UM
            far = np.fmin(
                np.nanmedian(profile[:, outer & (across < 0)], 1), np.nanmedian(profile[:, outer & (across > 0)], 1)
            )
            widths = []
            for row, low in zip(profile, far + 0.5 * (profile[:, centre] - far), strict=True):
                if not np.isfinite(low):
                    continue
                above_half = np.nan_to_num(row, nan=-np.inf) >= low
                if not above_half[centre]:
                    widths.append(0.0)
                    continue
                left = np.argmin(above_half[centre::-1]) if not above_half[: centre + 1].all() else centre + 1
                right = np.argmin(above_half[centre:]) if not above_half[centre:].all() else len(across) - centre
                widths.append((left + right - 1) * 1.5)
            width = round(float(np.median(widths)), 1) if widths else None
        found.append(
            {
                "point": tuple(float(np.interp(arc[-1] / 2, arc, points[:, k])) for k in range(3)),
                "ends": [tuple(float(v) for v in points[0]), tuple(float(v) for v in points[-1])],
                "length_um": float(arc[-1]),
                "score": float(sample(tube, points).mean()),
                "contrast": float(along.mean() / max(background, 1.0)),
                "axis": axis,
                "z_angle_deg": z_angle,
                "beaded": beaded,
                "along_z": bool(is_steep or z_angle < 45.0 or z_angle <= z_cone_deg),
                "faint": False,
                "line": points.tolist(),
                "meets": meets,
                "radius_um": [float(r) if np.isfinite(r) else None for r in radii],
                "network": True,
                "prominence": prominence,
                "low_contrast": low_contrast,
                "width_um": width,
            }
        )
    return found
