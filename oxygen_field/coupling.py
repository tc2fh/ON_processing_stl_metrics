"""Vessel-to-grid coupling of the whole-field solver: cuts every flowing segment into blood pieces, marks the lumen
cells of wide vessels (`voxelize_lumen`) and builds the exchange groups between blood pieces and tissue cells
(`build_exchange`).

An exchange group e belongs to one blood piece p(e), has a conductance G_e [U / mmHg] and a weight row w_e over
tissue cells (non-negative, summing to 1). Its flux from the blood into the tissue is
    G_e * (P_blood(p) - sum_c w_ec P(c)),
deposited in the cells with the same weights, so the coupling matrix  W^T G W  is symmetric positive semi-definite.
G_e is not fixed by the geometry alone: it depends on the decay length lambda = sqrt(D alpha / k) of the tissue, so
`Coupling.conductance(k)` returns it for the first-order consumption rate k the group sees (the secant slope
M0 / (P + Km) of the Michaelis-Menten law); the solver calls it every outer iteration.
All lengths are um; the grid is cell centered with cell (i, j, k) centered at origin + (index + 0.5) * h, axis order
x, y, z, flat index (i * ny + j) * nz + k.

Two treatments, chosen per segment by its diameter d (resolved when d >= switch_factor * h):

- Thin vessel: ring-kernel line source (the distributed-source idea of Koch, Schneider, Helmig and Jenny,
  J. Comput. Phys. 2020, whose source lies on a cylinder around the axis and whose cell values are averaged over the
  same cylinder; here the cylinder is sampled at nring points per sample and each point is spread to the 8 nearest
  cell centers with trilinear weights). The ring has radius rho = max(a, 0.5 h), a = d / 2. Source and average use
  the same weights. The lattice ring average of a unit line source in uniform tissue equals the continuum value
  K0(r_e / lambda) / (2 pi D alpha) with an equivalent radius r_e measured on the screened lattice Green function
  for random orientations and offsets (table RHO_E_EXCESS in rho / h and lambda / h; the spread over orientation and
  offset is 2 to 5 percent; `tests/test_oxygen_field.py` repeats the measurement). Between that ring average and
  the wall of a hollow vessel (no consumption inside radius a) the tension drop per flux is the closed form given in
  `Coupling.conductance`, in series with the wall resistance K. The validity range of the table is
  0.25 <= lambda / h <= 8 (held at the edges outside it) and rho / h <= 2. A single-cell well model (Peaceman
  1978/1983, r_e = 0.2 h) is not used: its r_e varies by tens of percent with orientation and offset of the line
  inside the cell. Weights that fall on lumen cells of resolved vessels are dropped and the rest renormalized. The
  tissue volume of a cell is its volume minus the lumen volume pi a^2 L of the pieces (spread over the cells by
  trilinear weights at the axis), so that the blood inside a thin vessel does not consume oxygen. The conductance
  of a group is scaled by the weight that falls on tissue cells (what falls on lumen cells exchanges with the lumen
  blood, not the tissue); without that scaling the whole flux of a thin piece next to a wide vessel landed on few
  cells and put two cells of the real tree 5.6 mmHg above the inlet (1.2 mmHg with it, default parameters; 6.3 mmHg
  with the human parameters of `scripts/oxygen_defaults.py`, see `FieldResult.overshoot`).
- Resolved vessel. Cells whose center lies inside the lumen (the cylinder of a wide segment, or the ball at a joint
  of two or more wide segments, so that a bend leaves no wedge; free ends stay flat, which the cap rule 4 relies on)
  are lumen cells (blood, no tissue unknown). Every face between a tissue cell and a lumen cell is a wall face. What
  is geometry and what is calibration:
  1. Radial resistance (derived). The face carries (P_blood - P(c)) * g with  g = A / (K pi d + R_annulus):
     the wall resistance per wall area K pi d in series with the diffusion resistance of the cylindrical annulus
     between a wall radius a_w and the tissue cell center (distance r_c from the vessel axis, measured, not assumed
     h / 2), screened by the decay length lambda of the tissue (a_w ln(r_c / a_w) / (D alpha) for lambda -> inf).
     A planar h / 2 resistance made resolved vessels 10 to 17 percent low (cylinder, not slab).
  2. Accuracy (measured, not derived). The voxelized lumen of a chain has the equivalent radius sqrt(N h^3 / (pi L))
     (N lumen cells, L chain length), which differs from the true radius a by up to 30 percent at 2 to 3.5 cells per
     diameter and follows the number of cell centers in the cross-section. The model uses the true radius a, so the
     uptake of a resolved vessel at 2 to 3.5 cells per diameter is within about +-10 percent per vessel position for
     most positions, with a tail to +18 and -10 percent (axis-aligned dense offset scan 0.96 to 1.15; at d/h = 3.0,
     4 cell centers in the section give +12 percent and 9 give -3.6 percent). Random orientations and offsets, 120
     draws (seeds 6 to 125) per case, d/h 2.2, 2.5 and 3.0, decay length 0.5, 1 and 3 cells (h = 10 um, length 30
     cells): central range (5th to 95th percentile) 0.956 to 1.087 of the Bessel value, mean 0.997 to 1.026, worst
     case 0.903 to 1.178 (upper tail 1.125 to 1.178 at d/h 2.2 and 2.5 with decay 0.5 and 1 cells, mostly vessels
     within a few degrees of a coordinate plane; at decay 3 cells and at d/h 3.0 the range is 0.938 to 1.081).
     A wall radius equal to the voxel radius overcorrected, and a half-weight mix reduced the axis-aligned range
     only, so neither is used.
  3. Area (a normalization, not a fit). A face stands for the true wall area h^2 / |n|_1 (n the unit radial direction
     at the face), the sum of these areas over the faces of a chain is then scaled to the true wall area  sum(pi d L)
     of the chain (a chain is a set of wide segments joined at nodes of degree two, so the result does not depend on
     how a straight vessel is cut). The scale absorbs any common factor of the face areas; only the relative areas
     of the faces of a chain come from |n|_1 (tested directly, since the uptake of a vessel hardly notices). The
     scale is far from a small staircase correction on real geometry: on the real tree at 50 um it is 1.3
     area-weighted (median
     1.02, p90 1.7, up to 7), because 25 percent of the lumen-tissue faces are dropped as caps (3.) and at the thin
     ends of short chains few faces remain. It is reported (`Coupling.wall_factor`, `FieldResult.wall_factor`) and
     the solver warns when more than 10 percent of the wall area has a factor above 3. Without the joint
     balls the real tree had 1.41 (max 18.6) at 50 um.
  4. Caps. A tissue cell whose center lies inside the infinite cylinder of the owner (radius a around the axis)
     faces an end plane, not the wall: its faces take no exchange and no area (a finite vessel's end caps would
     otherwise take 2 pi a^2 of the area pi d L and bias the side wall low by a / (L + a)).
  5. Which blood piece. Every face spreads its exchange over the pieces of its chain that its axial footprint (the
     projection of the h x h face on the chain axis) overlaps, in proportion to the overlap; ownership of the lumen
     cell does not matter. So per-segment and per-piece outputs are meaningful also for segments shorter than a cell
     (measured: segments of half a cell carry 0.88 to 1.11 times the median flux of an oblique vessel; the cell next
     to the wall decided before, 0 to 2 times). A chain with several segments is ordered along its path
     (`chain_layout`).
  A chain with no usable wall face (shorter than a cell) is treated as line sources, as a whole.
- Grid box: parts of segments outside the grid exchange nothing (their blood still flows): thin pieces sample rings
  only inside, and the wall area of a chain is the part inside; `Coupling.outside` counts the pieces concerned.
- Piece length: thin pieces are spread from sample rings every h or less along the piece, so max_length may exceed h.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.special import i0e, i1e, k0e, k1e

# Ring-kernel equivalent radius: rho_e = rho + RHO_E_EXCESS(rho / h, lambda / h) * h, bilinear in (rho / h,
# ln(lambda / h)) and held at the edges; lambda = sqrt(D alpha / k) is the decay length of the tissue (k the
# first-order consumption rate). Measured with the screened lattice Green function on an 80^3 grid (mean over 4
# random orientations and offsets, spread 2 to 5 percent); tests/test_oxygen_field.py repeats the measurement.
RHO_OVER_H = np.array([0.5, 0.75, 1.0, 1.5, 2.0])
LAMBDA_OVER_H = np.array([0.25, 0.35, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0])
RHO_E_EXCESS = np.array(
    [
        [0.052, 0.110, 0.157, 0.190, 0.214, 0.230, 0.238, 0.244, 0.249, 0.254],
        [-0.108, -0.026, 0.049, 0.104, 0.148, 0.181, 0.196, 0.210, 0.220, 0.229],
        [-0.286, -0.181, -0.078, 0.004, 0.073, 0.129, 0.156, 0.182, 0.200, 0.215],
        [-0.688, -0.546, -0.392, -0.252, -0.121, -0.004, 0.058, 0.119, 0.165, 0.196],
        [-1.122, -0.955, -0.763, -0.574, -0.381, -0.191, -0.084, 0.028, 0.115, 0.171],
    ]
)
RING_MIN = 0.5  # smallest ring radius in units of h


@dataclass
class Coupling:
    """Everything the solver needs about the vessel geometry on the grid.

    Attributes:
        piece_segment: Index (into the flowing-segment arrays) of each piece, shape (npiece,); pieces are stored
            segment by segment, in flow direction (from the start of the flow to its end).
        piece_length: Length of each piece (um).
        piece_t: Axial coordinate of the piece midpoint as a fraction of the segment (0 at the flow start).
        segment_first: Index of the first piece of each segment, shape (nseg,).
        segment_pieces: Number of pieces of each segment, shape (nseg,).
        group_piece: Piece of each exchange group, shape (ngroup,).
        group_length: Wall length each group stands for (um): the piece length of a line-source group, the wall area
            divided by pi d for a wall face; so  wall tension = P_blood - K * flux / sum(group_length)  per piece.
        group_wall: Wall resistance K of each group (mmHg um s / um3 O2).
        group_radius: Vessel radius a of each group (um).
        group_reach: Ring radius rho of a line-source group, or distance r_c of a wall face's tissue cell center from
            the axis (um).
        group_face: True for wall-face groups, False for line-source groups.
        group_valid: False for line-source groups without any tissue cell (they exchange nothing).
        d_alpha: Tissue D*alpha (U / um / mmHg).
        h: Cell size (um).
        w_group, w_cell, w_value: Weights of the groups over cells as coordinate arrays (group, flat cell index,
            weight), sorted by group; the weights of a group sum to 1.
        owner: Segment owning each lumen cell (-1 for tissue), shape = grid shape.
        volume: Tissue volume of every cell (um3), grid shape: h^3 in plain tissue, less where thin vessels pass,
            zero in lumen cells.
        unresolved: Wide segments of chains without a wall face (too short to hold a lumen cell); line sources.
        outside: Number of blood pieces that lie partly or fully outside the grid; they exchange only through the
            part inside.
        wall_factor: Per resolved chain, the true wall area divided by the sum of the face-rule areas of its wall
            faces (the staircase correction; near 1 for a straight vessel).
        wall_area: True wall area of each of these chains (um2).
    """

    piece_segment: np.ndarray
    piece_length: np.ndarray
    piece_t: np.ndarray
    segment_first: np.ndarray
    segment_pieces: np.ndarray
    group_piece: np.ndarray
    group_length: np.ndarray
    group_wall: np.ndarray
    group_radius: np.ndarray
    group_reach: np.ndarray
    group_face: np.ndarray
    group_valid: np.ndarray
    d_alpha: float
    h: float
    w_group: np.ndarray
    w_cell: np.ndarray
    w_value: np.ndarray
    owner: np.ndarray
    volume: np.ndarray
    unresolved: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    outside: int = 0
    wall_factor: np.ndarray = field(default_factory=lambda: np.zeros(0))
    wall_area: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def conductance(self, k: np.ndarray) -> np.ndarray:
        """Conductance G of every group (U / mmHg) for the first-order consumption rate k of the tissue it sees.

        The tissue decay length lambda = sqrt(D alpha / k) enters in two places: the equivalent radius of the ring
        kernel of a line source (table above), and the diffusion resistance of the annulus between the wall and the
        tissue cell center of a wall face,  lambda (K0(a / lambda) - K0(r_c / lambda)) / (D alpha K1(a / lambda))
        per wall area (the screened version of a ln(r_c / a) / (D alpha), which it tends to for lambda -> infinity).

        Args:
            k: Consumption rate per group (U / um3 / mmHg), shape (ngroup,); the secant slope M0 / (P + Km) of the
                Michaelis-Menten law at the tension the group sees, or the first-order rate.

        Returns:
            G per group, shape (ngroup,).
        """
        lam = np.sqrt(self.d_alpha / np.maximum(k, 1.0e-300))
        a, reach, wall = self.group_radius, self.group_reach, self.group_wall
        point = np.stack(
            [
                np.clip(reach / self.h, RHO_OVER_H[0], RHO_OVER_H[-1]),
                np.log(np.clip(lam / self.h, LAMBDA_OVER_H[0], LAMBDA_OVER_H[-1])),
            ],
            axis=-1,
        )
        excess = RegularGridInterpolator((RHO_OVER_H, np.log(LAMBDA_OVER_H)), RHO_E_EXCESS)(point)
        xa, xr, xe = a / lam, reach / lam, (reach + excess * self.h) / lam
        # Tension drop between the ring average of the lattice solution and the wall of the vessel, per flux q per
        # length in units of 1 / (2 pi D alpha). Physical wall value of a hollow cylinder (no tissue inside radius a,
        # exterior solution A K0(r / lambda), flux q at the wall): K0(xa) / (xa K1(xa)). Lattice ring average: the
        # table gives the average K0(xe) for a ring in uniform tissue; removing the consumption inside the vessel
        # (the volume correction) multiplies it by hole = 1 + K0(xr) I1(xa) / (I0(xr) K1(xa)) (ring radius rho >= a,
        # zero flux at the hollow, derived from the radial solution inside the ring). For lambda -> infinity the
        # drop is ln(r_e / a).
        hole = 1.0 + k0e(xr) / i0e(xr) * i1e(xa) / k1e(xa) * np.exp(2.0 * (xa - xr))
        drop = k0e(xa) / (xa * k1e(xa)) - hole * np.exp(-xe) * k0e(xe)
        line = self.group_length / (wall + np.maximum(drop, 0.0) / (2.0 * np.pi * self.d_alpha))
        xc = np.maximum(reach, 1.0001 * a) / lam
        ratio = (k0e(xa) - np.exp(xa - xc) * k0e(xc)) / k1e(xa)  # (K0(xa) - K0(xc)) / K1(xa), without overflow
        face = self.group_length / (wall + lam * ratio / (2.0 * np.pi * a * self.d_alpha))
        return np.where(self.group_face, face, np.where(self.group_valid, line, 0.0))


def voxelize_lumen(
    start: np.ndarray,
    end: np.ndarray,
    diam: np.ndarray,
    node_from: np.ndarray,
    node_to: np.ndarray,
    wide: np.ndarray,
    origin: np.ndarray,
    h: float,
    shape: tuple,
) -> np.ndarray:
    """Mark the cells whose center lies inside the cylinder of a wide segment or inside the ball at a joint.

    A joint is a node shared by at least two wide segments; its ball (radius of the thickest incident segment) closes
    the wedge that two cylinders leave open on the outer side of a bend. A cell inside several of these shapes
    belongs to the one in which it is closest to the axis or center in units of the radius.

    Args:
        start: Segment start points (um), shape (nseg, 3).
        end: Segment end points (um), shape (nseg, 3).
        diam: Segment diameters (um), shape (nseg,).
        node_from: Node index at the start of each segment, shape (nseg,).
        node_to: Node index at the end of each segment, shape (nseg,).
        wide: True for the segments to voxelize, shape (nseg,).
        origin: Low corner of the grid (um), shape (3,).
        h: Cell size (um).
        shape: Grid shape (nx, ny, nz).

    Returns:
        Segment index of the owner of each lumen cell, -1 elsewhere; int32 array of the grid shape.
    """
    owner = np.full(shape, -1, dtype=np.int32)
    best = np.full(shape, np.inf, dtype=np.float32)
    for s in np.flatnonzero(wide):
        r = diam[s] / 2.0
        length = np.linalg.norm(end[s] - start[s])
        axis = (end[s] - start[s]) / length
        lo = np.floor((np.minimum(start[s], end[s]) - r - origin) / h).astype(int).clip(0, np.array(shape) - 1)
        hi = np.floor((np.maximum(start[s], end[s]) + r - origin) / h).astype(int).clip(0, np.array(shape) - 1)
        centers = [origin[a] + (np.arange(lo[a], hi[a] + 1) + 0.5) * h for a in range(3)]
        v = np.stack(np.meshgrid(*centers, indexing="ij"), axis=-1) - start[s]
        along = v @ axis
        rel = np.sqrt(np.maximum((v**2).sum(-1) - along**2, 0.0)) / r
        inside = (along >= 0.0) & (along <= length) & (rel <= 1.0)
        window = tuple(slice(lo[a], hi[a] + 1) for a in range(3))
        take = inside & (rel < best[window])
        owner[window][take] = s
        best[window][take] = rel[take]
    ends = np.flatnonzero(wide)
    nodes, segs = np.concatenate([node_from[ends], node_to[ends]]), np.concatenate([ends, ends])
    points = np.concatenate([start[ends], end[ends]])
    for n in np.unique(nodes[np.bincount(nodes)[nodes] >= 2]):
        incident = nodes == n
        r = diam[segs[incident]].max() / 2.0
        lo = np.floor((points[incident][0] - r - origin) / h).astype(int).clip(0, np.array(shape) - 1)
        hi = np.floor((points[incident][0] + r - origin) / h).astype(int).clip(0, np.array(shape) - 1)
        centers = [origin[a] + (np.arange(lo[a], hi[a] + 1) + 0.5) * h for a in range(3)]
        v = np.stack(np.meshgrid(*centers, indexing="ij"), axis=-1) - points[incident][0]
        rel = np.sqrt((v**2).sum(-1)) / r
        window = tuple(slice(lo[a], hi[a] + 1) for a in range(3))
        take = (rel <= 1.0) & (rel < best[window])
        owner[window][take] = segs[incident][np.argmax(diam[segs[incident]])]
        best[window][take] = rel[take]
    return owner


def tissue_mask(
    start: np.ndarray,
    end: np.ndarray,
    diam: np.ndarray,
    origin: np.ndarray,
    shape: tuple,
    spacing: float,
    distance: float,
    exclude_lumen: bool = True,
) -> np.ndarray:
    """Mark the cells whose center lies within `distance` of the wall of a segment and outside every lumen.

    The distance of a cell center to a segment is measured to the finite axis (the end caps are spheres); the center
    is within reach when that distance is at most radius + distance, and inside the lumen when it is below the radius.
    The test is exact at the cell centers and windowed per segment, so it needs no distance transform of the grid.

    Args:
        start: Segment start points (um), shape (nseg, 3).
        end: Segment end points (um), shape (nseg, 3).
        diam: Segment diameters (um), shape (nseg,).
        origin: Low corner of the grid (um), shape (3,); cell (i, j, k) is centered at origin + (index + 0.5) * spacing.
        shape: Grid shape (nx, ny, nz).
        spacing: Cell size (um).
        distance: Largest distance from a vessel wall that still counts as tissue (um).
        exclude_lumen: True to leave out the cells whose center lies inside the lumen of any segment; False to keep
            them (the grid solver, which accounts for the blood volume of its own lumen cells and thin vessels).

    Returns:
        True for the cells within reach of at least one segment (and, with `exclude_lumen`, inside no lumen); bool
        array of the grid shape.
    """
    reach, lumen = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    last = np.array(shape) - 1
    for s in range(len(start)):
        r = diam[s] / 2.0
        span = r + distance
        lo = np.floor((np.minimum(start[s], end[s]) - span - origin) / spacing).astype(int).clip(0, last)
        hi = np.floor((np.maximum(start[s], end[s]) + span - origin) / spacing).astype(int).clip(0, last)
        centers = [origin[a] + (np.arange(lo[a], hi[a] + 1) + 0.5) * spacing for a in range(3)]
        v = np.stack(np.meshgrid(*centers, indexing="ij"), axis=-1) - start[s]
        axis = end[s] - start[s]
        t = np.clip((v @ axis) / max(axis @ axis, 1.0e-300), 0.0, 1.0)
        dist = np.linalg.norm(v - t[..., None] * axis, axis=-1)
        window = tuple(slice(lo[a], hi[a] + 1) for a in range(3))
        reach[window] |= dist <= span
        lumen[window] |= (dist < r) & exclude_lumen
    return reach & ~lumen


def ring_weights(
    mid: np.ndarray,
    axis: np.ndarray,
    rho: np.ndarray,
    origin: np.ndarray,
    shape: tuple,
    h: float,
    group: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spread each point over the cells around a ring of radius rho perpendicular to its axis.

    Args:
        mid: Ring centers (um), shape (n, 3).
        axis: Unit axis of each ring, shape (n, 3).
        rho: Ring radius of each point (um), shape (n,).
        origin: Low corner of the grid (um), shape (3,).
        shape: Grid shape (nx, ny, nz).
        h: Cell size (um).
        group: Output group of each ring, shape (n,), default one group per ring; the rings of a group share its
            unit weight equally.

    Returns:
        (group, cell, weight): coordinate arrays of the weights (summing to 1 per group), sorted by group; the
        ring points are clamped to the hull of the cell centers.
    """
    n = len(mid)
    group = np.arange(n) if group is None else group
    nring = np.maximum(8, np.ceil(4.0 * np.pi * rho / h)).astype(np.int64)
    share = 1.0 / np.bincount(group)[group]
    ring_piece = np.repeat(np.arange(n), nring)
    ring_k = np.arange(len(ring_piece)) - np.repeat(np.cumsum(nring) - nring, nring)
    ang = 2.0 * np.pi * (ring_k + 0.3) / nring[ring_piece]
    ax = axis[ring_piece]
    e1 = np.cross(ax, np.where(np.abs(ax[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]))
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(ax, e1)
    pts = mid[ring_piece] + rho[ring_piece, None] * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2)
    u = ((pts - origin) / h - 0.5).clip(0.0, np.array(shape) - 1.0)
    i0 = np.minimum(np.floor(u).astype(np.int64), np.array(shape) - 2).clip(0)
    f = u - i0
    strides = np.array([shape[1] * shape[2], shape[2], 1])
    groups, cells, weights = [], [], []
    for corner in range(8):
        bit = np.array([corner >> 2 & 1, corner >> 1 & 1, corner & 1])
        w = np.prod(np.where(bit, f, 1.0 - f), axis=1) * (share / nring)[ring_piece]
        i = np.minimum(i0 + bit, np.array(shape) - 1)
        groups.append(group[ring_piece])
        cells.append(i @ strides)
        weights.append(w)
    groups, cells, weights = np.concatenate(groups), np.concatenate(cells), np.concatenate(weights)
    key, inverse = np.unique(groups * int(np.prod(shape)) + cells, return_inverse=True)
    return key // int(np.prod(shape)), key % int(np.prod(shape)), np.bincount(inverse, weights=weights)


def lumen_faces(lumen: np.ndarray, owner: np.ndarray, origin: np.ndarray, h: float) -> tuple[np.ndarray, ...]:
    """List the faces between a tissue cell and a lumen cell.

    Args:
        lumen: True for lumen cells, grid shape.
        owner: Segment owning each lumen cell, grid shape.
        origin: Low corner of the grid (um), shape (3,).
        h: Cell size (um).

    Returns:
        (cell, seg, face_center, cell_center): flat index of the tissue cell, owner segment of the lumen cell, and
        the coordinates (um) of the face center and of the tissue cell center, one row per face.
    """
    shape = lumen.shape
    strides = np.array([shape[1] * shape[2], shape[2], 1])
    cells, segs, faces, centers = [], [], [], []
    for ax in range(3):
        for sign in (1, -1):
            lo, hi = (slice(None, -1), slice(1, None)) if sign == 1 else (slice(1, None), slice(None, -1))
            tissue_sl, lumen_sl = [slice(None)] * 3, [slice(None)] * 3
            tissue_sl[ax], lumen_sl[ax] = lo, hi
            hit = np.argwhere(~lumen[tuple(tissue_sl)] & lumen[tuple(lumen_sl)])
            c3 = hit.copy()
            c3[:, ax] += 1 if sign == -1 else 0  # the tissue slice starts at 1 when the lumen is on the low side
            cells.append(c3 @ strides)
            segs.append(owner[tuple(lumen_sl)][tuple(hit.T)])
            center = origin + (c3 + 0.5) * h
            centers.append(center)
            face = center.copy()
            face[:, ax] += 0.5 * sign * h
            faces.append(face)
    return tuple(np.concatenate(x) for x in (cells, segs, faces, centers))


def chain_layout(
    node_from: np.ndarray, node_to: np.ndarray, length: np.ndarray, wide: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Order the segments of every chain along its path. A chain is a set of wide segments joined at nodes where
    exactly two segments meet (any other segment is a chain of its own).

    Args:
        node_from: Node index at the start of each segment, shape (nseg,).
        node_to: Node index at the end of each segment, shape (nseg,).
        length: Segment lengths (um), shape (nseg,).
        wide: True for the segments that can be joined into chains, shape (nseg,).

    Returns:
        (chain, offset, sign, chain_length): chain index of each segment; the arc length from the start of the
        chain's path to the end of the segment that is met first; +1 where the path runs from node_from to node_to
        of the segment and -1 where it runs the other way; and the total length of each chain.
    """
    nseg = len(node_from)
    nodes, segs = np.concatenate([node_from, node_to]), np.tile(np.arange(nseg), 2)
    order = np.argsort(nodes, kind="stable")
    nodes, segs = nodes[order], segs[order]
    two = np.flatnonzero(np.bincount(nodes)[nodes] == 2)[::2]
    neighbors = [[] for _ in range(nseg)]  # (other segment, shared node)
    for a, b, n in zip(segs[two], segs[two + 1], nodes[two]):
        if a != b and wide[a] and wide[b]:
            neighbors[a].append((b, n))
            neighbors[b].append((a, n))
    chain, offset, sign, chain_length = np.full(nseg, -1), np.zeros(nseg), np.ones(nseg, dtype=np.int64), []
    for s0 in np.argsort([len(x) >= 2 for x in neighbors], kind="stable"):  # path ends first, cycles last
        if chain[s0] >= 0:
            continue
        s, pos = s0, 0.0
        enter = node_to[s0] if node_from[s0] in {n for _, n in neighbors[s0]} else node_from[s0]
        while s >= 0 and chain[s] < 0:
            chain[s], offset[s], sign[s] = len(chain_length), pos, 1 if enter == node_from[s] else -1
            pos += length[s]
            enter = node_to[s] if enter == node_from[s] else node_from[s]
            s = next((b for b, n in neighbors[s] if n == enter and chain[b] < 0), -1)
        chain_length.append(pos)
    return chain, offset, sign, np.array(chain_length)


def build_exchange(
    start: np.ndarray,
    end: np.ndarray,
    diam: np.ndarray,
    resistance: np.ndarray,
    node_from: np.ndarray,
    node_to: np.ndarray,
    origin: np.ndarray,
    shape: tuple,
    h: float,
    switch_factor: float,
    max_length: float,
    d_alpha: float,
) -> Coupling:
    """Build the pieces and exchange groups of all segments on the grid (see the module docstring).

    Args:
        start: Flow-start point of each segment (um), shape (nseg, 3).
        end: Flow-end point of each segment (um), shape (nseg, 3).
        diam: Segment diameters (um), shape (nseg,).
        resistance: Wall resistance K of each segment (mmHg um s / um3 O2), shape (nseg,).
        node_from: Node index of the start of each segment, shape (nseg,); nodes are only used to find which
            segments continue each other.
        node_to: Node index of the end of each segment, shape (nseg,).
        origin: Low corner of the grid (um), shape (3,).
        shape: Grid shape (nx, ny, nz).
        h: Cell size (um).
        switch_factor: Segments with diam >= switch_factor * h are resolved as lumen cells.
        max_length: Longest blood piece (um).
        d_alpha: Tissue D*alpha in U / (um mmHg).

    Returns:
        The Coupling.

    Raises:
        ValueError: If a segment has zero length.
    """
    nseg = len(start)
    length = np.linalg.norm(end - start, axis=1)
    if length.min() <= 0.0:
        raise ValueError("a segment has zero length")
    wide = diam >= switch_factor * h
    pieces = np.maximum(1, np.ceil(length / max_length - 1.0e-9)).astype(np.int64)
    first = np.cumsum(pieces) - pieces
    seg = np.repeat(np.arange(nseg), pieces)
    k = np.arange(len(seg)) - first[seg]
    piece_len = length[seg] / pieces[seg]
    axis = (end - start) / length[:, None]
    ncell = int(np.prod(shape))

    # part of every segment inside the grid (slab clipping): t in [t0, t1]; pieces outside exchange nothing
    box_lo, box_hi = origin, origin + np.array(shape) * h
    step = end - start
    with np.errstate(divide="ignore", invalid="ignore"):
        t_a, t_b = (box_lo - start) / step, (box_hi - start) / step
    parallel = step == 0.0
    inside_axis = (start >= box_lo) & (start <= box_hi)
    t_lo = np.where(parallel, np.where(inside_axis, -np.inf, np.inf), np.minimum(t_a, t_b))
    t_hi = np.where(parallel, np.where(inside_axis, np.inf, -np.inf), np.maximum(t_a, t_b))
    t0, t1 = np.maximum(t_lo.max(1), 0.0), np.minimum(t_hi.min(1), 1.0)
    seg_inside = np.maximum(t1 - t0, 0.0)
    p_lo, p_hi = k / pieces[seg], (k + 1.0) / pieces[seg]
    piece_inside = np.clip(np.minimum(p_hi, t1[seg]) - np.maximum(p_lo, t0[seg]), 0.0, None) * pieces[seg]
    outside = int((piece_inside < 1.0 - 1.0e-6).sum())

    chain, offset, sign, chain_length = chain_layout(node_from, node_to, length, wide)
    nchain = len(chain_length)
    wall_area = np.bincount(chain, weights=np.pi * diam * length * seg_inside, minlength=nchain)

    # lumen, wall faces and their areas; a chain without a wall face (too short to hold a lumen cell) becomes line
    # sources (second pass)
    resolved = wide & (seg_inside > 0.0)
    for _ in range(2):
        owner = voxelize_lumen(start, end, diam, node_from, node_to, resolved, origin, h, shape)
        lumen = owner >= 0
        f_cell, f_seg, f_pos, f_cc = lumen_faces(lumen, owner, origin, h)
        f_ax = np.abs(f_pos - f_cc).argmax(1)  # axis of the face normal
        ax_f = axis[f_seg]
        v = f_cc - start[f_seg]
        r_c = np.linalg.norm(v - (v * ax_f).sum(1, keepdims=True) * ax_f, axis=1)  # tissue cell center to axis
        keep = r_c >= diam[f_seg] / 2.0  # a cell inside the infinite cylinder faces an end cap
        f_cell, f_seg, f_pos, r_c, f_ax = f_cell[keep], f_seg[keep], f_pos[keep], r_c[keep], f_ax[keep]
        ax_f = axis[f_seg]
        v = f_pos - start[f_seg]
        radial = v - (v * ax_f).sum(1, keepdims=True) * ax_f
        radial /= np.linalg.norm(radial, axis=1, keepdims=True)
        face_area = h * h / np.abs(radial).sum(1)  # true wall area that one voxel face stands for
        chain_area = np.bincount(chain[f_seg], weights=face_area, minlength=nchain)
        failed = resolved & (chain_area[chain] == 0.0)
        if not failed.any():
            break
        resolved &= ~failed
    unresolved = np.flatnonzero(wide & ~resolved & (seg_inside > 0.0))
    has_face = chain_area > 0.0
    wall_factor = wall_area[has_face] / chain_area[has_face]
    fc = chain[f_seg]
    face_area *= wall_area[fc] / chain_area[fc]

    # every face spreads its area over the blood pieces of its chain that its axial footprint (the projection of
    # the h x h face on the axis of its owner) overlaps, in proportion to the overlap, so that the exchange of
    # segments shorter than a cell does not depend on which segment owns the lumen cell next to the face
    s_face = (v * ax_f).sum(1)
    s_face = np.clip(offset[f_seg] + np.where(sign[f_seg] > 0, s_face, length[f_seg] - s_face), 0.0, chain_length[fc])
    width = np.maximum(h * (np.abs(ax_f).sum(1) - np.abs(ax_f[np.arange(len(f_seg)), f_ax])), 1.0e-3 * h)
    base = np.cumsum(chain_length) - chain_length
    rp = np.flatnonzero(resolved[seg])
    rs = seg[rp]
    u_lo, u_hi = p_lo[rp] * length[rs], p_hi[rp] * length[rs]
    c_lo = base[chain[rs]] + offset[rs] + np.where(sign[rs] > 0, u_lo, length[rs] - u_hi)
    c_hi = base[chain[rs]] + offset[rs] + np.where(sign[rs] > 0, u_hi, length[rs] - u_lo)
    srt = np.argsort(c_lo, kind="stable")
    rp, g_lo, g_hi = rp[srt], c_lo[srt], c_hi[srt]
    a_lo = base[fc] + np.clip(s_face - 0.5 * width, 0.0, chain_length[fc])
    a_hi = base[fc] + np.clip(s_face + 0.5 * width, 0.0, chain_length[fc])
    lo_i = np.minimum(np.searchsorted(g_hi, a_lo, side="right"), max(len(rp) - 1, 0))
    count = np.maximum(np.searchsorted(g_lo, a_hi, side="left") - lo_i, 1)
    spread_face = np.repeat(np.arange(len(f_cell)), count)
    within = np.arange(len(spread_face)) - np.repeat(np.cumsum(count) - count, count)
    spread_piece = np.minimum(lo_i[spread_face] + within, len(rp) - 1)
    overlap = np.minimum(g_hi[spread_piece], a_hi[spread_face]) - np.maximum(g_lo[spread_piece], a_lo[spread_face])
    overlap = np.maximum(overlap, 0.0)
    total = np.bincount(spread_face, weights=overlap, minlength=len(f_cell))[spread_face]
    share = np.where(total > 0.0, overlap / np.where(total > 0.0, total, 1.0), 1.0 / count[spread_face])
    f_piece = rp[spread_piece]
    f_seg2 = seg[f_piece]
    a_f = diam[f_seg2] / 2.0
    face_length = face_area[spread_face] * share / (np.pi * diam[f_seg2])

    # thin pieces: one group per piece, rings sampled every h or less along the piece (those inside the grid), lumen
    # cells dropped and the rest renormalized
    thin = np.flatnonzero(~resolved[seg])
    a = diam[seg[thin]] / 2.0
    rho = np.maximum(a, RING_MIN * h)
    m = np.maximum(1, np.ceil(piece_len[thin] / h - 1.0e-9)).astype(np.int64)
    sample = np.repeat(np.arange(len(thin)), m)
    sub = np.arange(len(sample)) - np.repeat(np.cumsum(m) - m, m)
    s_seg = seg[thin][sample]
    s_t = (k[thin][sample] + (sub + 0.5) / m[sample]) / pieces[s_seg]
    mid = start[s_seg] + s_t[:, None] * (end - start)[s_seg]
    on_grid = ((mid >= box_lo) & (mid <= box_hi)).all(axis=1)
    sample, mid, s_seg = sample[on_grid], mid[on_grid], s_seg[on_grid]
    gi, ci, wi = ring_weights(mid, axis[s_seg], rho[sample], origin, shape, h, sample)
    keep = ~lumen.ravel()[ci]
    gi, ci, wi = gi[keep], ci[keep], wi[keep]
    total = np.bincount(gi, weights=wi, minlength=len(thin))
    has = total > 0.0
    wi = wi / np.where(has, total, 1.0)[gi]
    gv, cv, wv = ring_weights(mid, axis[s_seg], np.zeros(len(sample)), origin, shape, h, sample)
    thin_volume = np.pi * a**2 * piece_len[thin] * piece_inside[thin]
    blood_volume = np.bincount(cv, weights=wv * thin_volume[gv], minlength=ncell)
    volume = np.where(lumen.ravel(), 0.0, np.maximum(h**3 - blood_volume, 0.0)).reshape(shape)

    nthin = len(thin)
    return Coupling(
        piece_segment=seg,
        piece_length=piece_len,
        piece_t=(k + 0.5) / pieces[seg],
        segment_first=first,
        segment_pieces=pieces,
        group_piece=np.concatenate([thin, f_piece]),
        group_length=np.concatenate([piece_len[thin] * piece_inside[thin] * np.minimum(total, 1.0), face_length]),
        group_wall=np.concatenate([resistance[seg[thin]], resistance[f_seg2]]),
        group_radius=np.concatenate([a, a_f]),
        group_reach=np.concatenate([rho, r_c[spread_face]]),
        group_face=np.concatenate([np.zeros(nthin, bool), np.ones(len(f_piece), bool)]),
        group_valid=np.concatenate([has, np.ones(len(f_piece), bool)]),
        d_alpha=d_alpha,
        h=h,
        w_group=np.concatenate([gi, nthin + np.arange(len(f_piece))]),
        w_cell=np.concatenate([ci, f_cell[spread_face]]),
        w_value=np.concatenate([wi, np.ones(len(f_piece))]),
        owner=owner,
        volume=volume,
        unresolved=unresolved,
        outside=outside,
        wall_factor=wall_factor,
        wall_area=wall_area[has_face],
    )
