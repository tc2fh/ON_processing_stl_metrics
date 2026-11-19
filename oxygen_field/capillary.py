"""Lumped capillary territories of the whole-field solver (spec: docs/capillary_territories_spec.md).

The imaged vessels end in cut stumps (outflow tips) with no capillary bed behind them. One non-spatial capillary
compartment is attached to every outflow tip and coupled to a territory of grid cells; the blood that leaves the
compartment goes into a venous sink that is not modelled.

  - `CapillaryParams`: the parameters and `conductance`, the exchange conductance per capillary length k_L.
  - `territories`: the tips, their territory cells with weights (non-overlapping "grown" regions or overlapping
    "balls") and the conductance G_i of every compartment, built once per solve.
  - `exchange`: the blood balance of all compartments for given territory-mean tensions, one vectorized call.

Tip i has flow Q_i (sum of the incoming segment flows), discharge hematocrit H_i and the blood tension P_in,i of the
flux-weighted mix of its incoming segments (the mixing rule of `BloodPass`). The compartment obeys
    Q_i dC(P_b, H_i)/ds = -G_i (P_b - Pbar_i),  s in [0, 1],  P_b(0) = P_in,i,   Pbar_i = sum_c w_c P_c,
integrated by `BloodPass.relax_pieces` (EXCHANGE_PIECES equal pieces, each the exact exponential step, so oxygen is
conserved to rounding), with the oxygen uptake U_i = Q_i (C(P_in,i) - C(P_out,i)) and the venous tension P_out,i.
Cell c of the territory receives G_i w_c (Pstar_i - P_c) with the effective capillary tension
Pstar_i = Pbar_i + U_i / G_i, which sums over the territory to exactly U_i;
the solver linearizes U_i in Pbar_i at the last iteration (solver.py), which has the same fixed point.

G_i = k_L rho_L V_i: the conductance per capillary length times the capillary length rho_L V_i of the territory (V_i
its volume). With `sizing="anatomy"`, V_i = N_i L_C / rho_L and this is k_L N_i L_C (N_i = Q_i / Q_C capillaries of
length L_C); with `sizing="perfusion"` (V_i = Q_i / perfusion) the length is the one that the density implies for the
volume, so only k_L rho_L and V_i matter, as the spec states. A territory that the grid clips keeps its G_i (all
capillaries still carry the blood) on its remaining cells.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from greens import Resistance

from .blood import BloodPass
from .physics import FLOW_TO_UM3_PER_S, wall_resistance

# "grown" search: a tip first looks at cells within GROW_START times the radius of a ball of its volume (plus one
# cell); a tip that is still not full after the greedy pass has its radius multiplied by GROW_STEP and the pass is
# repeated, until every tip is full or sees the whole grid. The result is exactly that of the unbounded search, see
# `territories`.
GROW_START = 1.25
GROW_STEP = 1.5
# Pieces of the capillary integration (equal pieces, each the exact exponential step of BloodPass). Measured against
# scipy's ODE solution for P_in 20 to 75, Pbar 0 to 60 mmHg and G / (Q dC/dP) 0.5 to 30: worst uptake error 19 percent
# with 1 piece, 0.73 with 8, 0.20 with 16, 0.053 with 32 percent.
EXCHANGE_PIECES = 16
# Step (mmHg) of the difference quotient that gives the slope of the capillary uptake against the territory mean.
EXCHANGE_STEP = 0.01
# A warning is issued for territories of fewer cells than this (a ball of 8 cells is a 2 x 2 x 2 block).
MIN_TERRITORY_CELLS = 8


@dataclass
class CapillaryParams:
    """Parameters of the capillary compartments.

    Attributes:
        flow: Blood flow of one capillary (nl/min); only sets the number of capillaries N_i = Q_i / flow (0.211: the
            Arciero group, diameter 6 um, wall shear stress 15 dyn/cm2, viscosity 9.05 cP).
        diameter: Capillary diameter (um), used for the wall resistance table lookup and the sleeve geometry.
        length_density: Capillary length per tissue volume rho_L (mm/mm3); 300 default, 160 (human white matter) to
            500 (retina).
        perfusion: Blood flow per tissue volume (ml/100 ml/min) that sizes the territories with sizing "perfusion".
        sizing: "perfusion": V_i = Q_i / perfusion; "anatomy": V_i = N_i * length / length_density.
        length: Capillary length L_C (mm), used by sizing "anatomy" only (placeholder, no source).
        shape: "grown": non-overlapping regions grown from the tips; "balls": the ball around each tip, overlapping.
    """

    flow: float = 0.211
    diameter: float = 6.0
    length_density: float = 300.0
    perfusion: float = 14.0
    sizing: str = "perfusion"
    length: float = 0.5
    shape: str = "grown"

    def __post_init__(self) -> None:
        """Reject unknown strings and non-positive numbers.

        Raises:
            ValueError: If sizing or shape is not one of the listed values or a number is not positive.
        """
        if self.sizing not in ("perfusion", "anatomy"):
            raise ValueError(f"sizing must be 'perfusion' or 'anatomy', not {self.sizing!r}")
        if self.shape not in ("grown", "balls"):
            raise ValueError(f"shape must be 'grown' or 'balls', not {self.shape!r}")
        for name in ("flow", "diameter", "length_density", "perfusion", "length"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be positive, not {getattr(self, name)!r}")

    def conductance(self, resistance: Resistance, d_alpha: float) -> float:
        """Exchange conductance per capillary length k_L between capillary blood and the mean of its tissue sleeve.

        Two resistances per unit length in series (U is the flux unit of `physics.py`):
          1. intravascular and wall: K, the solver's resistance table at the capillary diameter (the oxygen leaving
             a vessel per length is (P_blood - P_wall) / K);
          2. the Krogh sleeve from the wall to the mean tension of the sleeve. With capillary radius a, sleeve radius
             b = 1 / sqrt(pi rho_L) (the tissue cylinder one capillary of the density rho_L serves), uniform
             consumption M in the sleeve and no flux at r = b:  D alpha (P'' + P'/r) = M,  P(a) = P_w,  P'(b) = 0, so
                 P(r) = P_w + M / (4 D alpha) (r^2 - a^2 - 2 b^2 ln(r / a)),
             and the flux into the capillary per length is q = pi (b^2 - a^2) M. The area-weighted mean over
             a < r < b, using  int 2 r ln(r / a) dr = r^2 ln(r / a) - r^2 / 2,  gives
                 P_w - Pmean = q / (2 pi D alpha) f(x),
                 f(x) = x^2 ln(x) / (2 (x - 1)^2) - 1/4 - x / (2 (x - 1)),   x = (b / a)^2.
             Limits: f -> ln(b / a) - 3/4 for b >> a (the classical Krogh result), f -> (x - 1) / 6 for a thin
             sleeve (the mean drop of a slab with a uniform sink); tested against a finely resolved cylinder.
        The assumption is uniform consumption in the sleeve and no flux across its outer radius; with Michaelis-
        Menten consumption in hypoxic tissue the real sleeve resistance is somewhat different.

        Args:
            resistance: The wall resistance table (it must not be empty).
            d_alpha: Tissue D alpha in U / (um mmHg).

        Returns:
            k_L in U / (um mmHg).

        Raises:
            ValueError: If the sleeve radius is not larger than the capillary radius (the density is too high).
        """
        a = self.diameter / 2.0
        b = 1.0 / np.sqrt(np.pi * self.length_density * 1.0e-6)  # mm/mm3 = 1e-6 um/um3
        if b <= a:
            raise ValueError(f"length_density {self.length_density:g} mm/mm3 leaves no tissue around a capillary")
        x = (b / a) ** 2
        f = x**2 * np.log(x) / (2.0 * (x - 1.0) ** 2) - 0.25 - x / (2.0 * (x - 1.0))
        wall = float(wall_resistance(resistance, np.array([self.diameter]))[0])
        return 1.0 / (wall + f / (2.0 * np.pi * d_alpha))


@dataclass
class Territories:
    """The compartments (one per outflow tip) and their territories.

    Attributes:
        node: Node index of every tip, shape (ntip,).
        flow: Volume flow into the tip (um3/s).
        hd: Discharge hematocrit of the blood entering the tip.
        count: Number of capillaries N_i = Q_i / Q_C.
        volume: Territory volume V_i (um3).
        wanted: Number of cells the territory should hold, max(1, round(V_i / h^3)).
        held: Number of cells it holds (fewer when the grid has no more free cell, or the ball is clipped by it; 0 for
            a tip outside the grid).
        conductance: G_i (U/mmHg); 0 where the territory holds no cell.
        tip, cell, weight: One entry per (tip, cell) pair: tip index, flat cell index and weight w_c (the weights of
            a tip sum to 1).
        owner: Lowest tip index of each cell, -1 outside every territory; int32, grid shape (display only: balls
            may overlap).
    """

    node: np.ndarray
    flow: np.ndarray
    hd: np.ndarray
    count: np.ndarray
    volume: np.ndarray
    wanted: np.ndarray
    held: np.ndarray
    conductance: np.ndarray
    tip: np.ndarray
    cell: np.ndarray
    weight: np.ndarray
    owner: np.ndarray
    inside: np.ndarray


def territories(
    params: CapillaryParams,
    bp: BloodPass,
    node_pos: np.ndarray,
    resistance: Resistance,
    d_alpha: float,
    lumen: np.ndarray,
    origin: np.ndarray,
    shape: tuple,
    h: float,
) -> Territories:
    """Find the outflow tips of the flow graph and build their territories on the grid.

    A tip is a node that blood enters and does not leave. A tip whose node lies outside the grid gets no territory in
    either shape (no cell, conductance 0: its blood leaves unchanged). Territory sizes follow `params.sizing`; lumen
    cells never belong to a territory. Shape "balls": the n nearest non-lumen cells of the tip (ties by cell index),
    counting the cells outside the grid as non-lumen, so a ball clipped by the grid holds fewer than n cells. Shape
    "grown": all
    (tip, non-lumen cell) pairs are taken in order of increasing squared distance from the tip node to the cell
    center (ties by tip index, then cell index) and a cell goes to the first tip in that order that still has
    room, until every tip holds n cells or the grid has no free cell for it. The pairs are generated only within a
    search radius per tip (cells inside the grid window of that radius), and a tip that is not full after the pass
    gets a larger radius and the pass is repeated. The result is exactly the unbounded one: a tip that is full has
    taken its n cells at distances within its radius, so all of its pairs up to that distance were present, and its
    pairs beyond are all refused in the unbounded run (it is full); a tip that is not full has seen every cell.

    Args:
        params: Capillary parameters.
        bp: The blood pass (flow graph, tip flows and hematocrits).
        node_pos: Coordinates of every node (um), shape (nnode, 3).
        resistance: Wall resistance table, for k_L.
        d_alpha: Tissue D alpha in U / (um mmHg).
        lumen: True for lumen cells, flat shape (ncell,).
        origin: Low corner of the grid (um); cell (i, j, k) is centered at origin + (index + 0.5) * h.
        shape: Grid shape (nx, ny, nz).
        h: Cell size (um).

    Returns:
        The Territories.

    Raises:
        ValueError: If the flow graph has no outflow tip.
    """
    node = np.flatnonzero((bp.q_in > 0.0) & (np.bincount(bp.node_from, minlength=bp.nnode) == 0))
    flow, ntip = bp.q_in[node], len(node)
    if ntip == 0:
        raise ValueError("the flow graph has no outflow tip for a capillary compartment")
    hd = bp.qhd_in[node] / flow
    count = flow / (params.flow * FLOW_TO_UM3_PER_S)
    rho = params.length_density * 1.0e-6  # um of capillary per um3
    if params.sizing == "perfusion":
        volume = flow / FLOW_TO_UM3_PER_S * 1.0e6 / (params.perfusion / 100.0)  # nl/min -> um3 per (1/min)
    else:
        volume = count * params.length * 1.0e3 / rho
    wanted = np.maximum(1, np.rint(volume / h**3).astype(np.int64))
    pos = node_pos[node]
    inside = ((pos >= origin) & (pos <= origin + np.array(shape) * h)).all(axis=1)
    want = np.where(inside, wanted, 0)  # cells each tip may take
    ny, nz = shape[1], shape[2]
    last = np.array(shape) - 1
    tips, cells = [np.zeros(0, int)], [np.zeros(0, int)]

    def window(i: int, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Squared distance to tip i, flat cell index (-1 outside the grid) and lumen flag of the lattice cells
        lo..hi (inclusive per axis; cells outside the grid get index -1 and are never lumen).

        Args:
            i: Tip index.
            lo: Lowest lattice index per axis, shape (3,).
            hi: Highest lattice index per axis, shape (3,).

        Returns:
            (squared distance (um2), flat cell index, lumen flag), each of shape (ncell_window,).
        """
        axes = [np.arange(lo[a], hi[a] + 1) for a in range(3)]
        d2 = sum(
            (((origin[a] + (axes[a] + 0.5) * h - pos[i, a]) ** 2).reshape(np.roll([-1, 1, 1], a)))
            for a in range(3)
        )
        inside = [(axes[a] >= 0) & (axes[a] <= last[a]) for a in range(3)]
        ok = inside[0][:, None, None] & inside[1][None, :, None] & inside[2][None, None, :]
        flat = (axes[0][:, None, None] * ny + axes[1][None, :, None]) * nz + axes[2][None, None, :]
        flat = np.where(ok, flat, -1)
        return d2.ravel(), flat.ravel(), np.where(ok, lumen[np.maximum(flat, 0)], False).ravel()

    if params.shape == "balls":
        for i in np.flatnonzero(inside):
            m = int(np.ceil((3.0 * wanted[i] / (4.0 * np.pi)) ** (1.0 / 3.0))) + 2
            c0 = np.floor((pos[i] - origin) / h).astype(int)
            while True:
                d2, flat, lum = window(i, c0 - m, c0 + m)
                cand = np.flatnonzero(~lum)
                pick = cand[np.argsort(d2[cand], kind="stable")[: wanted[i]]]
                if len(pick) == wanted[i] and d2[pick[-1]] < ((m + 0.5) * h) ** 2:
                    break
                m *= 2
            pick = pick[flat[pick] >= 0]
            tips.append(np.full(len(pick), i))
            cells.append(flat[pick])
        tip, cell = np.concatenate(tips), np.concatenate(cells)
    else:
        radius = (3.0 * wanted * h**3 / (4.0 * np.pi)) ** (1.0 / 3.0) * GROW_START + h
        corner = np.maximum(pos - origin, np.array(shape) * h - (pos - origin))  # farthest corner per axis
        see_all = np.sqrt((corner**2).sum(1)) * (1.0 + 1.0e-9)
        radius = np.minimum(radius, see_all)
        while True:
            tl, cl, dl = [np.zeros(0, int)], [np.zeros(0, int)], [np.zeros(0)]
            for i in np.flatnonzero(inside):
                lo = np.floor((pos[i] - radius[i] - origin) / h).astype(int).clip(0, last)
                hi = np.floor((pos[i] + radius[i] - origin) / h).astype(int).clip(0, last)
                d2, flat, lum = window(i, lo, hi)
                keep = (d2 <= radius[i] ** 2) & ~lum
                tl.append(np.full(keep.sum(), i))
                cl.append(flat[keep])
                dl.append(d2[keep])
            t_all, c_all, d_all = np.concatenate(tl), np.concatenate(cl), np.concatenate(dl)
            order = np.lexsort((c_all, t_all, d_all))
            room, used, taken_t, taken_c = want.tolist(), set(), [], []
            left = int(inside.sum())
            for t, c in zip(t_all[order].tolist(), c_all[order].tolist(), strict=True):
                if room[t] and c not in used:
                    used.add(c)
                    room[t] -= 1
                    taken_t.append(t)
                    taken_c.append(c)
                    if not room[t]:
                        left -= 1
                        if not left:
                            break
            tip, cell = np.array(taken_t, dtype=int), np.array(taken_c, dtype=int)
            settled = (np.bincount(tip, minlength=ntip) == want) | (radius >= see_all)
            if settled.all():
                break
            radius = np.where(settled, radius, np.minimum(radius * GROW_STEP, see_all))
    held = np.bincount(tip, minlength=ntip)
    weight = 1.0 / held[tip]
    owner = np.full(int(np.prod(shape)), -1, dtype=np.int32)
    owner[cell[::-1]] = tip[::-1]  # the lowest tip index is written last
    g = params.conductance(resistance, d_alpha) * rho * volume
    return Territories(
        node, flow, hd, count, volume, wanted, held, np.where(held > 0, g, 0.0), tip, cell, weight,
        owner.reshape(shape), inside,
    )


def exchange(
    terr: Territories, bp: BloodPass, f_out: np.ndarray, pbar: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Blood balance of every capillary compartment against the territory-mean tissue tension.

    Args:
        terr: The territories.
        bp: The blood pass whose last run produced `f_out`.
        f_out: Oxygen flux leaving every blood piece in that run (U), shape (npiece,).
        pbar: Territory-mean tissue tension Pbar_i of every tip (mmHg); ignored (the inlet tension is used) for a tip
            without cells.

    Returns:
        (p_in, p_out, uptake, pstar, slope), each of shape (ntip,): the tension entering the compartment (mmHg), the
        venous tension leaving it (mmHg), the oxygen uptake U_i = Q_i (C(P_in) - C(P_out)) (U), the effective
        capillary tension Pstar_i = Pbar_i + U_i / G_i (mmHg; the inlet tension where G_i = 0) and the slope
        A_i = -dU_i/dPbar_i in U/mmHg (a difference quotient over EXCHANGE_STEP, clipped to [0, G_i]; the solver
        linearizes the uptake with it).
    """
    last = bp.first + bp.pieces - 1  # last piece of every segment
    flux = np.bincount(bp.node_to, weights=f_out[last], minlength=bp.nnode)[terr.node]
    p_in = bp.blood.po2(flux / terr.flow, terr.hd)
    pbar = np.where(terr.held > 0, pbar, p_in)
    g, blood = terr.conductance, bp.blood

    def uptake_at(p_cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Venous tension and uptake for the territory mean p_cell.

        Args:
            p_cell: Territory-mean tissue tension of every tip (mmHg), shape (ntip,).

        Returns:
            (venous tension (mmHg), uptake (U)), each of shape (ntip,).
        """
        p_out = bp.relax_pieces(terr.flow, terr.hd, p_in, g, p_cell, EXCHANGE_PIECES)
        return p_out, terr.flow * (blood.content(p_in, terr.hd) - blood.content(p_out, terr.hd))

    p_out, uptake = uptake_at(pbar)
    slope = np.clip((uptake - uptake_at(pbar + EXCHANGE_STEP)[1]) / EXCHANGE_STEP, 0.0, g)
    pstar = np.where(g > 0.0, pbar + uptake / np.where(g > 0.0, g, 1.0), p_in)
    return p_in, p_out, uptake, pstar, slope
