"""Lumped capillary territories of the whole-field solver (spec: docs/capillary_territories_spec.md).

The imaged vessels end in cut stumps (outflow tips) with no capillary bed behind them. One non-spatial capillary
compartment is attached to every outflow tip and coupled to a territory of grid cells; the blood that leaves the
compartment goes into a venous sink that is not modelled.

  - `CapillaryParams`: the parameters and `conductance`, the exchange conductance per capillary length k_L.
  - `territories`: the tips, their territory cells (non-overlapping "grown" regions or overlapping "balls", equal
    weights within a territory) and the conductance G_i of every compartment, built once per solve.
  - `ReferenceTerritories`, `given_territories`: the territories of a reference run used as they are (cells and G_i of
    every tip), so that runs with different flows share one territory per tip (spec: "Territories from a reference
    run"); the slow building step is skipped.
  - `exchange`: the blood balance of every (tip, cell) pair for given cell tensions, one vectorized call (with
    `CapillaryParams.advected` the blood flows from cell to cell instead: advection.py).

Tip i has flow Q_i (sum of the incoming segment flows), discharge hematocrit H_i and the blood tension P_in,i of the
flux-weighted mix of its incoming segments (the mixing rule of `BloodPass`).
Cell c of the territory (weight w_c, equal within a territory) receives the share q_c = Q_i w_c of the tip's blood
at the tension P_in,i with the conductance share g_c = G_i w_c and exchanges with its own tissue tension P_c only:
    q_c dC(P_b, H_i)/ds = -g_c (P_b - P_c),  s in [0, 1],  P_b(0) = P_in,i,
integrated by `BloodPass.relax_pieces` (EXCHANGE_PIECES equal pieces, each the exact exponential step, so oxygen is
conserved to rounding). The cell takes U_c = q_c (C(P_in,i) - C(P_out,c)) from its blood, negative where the cell is
above the incoming blood (it loads its blood; that oxygen leaves to the vein). A clipped territory keeps its full flow
and conductance on the cells it holds. The venous blood of the tip is the content mix of its cells' outflows. The
solver linearizes U_c per cell at the last iteration (a diagonal term, solver.py), which has the same fixed point.

G_i = k_L rho_L V_i: the conductance per capillary length times the capillary length rho_L V_i of the territory (V_i
its volume). With `sizing="anatomy"`, V_i = N_i L_C / rho_L and this is k_L N_i L_C (N_i = Q_i / Q_C capillaries of
length L_C); with `sizing="perfusion"` (V_i = Q_i / perfusion) the length is the one that the density implies for the
volume, so only k_L rho_L and V_i matter, as the spec states.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from greens import Resistance
from scipy.interpolate import CubicSpline

from .blood import BloodPass
from .physics import FLOW_TO_UM3_PER_S, wall_resistance

# "grown" search: a tip first looks at cells within GROW_START times the radius of a ball of its volume (plus one
# cell); a tip that is still not full after the greedy pass has its radius multiplied by GROW_STEP and the pass is
# repeated, until every tip is full or sees the whole grid. The result is exactly that of the unbounded search, see
# `territories`.
GROW_START = 1.25
GROW_STEP = 1.5
# Pieces of the capillary integration (equal pieces, each the exact exponential step of BloodPass). Measured against
# scipy's ODE solution for P_in 20 to 75, P_cell 0 to 60 mmHg and G / (Q dC/dP) 0.5 to 30: worst uptake error 19 percent
# with 1 piece, 0.73 with 8, 0.20 with 16, 0.053 with 32 percent.
EXCHANGE_PIECES = 16
# Tension nodes per tip of the table that `exchange` interpolates to the cells (equally spaced over the range of the
# cell tensions of the iteration; the spline error against direct balances is tested).
EXCHANGE_NODES = 257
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
        advected: False: the per-cell balance of this module (`exchange`); True: the advected field of advection.py,
            where the capillary blood flows from cell to cell (needs shape "grown").
    """

    flow: float = 0.211
    diameter: float = 6.0
    length_density: float = 300.0
    perfusion: float = 14.0
    sizing: str = "perfusion"
    length: float = 0.5
    shape: str = "grown"
    advected: bool = False

    def __post_init__(self) -> None:
        """Reject unknown strings, non-positive numbers and the advected field with overlapping territories.

        Raises:
            ValueError: If sizing or shape is not one of the listed values, a number is not positive, or advected is
                combined with shape "balls".
        """
        if self.sizing not in ("perfusion", "anatomy"):
            raise ValueError(f"sizing must be 'perfusion' or 'anatomy', not {self.sizing!r}")
        if self.shape not in ("grown", "balls"):
            raise ValueError(f"shape must be 'grown' or 'balls', not {self.shape!r}")
        if self.advected and self.shape == "balls":
            raise ValueError("advected needs non-overlapping territories: use shape 'grown', not 'balls'")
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
            resistance: The wall resistance table (an empty table means no wall resistance, K = 0).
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
        tip, cell: One entry per (tip, cell) pair: tip index and flat cell index. Every cell of a territory has the
            weight w_c = 1 / held.
        owner: Lowest tip index of each cell, -1 outside every territory; int32, grid shape (display only: balls
            may overlap).
        inside: True for a tip whose node lies inside the grid (the others get no cell), shape (ntip,).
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
            (((origin[a] + (axes[a] + 0.5) * h - pos[i, a]) ** 2).reshape(np.roll([-1, 1, 1], a))) for a in range(3)
        )
        in_grid = [(axes[a] >= 0) & (axes[a] <= last[a]) for a in range(3)]
        ok = in_grid[0][:, None, None] & in_grid[1][None, :, None] & in_grid[2][None, None, :]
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
    owner = np.full(int(np.prod(shape)), -1, dtype=np.int32)
    owner[cell[::-1]] = tip[::-1]  # the lowest tip index is written last
    g = params.conductance(resistance, d_alpha) * rho * volume
    return Territories(
        node,
        flow,
        hd,
        count,
        volume,
        wanted,
        held,
        np.where(held > 0, g, 0.0),
        tip,
        cell,
        owner.reshape(shape),
        inside,
    )


@dataclass
class ReferenceTerritories:
    """Ready territories of a reference run, to be used by another run of the same network (`given_territories`).

    Attributes:
        node: Node index of every reference tip, shape (nref,).
        owner: Index (into `node`) of the tip that owns each cell, -1 elsewhere; non-overlapping territories, grid
            shape.
        conductance: G_i of every reference tip (U/mmHg), shape (nref,).
        volume: Territory volume V_i of every reference tip (um3), shape (nref,).
        cells: Number of cells every reference tip holds, shape (nref,); equal to the count of its cells in `owner`
            unless the territories overlapped (shape "balls"), which is refused.
        origin: Low corner of the reference grid (um), shape (3,).
        spacing: Cell size of the reference grid (um).
        position: Coordinates of every reference tip (um), shape (nref, 3), or None when the reference did not store
            them (then the node order of the reference cannot be checked).
    """

    node: np.ndarray
    owner: np.ndarray
    conductance: np.ndarray
    volume: np.ndarray
    cells: np.ndarray
    origin: np.ndarray
    spacing: float
    position: np.ndarray | None = None


def given_territories(
    ref: ReferenceTerritories,
    params: CapillaryParams,
    bp: BloodPass,
    node_pos: np.ndarray,
    lumen: np.ndarray,
    origin: np.ndarray,
    shape: tuple,
    h: float,
) -> tuple[Territories, np.ndarray, list[str]]:
    """Territories of this run taken from a reference run instead of being built (see `territories`).

    Every tip of the run keeps the cells and the conductance G_i of the same node in the reference; only its flow and
    hematocrit are the run's own. Reference cells that are lumen here drop out of their territory (the weights of the
    remaining cells are renormalised, G_i stays). A reference tip that carries no blood here (closed vessel) or is an
    inlet here has no compartment, but its cells still consume oxygen: they are returned as `idle`. Tips are matched by
    node; when the reference has the tip positions they must equal this run's (within a hundredth of a cell), else the
    node order differs and the territories would go to the wrong tips.

    Args:
        ref: The reference territories.
        params: Capillary parameters of this run (only the capillary flow is used, for the capillary counts).
        bp: The blood pass of this run.
        node_pos: Coordinates of every node (um), shape (nnode, 3).
        lumen: True for lumen (or blocked) cells of this run, flat shape (ncell,).
        origin: Low corner of this run's grid (um).
        shape: Grid shape (nx, ny, nz).
        h: Cell size (um).

    Returns:
        (the Territories with the pairs of every tip in order of increasing distance from the tip; the flat indices of
        the cells of closed reference tips that are not lumen; warning texts).

    Raises:
        ValueError: If the grid differs from the reference grid, the reference territories overlap, the flow graph has
            no outflow tip, a tip of this run is no tip of the reference or lies elsewhere than the reference tip of
            that node, or a reference tip is no tip here but blood flows through its node.
    """
    if (
        tuple(ref.owner.shape) != tuple(shape) or abs(ref.spacing - h) > 1.0e-9 * h
        or not np.allclose(ref.origin, origin, rtol=0.0, atol=1.0e-6 * h)
    ):  # fmt: skip
        raise ValueError(
            f"the reference territories are on another grid (shape {ref.owner.shape}, spacing {ref.spacing:g} um, "
            f"origin {np.round(ref.origin, 3).tolist()}) than this run (shape {tuple(shape)}, spacing {h:g} um, "
            f"origin {np.round(origin, 3).tolist()})"
        )
    owner_flat = ref.owner.ravel()
    claimed = owner_flat >= 0
    if not np.array_equal(np.bincount(owner_flat[claimed], minlength=len(ref.node)), ref.cells):
        raise ValueError("the reference territories overlap (shape 'balls'): only 'grown' territories can be used")
    leaving = np.bincount(bp.node_from, minlength=bp.nnode)
    node = np.flatnonzero((bp.q_in > 0.0) & (leaving == 0))
    ntip = len(node)
    if ntip == 0:
        raise ValueError("the flow graph has no outflow tip for a capillary compartment")
    unknown = np.setdiff1d(node, ref.node)
    if len(unknown):
        raise ValueError(f"tips {unknown.tolist()} of this run are no tips of the reference territories")
    dropped_tips = np.setdiff1d(ref.node, node)
    through = dropped_tips[(dropped_tips < bp.nnode) & (bp.q_in[np.minimum(dropped_tips, bp.nnode - 1)] > 0.0)]
    if len(through):
        raise ValueError(f"nodes {through.tolist()} are tips of the reference but blood flows through them here")
    by_node = np.argsort(ref.node)
    row = by_node[np.searchsorted(ref.node, node, sorter=by_node)]  # reference index of every tip of this run
    pos = node_pos[node]
    messages = []
    if ref.position is None:
        messages.append("the reference has no stored tip positions: its node order could not be checked")
    else:
        moved = np.abs(pos - ref.position[row]).max(axis=1) > 0.01 * h
        if moved.any():
            raise ValueError(
                f"the tips {node[moved].tolist()} of this run lie elsewhere than the tips of the same nodes in the "
                "reference territories (another node order or another network)"
            )
    flow = bp.q_in[node]
    hd = bp.qhd_in[node] / flow
    inv = np.full(len(ref.node), -1)
    inv[row] = np.arange(ntip)
    cells = np.flatnonzero(claimed & ~lumen)
    mine = inv[owner_flat[cells]]
    idle, cell = cells[mine < 0], cells[mine >= 0]
    tip = mine[mine >= 0]
    d2 = np.zeros(len(cell))  # one axis at a time: no (npair, 3) temporaries (the 25 um run has 102 million pairs)
    for axis, index in enumerate(np.unravel_index(cell, shape)):
        d2 += (origin[axis] + (index + 0.5) * h - pos[tip, axis]) ** 2
    order = np.lexsort((cell, d2, tip))
    tip, cell = tip[order], cell[order]
    held = np.bincount(tip, minlength=ntip)
    owner = np.full(owner_flat.size, -1, dtype=np.int32)
    owner[cell] = tip
    inside = ((pos >= origin) & (pos <= origin + np.array(shape) * h)).all(axis=1)
    # wanted = held: nothing is clipped here, the cells lost to lumen have their own warning below
    terr = Territories(
        node, flow, hd, flow / (params.flow * FLOW_TO_UM3_PER_S), ref.volume[row], held, held,
        np.where(held > 0, ref.conductance[row], 0.0), tip, cell, owner.reshape(shape), inside,
    )  # fmt: skip
    lost = int((claimed & lumen).sum())
    if lost:
        messages.append(
            f"{lost} of the {int(claimed.sum())} cells of the reference territories are lumen or blocked in this run "
            "and dropped out of their territories (the weights of the remaining cells are renormalised, the "
            "conductances stay)"
        )
    inlet = dropped_tips[(dropped_tips < bp.nnode) & (leaving[np.minimum(dropped_tips, bp.nnode - 1)] > 0)]
    closed = np.setdiff1d(dropped_tips, inlet)
    for nodes, what in ((closed, "carry no blood"), (inlet, "are inlets")):
        if len(nodes):
            messages.append(
                f"the reference tips {nodes.tolist()} {what} in this run: their territory cells get no capillary "
                "blood and still consume oxygen"
            )
    if len(dropped_tips):
        messages.append(f"{len(idle)} territory cells of the reference tips without a compartment still consume")
    return terr, idle, messages


def exchange(
    terr: Territories, bp: BloodPass, f_out: np.ndarray, p_cell: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-cell capillary blood balance of every (tip, cell) pair.

    The cell of weight w_c in the territory of tip i receives the share q_c = Q_i w_c of the tip's blood (tension
    P_in,i, hematocrit H_i) with the conductance share g_c = G_i w_c and exchanges with its own tissue tension P_c
    only: q_c dC/ds = -g_c (P_b - P_c), integrated in EXCHANGE_PIECES exact pieces (`BloodPass.relax_pieces`). Its
    uptake is U_c = q_c (C(P_in,i) - C(P_out,c)); it is negative where the cell is above the incoming blood (the cell
    loads its blood), and its size is bounded by the blood that reaches the cell. The venous blood of the tip is the
    mix of its cells' outflows, content C(P_in,i) - sum_c U_c / Q_i. All cells of a tip share q_c, g_c, P_in and H, so
    U_c is one smooth function of P_c per tip: it is solved on EXCHANGE_NODES equally spaced tensions per tip (about
    350 x 257 balances per call, 0.93 s on the real tree, instead of one direct pass over its 897,384 pairs, 22 s)
    and interpolated by a cubic spline to the cells (the value and its derivative, the slope A_c = -dU_c/dP_c
    clipped to [0, g_c]). Oxygen is conserved to rounding: the cell uptakes sum to the tip uptake and the venous
    content is derived from that sum.

    Accuracy (tested against direct balances): the error is below 6.9e-5 of q_c (C(80) - C(0)) for cell tensions 0
    to 80 mmHg and G / (q_c dC/dP) 0.3 to 40, almost all of it in the nearly linear part below the content kink at
    0.1 P50 (own measurement 4.6e-5); above 12 mmHg it is 2e-10 (linear interpolation: 8e-6). Two limits: the error
    is relative to the full content range, so for a tip whose own inlet is hypoxic (0.5 to 5 mmHg) it can reach 13%
    of what its blood carries; and the table range is global (lowest to highest cell tension over all cells of all
    tips), so one extreme cell coarsens every tip's table.

    Args:
        terr: The territories.
        bp: The blood pass whose last run produced `f_out`.
        f_out: Oxygen flux leaving every blood piece in that run (U), shape (npiece,).
        p_cell: Tissue tension of the cell of every (tip, cell) pair (mmHg), shape (npair,).

    Returns:
        (p_in, p_out, uptake, u_cell, slope): the tension entering every tip (mmHg), its venous tension (mmHg; the
        entering tension for a tip without cells) and its uptake sum U_c (U), each of shape (ntip,); and for every
        pair the cell uptake U_c (U) and the slope A_c (U/mmHg), each of shape (npair,).
    """
    last = bp.first + bp.pieces - 1  # last piece of every segment
    flux = np.bincount(bp.node_to, weights=f_out[last], minlength=bp.nnode)[terr.node]
    blood, ntip = bp.blood, len(terr.node)
    p_in = blood.po2(flux / terr.flow, terr.hd)
    share = 1.0 / np.maximum(terr.held, 1)  # w_c of the cells of every tip
    lo, hi = (p_cell.min() - 0.5, p_cell.max() + 0.5) if len(p_cell) else (0.0, 1.0)
    nodes = np.linspace(lo, hi, EXCHANGE_NODES)
    grid = np.tile(nodes, ntip)  # tension nodes, tip-major
    on_tip = np.repeat(np.arange(ntip), EXCHANGE_NODES)
    q_c, hd, p_0 = (terr.flow * share)[on_tip], terr.hd[on_tip], p_in[on_tip]
    p_out = bp.relax_pieces(q_c, hd, p_0, (terr.conductance * share)[on_tip], grid, EXCHANGE_PIECES)
    table = (q_c * (blood.content(p_0, hd) - blood.content(p_out, hd))).reshape(ntip, EXCHANGE_NODES)
    coef = CubicSpline(nodes, table.T, axis=0).c  # (4, nodes - 1, ntip)
    k = np.clip(np.searchsorted(nodes, p_cell, side="right") - 1, 0, EXCHANGE_NODES - 2)
    c0, c1, c2, c3 = coef[:, k, terr.tip]
    dx = p_cell - nodes[k]
    u_cell = ((c0 * dx + c1) * dx + c2) * dx + c3
    slope = np.clip(-((3.0 * c0 * dx + 2.0 * c1) * dx + c2), 0.0, terr.conductance[terr.tip] * share[terr.tip])
    uptake = np.bincount(terr.tip, weights=u_cell, minlength=ntip)
    mix = blood.po2(blood.content(p_in, terr.hd) - uptake / terr.flow, terr.hd)
    return p_in, np.where(terr.held > 0, mix, p_in), uptake, u_cell, slope
