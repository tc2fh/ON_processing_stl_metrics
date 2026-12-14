"""Advected capillary field of the whole-field solver (spec: docs/capillary_advected_field_spec.md; the owner decisions
and the flow domain are in docs/oxygen_modeling_notes.md).

The per-cell balance of `capillary.exchange` gives every territory cell its own share of the tip's blood at the tip's
tension. Here the capillary blood instead flows from cell to cell, so oxygen picked up or lost in one cell reaches the
cells downstream. The model has two parts, both on the cells of the (non-overlapping, "grown") territories:

  - `fixed_flow` (once per solve): the blood flow, independent of the oxygen. Every tip i injects its flow Q_i in equal
    shares into the SOURCE_CELLS nearest cells of its territory; every territory cell drains the volume flow
    s_c = Q_i / held_i of its own territory i (uniform sink, see `fixed_flow`; blood of different tips mixes). A Darcy
    potential phi with unit permeability and unit face weights moves it: the volume flux through an open face (a face
    between two face-adjacent territory cells, of any owners) is q_ab = phi_a - phi_b (um3/s) and
        sum over the faces of a cell (phi_c - phi_n) = source_c - sink_c.
    It is a pure Neumann problem per connected component of territory cells; the sinks of a component with sources are
    scaled so that it balances exactly, a component without a source gets no blood. Each singular system is made
    nonsingular without changing its solution by a diagonal of 1 at one cell per component (the right-hand side sums to
    zero, so the Neumann solution with phi = 0 there satisfies the pinned system, which is positive definite). The
    open faces with q != 0 are oriented from higher to lower phi (an acyclic graph; the edges leaving a cell without a
    source and without inflow, which only an inexact solve leaves, are dropped), the cells are ordered in levels
    (longest upwind path) and the throughput T_c = source_c + inflow_c, the effective sink T_c - outflow_c (the balanced
    sink up to the solver residual, so blood volume is conserved to rounding) and the hematocrit mix
        H_c = (source_c H_tip + sum_in q H_up) / T_c
    are computed level by level.
  - `advect` (every outer iteration): the oxygen content carried by that flow, first-order upwind, one level of
    independent cells at a time. With c_tip,i the content of the blood arriving at tip i, for a cell
        F_in = source_c c_tip,i + sum_in q C_out,up,   C_mix = F_in / T_c,   P_mix = P(C_mix, H_c),
    the blood passes the cell as plug flow of the flow T_c exchanging with the cell's own tissue tension P_c,
        T_c dC(P_b, H_c)/ds = -g_c (P_b - P_c),  s in [0, 1],  P_b(0) = P_mix,  g_c = G_i / held_i,
    integrated by `BloodPass.relax_pieces` (EXCHANGE_PIECES exact exponential pieces, so oxygen is conserved to
    rounding). The cell gives U_c = F_in - T_c C_out of oxygen to its tissue (negative where it loads the blood); the
    blood leaving it (outgoing edges and the effective sink) has the content C_out = C(P_out, H_c). The oxygen of the
    tip blood is then exactly the tissue uptake plus what drains: sum U_c = sum Q_i c_tip,i - sum sink_c C_out,c.
    The linearization for the tissue equation is diagonal as in `capillary.exchange`, A_c = g_c (1 - exp(-z)) / z with
    z = g_c / (T_c S_c) and S_c the slope of the content at the leaving tension (the derivative of the closed form for
    a linear content curve; the fixed point does not depend on it, only the convergence rate). Against a central
    difference of the integrated balance (P_mix 5 to 75 mmHg, z 0.3 to 40 at P_mix, P_c 0 to 80, sampled on 15 x 12 x
    33 points) the median error is 0 to 5 percent; the largest errors are about 55 percent for a cell at 80 mmHg that
    loads the blood, 35 percent for other cells at P_c >= 5, and 75 percent below 5 mmHg (the kink of the content
    curve at 0.1 P50). The secant over [P_out, P_mix] is out by a factor of up to about 40 for z >= 3.

Known limits: first-order upwind has a numerical diffusion of about half a cell per cell crossed, which smooths the
gradients (50 um is coarse, 25 um is the working resolution); the flow pattern (sink rule, isotropic permeability) is
assumed, not imaged; cells without blood (components without a source) get no oxygen from capillaries.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .blood import BloodPass
from .capillary import EXCHANGE_PIECES, Territories
from .multigrid import Multigrid

# A tip's flow enters through its territory's SOURCE_CELLS nearest cells (all of them if it holds fewer), in equal shares.
SOURCE_CELLS = 8
# Relative residual and iteration limit of the Darcy solve (pinned system, multigrid-preconditioned CG).
FLOW_RTOL = 1.0e-12
FLOW_MAXIT = 5000
# An effective sink below minus this fraction of the balanced sink is an error (a flow solve far from its solution).
MAX_NEGATIVE_SINK = 1.0e-3


@dataclass
class Flow:
    """The fixed capillary blood flow (one entry per pair of the Territories arrays, i.e. per territory cell).

    Attributes:
        source: Volume flow injected into every cell by its tip (um3/s), shape (npair,).
        through: Throughput T_c = source + inflow of every cell (um3/s); 0 for cells without blood.
        sink: Effective sink T_c - outflow of every cell (um3/s).
        hct: Hematocrit of the blood of every cell (0 for cells without blood).
        potential: Darcy potential of every cell (um3/s; the solution of the pinned system).
        up, down, edge_flow: Open faces with a flow, oriented along it: the upwind cell, the downwind cell and the
            volume flow (um3/s); sorted by the level of the downwind cell.
        edge_slot: Position of the downwind cell of every edge within its level.
        edge_cuts: Edges of level l are edge_cuts[l]:edge_cuts[l + 1].
        order: The cells with blood sorted by level (cells of a level are independent).
        cell_cuts: Cells of level l are order[cell_cuts[l]:cell_cuts[l + 1]].
        fed: True for cells with blood, shape (npair,).
        deviation: Largest |effective sink - balanced sink| / balanced sink over the cells of components with sources.
        residual: Relative residual of the Darcy solve.
    """

    source: np.ndarray
    through: np.ndarray
    sink: np.ndarray
    hct: np.ndarray
    potential: np.ndarray
    up: np.ndarray
    down: np.ndarray
    edge_flow: np.ndarray
    edge_slot: np.ndarray
    edge_cuts: np.ndarray
    order: np.ndarray
    cell_cuts: np.ndarray
    fed: np.ndarray
    deviation: float
    residual: float

    @property
    def unfed(self) -> int:
        """Number of territory cells without blood."""
        return int((~self.fed).sum())


def fixed_flow(
    terr: Territories, shape: tuple, xp: object, multigrid: dict | None = None, source_cells: int | None = None
) -> Flow:
    """Solve the capillary blood flow of the territories (see the module docstring).

    The sink rule is the one marked below (uniform sink: every cell drains the flow of its own territory divided by
    the cells the territory holds); a second rule would replace that one line.

    Args:
        terr: The territories (non-overlapping: every cell is one pair; the pairs of a tip are in order of increasing
            distance from the tip, which sets its source cells).
        shape: Grid shape (nx, ny, nz).
        xp: numpy or cupy, the array module of the Darcy solve.
        multigrid: Extra keyword arguments for Multigrid.
        source_cells: Source cells per tip; default SOURCE_CELLS.

    Returns:
        The Flow.

    Raises:
        ValueError: If an effective sink is clearly negative (the Darcy solve is far from its solution).
        RuntimeError: If a cell with blood is left out of the level order (an internal error).
    """
    n_src = SOURCE_CELLS if source_cells is None else source_cells
    tip, cell, npair, ncell = terr.tip, terr.cell, len(terr.cell), int(np.prod(shape))
    by_tip = np.argsort(tip, kind="stable")
    rank = np.empty(npair, dtype=np.int64)  # position of every pair among the pairs of its tip
    rank[by_tip] = np.arange(npair) - (np.cumsum(terr.held) - terr.held)[tip[by_tip]]
    used = np.minimum(terr.held, n_src)
    source = np.where(rank < used[tip], terr.flow[tip] / np.maximum(used[tip], 1), 0.0)
    nominal = terr.flow[tip] / terr.held[tip]  # SINK RULE: uniform sink of the cell's own territory

    # components of the territory cells; a component with sources balances (scaled sinks), one without gets no blood
    active = np.zeros(ncell, dtype=bool)
    active[cell] = True
    labels, ncomp = ndimage.label(active.reshape(shape))
    comp = labels.ravel()[cell] - 1
    total_source, total_sink = (np.bincount(comp, weights=w, minlength=ncomp) for w in (source, nominal))
    scale = np.where(total_source > 0.0, total_source / np.maximum(total_sink, 1e-300), 0.0)
    sink = nominal * scale[comp]

    # Darcy potential on the pinned system, one pin (diagonal 1) at the first cell of every component
    pin = np.zeros(ncell)
    pin[cell[np.unique(comp, return_index=True)[1]]] = 1.0
    rhs = np.bincount(cell, weights=source - sink, minlength=ncell)
    mg = Multigrid(xp, xp.asarray(active.reshape(shape)), **(multigrid or {}))
    mg.set_diag(xp.asarray(pin.reshape(shape)))
    phi_dev, _, residual = mg.solve(xp.asarray(rhs.reshape(shape)), xp.zeros(shape), FLOW_RTOL, FLOW_MAXIT)
    phi = np.asarray(phi_dev if xp is np else phi_dev.get())

    # open faces with a flow, oriented from higher to lower potential, in components with sources only
    pair_of = np.full(ncell, -1)
    pair_of[cell] = np.arange(npair)
    pair_of = pair_of.reshape(shape)
    ends = []
    for axis in range(3):
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        a, b, q = pair_of[tuple(lo)], pair_of[tuple(hi)], phi[tuple(lo)] - phi[tuple(hi)]
        keep = (a >= 0) & (b >= 0) & (q != 0.0)
        a, b, q = a[keep], b[keep], q[keep]
        ends.append((np.where(q > 0.0, a, b), np.where(q > 0.0, b, a), np.abs(q)))
    up, down, edge_flow = (np.concatenate(part) for part in zip(*ends, strict=True))
    keep = (total_source > 0.0)[comp[up]]
    up, down, edge_flow = up[keep], down[keep], edge_flow[keep]

    # A cell without a source and without inflow (a local maximum of phi left by an inexact solve) has no blood to
    # send: its edges are dropped, repeatedly, so that every edge leaves a cell with blood and every fed cell gets a
    # level (its downwind cells then drain what they receive; the deviation shows the change).
    through = source + np.bincount(down, weights=edge_flow, minlength=npair)
    while len(up) and not (alive := through[up] > 0.0).all():
        up, down, edge_flow = up[alive], down[alive], edge_flow[alive]
        through = source + np.bincount(down, weights=edge_flow, minlength=npair)
    effective = through - np.bincount(up, weights=edge_flow, minlength=npair)
    if (effective < -MAX_NEGATIVE_SINK * sink).any():
        smallest = (effective / np.maximum(sink, 1e-300)).min()
        raise ValueError(
            f"the capillary flow solve left a negative effective sink (smallest {smallest:.3g} of the balanced sink, "
            f"residual {residual:.3g}): it did not reach its solution"
        )
    fed = through > 0.0
    balanced = sink > 0.0
    deviation = float((np.abs(effective - sink)[balanced] / sink[balanced]).max()) if balanced.any() else 0.0

    # levels: longest upwind path, by peeling off the cells without upwind cells (Kahn)
    counts = np.bincount(up, minlength=npair)
    start = np.concatenate([[0], np.cumsum(counts)])
    by_up = np.argsort(up, kind="stable")
    waiting = np.bincount(down, minlength=npair)
    level = np.full(npair, -1)
    frontier, nlevel = np.flatnonzero(fed & (waiting == 0)), 0
    while len(frontier):
        level[frontier] = nlevel
        nlevel += 1
        cnt = counts[frontier]
        if not cnt.sum():
            break
        first = np.repeat(start[frontier] - (np.cumsum(cnt) - cnt), cnt) + np.arange(cnt.sum())
        reached, hits = np.unique(down[by_up[first]], return_counts=True)
        waiting[reached] -= hits
        frontier = reached[waiting[reached] == 0]
    if (level[fed] < 0).any():  # cannot happen for edges that follow a potential and leave cells with blood
        raise RuntimeError(f"{int((level[fed] < 0).sum())} capillary cells with blood got no level in the sweep order")
    order = np.flatnonzero(fed)
    order = order[np.argsort(level[order], kind="stable")]
    cell_cuts = np.searchsorted(level[order], np.arange(nlevel + 1))
    by_level = np.argsort(level[down], kind="stable")
    up, down, edge_flow = up[by_level], down[by_level], edge_flow[by_level]
    edge_cuts = np.searchsorted(level[down], np.arange(nlevel + 1))
    position = np.empty(npair, dtype=np.int64)
    position[order] = np.arange(len(order))
    edge_slot = position[down] - cell_cuts[level[down]]

    # hematocrit mix, level by level
    hct = np.zeros(npair)
    mass = source * terr.hd[tip]
    for lv in range(nlevel):
        cells, edges = order[cell_cuts[lv] : cell_cuts[lv + 1]], slice(edge_cuts[lv], edge_cuts[lv + 1])
        mixed = np.bincount(edge_slot[edges], weights=edge_flow[edges] * hct[up[edges]], minlength=len(cells))
        hct[cells] = (mass[cells] + mixed) / through[cells]
    return Flow(
        source, through, effective, hct, phi.ravel()[cell], up, down, edge_flow, edge_slot, edge_cuts, order, cell_cuts,
        fed, deviation, float(residual),
    )  # fmt: skip


def advect(
    flow: Flow, terr: Territories, bp: BloodPass, f_out: np.ndarray, p_cell: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Oxygen of the capillary blood for given cell tensions: one upwind sweep over the levels of the flow.

    Args:
        flow: The fixed flow (`fixed_flow`).
        terr: The territories.
        bp: The blood pass whose last run produced `f_out`.
        f_out: Oxygen flux leaving every blood piece in that run (U), shape (npiece,).
        p_cell: Tissue tension of the cell of every (tip, cell) pair (mmHg), shape (npair,).

    Returns:
        (p_in, p_venous, uptake, u_cell, slope, p_blood): the five of `capillary.exchange`, namely the tension
        entering every tip (mmHg), its venous tension (the tension of the content mix, at the mixed hematocrit, of the
        blood that drains in its own cells; the entering tension for a tip that drains nothing) and its uptake
        sum U_c (U), each of shape (ntip,), and the cell uptake U_c (U) and the slope A_c (U/mmHg), each of shape
        (npair,); and the blood tension leaving every cell (mmHg, shape (npair,), NaN for cells without blood).
    """
    blood, tip = bp.blood, terr.tip
    last = bp.first + bp.pieces - 1
    c_tip = np.bincount(bp.node_to, weights=f_out[last], minlength=bp.nnode)[terr.node] / terr.flow
    p_in = blood.po2(c_tip, terr.hd)
    g = (terr.conductance / np.maximum(terr.held, 1))[tip]
    f_source = flow.source * c_tip[tip]
    c_out, p_blood, u_cell, slope = (
        np.zeros(len(tip)),
        np.full(len(tip), np.nan),
        np.zeros(len(tip)),
        np.zeros(len(tip)),
    )
    for lv in range(len(flow.cell_cuts) - 1):
        cells = flow.order[flow.cell_cuts[lv] : flow.cell_cuts[lv + 1]]
        edges = slice(flow.edge_cuts[lv], flow.edge_cuts[lv + 1])
        carried = np.bincount(
            flow.edge_slot[edges], weights=flow.edge_flow[edges] * c_out[flow.up[edges]], minlength=len(cells)
        )
        f_in, t, h, gc = f_source[cells] + carried, flow.through[cells], flow.hct[cells], g[cells]
        p_mix = blood.po2(f_in / t, h)
        p_end = bp.relax_pieces(t, h, p_mix, gc, p_cell[cells], EXCHANGE_PIECES)
        c_end = blood.content(p_end, h)
        c_out[cells], p_blood[cells], u_cell[cells] = c_end, p_end, f_in - t * c_end
        z = gc / (t * blood.slope(p_end, h))
        slope[cells] = gc * np.where(z > 1.0e-9, -np.expm1(-z) / np.where(z > 1.0e-9, z, 1.0), 1.0)
    ntip = len(terr.node)
    drained = np.bincount(tip, weights=flow.sink, minlength=ntip)
    safe = np.where(drained > 0.0, drained, 1.0)
    content = np.bincount(tip, weights=flow.sink * c_out, minlength=ntip) / safe
    mix_h = np.bincount(tip, weights=flow.sink * flow.hct, minlength=ntip) / safe
    venous = np.where(drained > 0.0, blood.po2(content, np.where(drained > 0.0, mix_h, terr.hd)), p_in)
    return p_in, venous, np.bincount(tip, weights=u_cell, minlength=ntip), u_cell, slope, p_blood
