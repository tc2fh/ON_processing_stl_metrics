"""Tests of the advected capillary field (`oxygen_field.advection`, spec docs/capillary_advected_field_spec.md).

  - 1-D channel against the exact plug-flow solution with a decaying flow (first-order convergence) and the exact
    discrete flows;
  - oxygen conservation of the full solver on the random branching networks and the diamond network (different
    hematocrits);
  - the per-cell model recovered when there is no transport (against direct balances and `capillary.exchange`);
  - the flow potential against the analytic radial case, and exact discrete flux conservation on shells;
  - the upwind sweep against an independent per-cell reference (direction, hematocrit mixing) and the maximum
    principle;
  - components: no blood for a fragment without a source, sink rescaling, the warning, conservation;
  - the model switch (balls raise, advected False is the old result) and GPU against CPU.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from oxygen_field import CapillaryParams, solve
from oxygen_field import advection as adv
from oxygen_field import capillary as cap
from oxygen_field.blood import BloodPass
from oxygen_field.physics import FLOW_TO_UM3_PER_S, Blood
from tests.test_oxygen_capillary import (
    NERVE,
    branching_tree,
    diamond,
    direct_uptake,
    pair_setup,
    reference_of,
    star,
)
from tests.test_oxygen_field import make_vessels

BOX = {"spacing": 25.0, "box": ((0.0,) * 3, (400.0,) * 3), "device": "cpu", "params": NERVE}
TIGHT = {"inlet_po2": 75.0, "tol": 1e-7, "balance_tol": 1e-7, "linear_rtol": 1e-10}


def territory(bp: BloodPass, groups: list, shape: tuple, conductance: float = 1.0) -> cap.Territories:
    """Territories of the tips of a `BloodPass` (node i + 1 is tip i) holding the given cells, in the given order.

    Args:
        bp: Blood pass of a star (node 0 feeding the nodes 1 .. ntip, one segment each).
        groups: One list of flat cell indices per tip, nearest first.
        shape: Grid shape.
        conductance: G_i of every territory (U/mmHg).

    Returns:
        The Territories (the fields that the advected field does not use are filled with zeros).
    """
    ntip = len(groups)
    node = np.arange(1, ntip + 1)
    flow = bp.q_in[node]
    held = np.array([len(g) for g in groups])
    owner = np.full(int(np.prod(shape)), -1, dtype=np.int32)
    for i, g in enumerate(groups):
        owner[g] = i
    zero = np.zeros(ntip)
    return cap.Territories(
        node, flow, bp.qhd_in[node] / flow, zero, zero, held, held, np.full(ntip, conductance),
        np.repeat(np.arange(ntip), held), np.concatenate(groups).astype(int), owner.reshape(shape),
        np.ones(ntip, bool),
    )  # fmt: skip


def tip_flux(terr: cap.Territories, bp: BloodPass, p_tip: np.ndarray) -> np.ndarray:
    """Oxygen flux leaving the segment of every tip of a star blood pass when the blood arrives at p_tip.

    Args:
        terr: The territories.
        bp: Blood pass of the star.
        p_tip: Tension of the blood arriving at every tip (mmHg), shape (ntip,).

    Returns:
        f_out, shape (nseg,).
    """
    return terr.flow * bp.blood.content(p_tip, terr.hd)


def channel(n: int, z0: float = 2.0, p_tip: float = 60.0) -> tuple:
    """One territory over a 1 x 1 x n channel, a single source cell at cell 0.

    Args:
        n: Number of cells.
        z0: G / (Q0 dC/dP) at the entering tension.
        p_tip: Tension of the blood entering the channel (mmHg).

    Returns:
        (Territories, BloodPass, f_out, Flow, Q0 (um3/s), G (U/mmHg)).
    """
    bp, _ = star(np.zeros((1, 3)), [1.0])
    g = z0 * bp.q_in[1] * float(bp.blood.slope(p_tip, 0.4))
    terr = territory(bp, [np.arange(n)], (1, 1, n), g)
    flow = adv.fixed_flow(terr, (1, 1, n), np, source_cells=1)
    return terr, bp, tip_flux(terr, bp, np.array([p_tip])), flow, float(bp.q_in[1]), g


def exact_channel(bp: BloodPass, q0: float, g: float, n: int, p_tip: float, p_t: float) -> np.ndarray:
    """Tension of the blood at the cell faces x = (k + 1) / n, k = 0 .. n - 2, of the channel with the flow
    Q(x) = Q0 (1 - x): the solution of Q(x) dC/dx = -G (P - P_t) integrated with scipy (tight tolerances).

    Args:
        bp: Blood pass (for the blood curve; hematocrit 0.4).
        q0: Flow entering at x = 0 (um3/s).
        g: Total conductance (U/mmHg).
        n: Number of cells.
        p_tip: Entering tension (mmHg).
        p_t: Uniform tissue tension (mmHg).

    Returns:
        The tensions, shape (n - 1,).
    """
    sol = solve_ivp(
        lambda x, p: -g * (p - p_t) / (q0 * (1.0 - x) * bp.blood.slope(p, 0.4)), [0.0, (n - 1) / n], [p_tip],
        t_eval=np.arange(1, n) / n, method="LSODA", rtol=1e-11, atol=1e-11,
    )  # fmt: skip
    return sol.y[0]


def test_one_dimensional_channel_converges_to_the_plug_flow_solution_with_a_decaying_flow() -> None:
    """Guards the upwind scheme, the flows and the throughput bookkeeping. A channel of n cells with one source cell
    at one end and a uniform sink has the face flux Q0 (1 - (k + 1) / n) (exact, to the Darcy solver's 1e-9), and the
    blood tension leaving cell k against the solution of Q(x) dC/dx = -G (P - P_t), Q(x) = Q0 (1 - x) (real blood
    curve, scipy): the error halves when n doubles (first-order upwind) and is small at n = 256. A wrong throughput
    (e.g. the flow of the cell's own sink left out), a wrong upwind direction or a lost sink changes the order or the
    size of the error."""
    errors = []
    for n in (16, 32, 64, 128, 256):
        terr, bp, f_out, flow, q0, g = channel(n)
        k = np.arange(n - 1)
        assert np.allclose(flow.edge_flow, q0 * (1.0 - (k + 1) / n), rtol=1e-9, atol=0.0)
        assert (flow.up == k).all() and (flow.down == k + 1).all() and flow.unfed == 0 and flow.deviation < 1e-9
        out = adv.advect(flow, terr, bp, f_out, np.full(n, 20.0))
        errors.append(np.abs(out[5][:-1] - exact_channel(bp, q0, g, n, 60.0, 20.0)).max())
    ratios = np.array(errors[:-1]) / np.array(errors[1:])
    assert ((ratios > 1.6) & (ratios < 2.4)).all(), (errors, ratios)
    assert errors[-1] < 0.01 * 40.0  # below 1 percent of the 40 mmHg between blood and tissue


def conserve(r: object, tips: int | None = None) -> None:
    """Common conservation checks of an advected run.

    Args:
        r: The FieldResult.
        tips: Number of tips expected, or None.
    """
    assert r.converged and r.capillary_uptake > 0.0 and (tips is None or len(r.tip_node) == tips)
    assert r.consumption == pytest.approx(r.uptake + r.capillary_uptake, rel=1e-6, abs=0.0)
    balance = r.uptake + r.capillary_uptake - r.junction_source
    assert r.inflow - r.venous_outflow == pytest.approx(balance, rel=1e-9, abs=0.0)
    assert r.capillary_source.sum() == pytest.approx(r.capillary_uptake, rel=1e-9, abs=0.0)
    assert r.tip_uptake.sum() == pytest.approx(r.capillary_uptake, rel=1e-9, abs=0.0)
    assert (r.capillary_source[r.territory < 0] == 0.0).all()
    assert np.array_equal(np.isfinite(r.capillary_po2), r.territory >= 0) and not any(
        "no capillary blood" in w for w in r.warnings
    )


@pytest.mark.parametrize("seed", [0, 1])
def test_oxygen_is_conserved_on_a_random_branching_network(seed: int) -> None:
    """Guards the bookkeeping of the sweep (effective sinks, per-tip uptake, blood tension field): inflow minus venous
    outflow equals the vessel and capillary uptakes, consumption equals the uptakes, the per-cell source and the tip
    uptakes add up to the capillary uptake, every territory cell has a blood tension.

    Args:
        seed: Random seed of the network.
    """
    net, fr = branching_tree(seed)
    r = solve(
        net, fr, spacing=25.0, box=BOX["box"], device="cpu", params=NERVE, tissue_distance=60.0, **TIGHT,
        capillary=CapillaryParams(perfusion=40.0, advected=True),
    )  # fmt: skip
    conserve(r, 4)
    assert (r.tip_po2_venous > 0.0).all() and np.nanmin(r.po2) >= 0.0


def test_tip_sums_and_hematocrit_mixing_on_the_diamond_network() -> None:
    """Different hematocrits at the tips (a tip fed by two segments): the oxygen arriving at the tips is the outflow of
    the network, the conservation checks hold, and the tip hematocrits are those of the network (the venous tension
    at the mixed hematocrit of the drained blood is tested in `test_venous_tensions_match_an_independent_reference`)."""
    net, fr = diamond()
    r = solve(
        net, fr, spacing=25.0, box=BOX["box"], device="cpu", params=NERVE, **TIGHT,
        capillary=CapillaryParams(perfusion=40.0, advected=True),
    )  # fmt: skip
    conserve(r, 2)
    q = np.abs(net.q)
    hd = np.array([(q[[3, 4]] * net.hd[[3, 4]]).sum() / q[[3, 4]].sum(), net.hd[5]])
    qs = r.tip_flow * FLOW_TO_UM3_PER_S
    assert (qs * Blood(NERVE).content(r.tip_po2_in, hd)).sum() * 1e-12 == pytest.approx(r.outflow, rel=1e-9, abs=0.0)
    assert (r.tip_po2_in < 74.0).all() and (r.tip_po2_venous < r.tip_po2_in + 1e-9).all()


@pytest.mark.parametrize("z", [0.3, 5.0, 40.0])
def test_without_transport_the_per_cell_model_is_recovered(z: float) -> None:
    """Guards the exchange of one cell (flow, conductance share, slope sign): a flow object built by hand with no
    edges and source = sink = Q_i / held_i in every cell gives the uptakes of direct `relax_pieces` balances to
    rounding, those of `capillary.exchange` within its spline accuracy (1e-4 of q_c times the content range), and
    the slope A_c = -dU_c/dP_c of a central difference of the direct balance (5 percent of the largest; a secant slope
    over [P_out, P_mix] instead of the slope at P_out is off by a factor of 2 to 20 for z = 5 and 40), in (0, g_c].

    Args:
        z: g_c / (q_c dC/dP) at the entering tension.
    """
    n = 400
    terr, bp, f_out, _, q_c, g_c = pair_setup(z, n_cells=n)
    flow = adv.Flow(
        source=np.full(n, q_c), through=np.full(n, q_c), sink=np.full(n, q_c), hct=np.full(n, 0.4),
        potential=np.zeros(n), up=np.zeros(0, int), down=np.zeros(0, int), edge_flow=np.zeros(0),
        edge_slot=np.zeros(0, int), edge_cuts=np.array([0, 0]), order=np.arange(n), cell_cuts=np.array([0, n]),
        fed=np.ones(n, bool), deviation=0.0, residual=0.0,
    )  # fmt: skip
    p_cell = np.random.default_rng(0).uniform(0.0, 80.0, n)
    p_in, venous, uptake, u_cell, slope, p_blood = adv.advect(flow, terr, bp, f_out, p_cell)
    scale = q_c * float(bp.blood.content(80.0, 0.4) - bp.blood.content(0.0, 0.4))
    direct = direct_uptake(bp, q_c, g_c, p_cell)
    assert np.abs(u_cell - direct).max() < 1e-11 * scale
    assert np.abs(u_cell - cap.exchange(terr, bp, f_out, p_cell)[3]).max() < 1e-4 * scale
    assert uptake[0] == pytest.approx(u_cell.sum(), rel=1e-12) and p_in[0] == pytest.approx(40.0, abs=1e-9)
    assert bp.blood.content(venous[0], 0.4) == pytest.approx(
        bp.blood.content(p_in[0], 0.4) - uptake[0] / terr.flow[0], rel=1e-9
    )
    step = 0.3
    derivative = -(direct_uptake(bp, q_c, g_c, p_cell + step) - direct_uptake(bp, q_c, g_c, p_cell - step)) / (2 * step)
    assert (slope > 0.0).all() and (slope <= g_c * (1.0 + 1e-12)).all()
    assert np.abs(slope - derivative).max() < 0.05 * derivative.max()
    assert np.isfinite(p_blood).all()


def test_flow_potential_matches_the_analytic_radial_case_and_conserves_flux_on_shells() -> None:
    """Guards the Darcy problem (sign, unit weights, sources and sinks, pinning). One territory that is a ball of
    cells in a larger grid, one source cell at the centre, uniform sink s = Q / N: away from the source and the
    surface (4 < r < R - 3), phi(r) follows Q / (4 pi K r) + s r^2 / (6 K) + const. The unit face weights mean that the face flux
    phi_a - phi_b equals K h (gradient) h^2 / h, so K = 1 / h, and in cell units (h = 1) K = 1. The net flux out of every
    set of cells within a radius equals the source minus the sinks inside it (an identity of the discrete system)."""
    n, radius = 41, 12.0
    centre = np.array([20, 20, 20])
    index = np.indices((n, n, n)).reshape(3, -1).T
    dist = np.linalg.norm(index - centre, axis=1)
    cells = np.flatnonzero(dist <= radius)
    cells = cells[np.argsort(dist[cells], kind="stable")]  # nearest first: the source cell is the centre
    assert dist[cells[0]] == 0.0
    bp, _ = star(np.zeros((1, 3)), [1.0])
    terr = territory(bp, [cells], (n, n, n))
    flow = adv.fixed_flow(terr, (n, n, n), np, source_cells=1)
    q, r, count = float(bp.q_in[1]), dist[cells], len(cells)
    sink = q / count
    analytic = q / (4.0 * np.pi * np.maximum(r, 1.0)) + sink * r**2 / 6.0
    mid = (r > 4.0) & (r < radius - 3.0)
    offset = (flow.potential - analytic)[mid]
    spread = offset.max() - offset.min()
    assert spread < 0.05 * (flow.potential[mid].max() - flow.potential[mid].min()), spread
    assert flow.deviation < 1e-8 and flow.residual < 1e-11
    for shell in np.arange(0.5, radius + 2.0, 1.0):
        inside = np.zeros(len(cells), bool)
        inside[r <= shell] = True
        leaving = flow.edge_flow[inside[flow.up] & ~inside[flow.down]].sum()
        entering = flow.edge_flow[~inside[flow.up] & inside[flow.down]].sum()
        assert leaving - entering == pytest.approx(q - sink * inside.sum(), abs=1e-9 * q)


def sweep_reference(
    terr: cap.Territories, bp: BloodPass, flow: adv.Flow, shape: tuple, source_cells: int, p_in: np.ndarray,
    p_cell: np.ndarray,
) -> tuple:
    """Independent per-cell implementation of the upwind sweep: cells in order of decreasing potential, neighbours and
    flows found from the potential by face adjacency, one `relax_pieces` call per cell.

    Args:
        terr: The territories (one tip entry per group).
        bp: Blood pass.
        flow: The flow (only its potential is used).
        shape: Grid shape.
        source_cells: Source cells per tip.
        p_in: Tension arriving at every tip (mmHg).
        p_cell: Tissue tension of every pair (mmHg).

    Returns:
        (blood tension leaving every pair, throughput, hematocrit, effective sink = throughput - outflow).
    """
    blood, npair = bp.blood, len(terr.cell)
    coords = np.array(np.unravel_index(terr.cell, shape)).T
    where = {tuple(c): i for i, c in enumerate(coords)}
    seen, source = np.zeros(len(terr.node), int), np.zeros(npair)
    for i in range(npair):  # the first source_cells pairs of every tip
        t = terr.tip[i]
        if seen[t] < source_cells:
            seen[t] += 1
            source[i] = terr.flow[t] / min(source_cells, terr.held[t])
    out, through, hct = np.full(npair, np.nan), np.zeros(npair), np.zeros(npair)
    content, outflow = np.zeros(npair), np.zeros(npair)
    for i in np.argsort(-flow.potential, kind="stable"):
        ups = []
        for axis in range(3):
            for step in (-1, 1):
                nb = coords[i].copy()
                nb[axis] += step
                j = where.get(tuple(nb))
                if j is not None and flow.potential[j] > flow.potential[i]:
                    ups.append((j, flow.potential[j] - flow.potential[i]))
                elif j is not None:
                    outflow[i] += flow.potential[i] - flow.potential[j]
        t = terr.tip[i]
        through[i] = source[i] + sum(q for _, q in ups)
        hct[i] = (source[i] * terr.hd[t] + sum(q * hct[j] for j, q in ups)) / through[i]
        f_in = source[i] * blood.content(p_in[t], terr.hd[t]) + sum(q * content[j] for j, q in ups)
        p_mix = blood.po2(np.array([f_in / through[i]]), np.array([hct[i]]))
        g = terr.conductance[t] / terr.held[t]
        out[i] = bp.relax_pieces(
            np.array([through[i]]), np.array([hct[i]]), p_mix, np.array([g]), np.array([p_cell[i]]), cap.EXCHANGE_PIECES
        )[0]
        content[i] = blood.content(out[i], hct[i])
    return out, through, hct, through - outflow


def two_tip_case() -> tuple:
    """Two tips with different hematocrits (0.3 and 0.5) whose territories (z < 3 and z >= 3 of a 5 x 5 x 6 grid) touch
    along a face, blood arriving at 60 and 45 mmHg, three source cells per tip.

    Returns:
        (Territories, BloodPass, f_out, Flow, shape).
    """
    shape = (5, 5, 6)
    z = np.indices(shape)[2].ravel()
    groups = [np.flatnonzero(z < 3), np.flatnonzero(z >= 3)]
    bp = BloodPass(
        Blood(NERVE), np.zeros(2, int), np.array([1, 2]), np.array([2.0e5, 1.0e5]), np.array([0.3, 0.5]),
        np.ones(2, int), 75.0,
    )  # fmt: skip
    terr = territory(bp, groups, shape, 3.0e-4)
    f_out = tip_flux(terr, bp, np.array([60.0, 45.0]))
    return terr, bp, f_out, adv.fixed_flow(terr, shape, np, source_cells=3), shape


def test_sweep_matches_an_independent_reference() -> None:
    """Guards the upwind direction, the level order and the hematocrit mixing. Two touching territories with different
    hematocrits (blood of the two tips mixes across their border): the blood tension leaving every cell, its throughput
    and its hematocrit equal those of an independent cell-by-cell implementation (cells by decreasing potential, flows
    from potential differences, mixed hematocrit); the hematocrit field is genuinely mixed (it takes values between
    those of the tips, in both territories) and the oxygen of the tip blood is tissue uptake plus what drains."""
    terr, bp, f_out, flow, shape = two_tip_case()
    rng = np.random.default_rng(3)
    p_cell = rng.uniform(5.0, 55.0, len(terr.cell))
    out = adv.advect(flow, terr, bp, f_out, p_cell)
    ref_p, ref_through, ref_hct, _ = sweep_reference(terr, bp, flow, shape, 3, out[0], p_cell)
    assert np.allclose(out[5], ref_p, rtol=0.0, atol=1e-8) and np.allclose(flow.through, ref_through, rtol=1e-9)
    assert np.allclose(flow.hct, ref_hct, rtol=1e-9)
    mixed = (flow.hct > 0.3 + 1e-3) & (flow.hct < 0.5 - 1e-3)
    assert all(mixed[terr.tip == i].sum() > 10 for i in range(2))
    drained = f_out.sum() - (flow.sink * bp.blood.content(out[5], flow.hct)).sum()
    assert out[3].sum() == pytest.approx(drained, rel=0.0, abs=1e-13 * f_out.sum())  # a small difference of big fluxes
    assert out[2].sum() == pytest.approx(out[3].sum(), rel=1e-12)


def test_venous_tensions_match_an_independent_reference() -> None:
    """Guards the venous tension of every tip: the tension of the content mix, at the mixed hematocrit, of the blood
    that drains in the tip's own cells (effective sinks from the potential), and the entering tension for a tip that
    drains nothing (a third tip without cells). The two territories of `two_tip_case` exchange blood across their
    border, so the hematocrit of the drained blood is not the tip's own and the two tips drain different blood."""
    shape = (5, 5, 6)
    z = np.indices(shape)[2].ravel()
    bp = BloodPass(
        Blood(NERVE), np.zeros(3, int), np.array([1, 2, 3]), np.array([2.0e5, 1.0e5, 0.5e5]),
        np.array([0.3, 0.5, 0.4]), np.ones(3, int), 75.0,
    )  # fmt: skip
    terr = territory(bp, [np.flatnonzero(z < 3), np.flatnonzero(z >= 3), np.zeros(0, int)], shape, 3.0e-4)
    f_out = tip_flux(terr, bp, np.array([60.0, 45.0, 50.0]))
    flow = adv.fixed_flow(terr, shape, np, source_cells=3)
    p_cell = np.random.default_rng(4).uniform(5.0, 55.0, len(terr.cell))
    p_in, venous, *_ = adv.advect(flow, terr, bp, f_out, p_cell)
    ref_p, _, ref_hct, ref_sink = sweep_reference(terr, bp, flow, shape, 3, p_in, p_cell)
    for i in range(2):
        own = terr.tip == i
        drained = ref_sink[own].sum()
        content = (ref_sink * bp.blood.content(ref_p, ref_hct))[own].sum() / drained
        mixed = (ref_sink * ref_hct)[own].sum() / drained
        assert abs(mixed - terr.hd[i]) > 1e-3  # the drained blood is a mix of both tips
        assert venous[i] == pytest.approx(float(bp.blood.po2(np.array([content]), np.array([mixed]))[0]), abs=1e-8)
    assert abs(venous[0] - venous[1]) > 1.0 and venous[2] == p_in[2] and p_in[2] == pytest.approx(50.0, abs=1e-9)


def test_the_source_is_spread_over_the_eight_nearest_cells() -> None:
    """Guards SOURCE_CELLS and the source rule of `fixed_flow` with its default: a tip whose territory holds 20 cells
    injects its flow in 8 equal shares into its 8 nearest cells (the first 8 of its pairs), a tip with 5 cells into
    all of them."""
    bp, _ = star(np.zeros((2, 3)), [1.0, 0.5])
    terr = territory(bp, [np.arange(20)[::-1], np.arange(21, 26)], (1, 1, 26))
    flow = adv.fixed_flow(terr, (1, 1, 26), np)
    q = bp.q_in[[1, 2]]
    assert np.array_equal(flow.source[:20], np.r_[np.full(8, q[0] / 8), np.zeros(12)])
    assert np.array_equal(flow.source[20:], np.full(5, q[1] / 5)) and flow.unfed == 0


def test_effective_sinks_conserve_oxygen_after_an_inexact_flow_solve(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guards the use of the effective sinks (throughput minus outflow, not the balanced sinks) in the sweep and the
    venous sums: with the Darcy solve stopped at a relative residual of 1e-5 (the effective sinks then differ from the
    balanced ones by about 4e-4, no error), the sinks are the flow balance of the edges to rounding and the oxygen
    of the tip blood is the tissue uptake plus the drained blood at the venous tension, to rounding.

    Args:
        monkeypatch: pytest fixture.
    """
    monkeypatch.setattr(adv, "FLOW_RTOL", 1.0e-5)
    shape = (10, 10, 10)
    bp, _ = star(np.zeros((1, 3)), [1.0])
    terr = territory(bp, [np.arange(1000)], shape, 2.0e-3)
    flow = adv.fixed_flow(terr, shape, np)
    assert flow.residual > 1e-7 and flow.deviation > 1e-5 and flow.unfed == 0
    balance = (
        flow.source + np.bincount(flow.down, weights=flow.edge_flow, minlength=1000)
        - np.bincount(flow.up, weights=flow.edge_flow, minlength=1000)
    )  # fmt: skip
    assert np.allclose(flow.sink, balance, rtol=1e-12, atol=0.0)
    f_out = tip_flux(terr, bp, np.array([60.0]))
    p_cell = np.random.default_rng(5).uniform(5.0, 55.0, 1000)
    _, venous, uptake, *_ = adv.advect(flow, terr, bp, f_out, p_cell)
    drained = balance.sum() * bp.blood.content(venous[0], (balance * flow.hct).sum() / balance.sum())
    assert f_out.sum() - uptake[0] == pytest.approx(drained, rel=1e-12)


def test_a_local_maximum_of_the_potential_without_a_source_keeps_oxygen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guards the edges of cells without blood. A 12-cell channel whose last cell's potential is raised 1e-6 above
    that of its neighbour (an inexact solve: a local maximum without a source, its effective sink slightly negative
    but within MAX_NEGATIVE_SINK): that cell has no blood and sends none, its neighbour drains what it receives, every
    other cell is fed and swept, and the oxygen of the tip blood is the tissue uptake plus the drained blood.

    Args:
        monkeypatch: pytest fixture.
    """

    class Raised(adv.Multigrid):
        """Multigrid whose solution has the potential of the last cell raised above its neighbour."""

        def solve(self, *args: object) -> tuple:
            """`Multigrid.solve` with the last cell's potential set 1e-6 above the one before it.

            Args:
                *args: Arguments of `Multigrid.solve`.

            Returns:
                (solution, iterations, residual).
            """
            phi, its, res = super().solve(*args)
            phi = phi.copy()
            phi[0, 0, -1] = phi[0, 0, -2] + 1.0e-6
            return phi, its, res

    monkeypatch.setattr(adv, "Multigrid", Raised)
    terr, bp, f_out, flow, q, _ = channel(12)
    assert flow.fed.tolist() == [True] * 11 + [False] and len(flow.order) == 11 and flow.cell_cuts[-1] == 11
    assert flow.sink[11] == 0.0 and flow.sink[10] == pytest.approx(2.0 * q / 12.0, rel=1e-9)
    assert flow.deviation == pytest.approx(1.0, rel=1e-6)
    out = adv.advect(flow, terr, bp, f_out, np.full(12, 20.0))
    assert np.isfinite(out[5][:11]).all() and np.isnan(out[5][11])
    gone = (flow.sink * bp.blood.content(out[5], flow.hct))[flow.fed].sum()
    assert out[2][0] == pytest.approx(f_out.sum() - gone, rel=1e-12)


def test_a_flow_solve_far_from_its_solution_raises_and_a_loose_one_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guards the two checks of the Darcy solve. A potential with one cell of a 12-cell channel sunk far below its
    neighbours (both send it more than they receive: effective sinks far below zero) raises ValueError; in the solver,
    a flow solve whose residual is above the solver's threshold (FLOW_RTOL as imported by solver.py, set to 0 here)
    is named in a warning, and one below it is not.

    Args:
        monkeypatch: pytest fixture.
    """

    class Sunk(adv.Multigrid):
        """Multigrid whose solution has the potential of cell 5 sunk far below its neighbours."""

        def solve(self, *args: object) -> tuple:
            """`Multigrid.solve` with the potential of cell 5 lowered by 1e6.

            Args:
                *args: Arguments of `Multigrid.solve`.

            Returns:
                (solution, iterations, residual).
            """
            phi, its, res = super().solve(*args)
            phi = phi.copy()
            phi[0, 0, 5] -= 1.0e6
            return phi, its, res

    with monkeypatch.context() as patch:
        patch.setattr(adv, "Multigrid", Sunk)
        with pytest.raises(ValueError, match="negative effective sink"):
            channel(12)
    import oxygen_field.solver as solver_module

    net, fr = make_vessels([[0.0, 0.0, 0.0], [0.0, 0.0, 100.0]], [[0, 1]], 8.0, 1.0)
    kw = {
        "spacing": 50.0, "box": ((-150.0, -150.0, -50.0), (150.0, 150.0, 150.0)), "device": "cpu", "params": NERVE,
        "capillary": CapillaryParams(perfusion=8.0, advected=True), **TIGHT,
    }  # fmt: skip
    assert not any("capillary flow (Darcy) solve stopped" in w for w in solve(net, fr, **kw).warnings)
    monkeypatch.setattr(solver_module, "FLOW_RTOL", 0.0)  # every residual now misses the solver's threshold
    r = solve(net, fr, **kw)
    assert 0.0 < r.capillary_flow["residual"] <= 1e-12
    assert any("capillary flow (Darcy) solve stopped" in w for w in r.warnings)


def test_the_change_of_the_cell_blood_tension_blocks_convergence(monkeypatch: pytest.MonkeyPatch) -> None:
    """The outer iteration's stopping test includes the blood tension leaving the cells of the advected field: with
    `advect` wrapped to report a cell blood tension that alternates by 1 mmHg between calls the run does not
    converge, without the wrapper it does.

    Args:
        monkeypatch: pytest fixture.
    """
    import oxygen_field.solver as solver_module

    net, fr = make_vessels([[0.0, 0.0, 0.0], [0.0, 0.0, 100.0]], [[0, 1]], 8.0, 1.0)
    kw = {
        "spacing": 50.0, "box": ((-150.0, -150.0, -50.0), (150.0, 150.0, 150.0)), "device": "cpu", "params": NERVE,
        "capillary": CapillaryParams(perfusion=8.0, advected=True), **TIGHT,
    }  # fmt: skip
    assert solve(net, fr, **kw).converged
    original, calls = solver_module.advect, []

    def shifted(*args: object) -> tuple:
        """`advect` with a cell blood tension that alternates by 1 mmHg between calls.

        Args:
            *args: Arguments of `advect`.

        Returns:
            The six results of `advect`, the last (cell blood tension) shifted.
        """
        out = list(original(*args))
        calls.append(1)
        out[5] = out[5] + (1.0 if len(calls) % 2 else -1.0)
        return tuple(out)

    monkeypatch.setattr(solver_module, "advect", shifted)
    assert not solve(net, fr, max_outer=40, **kw).converged


@pytest.mark.parametrize("tissue", [5.0, 70.0])
def test_blood_never_moves_away_from_the_tissue_value_along_the_flow(tissue: float) -> None:
    """Maximum principle of the upwind sweep, guarding the direction of the exchange (slope sign aside) and the mixing:
    with uniform tissue below all incoming blood (5 mmHg) the tension leaving a cell never exceeds the highest tension
    among its upwind cells and its tip's entering tension (a cell can be below a neighbour that is not upwind of it),
    and never goes below the tissue; with tissue above the blood (70 mmHg) the reverse. In 1-D (one upwind cell) this
    is monotone along every edge.

    Args:
        tissue: Uniform tissue tension (mmHg).
    """
    terr, bp, f_out, flow, _ = two_tip_case()
    out = adv.advect(flow, terr, bp, f_out, np.full(len(terr.cell), tissue))
    p_blood, sign = out[5], 1.0 if tissue < 40.0 else -1.0
    best = np.where(flow.source > 0.0, sign * out[0][terr.tip], -np.inf)  # the tension that a source cell receives
    for u, d in zip(flow.up, flow.down, strict=True):
        best[d] = max(best[d], sign * p_blood[u])
    assert (sign * p_blood <= best + 1e-9).all() and (sign * p_blood >= sign * tissue - 1e-9).all()
    terr1, bp1, f_out1, flow1, *_ = channel(32)
    p1 = adv.advect(flow1, terr1, bp1, f_out1, np.full(32, tissue))[5]
    assert (np.diff(p1) * sign <= 1e-12).all()


def test_a_fragment_without_a_source_gets_no_blood_and_sinks_are_rescaled() -> None:
    """Guards the component logic. A territory in two pieces (cell 4 of a 1 x 1 x 9 grid belongs to nobody) with
    a single source cell: the piece with the source (4 cells, nominal sink Q / 8 each) has its sinks doubled so that it
    balances exactly (effective sink Q / 4 per cell, flows 3/4, 1/2, 1/4 of Q), the other piece has no blood (not fed,
    zero throughput and sink, NaN blood tension, zero uptake and slope) and every fed component balances."""
    bp, _ = star(np.zeros((1, 3)), [1.0])
    terr = territory(bp, [np.array([0, 1, 2, 3, 5, 6, 7, 8])], (1, 1, 9))
    flow = adv.fixed_flow(terr, (1, 1, 9), np, source_cells=1)
    q = float(bp.q_in[1])
    assert flow.unfed == 4 and flow.fed.tolist() == [True] * 4 + [False] * 4
    assert np.allclose(flow.sink[:4], q / 4.0, rtol=1e-9) and (flow.sink[4:] == 0.0).all()
    assert np.allclose(flow.edge_flow, q * np.array([0.75, 0.5, 0.25]), rtol=1e-9) and flow.deviation < 1e-9
    out = adv.advect(flow, terr, bp, tip_flux(terr, bp, np.array([60.0])), np.full(8, 20.0))
    assert np.isnan(out[5][4:]).all() and np.isfinite(out[5][:4]).all()
    assert (out[3][4:] == 0.0).all() and (out[4][4:] == 0.0).all()
    gone = (flow.sink * bp.blood.content(out[5], flow.hct))[flow.fed].sum()
    assert out[3].sum() == pytest.approx(q * bp.blood.content(60.0, 0.4) - gone, rel=0.0, abs=1e-13 * q)


def test_solver_warns_about_cells_without_blood_and_still_conserves_oxygen() -> None:
    """Guards the solver wiring of unfed territory cells: a plane of blocked cells cuts the far layer of a territory
    off from the tip's source cells; the run reports it (warning, NaN blood tension and zero capillary source in
    those cells, they still consume), converges and conserves oxygen."""
    net, fr = make_vessels([[0.0, 0.0, 0.0], [0.0, 0.0, 100.0]], [[0, 1]], 8.0, 1.0)
    block = np.zeros((6, 6, 4), bool)
    block[:, :, 1] = True
    r = solve(
        net, fr, spacing=50.0, box=((-150.0, -150.0, -50.0), (150.0, 150.0, 150.0)), device="cpu", params=NERVE,
        territory_block=block, capillary=CapillaryParams(perfusion=8.0, advected=True), **TIGHT,
    )  # fmt: skip
    cut = (r.territory >= 0) & np.isnan(r.capillary_po2)
    assert cut.sum() == 28 and (r.territory >= 0).sum() == 100 and (r.capillary_source[cut] == 0.0).all()
    assert any("28 of 100 territory cells get no capillary blood" in w for w in r.warnings)
    assert r.converged and r.consumption == pytest.approx(r.uptake + r.capillary_uptake, rel=1e-6, abs=0.0)
    assert r.po2[cut].min() >= 0.0 and r.tip_uptake[0] == pytest.approx(r.capillary_uptake, rel=1e-12)
    assert r.tissue[cut].all()  # the cut-off cells still consume


def test_balls_cannot_be_advected_and_the_default_is_the_per_cell_model() -> None:
    """`advected` with overlapping territories raises; `advected=False` is the default and gives exactly the result of
    `CapillaryParams()` (no advected field, the old code path)."""
    with pytest.raises(ValueError, match="advected"):
        CapillaryParams(shape="balls", advected=True)
    net, fr = branching_tree(0)
    kw = {**BOX, "tissue_distance": 60.0}
    a = solve(net, fr, capillary=CapillaryParams(perfusion=40.0), **kw)
    b = solve(net, fr, capillary=CapillaryParams(perfusion=40.0, advected=False), **kw)
    assert CapillaryParams().advected is False and a.capillary_po2 is None and b.capillary_po2 is None
    assert np.array_equal(a.po2, b.po2, equal_nan=True) and np.array_equal(a.capillary_source, b.capillary_source)
    assert a.capillary_uptake == b.capillary_uptake and a.history == b.history


def test_gpu_matches_cpu() -> None:
    """The advected field on the GPU (CuPy flow solve) gives the CPU result on a small case (skipped without a working
    CuPy)."""
    cupy = pytest.importorskip("cupy")
    try:
        cupy.asarray([1.0]).sum().item()
    except Exception as exc:  # noqa: BLE001 - any CuPy/CUDA setup problem means no GPU here
        pytest.skip(f"CuPy is not usable: {exc}")
    net, fr = branching_tree(1)
    kw = {"spacing": 25.0, "box": BOX["box"], "params": NERVE, "tissue_distance": 60.0}
    prm = CapillaryParams(perfusion=40.0, advected=True)
    cpu, gpu = solve(net, fr, device="cpu", capillary=prm, **kw), solve(net, fr, device="gpu", capillary=prm, **kw)
    assert cpu.converged and gpu.converged
    assert np.allclose(cpu.po2, gpu.po2, rtol=1e-4, atol=1e-4, equal_nan=True)
    assert np.allclose(cpu.capillary_po2, gpu.capillary_po2, rtol=1e-4, atol=1e-3, equal_nan=True)
    assert gpu.capillary_uptake == pytest.approx(cpu.capillary_uptake, rel=1e-4)


def test_advected_run_with_territories_of_a_reference_keeps_the_cells_and_conserves_oxygen() -> None:
    """The advected solver on the territories of a reference run: the same flows reproduce the field, doubled flows keep
    the cells, the volumes and the conductances, every territory cell has blood and oxygen is conserved."""
    params = CapillaryParams(perfusion=40.0, advected=True)
    kw = {**BOX, **TIGHT, "tissue_distance": 60.0, "capillary": params}
    ref = solve(*branching_tree(0), **kw)
    reference = reference_of(ref)
    same = solve(*branching_tree(0), reference_territories=reference, **kw)
    assert np.allclose(same.po2, ref.po2, rtol=1e-9, atol=1e-9, equal_nan=True)
    assert np.allclose(same.capillary_po2, ref.capillary_po2, rtol=1e-9, atol=1e-9, equal_nan=True)
    more = solve(*branching_tree(0, 2.0), reference_territories=reference, **kw)
    conserve(more, 4)
    assert np.array_equal(more.territory, ref.territory) and np.array_equal(more.tip_volume, ref.tip_volume)
    assert np.array_equal(more.tip_conductance, ref.tip_conductance) and more.capillary_flow["unfed"] == 0
