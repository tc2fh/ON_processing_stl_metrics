"""Tests of the lumped capillary territories of the grid oxygen solver (`oxygen_field.capillary`, spec
docs/capillary_territories_spec.md).

  - parameters: unknown strings and non-positive numbers raise;
  - k_L: against a finely resolved Krogh cylinder (scipy.integrate.solve_bvp, independent of the closed form) and its
    limits;
  - territories: against brute-force implementations of the spec's order rule ("grown", including exact ties) and of
    the ball rule, that the bounded search radius does not change the result (forced to very small and very large
    starting radii), no overlap of grown regions, lumen cells excluded, overlap of balls, anatomy sizing, clipping
    by the grid edge;
  - territories from a reference run (`given_territories`, `solve(reference_territories=...)`): the same run
    reproduces the field with the building step skipped, scaled flows keep cells and volumes and move the tensions,
    lumen cells drop out, a closed tip keeps consuming, mismatching tips and grids raise;
  - the compartment in the solver: one compartment in a closed box with uniform tissue against the 1-D capillary
    equation integrated with scipy (ladder item 2, equilibrated and short of equilibrium), oxygen conservation on a
    random branching network for both shapes, a network with different hematocrits and a tip fed by two segments with
    sums computed independently in the test, venous tension bounds, tips without cells (outside the grid) in both
    shapes, the multi-piece capillary integration and the uptake slope against scipy, relax < 1, `capillary=None`
    unchanged, GPU against CPU.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from greens import Resistance, SoluteParams
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq

from oxygen_field import CapillaryParams, solve
from oxygen_field import capillary as cap
from oxygen_field.blood import BloodPass
from oxygen_field.physics import FLOW_TO_UM3_PER_S, Blood, wall_resistance
from tests.test_oxygen_field import make_vessels

D_ALPHA = SoluteParams().diff * 1.0e8
H = 50.0
NERVE = SoluteParams(p50=26.7, fn=2.7, diff=6e-10, tissparam=(1.5e-4, 10.5, 0.0))


def star(tip_pos: np.ndarray, flow_nl: np.ndarray) -> tuple[BloodPass, np.ndarray]:
    """Blood pass of one inflow node feeding every tip through its own segment (nodes: 0 inflow, 1.. the tips).

    Args:
        tip_pos: Tip coordinates (um), shape (ntip, 3).
        flow_nl: Flow into every tip (nl/min), shape (ntip,).

    Returns:
        (BloodPass, node coordinates of shape (ntip + 1, 3)).
    """
    n = len(flow_nl)
    pos = np.vstack([np.zeros(3), tip_pos])
    bp = BloodPass(
        Blood(SoluteParams()), np.zeros(n, int), np.arange(1, n + 1), np.asarray(flow_nl, float) * FLOW_TO_UM3_PER_S,
        np.full(n, 0.4), np.ones(n, int), 75.0,
    )  # fmt: skip
    return bp, pos


def build(
    params: CapillaryParams, tip_pos: np.ndarray, cells_wanted: np.ndarray, lumen: np.ndarray, shape: tuple
) -> cap.Territories:
    """Territories of tips with flows that give the wanted cell counts under perfusion sizing at 14 ml/100 ml/min.

    Args:
        params: Capillary parameters.
        tip_pos: Tip coordinates (um), shape (ntip, 3).
        cells_wanted: Cells every territory should hold, shape (ntip,).
        lumen: Lumen mask of the grid.
        shape: Grid shape (origin 0, cell size H).

    Returns:
        The Territories.
    """
    bp, pos = star(tip_pos, cells_wanted * H**3 * 0.14 * 1.0e-6)  # um3 -> nl at 0.14 per min
    return cap.territories(params, bp, pos, Resistance(), D_ALPHA, lumen.ravel(), np.zeros(3), shape, H)


def centers(shape: tuple) -> np.ndarray:
    """Cell centers of the grid with origin 0.

    Args:
        shape: Grid shape.

    Returns:
        Centers (um) in flat cell order, shape (ncell, 3).
    """
    return (np.indices(shape).reshape(3, -1).T + 0.5) * H


def brute_distances(pos: np.ndarray, shape: tuple) -> np.ndarray:
    """Squared distance of every tip to every cell center with the summation order of the implementation.

    Args:
        pos: Tip coordinates (um), shape (ntip, 3).
        shape: Grid shape.

    Returns:
        Squared distances (um2), shape (ntip, ncell).
    """
    c = centers(shape)
    return np.stack([(c[:, 0] - p[0]) ** 2 + (c[:, 1] - p[1]) ** 2 + (c[:, 2] - p[2]) ** 2 for p in pos])


def brute_grown(pos: np.ndarray, wanted: np.ndarray, lumen: np.ndarray, shape: tuple) -> list[list[int]]:
    """The spec's definition taken literally: all pairs of the whole grid in the order (distance, tip, cell).

    Args:
        pos: Tip coordinates (um), shape (ntip, 3).
        wanted: Cells every tip should hold, shape (ntip,).
        lumen: Lumen mask of the grid.
        shape: Grid shape.

    Returns:
        The sorted flat cell indices of every tip.
    """
    d2 = brute_distances(pos, shape)
    ntip = len(d2)
    free = np.flatnonzero(~lumen.ravel())
    t, c = np.meshgrid(np.arange(ntip), free, indexing="ij")
    t, c, d = t.ravel(), c.ravel(), d2[t.ravel(), c.ravel()]
    room, used, out = wanted.tolist(), set(), [[] for _ in range(ntip)]
    for i in np.lexsort((c, t, d)):
        if room[t[i]] and c[i] not in used:
            used.add(c[i])
            room[t[i]] -= 1
            out[t[i]].append(int(c[i]))
    return [sorted(o) for o in out]


def per_tip(terr: cap.Territories) -> list[list[int]]:
    """Sorted cells of every tip.

    Args:
        terr: The territories.

    Returns:
        One sorted list of flat cell indices per tip.
    """
    return [sorted(terr.cell[terr.tip == i].tolist()) for i in range(len(terr.node))]


SHAPE = (12, 10, 9)


def random_tips(seed: int, n: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tip positions inside the grid, wanted cell counts and a lumen mask with a wall of lumen cells.

    Args:
        seed: Random seed.
        n: Number of tips.

    Returns:
        (positions (um) of shape (n, 3), wanted cells of shape (n,), lumen mask of shape SHAPE).
    """
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.3, 0.7, (n, 3)) * np.array(SHAPE) * H
    lumen = np.zeros(SHAPE, bool)
    lumen[5, :, 2:7] = True
    return pos, rng.integers(30, 80, n), lumen


def test_parameters_reject_unknown_strings_and_bad_numbers() -> None:
    """Unknown sizing or shape and non-positive numbers raise."""
    with pytest.raises(ValueError, match="sizing"):
        CapillaryParams(sizing="volume")
    with pytest.raises(ValueError, match="shape"):
        CapillaryParams(shape="ball")
    with pytest.raises(ValueError, match="length_density"):
        CapillaryParams(length_density=0.0)
    with pytest.raises(ValueError, match="no tissue"):
        CapillaryParams(length_density=1.0e5).conductance(Resistance(), D_ALPHA)


@pytest.mark.parametrize("density", [160.0, 300.0, 500.0, 1.0e4])
def test_conductance_matches_a_resolved_krogh_cylinder(density: float) -> None:
    """k_L = 1 / (K + sleeve resistance): the sleeve resistance of the closed form against a boundary value problem
    for D alpha (P'' + P'/r) = M with P(a) = 0 and P'(b) = 0, averaged over the sleeve area on 20,000 points.

    Args:
        density: Capillary length density (mm/mm3).
    """
    prm = CapillaryParams(length_density=density)
    a, b = prm.diameter / 2.0, 1.0 / np.sqrt(np.pi * density * 1.0e-6)
    m = 1.0e-3

    def rhs(r: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Right-hand side of the radial system for y = (P, r P').

        Args:
            r: Radii (um), shape (n,).
            y: (P, r P'), shape (2, n).

        Returns:
            Derivatives, shape (2, n).
        """
        return np.vstack([y[1] / r, r * m / D_ALPHA])

    r = np.linspace(a, b, 400)
    sol = solve_bvp(rhs, lambda ya, yb: np.array([ya[0], yb[1]]), r, np.zeros((2, len(r))), tol=1e-7)
    assert sol.success
    rr = np.linspace(a, b, 20001)
    mean = np.trapezoid(sol.sol(rr)[0] * 2.0 * rr, rr) / (b**2 - a**2)
    sleeve = -mean / (np.pi * (b**2 - a**2) * m)
    wall = float(wall_resistance(Resistance(), np.array([6.0]))[0])
    assert wall == pytest.approx(1.74)
    assert prm.conductance(Resistance(), D_ALPHA) == pytest.approx(1.0 / (wall + sleeve), rel=2e-7)


def test_territories_grown_match_the_literal_order_rule_with_and_without_a_bounded_radius(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The spec's order rule implemented literally on the whole grid (brute force) gives the same cells for every tip
    as `territories`, whatever the starting search radius: a tiny one (many growth rounds) and a huge one (no bound)
    give the identical territories, so the bound only saves work. Tips on cell centers make exact distance ties.

    Args:
        monkeypatch: pytest fixture.
    """
    for seed in range(4):
        pos, wanted, lumen = random_tips(seed)
        if seed == 3:
            pos = np.floor(pos / H) * H + H / 2  # exact ties between equidistant cells and tips
        expected = brute_grown(pos, wanted, lumen, SHAPE)
        for start in (cap.GROW_START, 0.02, 1.0e3):
            monkeypatch.setattr(cap, "GROW_START", start)
            terr = build(CapillaryParams(), pos, wanted, lumen, SHAPE)
            assert per_tip(terr) == expected
        assert (terr.held == wanted).all()


def test_grown_territories_do_not_overlap_have_their_cell_count_and_exclude_lumen() -> None:
    """Every cell belongs to at most one tip, each territory holds its cell count, no lumen cell
    is taken and the display array names the owner."""
    pos, wanted, lumen = random_tips(1)
    terr = build(CapillaryParams(), pos, wanted, lumen, SHAPE)
    assert len(np.unique(terr.cell)) == len(terr.cell) and (terr.held == wanted).all()
    assert not lumen.ravel()[terr.cell].any()
    assert (np.bincount(terr.tip) == terr.held).all()
    assert (terr.owner.ravel()[terr.cell] == terr.tip).all() and (terr.owner >= 0).sum() == len(terr.cell)


def test_balls_hold_the_nearest_cells_may_overlap_and_exclude_lumen() -> None:
    """A ball is the n nearest non-lumen cells of its tip (checked against distances: no outside cell is nearer than
    an inside one); neighbouring balls overlap; lumen cells are excluded; the display owner is the lowest index."""
    pos, wanted, lumen = random_tips(2)
    pos[1] = pos[0] + [30.0, 20.0, -10.0]  # two tips close together
    terr = build(CapillaryParams(shape="balls"), pos, wanted, lumen, SHAPE)
    d2 = brute_distances(pos, SHAPE)
    for i, cells in enumerate(per_tip(terr)):
        assert len(cells) == wanted[i] and not lumen.ravel()[cells].any()
        outside = np.setdiff1d(np.flatnonzero(~lumen.ravel()), cells)
        assert d2[i, cells].max() <= d2[i, outside].min()
    assert len(np.unique(terr.cell)) < len(terr.cell)
    assert (np.bincount(terr.tip) == terr.held).all()
    shared = np.intersect1d(*per_tip(terr)[:2])
    assert len(shared) > 0 and (terr.owner.ravel()[shared] == 0).all()


def test_sizing_by_anatomy_and_by_perfusion() -> None:
    """Perfusion sizing: V = Q / perfusion; anatomy sizing: V = (Q / Q_C) L_C / rho_L; the number of capillaries is
    Q / Q_C; G = k_L rho_L V."""
    bp, pos = star(np.array([[300.0, 200.0, 100.0]]), [20.0])
    args = (bp, pos, Resistance(), D_ALPHA, np.zeros(10**6, bool), np.zeros(3), (100, 100, 100), H)
    by_flow = cap.territories(CapillaryParams(perfusion=14.0), *args)
    by_anatomy = cap.territories(CapillaryParams(sizing="anatomy", length=0.5, length_density=250.0), *args)
    assert by_flow.volume[0] == pytest.approx(20.0 * 1.0e6 / 0.14)
    assert by_flow.count[0] == pytest.approx(20.0 / 0.211)
    assert by_anatomy.volume[0] == pytest.approx(20.0 / 0.211 * 500.0 / (250.0e-6))
    k_l = CapillaryParams().conductance(Resistance(), D_ALPHA)
    assert by_flow.conductance[0] == pytest.approx(k_l * 300.0e-6 * by_flow.volume[0])
    # the cell count is the rounded volume in cells (20.55 cells: 21, not 20)
    bp, pos = star(np.array([[300.0, 200.0, 100.0]]), [20.55 * H**3 * 0.14e-6])
    assert cap.territories(CapillaryParams(), bp, pos, *args[2:]).wanted[0] == 21


def test_territory_clipped_by_the_grid_is_reported() -> None:
    """A ball at the grid corner holds fewer cells than it needs; a grown territory too when the grid has no more
    free cell; the solver warns and counts the lost volume."""
    net, fr = make_vessels([[-120.0, -120.0, -120.0], [-120.0, -120.0, -70.0]], [[0, 1]], 8.0, 0.5)
    kw = {"spacing": H, "box": ((-125.0,) * 3, (125.0,) * 3), "device": "cpu", "params": NERVE}
    ball = solve(net, fr, capillary=CapillaryParams(shape="balls", perfusion=3.0), **kw)
    assert ball.tip_cells[0] < ball.tip_volume[0] / H**3 and any("clipped" in w for w in ball.warnings)
    grown = solve(net, fr, capillary=CapillaryParams(perfusion=0.3), **kw)
    assert grown.tip_cells[0] == 125 and any("clipped" in w for w in grown.warnings)


def box_problem(flow: float = 2.0) -> tuple[tuple, dict]:
    """One thin vessel without wall exchange (table value 1e9 at 2 um) feeding one tip in a closed 6 x 6 x 4 box of
    50 um cells; the 6 um capillary resistance of the table stays 1.74.

    Args:
        flow: Blood flow (nl/min).

    Returns:
        ((Network, FlowResult), keyword arguments of `solve`).
    """
    net, fr = make_vessels([[0.0, 0.0, 0.0], [0.0, 0.0, 100.0]], [[0, 1]], 2.0, flow)
    kw = {
        "params": NERVE, "resistance": Resistance(diameter=(2.0, 6.0), resistance=(1.0e9, 1.74)), "spacing": H,
        "box": ((-150.0, -150.0, -50.0), (150.0, 150.0, 150.0)), "device": "cpu", "inlet_po2": 75.0, "tol": 1e-7,
        "balance_tol": 1e-7, "linear_rtol": 1e-10,
    }  # fmt: skip
    return (net, fr), kw


@pytest.mark.parametrize(("flow", "perfusion", "regime"), [(2.0, 0.15, "equilibrated"), (200.0, 500.0, "short")])
def test_one_compartment_in_a_closed_box_matches_the_one_dimensional_capillary_equation(
    flow: float, perfusion: float, regime: str
) -> None:
    """Ladder item 2. The territory is the whole box (its volume is far larger than the box, so it is clipped), the
    tissue is uniform, so its tension P_t is one number: the capillary equation Q dC/ds = -G (P_b - P_t) integrated with
    scipy gives the uptake U(P_t), and uptake = consumption M0 P_t / (P_t + Km) V fixes P_t (brentq). The solver
    must give that tension in every cell, that uptake and that venous tension, and conserve oxygen. Two regimes:
    blood that equilibrates with the tissue (G / (Q dC/dP) of order 1000) and blood that does not (order 1; the
    clipped territory keeps its full G, a tissue tension just below the blood). With uniform tissue every cell has
    the same balance, so the per-cell model gives the per-territory answer of commit bfef84a (checked by running both):
    equilibrated P_t 33.54732 mmHg, capillary uptake 2.056338e-9 cm3/s, 14 outer iterations; short of equilibrium
    P_t 72.83007, uptake 2.359745e-9, venous 73.4316 (entering 75), 6 iterations; identical to 7 digits.

    Args:
        flow: Blood flow into the tip (nl/min).
        perfusion: Perfusion that sizes the (clipped) territory, ml/100 ml/min.
        regime: Name of the regime (for the report only).
    """
    (net, fr), kw = box_problem(flow)
    prm = CapillaryParams(perfusion=perfusion)
    r = solve(net, fr, capillary=prm, **kw)
    assert r.converged and r.mass_balance_error < 1e-6 and len(r.tip_node) == 1 and r.tip_cells[0] == 144
    k_l = prm.conductance(kw["resistance"], kw["params"].diff * 1.0e8)
    g = k_l * prm.length_density * 1.0e-6 * r.tip_volume[0]
    q, hd, blood = flow * FLOW_TO_UM3_PER_S, 0.4, Blood(kw["params"])
    volume = 144 * H**3 - np.pi * 1.0**2 * 100.0  # the 2 um vessel displaces a little tissue
    m0, km = kw["params"].tissparam[:2]

    def uptake(p_t: float) -> tuple[float, float]:
        """Uptake (U) and venous tension (mmHg) of the capillary equation for the tissue tension p_t.

        Args:
            p_t: Uniform tissue tension (mmHg).

        Returns:
            (uptake, venous tension).
        """
        sol = solve_ivp(
            lambda _, p: -g * (p - p_t) / (q * blood.slope(p, hd)), [0.0, 1.0], [75.0], rtol=1e-11, atol=1e-11
        )
        return q * float(blood.content(75.0, hd) - blood.content(sol.y[0, -1], hd)), float(sol.y[0, -1])

    p_t = brentq(lambda p: uptake(p)[0] - m0 * p / (p + km) * volume, 1.0, 75.0, xtol=1e-12)
    u, p_out = uptake(p_t)
    inside = ~r.lumen
    assert np.abs(r.po2[inside] - p_t).max() < 2e-3 * p_t
    assert r.capillary_uptake * 1e12 == pytest.approx(u, rel=2e-3)
    assert r.tip_po2_venous[0] == pytest.approx(p_out, abs=2e-3 * 75.0) and 0.1 < p_t < 74.0
    assert regime != "short" or 1.0e-3 * q * blood.slope(75.0, hd) < g < 3.0 * q * blood.slope(75.0, hd)
    assert p_t - 1e-3 <= r.tip_po2_venous[0] <= r.tip_po2_in[0]  # the blood is above the tissue here
    assert r.consumption == pytest.approx(r.uptake + r.capillary_uptake, rel=1e-6, abs=0.0)
    assert abs(r.uptake) < 1e-6 * r.capillary_uptake
    assert r.venous_outflow == pytest.approx(r.outflow - r.capillary_uptake)


def branching_tree(seed: int, flow_scale: float = 1.0) -> tuple:
    """Binary tree with four tips: random node positions in a 400 um box, thin and resolved segments, flows that
    split at the nodes, one hematocrit.

    Args:
        seed: Random seed of the node positions.
        flow_scale: Factor on every flow.

    Returns:
        (Network, FlowResult).
    """
    rng = np.random.default_rng(seed)
    pts = rng.uniform(40.0, 360.0, (8, 3))
    segs = [[0, 1], [1, 2], [1, 3], [2, 4], [2, 5], [3, 6], [3, 7]]
    flow = np.array([2.4, 1.4, 1.0, 0.7, 0.7, 0.5, 0.5]) * flow_scale
    return make_vessels(pts, segs, [12.0, 28.0, 8.0, 6.0, 8.0, 6.0, 10.0], flow)


@pytest.mark.parametrize("shape", ["grown", "balls"])
@pytest.mark.parametrize("seed", [0, 1])
def test_oxygen_is_conserved_on_a_random_branching_network(shape: str, seed: int) -> None:
    """Vessel uptake + capillary uptake = consumption to 1e-6 relative, inflow - venous outflow equals the uptakes,
    the tip uptakes and the per-cell sources add up, the venous tension lies between the lowest cell tension (or the
    entering tension if lower) and the highest (grown territories; the tissue may be above or below the blood), and
    is below the entering tension when no cell of the territory is above it; tissue tension is nowhere negative.

    Args:
        shape: Territory shape.
        seed: Random seed of the network.
    """
    net, fr = branching_tree(seed)
    r = solve(
        net, fr, NERVE, spacing=25.0, box=((0.0,) * 3, (400.0,) * 3), device="cpu", inlet_po2=75.0, tol=1e-7,
        balance_tol=1e-7, linear_rtol=1e-10, tissue_distance=60.0,
        capillary=CapillaryParams(shape=shape, perfusion=40.0, length_density=300.0),
    )  # fmt: skip
    assert r.converged and len(r.tip_node) == 4 and r.capillary_uptake > 0.0
    assert r.consumption == pytest.approx(r.uptake + r.capillary_uptake, rel=1e-6, abs=0.0)
    balance = r.uptake + r.capillary_uptake - r.junction_source
    assert r.inflow - r.venous_outflow == pytest.approx(balance, rel=1e-6, abs=0.0)
    assert r.tip_uptake.sum() == pytest.approx(r.capillary_uptake, rel=1e-12, abs=0.0)
    assert (r.tip_po2_venous > 0.0).all() and np.nanmin(r.po2) >= 0.0 and (r.territory >= 0).sum() > 0
    assert not any("fewer than" in w for w in r.warnings)  # every territory holds at least 8 cells
    assert r.capillary_source.sum() == pytest.approx(r.capillary_uptake, rel=1e-12, abs=0.0)
    assert (r.capillary_source[r.territory < 0] == 0.0).all()
    if shape == "grown":
        low = np.array([r.po2[r.territory == i].min() for i in range(4)])
        high = np.array([r.po2[r.territory == i].max() for i in range(4)])
        lo, hi = np.minimum(r.tip_po2_in, low), np.maximum(r.tip_po2_in, high)
        assert ((r.tip_po2_venous >= lo - 1e-9) & (r.tip_po2_venous <= hi + 1e-9)).all()
        below = high < r.tip_po2_in
        assert (r.tip_po2_venous[below] <= r.tip_po2_in[below] + 1e-9).all()


def test_no_capillary_is_the_default_and_adds_nothing() -> None:
    """`capillary=None` gives the result of omitting it, the new fields are empty and the balance is the old one."""
    net, fr = branching_tree(0)
    kw = {"spacing": 25.0, "box": ((0.0,) * 3, (400.0,) * 3), "device": "cpu", "params": NERVE}
    a, b = solve(net, fr, **kw), solve(net, fr, capillary=None, **kw)
    assert np.array_equal(a.po2, b.po2, equal_nan=True) and a.uptake == b.uptake
    assert a.capillary_uptake == 0.0 and a.venous_outflow == a.outflow and len(a.tip_node) == 0 and a.territory is None
    assert a.mass_balance_error == pytest.approx(abs(a.uptake - a.consumption) / a.consumption)


def diamond() -> tuple:
    """Network with different hematocrits where tip node 4 is fed by two segments (flows 1.2 and 1.0 nl/min, hematocrit
    0.3 and 0.5) and tip node 5 by one; the thin segments take up oxygen on the way, so no tip sees the inlet tension.

    Returns:
        (Network, FlowResult).
    """
    pts = np.array(
        [[60, 60, 60], [150, 150, 150], [250, 120, 180], [140, 260, 200], [300, 300, 300], [100, 200, 330]], float
    )
    segs = [[0, 1], [1, 2], [1, 3], [2, 4], [3, 4], [1, 5]]
    return make_vessels(
        pts,
        segs,
        [14.0, 10.0, 8.0, 10.0, 8.0, 8.0],
        [3.0, 1.2, 1.0, 1.2, 1.0, 0.8],
        [1.18 / 3.0, 0.3, 0.5, 0.3, 0.5, 0.4],
    )


def test_tip_sums_are_conserved_with_different_hematocrits_and_a_tip_fed_by_two_segments() -> None:
    """Sums computed in the test from the network's own flows and hematocrits: sum Q_i C(P_in,i, H_i) is the oxygen
    leaving the network, sum Q_i C(P_venous,i, H_i) is `venous_outflow`; tip flows are those of the network (nl/min),
    the tip fed by two segments has their flow-weighted hematocrit, and blood has lost oxygen before it reaches the
    tips (no tip sees the inlet tension)."""
    net, fr = diamond()
    r = solve(
        net, fr, NERVE, spacing=25.0, box=((0.0,) * 3, (400.0,) * 3), device="cpu", inlet_po2=75.0, tol=1e-7,
        balance_tol=1e-7, linear_rtol=1e-10, capillary=CapillaryParams(perfusion=40.0),
    )  # fmt: skip
    assert r.converged and r.tip_node.tolist() == [4, 5]
    assert r.capillary_source.sum() == pytest.approx(r.capillary_uptake, rel=1e-12, abs=0.0)
    q = np.abs(net.q)
    hd = np.array([(q[[3, 4]] * net.hd[[3, 4]]).sum() / q[[3, 4]].sum(), net.hd[5]])
    flow_nl = np.array([q[3] + q[4], q[5]])
    assert np.allclose(r.tip_flow, flow_nl) and np.allclose(hd, [0.86 / 2.2, 0.4])
    blood, qs = Blood(NERVE), flow_nl * FLOW_TO_UM3_PER_S
    assert (qs * blood.content(r.tip_po2_in, hd)).sum() * 1e-12 == pytest.approx(r.outflow, rel=1e-9, abs=0.0)
    venous = (qs * blood.content(r.tip_po2_venous, hd)).sum() * 1e-12
    assert venous == pytest.approx(r.venous_outflow, rel=1e-9, abs=0.0)
    assert (r.tip_po2_in < 74.0).all() and (r.tip_po2_venous < r.tip_po2_in).all()
    # direct balances from each tip's own hematocrit, flow share and conductance share on the cells of its territory
    k_l = CapillaryParams().conductance(Resistance(), NERVE.diff * 1.0e8)
    bp = BloodPass(blood, np.array([0]), np.array([1]), np.array([1.0]), np.array([0.4]), np.array([1]), 75.0)
    for i in range(2):
        cells = r.territory == i
        n = int(cells.sum())
        assert n == r.tip_cells[i]
        p_out = bp.relax_pieces(
            np.full(n, qs[i] / n), np.full(n, hd[i]), np.full(n, r.tip_po2_in[i]),
            np.full(n, k_l * 300.0e-6 * r.tip_volume[i] / n), r.po2[cells], cap.EXCHANGE_PIECES,
        )  # fmt: skip
        direct = qs[i] / n * (blood.content(r.tip_po2_in[i], hd[i]) - blood.content(p_out, hd[i]))
        scale = qs[i] / n * float(blood.content(80.0, hd[i]) - blood.content(0.0, hd[i]))
        assert np.abs(r.capillary_source[cells] * 1e12 - direct).max() < 1e-4 * scale
        assert r.tip_uptake[i] * 1e12 == pytest.approx(direct.sum(), rel=1e-3)
    balance = r.uptake + r.capillary_uptake - r.junction_source
    assert r.inflow - r.venous_outflow == pytest.approx(balance, rel=1e-6, abs=0.0)


@pytest.mark.parametrize("shape", ["grown", "balls"])
@pytest.mark.parametrize("far", [(0.0, 0.0, 300.0), (0.0, 0.0, -300.0), (300.0, 0.0, 50.0), (-300.0, 0.0, 50.0)])
def test_a_tip_outside_the_grid_has_no_territory_does_not_block_convergence_and_is_named(
    shape: str, far: tuple
) -> None:
    """One vessel whose tip lies outside the explicit box (above or below the z faces, beyond or before the x
    faces): in both shapes the tip gets no cell, its blood leaves unchanged (venous = entering tension, no capillary
    uptake), the run converges, the warning names the tip outside the grid; with a second tip inside the box the
    outside one still takes nothing and the other holds its cells.

    Args:
        shape: Territory shape.
        far: Coordinates of the tip outside the box (um).
    """
    net, fr = make_vessels([[0.0, 0.0, 0.0], list(far)], [[0, 1]], 8.0, 0.5)
    kw = {"spacing": H, "box": ((-125.0,) * 2 + (-50.0,), (125.0,) * 2 + (150.0,)), "device": "cpu", "params": NERVE}
    r = solve(net, fr, capillary=CapillaryParams(shape=shape, perfusion=14.0), **kw)
    assert r.converged and r.tip_cells.tolist() == [0] and (r.territory == -1).all()
    assert r.tip_po2_venous[0] == r.tip_po2_in[0] and r.capillary_uptake == 0.0
    assert any("outside the grid" in w for w in r.warnings)
    net, fr = make_vessels(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 100.0], list(far), [60.0, 0.0, 120.0]],
        [[0, 1], [1, 2], [1, 3]],
        8.0,
        [1.0, 0.5, 0.5],
    )
    r = solve(net, fr, capillary=CapillaryParams(shape=shape, perfusion=14.0), **kw)
    assert r.converged and r.tip_node.tolist() == [2, 3] and r.tip_cells[0] == 0 and r.tip_cells[1] > 8
    assert r.tip_po2_venous[0] == r.tip_po2_in[0] and r.tip_uptake[0] == 0.0 and r.tip_uptake[1] > 0.0


def piece_case(z: float, p_in: float, p_cell: float) -> tuple[BloodPass, np.ndarray, float, float]:
    """One tip (flow 1e5 um3/s, hematocrit 0.45) with the conductance z times Q dC/dP at the entering tension.

    Args:
        z: G / (Q dC/dP) at the entering tension.
        p_in: Entering tension (mmHg).
        p_cell: Tissue tension (mmHg).

    Returns:
        (BloodPass, conductance array, reference uptake (U) from scipy's ODE solution, flow Q (um3/s)).
    """
    blood = Blood(NERVE)
    bp = BloodPass(blood, np.array([0]), np.array([1]), np.array([1.0e5]), np.array([0.45]), np.array([1]), 75.0)
    g = z * 1.0e5 * float(blood.slope(p_in, 0.45))
    sol = solve_ivp(
        lambda _, p: -g * (p - p_cell) / (1.0e5 * blood.slope(p, 0.45)),
        [0.0, 1.0],
        [p_in],
        rtol=1e-11,
        atol=1e-12,
        method="LSODA",
    )
    return bp, np.array([g]), 1.0e5 * float(blood.content(p_in, 0.45) - blood.content(sol.y[0, -1], 0.45)), 1.0e5


def test_capillary_integration_matches_the_ode_over_the_real_range() -> None:
    """The multi-piece balance (`BloodPass.relax_pieces` with EXCHANGE_PIECES pieces) gives the uptake of scipy's
    solution of Q dC/ds = -G (P - Pbar) within 0.5 percent for P_in 20 to 75, Pbar 0 to 60 and G / (Q dC/dP) 0.5 to 30
    (measured worst case 0.20 percent; one piece is off by up to 19 percent), and one piece is `_relax` itself."""
    blood, worst = Blood(NERVE), 0.0
    hd = np.array([0.45])
    for p_in in (20.0, 35.0, 50.0, 75.0):
        for p_cell in (0.0, 10.0, 30.0, 60.0):
            for z in (0.5, 2.0, 8.0, 15.0, 30.0):
                if p_cell >= p_in:
                    continue
                bp, g, ref, q = piece_case(z, p_in, p_cell)
                args = (np.array([q]), hd, np.array([p_in]), g, np.array([p_cell]))
                u_out = blood.content(bp.relax_pieces(*args, cap.EXCHANGE_PIECES)[0], 0.45)
                u = q * float(blood.content(p_in, 0.45) - u_out)
                worst = max(worst, abs(u / ref - 1.0))
                assert bp.relax_pieces(*args, 1)[0] == bp._relax(*args)[0][0]
    assert worst < 5.0e-3


def pair_setup(z: float, n_cells: int = 6) -> tuple:
    """One tip (20 nl/min, hematocrit 0.4, 6 cells) whose blood reaches it at 40 mmHg, and the per-cell shares.

    Args:
        z: g_c / (q_c dC/dP) at the entering tension (the same for every cell of the tip).
        n_cells: Cells of the territory.

    Returns:
        (Territories, BloodPass, f_out, reference function of the cell tension giving the ODE uptake (U), q_c, g_c).
    """
    bp, pos = star(np.array([[300.0, 200.0, 100.0]]), [20.0])
    lumen = np.zeros(10**6, bool)
    terr = cap.territories(CapillaryParams(), bp, pos, Resistance(), D_ALPHA, lumen, np.zeros(3), (100, 100, 100), H)
    terr.tip, terr.cell = terr.tip[:n_cells], terr.cell[:n_cells]
    terr.held[:] = n_cells
    blood, p_tip = bp.blood, 40.0
    q_c = terr.flow[0] / n_cells
    g_c = z * q_c * float(blood.slope(p_tip, 0.4))
    terr.conductance[:] = g_c * n_cells
    f_out = np.array([terr.flow[0] * float(blood.content(p_tip, 0.4))])

    def reference(p_c: float) -> float:
        """Uptake of one cell from scipy's ODE solution.

        Args:
            p_c: Tissue tension of the cell (mmHg).

        Returns:
            Uptake (U).
        """
        sol = solve_ivp(
            lambda _, p: -g_c * (p - p_c) / (q_c * blood.slope(p, 0.4)),
            [0.0, 1.0],
            [p_tip],
            rtol=1e-11,
            atol=1e-12,
            method="LSODA",
        )
        return q_c * float(blood.content(p_tip, 0.4) - blood.content(sol.y[0, -1], 0.4))

    return terr, bp, f_out, reference, q_c, g_c


@pytest.mark.parametrize("z", [0.3, 1.0, 5.0, 25.0])
def test_exchange_per_cell_matches_the_ode_including_a_cell_hotter_than_the_inlet(z: float) -> None:
    """`exchange` against scipy for every cell of a tip, tissue tensions from 2 to 70 mmHg (inlet 40, so the two
    hottest cells load their blood): cell uptake within 5e-4 of q_c times the content range, slope A_c = -dU_c/dP_c
    against a central difference of the ODE (3 percent, in [0, g_c]), tip uptake the sum of the cells, venous content
    the entering content minus the uptake per flow.

    Args:
        z: g_c / (q_c dC/dP) at the entering tension.
    """
    terr, bp, f_out, reference, q_c, g_c = pair_setup(z)
    blood = bp.blood
    p_cell = np.array([2.0, 12.0, 25.0, 39.0, 55.0, 70.0])
    p_in, p_out, uptake, u_cell, slope = cap.exchange(terr, bp, f_out, p_cell)
    assert p_in[0] == pytest.approx(40.0, abs=1e-9)
    scale = q_c * float(blood.content(40.0, 0.4) - blood.content(2.0, 0.4))
    for c, p_c in enumerate(p_cell):
        assert u_cell[c] == pytest.approx(reference(p_c), abs=5e-4 * scale)
        assert slope[c] == pytest.approx(-(reference(p_c + 0.3) - reference(p_c - 0.3)) / 0.6, rel=3e-2)
        assert 0.0 < slope[c] <= g_c
    assert (u_cell[:4] > 0).all() and (u_cell[4:] < 0).all()
    assert uptake[0] == pytest.approx(u_cell.sum())
    content = blood.content(p_in[0], 0.4) - uptake[0] / terr.flow[0]
    assert blood.content(p_out[0], 0.4) == pytest.approx(content, rel=1e-9, abs=0.0)


def test_a_hot_cell_does_not_change_the_other_cells_and_loads_a_bounded_amount() -> None:
    """No sideways transport: lifting the tissue tension of ONE cell far above the inlet leaves the other cells'
    uptakes unchanged (to the interpolation accuracy), and the hot cell's negative uptake is bounded by q_c times the
    content difference between its tension and the inlet tension (its blood cannot take up more)."""
    terr, bp, f_out, _, q_c, _ = pair_setup(2.0)
    blood = bp.blood
    p_cell = np.array([10.0, 15.0, 20.0, 25.0, 30.0, 35.0])
    base = cap.exchange(terr, bp, f_out, p_cell)[3]
    hot = p_cell.copy()
    hot[2] = 150.0
    u = cap.exchange(terr, bp, f_out, hot)[3]
    scale = q_c * float(blood.content(40.0, 0.4) - blood.content(10.0, 0.4))
    assert np.abs(np.delete(u, 2) - np.delete(base, 2)).max() < 1e-4 * scale
    bound = q_c * float(blood.content(40.0, 0.4) - blood.content(150.0, 0.4))
    assert bound <= u[2] < 0.0


def direct_uptake(bp: BloodPass, q_c: float, g_c: float, p_cell: np.ndarray) -> np.ndarray:
    """Direct 16-piece balances (inlet 40 mmHg, hematocrit 0.4) of cells with the shares q_c and g_c.

    Args:
        bp: The blood pass (for `relax_pieces` and the blood curve).
        q_c: Flow share of every cell (um3/s).
        g_c: Conductance share of every cell (U/mmHg).
        p_cell: Tissue tension of every cell (mmHg), shape (n,).

    Returns:
        The uptake of every cell (U), shape (n,).
    """
    n = len(p_cell)
    p_out = bp.relax_pieces(
        np.full(n, q_c), np.full(n, 0.4), np.full(n, 40.0), np.full(n, g_c), p_cell, cap.EXCHANGE_PIECES
    )
    return q_c * (bp.blood.content(40.0, 0.4) - bp.blood.content(p_out, 0.4))


@pytest.mark.parametrize("z", [0.3, 5.0, 40.0])
def test_the_table_interpolation_matches_direct_balances(z: float) -> None:
    """The cell uptake interpolated from the per-tip table against direct `relax_pieces` balances of 400 random cells
    (the table range is pinned to 0 to 80 mmHg by two of them), relative to q_c (C(80) - C(0)), for G / (q_c dC/dP)
    of 0.3 to 40: over the whole range 0 to 80 below 1e-4 (measured worst of the cubic spline 4.6e-5, linear
    interpolation 8.0e-5; the error sits in the nearly linear part below the content kink at 0.1 P50, and the
    reviewer's wider scan gave 6.9e-5); for tensions 12 to 70 mmHg below 1e-7 (spline 2e-10, linear interpolation
    8e-6, which this bound rejects).

    Args:
        z: G / (q_c dC/dP) at the entering tension.
    """
    terr, bp, f_out, _, q_c, g_c = pair_setup(z, n_cells=400)
    scale = q_c * float(bp.blood.content(80.0, 0.4) - bp.blood.content(0.0, 0.4))
    rng = np.random.default_rng(0)
    for lo, hi, bound in ((0.0, 80.0, 1e-4), (12.0, 70.0, 1e-7)):
        p_cell = rng.uniform(lo, hi, 400)
        p_cell[:2] = (lo, hi)
        u = cap.exchange(terr, bp, f_out, p_cell)[3]
        assert np.abs(u - direct_uptake(bp, q_c, g_c, p_cell)).max() < bound * scale


def test_the_change_of_the_venous_tension_blocks_convergence(monkeypatch: pytest.MonkeyPatch) -> None:
    """The outer iteration's stopping test includes the venous tension of the tips: with `exchange` wrapped to
    report a venous tension that alternates by 1 mmHg (a change that never dies out) the run does not converge,
    without the wrapper it does.

    Args:
        monkeypatch: pytest fixture.
    """
    import oxygen_field.solver as solver_module

    (net, fr), kw = box_problem(200.0)
    prm = CapillaryParams(perfusion=500.0)
    assert solve(net, fr, capillary=prm, **kw).converged
    original, calls = solver_module.exchange, []

    def shifted(*args: object) -> tuple:
        """`exchange` with a venous tension that alternates by 1 mmHg between calls.

        Args:
            *args: Arguments of `exchange`.

        Returns:
            The five results of `exchange`, the second (venous tension) shifted.
        """
        out = list(original(*args))
        calls.append(1)
        out[1] = out[1] + (1.0 if len(calls) % 2 else -1.0)
        return tuple(out)

    monkeypatch.setattr(solver_module, "exchange", shifted)
    assert not solve(net, fr, capillary=prm, max_outer=40, **kw).converged


def test_relaxation_gives_the_same_field_and_territory_cells_consume() -> None:
    """`relax` 0.6 reaches the same solution as `relax` 1 (the linearization point is relaxed, not the model); every
    territory cell consumes oxygen even outside the near-vessel band, and the band alone consumes less."""
    net, fr = branching_tree(0)
    kw = {
        "spacing": 25.0, "box": ((0.0,) * 3, (400.0,) * 3), "device": "cpu", "params": NERVE, "tol": 1e-7,
        "balance_tol": 1e-7, "linear_rtol": 1e-10, "tissue_distance": 40.0,
    }  # fmt: skip
    prm = CapillaryParams(perfusion=40.0)
    a, b = solve(net, fr, capillary=prm, **kw), solve(net, fr, capillary=prm, relax=0.6, max_outer=400, **kw)
    assert a.converged and b.converged
    assert np.allclose(a.po2, b.po2, rtol=1e-4, atol=1e-4, equal_nan=True)
    assert a.capillary_uptake == pytest.approx(b.capillary_uptake, rel=1e-4)
    top = np.abs(a.capillary_source).max()
    assert np.abs(a.capillary_source - b.capillary_source).max() < 1e-4 * top
    for res in (a, b):  # the field is built from the last uptake, not from the (relaxed, lagged) linearization point
        assert res.capillary_source.sum() == pytest.approx(res.capillary_uptake, rel=1e-12, abs=0.0)
    band = solve(net, fr, **kw).tissue
    assert a.tissue[a.territory >= 0].all() and (a.tissue & ~band).sum() > 0 and a.tissue.sum() > band.sum()


def test_gpu_matches_cpu() -> None:
    """The capillary coupling on the GPU (CuPy) gives the CPU result on a small case (skipped without a working
    CuPy)."""
    cupy = pytest.importorskip("cupy")
    try:
        cupy.asarray([1.0]).sum().item()
    except Exception as exc:  # noqa: BLE001 - any CuPy/CUDA setup problem means no GPU here
        pytest.skip(f"CuPy is not usable: {exc}")
    net, fr = branching_tree(1)
    kw = {"spacing": 25.0, "box": ((0.0,) * 3, (400.0,) * 3), "params": NERVE, "tissue_distance": 60.0}
    prm = CapillaryParams(perfusion=40.0)
    cpu, gpu = solve(net, fr, device="cpu", capillary=prm, **kw), solve(net, fr, device="gpu", capillary=prm, **kw)
    assert cpu.converged and gpu.converged
    assert np.allclose(cpu.po2, gpu.po2, rtol=1e-4, atol=1e-4, equal_nan=True)
    assert gpu.capillary_uptake == pytest.approx(cpu.capillary_uptake, rel=1e-4)
    assert np.array_equal(cpu.territory, gpu.territory)


def test_territories_of_fewer_than_eight_cells_are_warned_about() -> None:
    """A tip with so little flow that its territory holds 3 cells at 50 um raises the warning (the cells held are
    counted)."""
    net, fr = make_vessels([[0.0, 0.0, 0.0], [0.0, 0.0, 100.0]], [[0, 1]], 8.0, 0.05)
    r = solve(
        net,
        fr,
        NERVE,
        spacing=H,
        box=((-125.0,) * 2 + (-50.0,), (125.0,) * 2 + (150.0,)),
        device="cpu",
        capillary=CapillaryParams(),
    )
    assert r.tip_cells.tolist() == [3] and any("fewer than 8 cells" in w for w in r.warnings)


SOLVE = {
    "spacing": 25.0, "box": ((0.0,) * 3, (400.0,) * 3), "device": "cpu", "params": NERVE, "inlet_po2": 75.0,
    "tol": 1e-7, "balance_tol": 1e-7, "linear_rtol": 1e-10, "tissue_distance": 60.0,
}  # fmt: skip


def reference_of(r: object) -> cap.ReferenceTerritories:
    """The territories of a solved run as a reference.

    Args:
        r: The FieldResult of a run with capillaries.

    Returns:
        The ReferenceTerritories.
    """
    return cap.ReferenceTerritories(
        r.tip_node, r.territory, r.tip_conductance, r.tip_volume, r.tip_cells, r.origin, r.spacing, r.tip_position
    )


def test_territories_of_a_reference_reproduce_the_run_and_skip_the_building(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same network with the territories of its own run gives the same field, the same tip arrays and no warning,
    and `territories` is not called; the stored conductance is k_L rho_L V_i."""
    net, fr = branching_tree(0)
    params = CapillaryParams(perfusion=40.0)
    ref = solve(net, fr, capillary=params, **SOLVE)
    g = params.conductance(Resistance(), NERVE.diff * 1.0e8) * 300.0e-6 * ref.tip_volume
    assert np.allclose(ref.tip_conductance, g, rtol=1e-12, atol=0.0)
    monkeypatch.setattr("oxygen_field.solver.territories", lambda *a: pytest.fail("territories were built"))
    r = solve(net, fr, capillary=params, reference_territories=reference_of(ref), **SOLVE)
    assert r.converged and r.warnings == ref.warnings
    assert np.allclose(r.po2, ref.po2, rtol=1e-9, atol=1e-9, equal_nan=True)
    assert np.array_equal(r.territory, ref.territory) and np.array_equal(r.tip_cells, ref.tip_cells)
    assert np.allclose(r.tip_uptake, ref.tip_uptake, rtol=1e-9) and np.allclose(r.tip_volume, ref.tip_volume)


def test_scaled_flows_keep_the_territories_and_only_change_the_blood(monkeypatch: pytest.MonkeyPatch) -> None:
    """Doubling every flow with the territories of the reference: same cells and volumes, doubled tip flows and
    capillary counts, closed oxygen balance, higher mean tension in the territories; without the option the volumes
    double instead (the default is unchanged)."""
    params = CapillaryParams(perfusion=40.0)
    ref = solve(*branching_tree(0), capillary=params, **SOLVE)
    net, fr = branching_tree(0, 2.0)
    fixed = solve(net, fr, capillary=params, reference_territories=reference_of(ref), **SOLVE)
    free = solve(net, fr, capillary=params, **SOLVE)
    assert fixed.converged and np.array_equal(fixed.territory, ref.territory)
    assert np.array_equal(fixed.tip_volume, ref.tip_volume) and np.array_equal(fixed.tip_cells, ref.tip_cells)
    assert np.allclose(fixed.tip_flow, 2.0 * ref.tip_flow)
    assert np.allclose(fixed.tip_capillaries, 2.0 * ref.tip_capillaries)
    assert fixed.mass_balance_error < 1e-6 and fixed.consumption == pytest.approx(fixed.uptake + fixed.capillary_uptake)
    inside = ref.territory >= 0
    assert fixed.po2[inside].mean() > ref.po2[inside].mean()
    assert np.allclose(free.tip_volume, 2.0 * ref.tip_volume) and free.tip_cells.sum() > ref.tip_cells.sum()


def reference_from(
    terr: cap.Territories, node_pos: np.ndarray, order: list | None = None, stored: bool = True
) -> cap.ReferenceTerritories:
    """Reference territories of territories made by `build`, with the tips listed in another order.

    Args:
        terr: The territories.
        node_pos: Node coordinates (um), as `star` returns them.
        order: Old index of the tip at every reference index (default: unchanged).
        stored: False: the reference has no tip positions.

    Returns:
        The ReferenceTerritories (owner indices, conductances, volumes and counts follow the new order).
    """
    order = np.arange(len(terr.node)) if order is None else np.asarray(order)
    new = np.empty(len(order), int)
    new[order] = np.arange(len(order))
    owner = np.where(terr.owner >= 0, new[np.maximum(terr.owner, 0)], -1)
    return cap.ReferenceTerritories(
        terr.node[order], owner, terr.conductance[order], terr.volume[order], terr.held[order], np.zeros(3), H,
        node_pos[terr.node[order]] if stored else None,
    )  # fmt: skip


def test_cells_that_are_lumen_drop_out_and_a_closed_tip_keeps_its_cells_idle() -> None:
    """Reference territories on a grid where a wall of lumen cells now cuts through them: those cells leave their
    territory (weights renormalised through `held`, G_i unchanged, pairs of every tip in order of distance) and are
    counted in the warning. A reference tip that carries no blood here has no compartment, its free cells are returned
    as idle and named in a warning."""
    pos, wanted, lumen = random_tips(0)
    terr = build(CapillaryParams(), pos, wanted, np.zeros(SHAPE, bool), SHAPE)
    bp, node_pos = star(pos[:4], terr.flow[:4] / FLOW_TO_UM3_PER_S)
    ref = reference_from(terr, np.vstack([np.zeros(3), pos]))
    got, idle, messages = cap.given_territories(
        ref, CapillaryParams(), bp, node_pos, lumen.ravel(), np.zeros(3), SHAPE, H
    )
    kept = [[c for c in cells if not lumen.ravel()[c]] for cells in per_tip(terr)]
    assert per_tip(got) == [sorted(k) for k in kept[:4]] and got.node.tolist() == [1, 2, 3, 4]
    assert np.array_equal(got.held, [len(k) for k in kept[:4]]) and (got.held < terr.held[:4]).any()
    assert np.array_equal(got.conductance, terr.conductance[:4]) and np.array_equal(got.volume, terr.volume[:4])
    assert not lumen.ravel()[got.cell].any() and np.array_equal(np.sort(idle), sorted(kept[4]))
    d2 = brute_distances(node_pos[got.node], SHAPE)[got.tip, got.cell]
    assert all((np.diff(d2[got.tip == i]) >= 0).all() for i in range(4))
    dropped = int(((terr.owner >= 0) & lumen).sum())
    assert any(f"{dropped} of the {(terr.owner >= 0).sum()} cells" in m for m in messages)
    assert any("[5] carry no blood" in m for m in messages)
    assert any(f"{len(idle)} territory cells of the reference tips" in m for m in messages)


def test_reference_territories_that_do_not_fit_raise() -> None:
    """A tip that the reference does not have, a reference tip that blood flows through, and another grid are errors;
    the reference territories also need `capillary`."""
    pos, wanted, lumen = random_tips(1)
    terr = build(CapillaryParams(), pos, wanted, lumen, SHAPE)
    ref = reference_from(terr, np.vstack([np.zeros(3), pos]))
    args = (CapillaryParams(),)
    bp, node_pos = star(np.vstack([pos, pos[:1] + 10.0]), np.ones(6))
    with pytest.raises(ValueError, match=r"tips \[6\] of this run are no tips"):
        cap.given_territories(ref, *args, bp, node_pos, lumen.ravel(), np.zeros(3), SHAPE, H)
    bp, node_pos = star(pos, np.ones(5))
    for origin, spacing, shape in ((np.ones(3), H, SHAPE), (np.zeros(3), 2 * H, SHAPE), (np.zeros(3), H, (12, 10, 8))):
        with pytest.raises(ValueError, match="another grid"):
            cap.given_territories(
                dataclasses.replace(ref, origin=origin, spacing=spacing),
                *args, bp, node_pos, lumen.ravel(), np.zeros(3), shape, H,
            )  # fmt: skip
    chain = BloodPass(
        Blood(SoluteParams()), np.array([0, 1]), np.array([1, 2]), np.ones(2) * FLOW_TO_UM3_PER_S, np.full(2, 0.4),
        np.ones(2, int), 75.0,
    )  # fmt: skip
    with pytest.raises(ValueError, match=r"nodes \[1\] are tips of the reference but blood flows through"):
        cap.given_territories(ref, *args, chain, np.zeros((3, 3)), lumen.ravel(), np.zeros(3), SHAPE, H)
    net, fr = branching_tree(0)
    with pytest.raises(ValueError, match="reference_territories needs capillary"):
        solve(net, fr, reference_territories=ref, **SOLVE)


def test_tips_are_matched_by_node_whatever_their_order_and_checked_by_position() -> None:
    """A reference that lists its tips in another order gives every run tip its own cells, conductance and volume (by
    value); tip positions that disagree are an error, missing positions a warning; a reference tip that is an inlet
    here is reported as one; overlapping (balls) territories are refused."""
    pos, wanted, _ = random_tips(2)
    terr = build(CapillaryParams(), pos, wanted * 0 + 40 + np.arange(5) * 7, np.zeros(SHAPE, bool), SHAPE)
    bp, node_pos = star(pos, terr.flow / FLOW_TO_UM3_PER_S)
    nolumen, args = np.zeros(SHAPE, bool).ravel(), (CapillaryParams(), bp, node_pos)
    got, _, messages = cap.given_territories(
        reference_from(terr, node_pos, [3, 0, 4, 1, 2]), *args, nolumen, np.zeros(3), SHAPE, H
    )
    assert per_tip(got) == per_tip(terr) and messages == []
    assert np.array_equal(got.conductance, terr.conductance) and np.array_equal(got.volume, terr.volume)
    assert len(set(terr.volume)) == 5 and len(set(terr.conductance)) == 5
    swapped = reference_from(terr, node_pos)
    swapped.position = swapped.position[[1, 0, 2, 3, 4]]
    with pytest.raises(ValueError, match=r"tips \[1, 2\] of this run lie elsewhere"):
        cap.given_territories(swapped, *args, nolumen, np.zeros(3), SHAPE, H)
    _, _, messages = cap.given_territories(
        reference_from(terr, node_pos, stored=False), *args, nolumen, np.zeros(3), SHAPE, H
    )
    assert any("no stored tip positions" in m for m in messages)
    inlet = reference_from(terr, node_pos)
    inlet.node = np.array([1, 2, 3, 4, 0])  # node 0 is the inlet of the star
    bp4, pos4 = star(pos[:4], terr.flow[:4] / FLOW_TO_UM3_PER_S)
    _, idle, messages = cap.given_territories(inlet, CapillaryParams(), bp4, pos4, nolumen, np.zeros(3), SHAPE, H)
    assert len(idle) == terr.held[4] and any("[0] are inlets" in m for m in messages)
    balls = build(CapillaryParams(shape="balls"), pos, wanted, np.zeros(SHAPE, bool), SHAPE)
    assert (np.bincount(balls.owner[balls.owner >= 0], minlength=5) != balls.held).any()
    with pytest.raises(ValueError, match="overlap"):
        cap.given_territories(reference_from(balls, node_pos), *args, nolumen, np.zeros(3), SHAPE, H)


def test_a_closed_tip_in_the_solver_has_no_compartment_but_its_cells_consume() -> None:
    """One terminal vessel of the tree carries no flow: it has no tip here, the warning names its node, its cells of the
    reference still consume oxygen, and the balance closes with three compartments."""
    params = CapillaryParams(perfusion=40.0)
    ref = solve(*branching_tree(0), capillary=params, **SOLVE)
    pts = np.random.default_rng(0).uniform(40.0, 360.0, (8, 3))
    segs = [[0, 1], [1, 2], [1, 3], [2, 4], [2, 5], [3, 6], [3, 7]]
    flow = [1.7, 0.7, 1.0, 0.0, 0.7, 0.5, 0.5]  # the vessel to node 4 is closed; the flows still balance
    net, fr = make_vessels(pts, segs, [12.0, 28.0, 8.0, 6.0, 8.0, 6.0, 10.0], flow)
    closed = 4
    r = solve(net, fr, capillary=params, reference_territories=reference_of(ref), **SOLVE)
    assert r.converged and len(r.tip_node) == 3 and closed not in r.tip_node
    assert any(f"[{closed}] carry no blood" in w for w in r.warnings)
    index = int(np.flatnonzero(ref.tip_node == closed)[0])
    cells = (ref.territory == index) & ~r.lumen
    assert cells.any() and r.tissue[cells].all() and (r.capillary_source[cells] == 0.0).all()
    assert r.consumption == pytest.approx(r.uptake + r.capillary_uptake, rel=1e-6, abs=0.0)


@pytest.mark.parametrize(("shift", "refused"), [(0.5, True), (0.005, False)])
def test_tip_positions_are_compared_to_a_hundredth_of_a_cell(shift: float, refused: bool) -> None:
    """A tip that lies half a cell from the reference's tip of the same node is refused, one that lies 0.005 cell away
    (a rounding of the stored position) is accepted.

    Args:
        shift: Displacement of the reference position in cells.
        refused: Whether the territories are refused.
    """
    pos, wanted, _ = random_tips(3)
    terr = build(CapillaryParams(), pos, wanted, np.zeros(SHAPE, bool), SHAPE)
    bp, node_pos = star(pos, terr.flow / FLOW_TO_UM3_PER_S)
    ref = reference_from(terr, node_pos)
    ref.position = ref.position + np.array([0.0, shift * H, 0.0])
    call = (ref, CapillaryParams(), bp, node_pos, np.zeros(SHAPE, bool).ravel(), np.zeros(3), SHAPE, H)
    if refused:
        with pytest.raises(ValueError, match="lie elsewhere"):
            cap.given_territories(*call)
    else:
        assert cap.given_territories(*call)[0].held.sum() == terr.held.sum()
