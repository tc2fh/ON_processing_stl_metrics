"""Tests of the flow regulation wall model and the seven compartment model (`flow_regulation`) against numbers
printed in the papers: Carlson, Arciero, Secomb 2008 (AJP Heart 295:H1572; "Carlson 2008"), Arciero, Carlson,
Secomb 2008 (AJP Heart 295:H1562; "Arciero 2008") and Arciero, Secomb 2012 (Math Med Biol 29:163). Each test names
its source; where no published number exists the test checks an identity and says so. Tolerances follow from the
number of printed digits unless stated otherwise. Extraction of the papers: docs/autoregulation_literature_mechanism.md.
"""

from __future__ import annotations

import warnings
from dataclasses import fields, replace
from functools import cache

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.signal import find_peaks

from flow_regulation import (
    MMHG,
    Control,
    Wall,
    activation_target,
    control_state,
    equilibrium_diameter,
    rates,
    relax,
    solve,
    wall_tension,
)
from flow_regulation.compartments import M0_CONTROL, UM, WALL_2008, conducted_response
from flow_regulation.wall import SAMPLES_PER_WINDOW

MYO_SHEAR = frozenset({"myogenic", "shear"})
P_SINGLE = 90.0 * MMHG


@cache
def _state():
    """Control state of the seven compartments, built once."""
    return control_state()


def _long_run(rhs, y0: np.ndarray, t_end: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent reference: integrate dy/dt = rhs(t, y) from y0 to t_end (LSODA, rtol 1e-9) and return the times
    and states (shape (k, m)) of the second half on a fine grid, with normalized Hann weights over them."""
    sol = solve_ivp(rhs, (0.0, t_end), y0, "LSODA", rtol=1e-9, atol=1e-13, dense_output=True)
    t = np.linspace(t_end / 2.0, t_end, 50001)
    w = np.sin(np.pi * np.arange(len(t)) / (len(t) - 1)) ** 2
    return t, sol.sol(t), w / w.sum()


def test_wall_identities():
    """Carlson 2008 Table 1: the printed C_pass equals the Laplace tension at 100 mmHg and the printed D0 (a check of
    the printed table and of D0 as the passive diameter at 100 mmHg, 0.02 %). Arciero 2008: the tension balance at
    A = 0.5 and the midpoint pressures 82.5 and 55 mmHg gives the control diameters 65.2 and 14.8 um; the root is
    checked against an independent brentq root. Uniqueness: the small arteriole at 55 mmHg also has an unstable root
    at 1.09 um, which must not count; the large arteriole at 120 mmHg has two stable roots (87.9 and 155.6 um), which
    must raise."""
    np.testing.assert_allclose(100.0 * MMHG * WALL_2008.d0 / 2.0, WALL_2008.c_pass, rtol=3e-4)
    p = np.array([82.5, 55.0]) * MMHG
    d = equilibrium_diameter(p, np.full(2, 0.5), WALL_2008)
    np.testing.assert_allclose(d / UM, [65.2, 14.8], atol=0.05)
    for i, (lo, hi) in enumerate(((50.0, 80.0), (10.0, 20.0))):
        w = Wall(*(getattr(WALL_2008, f.name)[i : i + 1] for f in fields(Wall)))
        ref = brentq(
            lambda x, i=i, w=w: p[i] * x / 2.0 - wall_tension(np.array([x]), np.array([0.5]), w)[0], lo * UM, hi * UM
        )
        assert d[i] == pytest.approx(ref, rel=1e-12)
    with pytest.raises(ValueError, match="not unique"):
        equilibrium_diameter(np.array([120.0, 55.0]) * MMHG, np.full(2, 0.5), WALL_2008)


def test_rates_by_hand():
    """Identity: the right-hand sides of Arciero 2008 Eq. 12 with Carlson 2008 Eqs. 1-7 and Fry 2025's Reg, written
    out by hand for two different vessels (LA and SA walls, outside pressure per vessel, Reg = 0.7, tau_d = 2 s,
    tau_a = 30 s); and Reg = 0 gives A_total = 0.5 whatever the inputs."""
    s = _state()
    w, c = s.wall, s.control
    d, a = np.array([70.0, 16.0]) * UM, np.array([0.4, 0.6])
    p, p_out = np.array([85.0, 60.0]) * MMHG, np.array([10.0, 3.0]) * MMHG
    tau, s_meta = np.array([40.0, 70.0]), np.array([0.3, 0.45])
    d_rate, a_rate = rates(d, a, p, tau, s_meta, w, c, reg=0.7, p_out=p_out, tau_d=2.0, tau_a=30.0)
    for i in range(2):
        t = (p[i] - p_out[i]) * d[i] / 2.0
        x = d[i] / w.d0[i]
        t_total = w.c_pass[i] * np.exp(w.c_pass_prime[i] * (x - 1.0)) + a[i] * w.c_act[i] * np.exp(
            -(((x - w.c_act_prime[i]) / w.c_act_dprime[i]) ** 2)
        )
        s_tone = 0.7 * (w.c_myo[i] * t - w.c_shear[i] * tau[i] - w.c_meta[i] * s_meta[i] + w.c_tone[i])
        assert d_rate[i] == pytest.approx(c.d[i] / c.t[i] * (t - t_total) / 2.0, rel=1e-12)
        assert a_rate[i] == pytest.approx((1.0 / (1.0 + np.exp(-s_tone)) - a[i]) / 30.0, rel=1e-12)
    np.testing.assert_array_equal(activation_target(10.0 * c.t, 3.0 * c.tau, 2.0 * c.s_meta, w, c, reg=0.0), 0.5)


def test_control_state():
    """Arciero 2008 Table 2 (computed entries) and text: venule diameters 23.5 and 119.1 um, venous pressure drops
    4.60, 1.49, 1.00 mmHg (so 12.91 mmHg at the outlet, as in Roy 2012 and Fry 2013), segment numbers 143 and 5515,
    lengths 0.61, 0.59, 0.36, 0.05, positions 0.90 and 1.38 cm of the LA and SA midpoints and 2.57 cm of the end of
    LV (Table 1), perfusion 70.9, tissue width 18.8 um, viscosities. The segment number of SA is 144.7 against the
    printed 143 (the printed D and viscosity give 143.9 themselves), hence 1.5 % on the numbers."""
    s = _state()
    np.testing.assert_allclose(s.d[[4, 5]] / UM, [23.5, 119.1], rtol=5e-3)
    dp = s.resistance * s.q_tot / MMHG
    np.testing.assert_allclose(dp[4:], [4.60, 1.49, 1.00], atol=5e-3)
    assert s.p_out / MMHG == pytest.approx(12.91, abs=5e-3)
    np.testing.assert_allclose(s.n[[2, 3, 4]], [143.0, 5515.0, 143.0], rtol=1.5e-2)
    np.testing.assert_allclose(s.length, [0.61, 0.59, 0.36, 0.05, 0.36, 0.59, 0.61], atol=5e-3)
    x_la = s.length[0] + s.length[1] / 2.0
    x_sa = s.length[:2].sum() + s.length[2] / 2.0
    np.testing.assert_allclose([x_la, x_sa, s.length[:6].sum()], [0.90, 1.38, 2.57], atol=7e-3)
    assert s.perfusion == pytest.approx(70.9, abs=0.05)
    assert s.tissue_width / UM == pytest.approx(18.8, abs=0.05)
    np.testing.assert_allclose(s.mu * 100.0, [2.26, 2.11, 3.55, 9.05, 2.56, 2.34, 2.50], rtol=4e-3)


def test_control_metabolic_signal():
    """Carlson 2008 Table 1 C''_tone = 10.11 (LA) and 10.66 (SA), set so that S_tone = 0 in the control state, imply
    C_meta S_CR = 12.31 and 11.19. The ATP model of Arciero 2008 Eqs. 2-8 gives 12.17 and 10.90 (1.1 % and 2.6 %
    low; the extraction found the same with the printed, rounded geometry), so the constants computed here are 9.97
    and 10.37. The cause of the gap was not found. This is the only published check of the signal, so its constants
    (R0, R1, H_T, H_D, k_d, S(0), C(0), the consumption) are protected by a published number only to this level;
    `test_conducted_response_direct` checks the implementation of the equations, not these values."""
    s = _state()
    np.testing.assert_allclose(s.wall.c_meta * s.s_cr, [12.31, 11.19], rtol=3e-2)
    np.testing.assert_allclose(s.wall.c_tone, [10.11, 10.66], rtol=3e-2)
    target = activation_target(s.control.t, s.control.tau, s.control.s_meta, s.wall, s.control)
    np.testing.assert_allclose(target, 0.5, atol=1e-12)


@pytest.mark.parametrize("flow_factor", [1.0, 0.3])
def test_conducted_response_direct(flow_factor: float):
    """Identity: S_CR and the venous saturation of `conducted_response` against a direct numerical integration of
    Arciero 2008 Eqs. 2, 5 and 8 (constants of its Table 1 typed again here), at control flow and at 0.3 times it,
    where saturation reaches zero inside the capillaries and consumption stops there."""
    s = _state()
    q_tot = flow_factor * s.q_tot
    c0, h_d, h_t, r0, r1, k_d = 0.5, 0.4, 0.3, 1.4, 0.891, 2e-4
    y, x0, at_mid, zero_reached = np.array([0.97, 0.5, 0.0]), 0.0, [], False
    for j in range(6):
        q = q_tot / s.n[j]
        consumption = M0_CONTROL / 6000.0 * s.sleeve[j] / (q * c0 * h_d)

        def rhs(x: float, z: np.ndarray, j=j, q=q, consumption=consumption) -> np.ndarray:
            """d(S, C, int exp(-x/L0) C dx)/dx in compartment j."""
            sat = consumption if z[0] > 0.0 else 0.0
            release = np.pi / 4.0 * s.d[j] ** 2 * h_t * r0 * (1.0 - r1 * max(z[0], 0.0))
            dc = (release - k_d * np.pi * s.d[j] * z[1]) / ((1.0 - h_d) * q)
            return np.array([-sat, dc, np.exp(-x) * z[1]])

        def empty(_: float, z: np.ndarray) -> float:
            """Event: saturation reaches zero."""
            return z[0]

        empty.terminal = True
        stops = [x0 + s.length[j] / 2.0, x0 + s.length[j]] if j in (1, 2) else [x0 + s.length[j]]
        for stop in stops:
            sol = solve_ivp(rhs, (x0, stop), y, events=empty, rtol=1e-12, atol=1e-14)
            if sol.status == 1:
                zero_reached = True
                y = np.array([0.0, *sol.y[1:, -1]])
                sol = solve_ivp(rhs, (sol.t[-1], stop), y, rtol=1e-12, atol=1e-14)
            x0, y = stop, sol.y[:, -1]
            if j in (1, 2) and stop == stops[0]:
                at_mid.append((stop, y[2]))
    reference = np.array([np.exp(x) * (y[2] - integral) for x, integral in at_mid])
    s_cr, venous = conducted_response(s.d, s.n, s.length, s.sleeve, q_tot, M0_CONTROL)
    np.testing.assert_allclose(s_cr, reference, rtol=1e-8)
    assert venous == pytest.approx(max(y[0], 0.0), abs=1e-10)
    assert zero_reached == (flow_factor < 1.0)


_TABLE3_CASES = {
    "A = 0.5": (frozenset(), 0.0),
    "myogenic": (frozenset({"myogenic"}), 1.0),
    "myogenic and shear": (MYO_SHEAR, 1.0),
    "all three": (frozenset({"myogenic", "shear", "metabolic"}), 1.0),
    "metabolic": (frozenset({"metabolic"}), 1.0),
    "metabolic and shear": (frozenset({"metabolic", "shear"}), 1.0),
    "metabolic and myogenic": (frozenset({"metabolic", "myogenic"}), 1.0),
}


@cache
def _flow(case: str, p_mmhg: float) -> float:
    """Total flow (cm^3/s) at arterial pressure p_mmhg for a case of Carlson 2008 Table 3, from the control state."""
    active, reg = _TABLE3_CASES[case]
    q, result = solve(_state(), p_mmhg * MMHG, active=active, reg=reg)
    assert result.steady
    return q


_TABLE3 = [
    ("A = 0.5", 5.29, None),
    ("myogenic", 1.66, 3.55),
    ("myogenic and shear", 2.43, 12.24),
    ("all three", 1.18, 1.44),
    ("metabolic", 1.18, 1.43),
    ("metabolic and shear", 1.28, 1.66),
    ("metabolic and myogenic", 1.09, 1.23),
]


@pytest.mark.parametrize(
    ("case", "low", "high", "factor"),
    [pytest.param(c, 80.0, 130.0, f1, id=f"{c} 130:80") for c, f1, _ in _TABLE3]
    + [pytest.param(c, 50.0, 150.0, f2, id=f"{c} 150:50") for c, _, f2 in _TABLE3 if f2 is not None],
)
def test_carlson_table3(case: str, low: float, high: float, factor: float):
    """Carlson 2008 Table 3: factor by which flow rises from `low` to `high` mmHg, each solved from the control state
    (every case is steady). Measured worst agreement: 2.3 % (metabolic and shear at 150:50, 1.698 against 1.66); the
    tolerance 3 % is that plus the rounding of the printed two or three digits. The A = 0.5 entry at 150:50 is in
    `test_table3_rounding_bracket`."""
    assert _flow(case, high) / _flow(case, low) == pytest.approx(factor, rel=3e-2)


def test_table3_rounding_bracket():
    """Carlson 2008 Table 3, A = 0.5 at 150:50 (122.99): the printed parameters give 130.1, but the entry sits next to
    the closing of the small arteriole at 50 mmHg and is steep in C''_act of the small arteriole, printed as 0.384
    (Table 1). Over its rounding interval [0.3835, 0.3845] the factor runs from 122.35 to 139.25, so the printed
    122.99 is bracketed; 130:80 stays within 1 % of 5.29 (5.291 to 5.334)."""
    factors = []
    for c_act_dprime in (0.3835, 0.3845):
        state = control_state(replace(WALL_2008, c_act_dprime=np.array([0.2905, c_act_dprime])))
        q = {p: solve(state, p * MMHG, reg=0.0)[0] for p in (50.0, 80.0, 130.0, 150.0)}
        assert q[130.0] / q[80.0] == pytest.approx(5.29, rel=1e-2)
        factors.append(q[150.0] / q[50.0])
    assert factors[0] < 122.99 < factors[1]


def test_pressure_curve_by_continuation():
    """Carlson 2008 Figs. 2A and 3A (all three mechanisms; values read off the figures in the extraction, accurate to
    3 to 5 %, hence 5 % here): walking the arterial pressure in 5 mmHg steps, each started from the previous state,
    gives normalized flow about 2.0 and D_LA about 66 um at 200 mmHg, flow about 0.87 at 60 and 0.78 at 40 mmHg, and
    D_LA about 125, D_SA 33 to 34 um at 30 mmHg. Walking back from 200 to 100 mmHg returns the control state. A jump
    from the control state to 200 mmHg lands on another stable state (5.56 times control flow, LA near passive), and
    a jump to 30 mmHg closes the small arteriole: the result belongs to its starting state."""
    s = _state()

    def walk(pressures: range, start):
        """Solve along pressures (mmHg), each step from the previous state; returns {pressure: (flow, state)}."""
        out = {}
        for p in pressures:
            q, r = solve(s, p * MMHG, start=start)
            assert r.steady
            out[p], start = (q / s.q_tot, r), (r.d, r.a)
        return out

    up = walk(range(105, 205, 5), None)
    assert up[200][0] == pytest.approx(2.0, rel=0.05)
    assert up[200][1].d[0] / UM == pytest.approx(66.0, rel=0.05)
    back = walk(range(195, 95, -5), (up[200][1].d, up[200][1].a))
    assert back[100][0] == pytest.approx(1.0, rel=1e-8)
    np.testing.assert_allclose(back[100][1].d, s.d[1:3], rtol=1e-8)
    down = walk(range(95, 25, -5), None)
    assert down[60][0] == pytest.approx(0.87, rel=0.05)
    assert down[40][0] == pytest.approx(0.78, rel=0.05)
    np.testing.assert_allclose(down[30][1].d / UM, [125.0, 33.5], rtol=0.05)
    q_jump, _ = solve(s, 200.0 * MMHG)
    assert q_jump / s.q_tot > 2.5 * up[200][0]
    with pytest.raises(RuntimeError, match="vessel 1 closes"):
        solve(s, 30.0 * MMHG)


def test_closing_vessel_and_pressure_range():
    """Robustness (no published number): a closing vessel ends in RuntimeError naming the vessel (all mechanisms
    jumping to 20 mmHg; no oxygen demand at 100 mmHg), without warnings or non-finite values; an arterial pressure at
    or below the venous one, infinite or not a number, and a negative or non-finite oxygen demand are rejected with
    ValueError."""
    s = _state()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeError, match=r"vessel \d closes .* at t = "):
            solve(s, 20.0 * MMHG)
        with pytest.raises(RuntimeError, match=r"vessel \d closes"):
            solve(s, 100.0 * MMHG, m0=0.0)
        for p in (10.0, s.p_out / MMHG, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="arterial pressure"):
                solve(s, p * MMHG, tau_d=1.0, tau_a=1.0)
        for m0 in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="oxygen demand"):
                solve(s, 100.0 * MMHG, m0=m0)


def test_oxygen_demand_and_oscillating_flow():
    """Arciero 2008 (sign of the response) and Arciero and Secomb 2012 (vasomotion of the large arteriole at high
    demand, Fig. 10): with the metabolic response frozen the demand has no effect; with it, flow at 100 mmHg rises
    with demand. The values 0.252 and 1.830 times control for demand 1 and 25 are regression values of this
    implementation, not published numbers (the paper prints none for this case). Demand 50 at 80 mmHg
    oscillates; the flow returned is the weighted mean of the flow over the stored samples (computed here by hand from
    the resistances), which differs from the flow at the mean diameters."""
    s = _state()
    frozen = frozenset({"myogenic", "shear"})
    assert solve(s, 100.0 * MMHG, m0=25.0, active=frozen)[0] == pytest.approx(s.q_tot, rel=1e-9)
    flows = [solve(s, 100.0 * MMHG, m0=m0)[0] / s.q_tot for m0 in (1.0, M0_CONTROL, 25.0)]
    np.testing.assert_allclose(flows, [0.252, 1.0, 1.830], rtol=2e-3)
    q, result = solve(s, 80.0 * MMHG, m0=50.0)
    assert not result.steady
    assert len(result.weights) == SAMPLES_PER_WINDOW

    def flow(d: np.ndarray) -> float:
        """Total flow (cm^3/s) for LA and SA diameters d (cm), venous pressure fixed."""
        r = s.resistance.copy()
        r[1:3] = 128.0 * s.length[1:3] * s.mu[1:3] / (np.pi * s.n[1:3] * d**4)
        return (80.0 * MMHG - s.p_out) / r.sum()

    by_hand = sum(w * flow(d) for w, d in zip(result.weights, result.d_t, strict=True))
    assert q == pytest.approx(by_hand, rel=1e-12)
    assert abs(flow(result.d) / q - 1.0) > 3e-3  # measured 5.3e-3


def test_regulation_off():
    """Fry et al. 2025: Reg = 0 keeps the activation at 0.5 for every pressure. With every mechanism frozen at its
    control value (Carlson 2008) the result is the same. At 100 mmHg the control state reproduces itself."""
    s = _state()
    for p in (50.0, 100.0, 150.0):
        q_off, off = solve(s, p * MMHG, reg=0.0)
        np.testing.assert_array_equal(off.a, 0.5)
        q_frozen, frozen = solve(s, p * MMHG, active=frozenset())
        assert q_frozen == pytest.approx(q_off, rel=1e-9)
        np.testing.assert_allclose(frozen.d, off.d, rtol=1e-9)
    q, result = solve(s, 100.0 * MMHG)
    assert q == pytest.approx(s.q_tot, rel=1e-9)
    np.testing.assert_allclose(result.d, s.d[1:3], rtol=1e-9)


def test_steady_state_independent_of_time_constants():
    """Arciero 2008: the steady state does not depend on tau_d and tau_a (seven compartments, all mechanisms, 130
    mmHg)."""
    s = _state()
    reference, _ = solve(s, 130.0 * MMHG)
    for tau_d, tau_a in ((1.0, 1.0), (5.0, 20.0), (0.2, 300.0)):
        q, result = solve(s, 130.0 * MMHG, tau_d=tau_d, tau_a=tau_a)
        assert result.steady
        assert q == pytest.approx(reference, rel=1e-8)


def _single_vessel(c_tone: float, copies: int = 1) -> tuple[Wall, Control]:
    """Large arteriole of Carlson 2008 Table 1 as `copies` uncoupled vessels with myogenic and shear tone and constant
    c_tone; D_c and T_c (scales of the diameter equation) of the LA control state, as in Arciero and Secomb 2012."""
    s = _state()
    wall = Wall(*(np.repeat(getattr(s.wall, f.name)[:1], copies) for f in fields(Wall)))
    wall = replace(wall, c_meta=np.zeros(copies), c_tone=np.full(copies, c_tone))
    return wall, Control(np.repeat(s.control.d[:1], copies), np.repeat(s.control.t[:1], copies), *np.zeros((2, copies)))


@cache
def _fitted_tone() -> float:
    """Constant of the single-vessel stimulus fitted to the first equilibrium of Arciero and Secomb 2012 only:
    D* = 90.2 um at P = 90 mmHg and tau = 30 dyn/cm^2. The tension balance at D* gives A*, the sigmoid the constant."""
    wall, _ = _single_vessel(0.0)
    d = np.array([90.2 * UM])
    t_pass = wall_tension(d, np.zeros(1), wall)
    a = ((P_SINGLE * d / 2.0 - t_pass) / (wall_tension(d, np.ones(1), wall) - t_pass))[0]
    return float(np.log(a / (1.0 - a)) - wall.c_myo[0] * P_SINGLE * d[0] / 2.0 + wall.c_shear[0] * 30.0)


def _relax_single(
    tau: float | np.ndarray,
    start: tuple[np.ndarray, np.ndarray] | None = None,
    tau_d: float = 1.0,
    tau_a: float = 60.0,
):
    """Relaxation of single vessels (one per shear stress in tau) at 90 mmHg with the fitted constant and time
    constants tau_d, tau_a (s), from the LA control state or from `start`."""
    tau = np.atleast_1d(np.asarray(tau, float))
    wall, control = _single_vessel(_fitted_tone(), len(tau))
    d0, a0 = start if start is not None else (control.d, np.full(len(tau), 0.5))
    p = np.full(len(tau), P_SINGLE)
    return relax(d0, a0, lambda d: (p, tau, np.zeros(len(tau))), wall, control, MYO_SHEAR, tau_d=tau_d, tau_a=tau_a)


def _single_rhs(tau: np.ndarray, tau_d: float = 1.0, tau_a: float = 60.0):
    """Right-hand side f(t, y) of uncoupled single vessels, y = (D, A), with time constants tau_d, tau_a (s), for the
    independent long integrations; and the LA control state as start."""
    wall, control = _single_vessel(_fitted_tone(), len(tau))
    n = len(tau)

    def rhs(_: float, y: np.ndarray) -> np.ndarray:
        """dy/dt."""
        p = np.full(n, P_SINGLE)
        d_rate, a_rate = rates(y[:n], y[n:], p, tau, np.zeros(n), wall, control, MYO_SHEAR, tau_d=tau_d, tau_a=tau_a)
        return np.concatenate([d_rate, a_rate])

    return rhs, np.concatenate([control.d, np.full(n, 0.5)])


def _equilibrium(tau: float) -> tuple[float, float, float]:
    """Equilibrium (D in cm, A) of the single vessel at 90 mmHg and shear stress tau, and the largest real part of
    the eigenvalues of its Jacobian (1/s) with tau_d = 1 s, tau_a = 60 s."""
    wall, control = _single_vessel(_fitted_tone())
    rhs, _ = _single_rhs(np.array([tau]))

    def balance(d: float) -> float:
        """Tension residual with the activation at its target."""
        a = activation_target(np.array([P_SINGLE * d / 2.0]), np.array([tau]), np.zeros(1), wall, control, MYO_SHEAR)
        return float(P_SINGLE * d / 2.0 - wall_tension(np.array([d]), a, wall)[0])

    grid = np.linspace(40.0, 160.0, 241) * UM
    f = np.array([balance(x) for x in grid])
    roots = [brentq(balance, grid[i], grid[i + 1], xtol=1e-14) for i in np.nonzero(np.diff(np.sign(f)))[0]]
    assert len(roots) == 1
    y = np.array([roots[0], 0.0])
    y[1] = activation_target(np.array([P_SINGLE * y[0] / 2.0]), np.array([tau]), np.zeros(1), wall, control, MYO_SHEAR)[
        0
    ]
    h = np.array([1e-7 * y[0], 1e-7])
    jac = np.column_stack(
        [(rhs(0, y + h[k] * e) - rhs(0, y - h[k] * e)) / (2.0 * h[k]) for k, e in enumerate(np.eye(2))]
    )
    return y[0], y[1], float(np.max(np.linalg.eigvals(jac).real))


def test_single_vessel_arciero_secomb_2012():
    """Arciero and Secomb 2012 (Network I, P = 90 mmHg, LA parameters of Carlson 2008): stable equilibrium D* = 90.2
    um, A* = 0.36 at tau = 30 dyn/cm^2; at 60 a limit cycle (period about 60 s) around D* = 102.1 um, A* = 0.35; Hopf
    points at 57.13 and 126.3 dyn/cm^2; stable again at 150. The printed C'_tone = -2.22 does not reproduce these
    (it gives D* = 59.2 um at 30). The constant is fitted here to D* = 90.2 alone (giving -5.253): reaching 90.2 is
    therefore a consistency check, not a reproduction; every other number is a prediction. Hopf points come out at
    57.14 and 125.9 (0.3 %), hence 1 %. The period reported by `relax` (57.3 s) is checked against the peak spacing
    of an independent long integration to 1 %."""
    assert _fitted_tone() == pytest.approx(-5.25, abs=0.01)
    stable = _relax_single(30.0)
    assert stable.steady
    assert stable.d[0] / UM == pytest.approx(90.2, abs=1e-6)  # consistency check of the fit
    assert stable.a[0] == pytest.approx(0.36, abs=5e-3)
    d, a, growth = _equilibrium(60.0)
    assert (d / UM, a) == (pytest.approx(102.1, abs=0.2), pytest.approx(0.35, abs=5e-3))
    assert growth > 0.0
    cycle = _relax_single(60.0)
    assert not cycle.steady
    rhs, y0 = _single_rhs(np.array([60.0]))
    t, y, _ = _long_run(rhs, y0, 12000.0)
    peaks = find_peaks(y[0], prominence=0.5 * np.ptp(y[0]))[0]
    assert cycle.period == pytest.approx(np.mean(np.diff(t[peaks])), rel=1e-2)
    hopf = [brentq(lambda x: _equilibrium(x)[2], lo, hi, xtol=1e-6) for lo, hi in ((40, 80), (90, 140))]
    np.testing.assert_allclose(hopf, [57.13, 126.3], rtol=1e-2)
    assert _relax_single(150.0).steady


@pytest.mark.parametrize("tau", [56.5, 57.0, 57.1])
def test_relax_near_onset_of_oscillation(tau: float):
    """Robustness near the first Hopf point (57.14 here): the weakly damped equilibria at 56.5, 57.0 and 57.1
    dyn/cm^2 are reported steady (no wrong label, no zero-amplitude cycle), with the equilibrium computed
    independently by `_equilibrium`."""
    result = _relax_single(tau)
    assert result.steady
    d, a, growth = _equilibrium(tau)
    assert growth < 0.0
    assert (result.d[0], result.a[0]) == (pytest.approx(d, rel=1e-9), pytest.approx(a, abs=1e-9))


def test_relax_started_on_unstable_equilibrium():
    """Started exactly on the unstable equilibrium at 60 dyn/cm^2 (Arciero and Secomb 2012), `relax` must not report
    it steady: the eigenvalues mark it unstable, and the step along the unstable direction leads onto the same
    limit cycle as the start from the control state. At the Hopf point itself (leading eigenvalue below 1e-8 per s,
    inside the margin of 1e-6) the stability cannot be decided and `relax` says so."""
    d, a, _ = _equilibrium(60.0)
    on_root = _relax_single(60.0, (np.array([d]), np.array([a])))
    assert not on_root.steady
    assert on_root.d[0] == pytest.approx(_relax_single(60.0).d[0], rel=1e-4)
    hopf = brentq(lambda x: _equilibrium(x)[2], 55.0, 60.0, xtol=1e-9)
    d, a, growth = _equilibrium(hopf)
    assert abs(growth) < 1e-8
    with pytest.raises(RuntimeError, match="cannot decide stability"):
        _relax_single(hopf, (np.array([d]), np.array([a])))


@pytest.mark.parametrize(("gain", "stable_root"), [(249.0, True), (253.5, False), (256.5, False)])
def test_relax_unstable_symmetric_mode(gain: float, stable_root: bool):
    """Two identical vessels at 90 mmHg whose shear stress follows their mean diameter, tau = 30 + K (mean D / D* - 1)
    with D* = 90.2 um: the root D* is common to all K, and its symmetric mode turns unstable at K = 251.48 (growth
    8.2e-4 and 2.05e-3 per s at 253.5 and 256.5). Started on the root, `relax` must report the root steady below the
    threshold; above it, it must leave the root along the symmetric mode, to one side or the other (an exact start
    has none), and end where an independent integration from the root with a symmetric displacement of 1e-6 to that
    side ends (stable states near 89 and 151 um)."""
    wall, control = _single_vessel(_fitted_tone(), 2)
    p = np.full(2, P_SINGLE)

    def environment(d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pressure, shear stress following the mean diameter, no metabolic signal."""
        return p, np.full(2, 30.0 + gain * (d.mean() / (90.2 * UM) - 1.0)), np.zeros(2)

    stable = _relax_single(30.0)
    root = (np.full(2, stable.d[0]), np.full(2, stable.a[0]))
    result = relax(*root, environment, wall, control, MYO_SHEAR)
    assert result.steady
    if stable_root:
        np.testing.assert_allclose(result.d, root[0], rtol=1e-12)
        return

    def rhs(_: float, y: np.ndarray) -> np.ndarray:
        """dy/dt of the two vessels, y = (D, A)."""
        return np.concatenate(rates(y[:2], y[2:], *environment(y[:2]), wall, control, MYO_SHEAR))

    side = np.sign(result.d[0] - root[0][0])
    _, y, _ = _long_run(rhs, np.concatenate([root[0] * (1.0 + side * 1e-6), root[1]]), 60000.0)
    np.testing.assert_allclose(result.d, y[:2, -1], rtol=1e-4)  # final state of the reference
    assert abs(result.d[0] / root[0][0] - 1.0) > 0.01


@pytest.mark.parametrize("tau", [[60.0, 57.5], [60.0, 60.0, 60.0, 60.0]])
def test_relax_several_unstable_modes(tau: list[float]):
    """Uncoupled vessels started exactly on their unstable equilibria (two unstable modes at shear 60 and 57.5
    dyn/cm^2; four at 60): every unstable mode is displaced, so every vessel ends on its own limit cycle, with the
    means of the run from the control state (to 1e-4), not with amplitude 0 on its equilibrium."""
    roots = [_equilibrium(x) for x in tau]
    start = (np.array([r[0] for r in roots]), np.array([r[1] for r in roots]))
    on_roots, from_control = _relax_single(np.array(tau), start), _relax_single(np.array(tau))
    assert not on_roots.steady
    assert np.all(np.ptp(on_roots.d_t, axis=0) > 50.0 * UM)
    np.testing.assert_allclose(on_roots.d, from_control.d, rtol=1e-4)


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_relax_keeps_the_side_of_an_unstable_root(side: float):
    """Two identical vessels with shear following their mean diameter (as in `test_relax_unstable_symmetric_mode`)
    at K = 253.5, started 1e-4 below or above the unstable root D* = 90.2 um: the state leaves the root on its own
    side and ends where an independent integration from the same start ends (89.23 um below, 150.78 um above)."""
    wall, control = _single_vessel(_fitted_tone(), 2)
    p = np.full(2, P_SINGLE)

    def environment(d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pressure, shear stress following the mean diameter, no metabolic signal."""
        return p, np.full(2, 30.0 + 253.5 * (d.mean() / (90.2 * UM) - 1.0)), np.zeros(2)

    stable = _relax_single(30.0)
    start = (np.full(2, stable.d[0] * (1.0 + side * 1e-4)), np.full(2, stable.a[0]))
    result = relax(*start, environment, wall, control, MYO_SHEAR)

    def rhs(_: float, y: np.ndarray) -> np.ndarray:
        """dy/dt of the two vessels, y = (D, A)."""
        return np.concatenate(rates(y[:2], y[2:], *environment(y[:2]), wall, control, MYO_SHEAR))

    _, y, _ = _long_run(rhs, np.concatenate(start), 60000.0)
    np.testing.assert_allclose(result.d, y[:2, -1], rtol=1e-4)  # final state of the reference
    assert (result.d[0] > stable.d[0]) == (side > 0)


def test_relax_slow_spiral_is_not_a_cycle(monkeypatch):
    """A slowly decaying spiral is not a limit cycle: at shear 57.131 dyn/cm^2 (just below the Hopf point 57.137)
    the equilibrium decays at 8.8e-5 per s, so the amplitude falls by about 10 % per window of 1200 s. Within ten
    windows `relax` must neither accept it as a cycle nor reach the equilibrium; it ends in the documented error."""
    tau = brentq(lambda x: _equilibrium(x)[2] + 8.8e-5, 55.0, 57.137, xtol=1e-9)
    monkeypatch.setattr("flow_regulation.wall.MAX_WINDOWS", 10)
    with pytest.raises(RuntimeError, match="neither a stable equilibrium nor a limit cycle"):
        _relax_single(tau)


def test_relax_long_period_cycle():
    """A limit cycle with a long period: shear 100 dyn/cm^2, tau_d = 40 s, tau_a = 60 s (period about 191 s, so the
    first window of 1200 s holds only 6.3 periods; `relax` lengthens it to 40 periods). Means agree with an
    independent long integration to 3e-5 (an average over 6 periods is off by about 9e-5)."""
    result = _relax_single(100.0, tau_d=40.0, tau_a=60.0)
    assert not result.steady
    assert result.period == pytest.approx(191.0, rel=0.02)
    assert result.t[-1] - result.t[0] >= 20.0 * result.period
    rhs, y0 = _single_rhs(np.array([100.0]), 40.0, 60.0)
    _, y, w = _long_run(rhs, y0, 60000.0)
    assert result.d[0] == pytest.approx(y[0] @ w, rel=3e-5)
    assert result.a[0] == pytest.approx(y[1] @ w, abs=3e-5)


def test_relax_errors(monkeypatch):
    """The documented errors of `relax`: too few windows for the slowly damped equilibrium at 57.0 dyn/cm^2 (it needs
    about five), too few evaluations of the environment, and an environment that returns NaN once the diameter passes
    80 um (LSODA itself would carry the NaN on without failing)."""
    monkeypatch.setattr("flow_regulation.wall.MAX_WINDOWS", 2)
    with pytest.raises(RuntimeError, match="neither a stable equilibrium nor a limit cycle"):
        _relax_single(57.0)
    monkeypatch.setattr("flow_regulation.wall.MAX_WINDOWS", 100)
    monkeypatch.setattr("flow_regulation.wall.MAX_EVALUATIONS", 50)
    with pytest.raises(RuntimeError, match="evaluations of the environment"):
        _relax_single(30.0)
    monkeypatch.setattr("flow_regulation.wall.MAX_EVALUATIONS", 1_000_000)
    wall, control = _single_vessel(_fitted_tone())

    def environment(d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Single vessel at 90 mmHg and 30 dyn/cm^2 whose pressure turns NaN above 80 um."""
        return np.where(d > 80.0 * UM, np.nan, P_SINGLE), np.full(1, 30.0), np.zeros(1)

    with pytest.raises(RuntimeError, match="non-finite"):
        relax(control.d, np.full(1, 0.5), environment, wall, control, MYO_SHEAR)


def test_relax_several_periods():
    """Averaging with several periods at once: four uncoupled vessels at shear stress 60, 80, 100, 120 dyn/cm^2 (all
    oscillating, different periods). The Hann-weighted means agree with those of an independent long integration to
    1e-4 (measured 1.2e-5); the stored samples are bounded by SAMPLES_PER_WINDOW."""
    tau = np.array([60.0, 80.0, 100.0, 120.0])
    result = _relax_single(tau)
    assert not result.steady
    assert result.d_t.shape == (SAMPLES_PER_WINDOW, 4)
    rhs, y0 = _single_rhs(tau)
    _, y, w = _long_run(rhs, y0, 8000.0)
    np.testing.assert_allclose(result.d, y[:4] @ w, rtol=1e-4)
    np.testing.assert_allclose(result.a, y[4:] @ w, atol=1e-4)


def test_relax_outside_pressure():
    """Identity of the law of Laplace T = (P - P_out) D/2: raising intravascular and outside pressure together by
    the same amount changes nothing, for a scalar P_out and for one value per vessel."""
    tau = np.array([30.0, 150.0])
    wall, control = _single_vessel(_fitted_tone(), 2)
    reference = _relax_single(tau)
    for p_out in (20.0 * MMHG, np.array([20.0, 35.0]) * MMHG):
        p = P_SINGLE + p_out * np.ones(2)
        result = relax(
            control.d, np.full(2, 0.5), lambda d, p=p: (p, tau, np.zeros(2)), wall, control, MYO_SHEAR, p_out=p_out
        )
        assert result.steady
        np.testing.assert_allclose(result.d, reference.d, rtol=1e-9)
