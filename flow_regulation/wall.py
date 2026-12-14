"""Vessel wall model of the Arciero-Secomb group: tension, smooth muscle activation and its relaxation in time.

Equations (Carlson, Arciero, Secomb 2008, Eqs. 1-7; Arciero, Carlson, Secomb 2008, Eq. 12; Fry et al. 2025 for the
capacity factor Reg), for every regulating vessel:
  T = (P - P_out) D / 2                                       law of Laplace (P_out = 0 in the 2008 papers)
  T_total = T_pass + A T_act_max
  T_pass = C_pass exp[C'_pass (D/D0 - 1)],  T_act_max = C_act exp[-((D/D0 - C'_act)/C''_act)^2]
  S_tone = Reg (C_myo T - C_shear tau - C_meta S_meta + C_tone),   A_total = 1 / (1 + exp(-S_tone))
  dD/dt = (1/tau_d)(D_c/T_c)(T - T_total),   dA/dt = (1/tau_a)(A_total - A)
A mechanism is switched off by freezing its input (T, tau or S_meta) at the control value inside S_tone only; the
tension balance always uses the true T (Arciero 2008). With C_tone chosen so that S_tone = 0 in the control state,
S_tone equals the deviation form of Fry 2025, Reg [C_myo (T - T_cs) - C_shear (tau - tau_cs) - C_meta (S - S_cs)].

Several stable states can exist for the same conditions (Arciero and Secomb 2012; e.g. two stable diameters of the
large arteriole at 150 mmHg with A = 0.5), so the result of `relax` belongs to its starting state.

Units: CGS throughout (dyn, cm, s): diameters in cm, pressures in dyn/cm^2, tensions in dyn/cm, shear stress in
dyn/cm^2. S_meta is in whatever unit the caller's signal has, C_meta in its inverse. The wall functions assume
nothing about the network: the caller supplies pressure, shear stress and metabolic signal for given diameters.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks

MMHG = 1333.22
"""One mmHg in dyn/cm^2."""

MECHANISMS = frozenset({"myogenic", "shear", "metabolic"})
"""Names of the three tone mechanisms; a mechanism left out of the active set is frozen at its control value."""

SAMPLES_PER_WINDOW = 2048
"""Samples stored per integration window of an oscillating state (the Hann average is taken over them)."""

MAX_WINDOWS = 100
"""Integration windows `relax` may spend (each 20 max(tau_d, tau_a) long) before it gives up."""

MAX_EVALUATIONS = 1_000_000
"""Calls of `environment` `relax` may spend before it gives up."""


@dataclass(frozen=True)
class Wall:
    """Wall and tone parameters of n vessels, each field an array of shape (n,), CGS units.

    d0: passive diameter at the reference pressure (cm). c_pass (dyn/cm), c_pass_prime: passive tension.
    c_act (dyn/cm), c_act_prime, c_act_dprime: maximal active tension. c_myo (cm/dyn), c_shear (cm^2/dyn),
    c_meta (inverse unit of the metabolic signal), c_tone: tone stimulus.
    """

    d0: np.ndarray
    c_pass: np.ndarray
    c_pass_prime: np.ndarray
    c_act: np.ndarray
    c_act_prime: np.ndarray
    c_act_dprime: np.ndarray
    c_myo: np.ndarray
    c_shear: np.ndarray
    c_meta: np.ndarray
    c_tone: np.ndarray


@dataclass(frozen=True)
class Control:
    """Control state values of n vessels, arrays of shape (n,): diameter d (cm), Laplace tension t (dyn/cm), wall
    shear stress tau (dyn/cm^2) and metabolic signal s_meta. d and t scale the diameter equation; t, tau and s_meta
    are the values a frozen mechanism is held at."""

    d: np.ndarray
    t: np.ndarray
    tau: np.ndarray
    s_meta: np.ndarray


@dataclass(frozen=True)
class Relaxation:
    """Result of `relax` for n vessels.

    d (cm), a: the equilibrium, or for an oscillating state the Hann-weighted means over the last window.
    steady: True if a stable equilibrium was reached. period: oscillation period (s) of the vessel with the largest
    amplitude, for information (nan when steady).
    t (s, shape (m,)), d_t (cm, shape (m, n)), a_t (shape (m, n)), weights (shape (m,), sum 1): the samples the means
    were taken over (m = 1 with weight 1 when steady, else SAMPLES_PER_WINDOW); a caller averages any derived
    quantity f the same way as sum(weights * f(samples)).
    """

    d: np.ndarray
    a: np.ndarray
    steady: bool
    period: float
    t: np.ndarray
    d_t: np.ndarray
    a_t: np.ndarray
    weights: np.ndarray


def wall_tension(d: np.ndarray, a: np.ndarray, wall: Wall) -> np.ndarray:
    """Total wall tension T_pass + A T_act_max (dyn/cm) at diameters d (cm) and activations a; arrays of shape (n,)
    or broadcastable to the parameters."""
    x = d / wall.d0
    t_pass = wall.c_pass * np.exp(wall.c_pass_prime * (x - 1.0))
    t_act = wall.c_act * np.exp(-(((x - wall.c_act_prime) / wall.c_act_dprime) ** 2))
    return t_pass + a * t_act


def activation_target(
    t: np.ndarray,
    tau: np.ndarray,
    s_meta: np.ndarray,
    wall: Wall,
    control: Control,
    active: frozenset[str] = MECHANISMS,
    reg: float = 1.0,
) -> np.ndarray:
    """Steady activation A_total = 1/(1 + exp(-S_tone)) for Laplace tension t (dyn/cm), wall shear stress tau
    (dyn/cm^2) and metabolic signal s_meta, arrays of shape (n,). Mechanisms not in `active` use their control value;
    reg (0 to 1) multiplies the stimulus, so reg = 0 gives A_total = 0.5."""
    t = t if "myogenic" in active else control.t
    tau = tau if "shear" in active else control.tau
    s_meta = s_meta if "metabolic" in active else control.s_meta
    s_tone = reg * (wall.c_myo * t - wall.c_shear * tau - wall.c_meta * s_meta + wall.c_tone)
    return 1.0 / (1.0 + np.exp(-s_tone))


def rates(
    d: np.ndarray,
    a: np.ndarray,
    p: np.ndarray,
    tau: np.ndarray,
    s_meta: np.ndarray,
    wall: Wall,
    control: Control,
    active: frozenset[str] = MECHANISMS,
    reg: float = 1.0,
    p_out: float | np.ndarray = 0.0,
    tau_d: float = 1.0,
    tau_a: float = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Right-hand sides dD/dt (cm/s) and dA/dt (1/s) of n vessels at diameters d (cm), activations a, intravascular
    pressure p and outside pressure p_out (dyn/cm^2, scalar or per vessel), wall shear stress tau (dyn/cm^2) and
    metabolic signal s_meta; time constants tau_d, tau_a (s)."""
    t = (p - p_out) * d / 2.0
    d_rate = control.d / control.t * (t - wall_tension(d, a, wall)) / tau_d
    a_rate = (activation_target(t, tau, s_meta, wall, control, active, reg) - a) / tau_a
    return d_rate, a_rate


def equilibrium_diameter(p: np.ndarray, a: np.ndarray, wall: Wall) -> np.ndarray:
    """Diameter (cm) where the Laplace tension p D/2 equals the wall tension at fixed activation a, for transmural
    pressures p (dyn/cm^2); arrays of shape (n,). Only roots stable at fixed activation count (Laplace minus wall
    tension falling through zero). Raises ValueError if a vessel has none, or more than one, in 0.02 D0 to 3 D0: the
    caller must then narrow the question (for example by relaxing from a known state)."""
    grid = np.linspace(0.02, 3.0, 3000)[:, None] * wall.d0
    f = p * grid / 2.0 - wall_tension(grid, a, wall)
    falling = (f[:-1] > 0) & (f[1:] <= 0)
    count = falling.sum(axis=0)
    if np.any(count != 1):
        raise ValueError(f"stable tension balance not unique: number of stable roots per vessel {count.tolist()}")
    k = np.argmax(falling, axis=0)
    cols = np.arange(grid.shape[1])
    lo, hi = grid[k, cols], grid[k + 1, cols]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        above = p * mid / 2.0 - wall_tension(mid, a, wall) > 0
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    return 0.5 * (lo + hi)


def relax(
    d_init: np.ndarray,
    a_init: np.ndarray,
    environment: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
    wall: Wall,
    control: Control,
    active: frozenset[str] = MECHANISMS,
    reg: float = 1.0,
    p_out: float | np.ndarray = 0.0,
    tau_d: float = 1.0,
    tau_a: float = 60.0,
) -> Relaxation:
    """Integrate the diameter and activation equations of n vessels in time from (d_init (cm), a_init) until the
    state is a stable equilibrium or a limit cycle. The result belongs to the starting state: where several stable
    states exist, a curve over a parameter must be walked in small steps, each started from the previous result.

    environment(d) returns pressure (dyn/cm^2), wall shear stress (dyn/cm^2) and metabolic signal at diameters d
    (always finite and positive), all of shape (n,); it is called at every evaluation, so one vessel and coupled
    vessels are treated alike. p_out (dyn/cm^2, scalar or per vessel) is the pressure outside the wall.

    Integration (LSODA, rtol 1e-10, atol 1e-12) runs on y = (ln(D/D_c), A), so a diameter stays positive, in
    windows of 20 max(tau_d, tau_a), lengthened to 40 periods once a measured period makes a window shorter than 20.
    Only SAMPLES_PER_WINDOW states per window are kept (t_eval, no dense output): memory of order
    SAMPLES_PER_WINDOW x 2n numbers plus LSODA's dense (2n)^2 Jacobian.

    Equilibrium: when both residuals |T - T_total|/T_c and |A_total - A| at the end of a window are below 1e-6 (four
    orders above the integration noise), one Newton step polishes the root (to about 1e-12) with a central-difference
    Jacobian (step 1e-7). Its entries carry an error of about 1e-8 (rounding of residuals of order 1e-15 over the
    step 2e-7, plus truncation of order 1e-14), so the eigenvalues of the ODE Jacobian carry about
    1e-8/min(tau_d, tau_a) per s; the margin is 100 times that, 1e-6/min(tau_d, tau_a). All eigenvalues below minus
    the margin: steady. Within the margin: RuntimeError (the onset of oscillation itself). Above it: unstable; the
    deviation of the state from the root is expressed in the eigenvectors, its component along every unstable
    eigenvector is scaled to size 1e-3 with its sign and phase kept (the eigenvector itself where the component is
    below 1e-9, an exact start), and integration goes on from the root plus these components. Stable components are
    dropped: they decay anyway, and dropping them keeps the restart in the linear neighbourhood of the root.

    Limit cycle: in two consecutive windows of equal length the peak-to-peak amplitudes of D/D_c of every vessel
    agree to 1e-3 (a spiral decaying or growing at less than about 1e-6 per s passes as a cycle, and its mean is then
    the equilibrium's). The result is the Hann-weighted mean over the last window, which carries an error of order
    1e-5 for 20 periods or more.

    Raises RuntimeError when a vessel closes (D below 1e-3 D_c, a convention for "closed"; the message names the
    vessel and the time), when `environment` returns a non-finite value, when stability cannot be decided, when
    neither an equilibrium nor a limit cycle is established within MAX_WINDOWS windows, or after MAX_EVALUATIONS calls
    of `environment`.
    """
    n = len(d_init)
    base = 20.0 * max(tau_d, tau_a)
    margin = 1e-6 / min(tau_d, tau_a)
    scale = np.concatenate([np.full(n, 1.0 / tau_d), np.full(n, 1.0 / tau_a)])
    evaluations = [0]

    def residuals(y: np.ndarray) -> np.ndarray:
        """Scaled residuals ((T - T_total)/T_c, A_total - A), shape (2n,), at the state y = (ln(D/D_c), A)."""
        evaluations[0] += 1
        if evaluations[0] > MAX_EVALUATIONS:
            raise RuntimeError(f"no result within {MAX_EVALUATIONS} evaluations of the environment")
        d, a = control.d * np.exp(y[:n]), y[n:]
        values = environment(d)
        if not all(np.all(np.isfinite(v)) for v in values):
            raise RuntimeError("the environment returned a non-finite value")
        d_rate, a_rate = rates(d, a, *values, wall, control, active, reg, p_out, 1.0, 1.0)
        return np.concatenate([d_rate / control.d, a_rate])

    def rhs(_: float, y: np.ndarray) -> np.ndarray:
        """Time derivative of y = (ln(D/D_c), A)."""
        return scale * residuals(y) / np.concatenate([np.exp(y[:n]), np.ones(n)])

    def collapse(_: float, y: np.ndarray) -> float:
        """Event: zero when the narrowest vessel reaches 1e-3 of its control diameter."""
        return float(np.min(y[:n])) - np.log(1e-3)

    collapse.terminal = True

    def polish(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One Newton step from a near-equilibrium y (residuals below 1e-6, so the step lands within about 1e-12 of
        the root); the root and the central-difference Jacobian of the residuals."""
        jac = np.column_stack([(residuals(y + e) - residuals(y - e)) / 2e-7 for e in 1e-7 * np.eye(2 * n)])
        return y - np.linalg.solve(jac, residuals(y)), jac

    hann = np.sin(np.pi * np.arange(SAMPLES_PER_WINDOW) / (SAMPLES_PER_WINDOW - 1)) ** 2
    hann /= hann.sum()
    y, t0, window, previous = np.concatenate([np.log(d_init / control.d), a_init]), 0.0, base, None
    for _ in range(MAX_WINDOWS):
        ts = np.linspace(t0, t0 + window, SAMPLES_PER_WINDOW)
        sol = solve_ivp(rhs, ts[[0, -1]], y, "LSODA", ts, events=collapse, rtol=1e-10, atol=1e-12)
        if sol.status == 1:
            vessel = int(np.argmin(sol.y_events[0][0][:n]))
            raise RuntimeError(
                f"vessel {vessel} closes (diameter below 1e-3 of control) at t = {sol.t_events[0][0]:.1f} s"
            )
        ys, t0, y = sol.y, ts[-1], sol.y[:, -1]
        if np.max(np.abs(residuals(y))) < 1e-6:
            root, jac = polish(y)
            values, vectors = np.linalg.eig(
                scale[:, None] * jac / np.concatenate([np.exp(root[:n]), np.ones(n)])[:, None]
            )
            k = int(np.argmax(values.real))
            if values[k].real < -margin:
                d = control.d * np.exp(root[:n])
                return Relaxation(d, root[n:], True, np.nan, np.array([t0]), d[None], root[None, n:], np.ones(1))
            if values[k].real <= margin:
                raise RuntimeError(f"cannot decide stability: leading eigenvalue {values[k].real:.2e} per s")
            coef = np.linalg.solve(vectors, y - root)
            size = np.abs(coef) * np.max(np.abs(vectors), axis=0)
            coef = np.where(size > 1e-9, coef, 1.0) / np.where(size > 1e-9, size, np.max(np.abs(vectors), axis=0))
            y, previous = root + 1e-3 * (vectors[:, values.real > margin] @ coef[values.real > margin]).real, None
            continue
        amplitude = np.ptp(np.exp(ys[:n]), axis=1)
        ref = ys[int(np.argmax(amplitude))]
        peaks = find_peaks(ref, prominence=0.5 * np.ptp(ref))[0]
        period = float(np.mean(np.diff(ts[peaks]))) if len(peaks) > 1 else np.nan
        if 20.0 * period > window:
            window, previous = 40.0 * period, None
            continue
        if previous is not None and np.allclose(amplitude, previous, rtol=1e-3, atol=0.0):
            d_t, a_t = (control.d[:, None] * np.exp(ys[:n])).T, ys[n:].T
            return Relaxation(hann @ d_t, hann @ a_t, False, period, ts, d_t, a_t, hann)
        previous = amplitude
    raise RuntimeError(
        f"neither a stable equilibrium nor a limit cycle within {MAX_WINDOWS} windows "
        "(slow decay or growth, typically near the onset of oscillation)"
    )
