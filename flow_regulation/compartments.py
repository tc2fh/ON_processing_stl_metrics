"""Seven compartment model of flow regulation in skeletal muscle (Arciero, Carlson, Secomb 2008, AJP Heart 295:H1562,
with the wall parameters of Carlson, Arciero, Secomb 2008, AJP Heart 295:H1572).

Compartments in series, each a set of n identical parallel segments: artery A, large arteriole LA, small arteriole
SA, capillary C, small venule SV, large venule LV, vein V. Only LA and SA regulate (wall model in `wall.py`); the
others are fixed resistances. The control state (Arciero 2008 Table 2) is built from the specified values: inlet
pressure 100 mmHg, pressure drops 10, 15, 40, 15 mmHg in A, LA, SA, C, shear stress 55 dyn/cm^2 in A to C and 10 in
SV to V, capillary diameter 6 um, n_LA = 1, activation 0.5 in LA and SA, symmetric numbers and lengths of arterial and
venous segments, capillary density 500 per mm^2 (which sets the tissue width around oxygen delivering vessels).
The artery length 0.61 cm is taken as printed: the papers do not say how it was chosen, and nothing else fixes it.
Flow: Q = (P_a - P_v)/sum R_i, Poiseuille resistance in LA and SA. Oxygen: saturation falls linearly along A, LA, SA,
C (Krogh sleeve, demand M0), venules exchange none. ATP: released by red cells as R0 (1 - R1 S), degraded at the wall
(Arciero 2008 Eqs. 4-7). Conducted response S_CR (uM cm): ATP integrated with decay length L0 from the midpoint of LA
or SA to the end of LV (Eq. 8). The stimulus constant C''_tone of each arteriole is computed so that S_tone = 0 in
the control state.

Readings adopted for the points the papers leave unsaid. Each was tried against Carlson 2008 Table 3 (flow factors
for 130:80 and 150:50 mmHg under seven combinations of mechanisms); the adopted set reproduces 13 of the 14 entries
within 2.3 %. The A = 0.5 entry at 150:50 is 130.1 against 122.99: at 50 mmHg the small arteriole is 6.1 um, next to
closing, and the entry moves by -8 % and +10 % for +0.5 and -0.5 mmHg of venous pressure. It lies inside the rounding
of the printed C''_act = 0.384 of the small arteriole (0.3835 gives 122.35, 0.3845 gives 139.25); the printed value
is kept.
  - Viscosity of LA and SA stays at its control value when their diameters change. Recomputing it from the in vivo
    law raises the A = 0.5 factors to 6.00 and 268.
  - The venous pressure stays at its control value 12.91 mmHg while the arterial pressure varies (as stated for the
    one segment network of Arciero and Secomb 2012). Scaling it with the arterial pressure, or setting it to zero,
    lowers the myogenic and shear factors by 6 to 24 % and closes the small arteriole at 50 mmHg with A = 0.5.
  - The pressure in T = P D/2 is the midpoint pressure of the compartment, the one the control diameters are
    defined with (82.5 and 55 mmHg reproduce 65.2 and 14.8 um).
  - The tissue sleeve around each oxygen delivering segment keeps its control cross section when the vessel dilates,
    so oxygen consumption per segment length is fixed. With r_t = r + d recomputed from the current radius the
    metabolic factors at 150:50 fall 5 to 7 % below the table.
  - Saturation cannot fall below zero: consumption stops where it reaches zero (S = 0 further on). In Table 3 zero
    saturation is reached only where the metabolic response is frozen (A = 0.5 at 50 and 80 mmHg, myogenic and
    myogenic with shear at 50 mmHg), where S_CR does not enter the tone; with the metabolic response active the
    venous saturation stays at 0.30 or above, so the table does not test this choice.
  - Time constants tau_d = 1 s, tau_a = 60 s (Arciero 2008 Table 1); they do not change a steady state, and every
    Table 3 case is steady.
  - Every Table 3 case is a jump from the control state. Between about 35 and 185 mmHg this agrees with walking the
    pressure in small steps; outside it does not (at 200 mmHg with all mechanisms a jump gives 5.56 times control flow,
    the stepped curve 2.02, as in Carlson 2008 Fig. 2A), so `solve` takes a starting state.

Units: CGS (dyn, cm, s; viscosity in poise); diameters in cm except inside `viscosity`, whose published formula takes
um. Oxygen demand in cm^3 O2 per 100 cm^3 tissue per min as printed; ATP concentration in uM, S_CR in uM cm.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq

from .wall import MECHANISMS, MMHG, Control, Relaxation, Wall, equilibrium_diameter, relax

UM = 1e-4
"""One micrometre in cm."""

M0_CONTROL = 8.28
"""Control oxygen demand, cm^3 O2 / 100 cm^3 / min (Arciero 2008)."""

L0 = 1.0
"""Length constant of the conducted response, cm."""

PER_100_PER_MIN = 6000.0
"""Divide a rate per 100 cm^3 of tissue per min by this to get it per cm^3 per s (100 cm^3 x 60 s/min)."""

WALL_2008 = Wall(
    d0=np.array([156.49, 38.99]) * UM,
    c_pass=np.array([1042.99, 259.90]),
    c_pass_prime=np.array([8.293, 11.467]),
    c_act=np.array([1596.3, 274.193]),
    c_act_prime=np.array([0.6804, 0.750]),
    c_act_dprime=np.array([0.2905, 0.384]),
    c_myo=np.array([0.0101, 0.0359]),
    c_shear=np.array([0.0258, 0.0258]),
    c_meta=np.array([30.0, 30.0]),
    c_tone=np.zeros(2),
)
"""Carlson 2008 Table 1 for LA and SA (C_meta in 1/(uM cm)); c_tone is set by `control_state`."""

_TAU = np.array([55.0, 55.0, 55.0, 55.0, 10.0, 10.0, 10.0])
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(16)


@dataclass(frozen=True)
class ControlState:
    """Control state of the seven compartments A, LA, SA, C, SV, LV, V (arrays of shape (7,)).

    d: diameter (cm). n: number of parallel segments. length (cm). mu: viscosity (poise). resistance: compartment
    resistance (dyn s/cm^5). sleeve: tissue cross section supplied per segment, pi((r + w)^2 - r^2) (cm^2; 0 in the
    venous compartments). p_in, p_out: inlet and venous pressure (dyn/cm^2). q_tot: flow (cm^3/s). tissue_width: w
    (cm). perfusion: cm^3 blood / 100 cm^3 tissue / min. s_cr: conducted response at LA, SA (uM cm). wall, control:
    wall parameters and control values of LA and SA for `wall.relax`.
    """

    d: np.ndarray
    n: np.ndarray
    length: np.ndarray
    mu: np.ndarray
    resistance: np.ndarray
    sleeve: np.ndarray
    p_in: float
    p_out: float
    q_tot: float
    tissue_width: float
    perfusion: float
    s_cr: np.ndarray
    wall: Wall
    control: Control


def viscosity(d: np.ndarray) -> np.ndarray:
    """Apparent blood viscosity (poise) in vessels of diameter d (cm): in vivo law of Pries et al. 1994 (Circ Res
    75:904) at discharge hematocrit 0.40 and plasma viscosity 1 cP. The published formula takes d in um."""
    x = d / UM
    mu45 = 6.0 * np.exp(-0.085 * x) + 3.2 - 2.44 * np.exp(-0.06 * x**0.645)
    c = (0.8 + np.exp(-0.075 * x)) * (-1.0 + 1.0 / (1.0 + 1e-11 * x**12)) + 1.0 / (1.0 + 1e-11 * x**12)
    f = (x / (x - 1.1)) ** 2
    return 0.01 * f * (1.0 + (mu45 - 1.0) * ((0.6**c - 1.0) / (0.55**c - 1.0)) * f)


def conducted_response(
    d: np.ndarray, n: np.ndarray, length: np.ndarray, sleeve: np.ndarray, q_tot: float, m0: float
) -> tuple[np.ndarray, float]:
    """Conducted response S_CR (uM cm) at the midpoints of LA and SA, and the saturation leaving the capillaries.

    d (cm), n, length (cm), sleeve (cm^2): per compartment, shape (7,); q_tot (cm^3/s); m0: oxygen demand
    (cm^3 O2 / 100 cm^3 / min). Arciero 2008 Eqs. 2-8: saturation starts at 0.97 and falls linearly by consumption
    m0 * sleeve per segment length (floored at zero); plasma ATP starts at 0.5 uM and follows
    (1 - H_D) Q dC/dx = (pi/4) D^2 H_T R0 (1 - R1 S) - k_d pi D C, solved in closed form piece by piece.
    """
    c0, h_d, h_t, r0, r1, k_d = 0.5, 0.4, 0.3, 1.4, 0.891, 2e-4  # R0 in uM/s (1.4e-9 mol s^-1 cm^-3)
    pieces = []  # (start, length, diameter, flow per segment, saturation at start, its slope)
    x, s = 0.0, 0.97
    for j in range(6):  # A to LV; the vein lies beyond the end of the integral
        q = q_tot / n[j]
        slope = -m0 / PER_100_PER_MIN * sleeve[j] / (q * c0 * h_d)
        for part in [length[j] / 2.0] * 2 if j in (1, 2) else [length[j]]:
            if slope < 0.0 and s + slope * part < 0.0:
                zero = -s / slope
                pieces += [(x, zero, d[j], q, s, slope), (x + zero, part - zero, d[j], q, 0.0, 0.0)]
            else:
                pieces.append((x, part, d[j], q, s, slope))
            s = max(s + slope * part, 0.0)
            x += part
    conc = 0.5
    starts, integrals = [], []
    for x0, part, dj, q, s0, slope in pieces:
        k = (1.0 - h_d) * q
        g = k_d * np.pi * dj / k
        release = np.pi / 4.0 * dj**2 * h_t * r0 / k
        beta = -release * r1 * slope / g
        alpha = (release * (1.0 - r1 * s0) - beta) / g
        y = 0.5 * part * (_GAUSS_X + 1.0)
        c_y = alpha + beta * y + (conc - alpha) * np.exp(-g * y)
        starts.append(x0)
        integrals.append(0.5 * part * np.sum(_GAUSS_W * np.exp(-(x0 + y) / L0) * c_y))
        conc = alpha + beta * part + (conc - alpha) * np.exp(-g * part)
    starts, integrals = np.array(starts), np.array(integrals)
    mids = np.array([length[0] + length[1] / 2.0, length[0] + length[1] + length[2] / 2.0])
    s_cr = np.array([np.exp(m / L0) * integrals[starts >= m - 1e-12].sum() for m in mids])
    return s_cr, s


def control_state(wall: Wall = WALL_2008) -> ControlState:
    """Control state of Arciero 2008 Table 2, built from its specified values (see the module docstring), with the
    wall parameters of LA and SA (default Carlson 2008 Table 1; c_tone is replaced by the computed constants)."""
    p_in = 100.0 * MMHG
    dp = np.zeros(7)
    dp[:4] = np.array([10.0, 15.0, 40.0, 15.0]) * MMHG
    p_mid = p_in - np.array([dp[0] + dp[1] / 2.0, dp[0] + dp[1] + dp[2] / 2.0])
    d, n, length = np.zeros(7), np.ones(7), np.zeros(7)
    d[1:3] = equilibrium_diameter(p_mid, np.full(2, 0.5), wall)
    d[3] = 6.0 * UM
    q_tot = _TAU[1] * np.pi * d[1] ** 3 / (32.0 * viscosity(d[1]))
    length[0] = 0.61
    d[0] = 4.0 * _TAU[0] * length[0] / dp[0]
    for j in (1, 2, 3):
        length[j] = dp[j] * d[j] / (4.0 * _TAU[j])
    for j in (0, 2, 3):
        n[j] = q_tot / (_TAU[j] * np.pi * d[j] ** 3 / (32.0 * viscosity(d[j])))
    for v, a in ((4, 2), (5, 1), (6, 0)):
        n[v], length[v] = n[a], length[a]
        q = q_tot / n[v]
        d[v] = brentq(lambda x, q=q, v=v: 32.0 * viscosity(x) * q / (np.pi * x**3) - _TAU[v], 2.0 * UM, 1e3 * UM)
        dp[v] = 4.0 * _TAU[v] * length[v] / d[v]
    delivering = np.arange(7) <= 3

    def tissue_volume(w: float) -> float:
        """Tissue volume per large arteriole (cm^3) for tissue width w (cm) around delivering segments."""
        return float(np.sum(np.pi * (d / 2.0 + w * delivering) ** 2 * n * length))

    width = brentq(lambda w: n[3] * length[3] / tissue_volume(w) - 5e4, 0.0, 1e-1, xtol=1e-14)  # 500 per mm^2
    sleeve = np.pi * ((d / 2.0 + width) ** 2 - (d / 2.0) ** 2) * delivering
    s_cr, _ = conducted_response(d, n, length, sleeve, q_tot, M0_CONTROL)
    t = p_mid * d[1:3] / 2.0
    wall = replace(wall, c_tone=wall.c_meta * s_cr + wall.c_shear * _TAU[1:3] - wall.c_myo * t)
    return ControlState(
        d=d,
        n=n,
        length=length,
        mu=viscosity(d),
        resistance=dp / q_tot,
        sleeve=sleeve,
        p_in=p_in,
        p_out=p_in - dp.sum(),
        q_tot=q_tot,
        tissue_width=width,
        perfusion=q_tot / tissue_volume(width) * PER_100_PER_MIN,
        s_cr=s_cr,
        wall=wall,
        control=Control(d=d[1:3], t=t, tau=_TAU[1:3], s_meta=s_cr),
    )


def solve(
    state: ControlState,
    p_a: float,
    m0: float = M0_CONTROL,
    active: frozenset[str] = MECHANISMS,
    reg: float = 1.0,
    tau_d: float = 1.0,
    tau_a: float = 60.0,
    start: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[float, Relaxation]:
    """Regulated state for arterial pressure p_a (dyn/cm^2), oxygen demand m0 (cm^3 O2 / 100 cm^3 / min), the set of
    active mechanisms and capacity reg, integrated in time with time constants tau_d, tau_a (s) from `start`
    (diameters in cm and activations of LA and SA; default the control state). The result belongs to its starting
    state (several stable states exist, for example at A = 0.5 and 150 mmHg): walk a pressure curve in small steps,
    each started from the previous result. Returns the total flow (cm^3/s; for an oscillating state its mean with the
    weights of the relaxation) and the relaxation of LA and SA. Raises ValueError if p_a is not finite and above the
    venous pressure or m0 is not finite and non-negative, RuntimeError as `wall.relax` (for example when a vessel
    closes)."""
    if not state.p_out < p_a < np.inf:  # also rejects a non-number
        raise ValueError(f"arterial pressure {p_a / MMHG:.2f} mmHg is not finite and above the venous pressure")
    if not 0.0 <= m0 < np.inf:
        raise ValueError(f"oxygen demand {m0} is not finite and non-negative")
    seg = slice(1, 3)
    d_start, a_start = start if start is not None else (state.d[seg], np.full(2, 0.5))

    def flow(d_reg: np.ndarray) -> tuple[float, np.ndarray]:
        """Total flow (cm^3/s) and resistances (dyn s/cm^5, shape (7,)) for LA and SA diameters d_reg (cm)."""
        r = state.resistance.copy()
        r[seg] = 128.0 * state.length[seg] * state.mu[seg] / (np.pi * state.n[seg] * d_reg**4)
        return (p_a - state.p_out) / r.sum(), r

    def environment(d_reg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Midpoint pressure, wall shear stress and S_CR in LA and SA for their diameters d_reg (cm)."""
        q, r = flow(d_reg)
        p = p_a - q * np.array([r[0] + r[1] / 2.0, r[0] + r[1] + r[2] / 2.0])
        tau = 32.0 * state.mu[seg] * q / (state.n[seg] * np.pi * d_reg**3)
        d = state.d.copy()
        d[seg] = d_reg
        s_cr, _ = conducted_response(d, state.n, state.length, state.sleeve, q, m0)
        return p, tau, s_cr

    result = relax(d_start, a_start, environment, state.wall, state.control, active, reg, 0.0, tau_d, tau_a)
    return float(result.weights @ np.array([flow(d)[0] for d in result.d_t])), result
