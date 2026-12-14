"""Flow regulation on a branching network (spec docs/autoregulation_spec.md section 7): the wall model of wall.py on
every regulating segment of a tree folder written by scripts/set_end_boundaries.py.

The folder as written is the control state: pressure inlets, at every outlet a fixed end conductance to the venous
pressure (end_boundaries.csv, it does not regulate), imaged diameters, activation 0.5, outside pressure P_out. A
segment's conductance follows netflow's own law (Poiseuille with the apparent viscosity of NetFlowV2/viscor.cpp at the
constant hematocrit of RheolParams.dat; phase separation off, so the network is linear for given diameters), here in
float64: netflow computes it in float32, so the two agree to about 1e-6, not better (see `control_state`). Segment
pressure: the mean of its node pressures; wall shear stress tau = 32 mu Q / (pi D^3).

Wall parameters per segment are the diameter fits of spec section 2 at the segment's D0, the root of
T_cs = T_pass(D_cs; D0) + 0.5 T_act_max(D_cs; D0). A segment regulates if and only if it has exactly one root for D0
in 5 to 205 um, the root lies in 13 to 151 um (the range of the fits) and its control state is stable at fixed
activation; every other segment (the wide trunks among them) keeps its control diameter.

Steady states are reached by integrating the wall equations in time from a known state (explicit Runge-Kutta, one
sparse flow solve per evaluation, no Jacobian), never by a root solve; a curve over pressure is walked in small steps.

Units of this module's interface: diameters and lengths um, pressures mmHg, flows nl/min, shear stress dyn/cm^2,
metabolic signal cm (C_meta = 1000 per cm). Wall and Control hold CGS values as in wall.py.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import netflow
import numpy as np
from scipy.integrate import RK45
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix, diags, identity
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from .wall import MECHANISMS, MMHG, Control, Wall, rates, wall_tension

UM = 1e-4
"""One um in cm."""

D0_RANGE_UM = (5.0, 205.0)
"""Search range of D0; C''_act of the fits reaches zero at 211 um."""

D0_FIT_UM = (13.0, 151.0)
"""D0 range in which a segment may regulate (the vessels the fits come from)."""

L0_CM = 1.0
"""Length constant of the conducted metabolic signal."""

P0_MMHG = 10.0
"""Tension at which the local metabolic signal is one half."""

CLOSED = 1e-3
"""A segment whose diameter falls below this fraction of its control value closes (RuntimeError)."""

WINDOW_SAMPLES = 256
"""Samples per window over which a state that does not settle is averaged."""

RTOL, ATOL = 1e-9, 1e-12
"""Tolerances of the explicit integrator on y = (ln(D / D_cs), A)."""


@dataclass(frozen=True)
class ControlNetwork:
    """Control state of a tree folder, everything `solve`, `metabolic_signal` and `write_network` need.

    folder: The source folder. segment_name, node_name: names in Network.dat order. ends: (nseg, 2) node indices
    (start, end) of every segment. length_um: segment lengths (netflow's own, from one run of the folder).
    d_cs_um: control diameters. rheology: the folder's RheolParams (viscosity law and hematocrit).
    inlets, outlets: node indices; end_conductance: (n_outlets,) nl/min/mmHg; p_cs_mmhg: control inlet pressure;
    p_venous_mmhg: pressure behind the end conductances; p_out_mmhg: pressure outside the wall.
    node_pressure, segment_pressure (mmHg), flow (nl/min, positive from start to end node), shear (dyn/cm^2),
    inflow (nl/min per inlet): the control solution. d0_um: D0 per segment (NaN unless exactly one root);
    roots: number of roots per segment; stable: control state stable at fixed activation (False without one root);
    regulating: mask of regulating segments; wall, control: their Wall and Control (CGS); s_meta: control metabolic
    signal per segment (cm). upstream, downstream: node indices per segment along the control flow. system: private
    sparse flow system and conduction operator of the metabolic signal (None where a node has two upstream segments).
    """

    folder: Path
    segment_name: np.ndarray
    node_name: np.ndarray
    ends: np.ndarray
    length_um: np.ndarray
    d_cs_um: np.ndarray
    rheology: netflow.RheolParams
    inlets: np.ndarray
    outlets: np.ndarray
    end_conductance: np.ndarray
    p_cs_mmhg: float
    p_venous_mmhg: float
    p_out_mmhg: float
    node_pressure: np.ndarray
    segment_pressure: np.ndarray
    flow: np.ndarray
    shear: np.ndarray
    inflow: np.ndarray
    d0_um: np.ndarray
    roots: np.ndarray
    stable: np.ndarray
    regulating: np.ndarray
    wall: Wall
    control: Control
    s_meta: np.ndarray
    upstream: np.ndarray
    downstream: np.ndarray
    system: dict


@dataclass(frozen=True)
class NetworkState:
    """A state of the network at one inlet pressure (all arrays over all segments, or nodes, or inlets).

    inlet_pressure_mmhg, active, reg: the conditions. d_um, a: diameters and activations (control diameter and 0.5
    where a segment does not regulate). node_pressure, segment_pressure (mmHg), flow (nl/min, start to end node),
    shear (dyn/cm^2), inflow (nl/min per inlet). residual_tension (largest |T - T_total| / T_cs) and
    residual_activation (largest |A_total - A|), over the regulating segments at the last instant. steady: both below
    the tolerance; otherwise every array is the Hann-weighted time average over the last window and amplitude is the
    largest peak-to-peak amplitude of D / D_cs in it (0 when steady). time_s: model time integrated; evaluations:
    sparse flow solves; seconds: wall-clock time of the call. s_meta: metabolic signal per segment (cm) at the state
    (the fixed signal of the call, or the Feedback's value at the state's diameters and flows; for a state that did
    not settle, at the mean diameters and flows).
    """

    inlet_pressure_mmhg: float
    active: frozenset
    reg: float
    d_um: np.ndarray
    a: np.ndarray
    node_pressure: np.ndarray
    segment_pressure: np.ndarray
    flow: np.ndarray
    shear: np.ndarray
    inflow: np.ndarray
    residual_tension: float
    residual_activation: float
    steady: bool
    amplitude: float
    time_s: float
    evaluations: int
    seconds: float
    s_meta: np.ndarray


def viscosity(d_um: np.ndarray, rheology: netflow.RheolParams) -> np.ndarray:
    """Apparent viscosity (cP) of netflow for diameters d_um at the constant hematocrit (NetFlowV2/viscor.cpp in
    float64; the constant viscosity where the law is switched off).

    Args:
        d_um: Diameters (um).
        rheology: Rheology of the folder (phase separation off).

    Returns:
        Viscosity in cP, shape of d_um.
    """
    if not rheology.varyviscosity:
        return np.full(np.shape(d_um), float(rheology.constvisc))
    c1, c2, c3, c4 = rheology.cpar
    v1, v2, v3, v4, v5, v6 = rheology.viscpar
    d = np.asarray(d_um, dtype=float) * (92.0 / rheology.mcv) ** 0.33333  # mean cell volume correction as netflow
    shape = 1.0 / (1.0 + 10.0**c3 * d**c4)
    c = (c1 + np.exp(c2 * d)) * (shape - 1.0) + shape
    eta45 = v1 * np.exp(v2 * d) + v3 + v4 * np.exp(v5 * d**v6)
    hd_factor = ((1.0 - rheology.consthd) ** c - 1.0) / ((1.0 - 0.45) ** c - 1.0)
    wall_factor = (d / (d - rheology.optw)) ** 2
    return (1.0 + (eta45 - 1.0) * hd_factor * wall_factor) * wall_factor * rheology.vplas


def _flow(net: ControlNetwork, d_um: np.ndarray, inlet_pressure: float) -> tuple[np.ndarray, ...]:
    """One sparse flow solve: the network at diameters d_um with every inlet at inlet_pressure.

    Args:
        net: The control network (structure, lengths, rheology, end conductances).
        d_um: (nseg,) diameters (um).
        inlet_pressure: Inlet pressure (mmHg).

    Returns:
        Node pressures, segment pressures (mmHg), flows (nl/min, start to end), shear stress (dyn/cm^2) and inflow
        per inlet (nl/min).
    """
    s = net.system
    mu = viscosity(d_um, net.rheology)
    cond = s["factor"] * d_um**4 / net.length_um / mu
    values = np.concatenate([cond[s["entry_segment"]] * s["entry_sign"], net.end_conductance])
    matrix = csc_matrix((np.bincount(s["slot"], values, s["nnz"]), s["indices"], s["indptr"]), shape=s["shape"])
    rhs = np.bincount(s["rhs_row"], cond[s["rhs_segment"]] * inlet_pressure, s["shape"][0]) + s["rhs_venous"]
    node_p = np.full(len(net.node_name), float(inlet_pressure))
    node_p[s["free"]] = splu(matrix, permc_spec="MMD_AT_PLUS_A").solve(rhs)
    a, b = net.ends.T
    q = cond * (node_p[a] - node_p[b])
    shear = 32.0 * mu * 0.01 * np.abs(q) * (1e-6 / 60.0) / (np.pi * (d_um * UM) ** 3)
    out = np.bincount(a, q, len(node_p)) - np.bincount(b, q, len(node_p))
    if not (np.isfinite(node_p).all() and np.isfinite(q).all()):
        raise RuntimeError("the flow solve gave non-finite pressures or flows")
    return node_p, 0.5 * (node_p[a] + node_p[b]), q, shear, out[net.inlets]


def _fits(d0_um: np.ndarray) -> Wall:
    """Wall parameters of the diameter fits of spec section 2 at D0 (um), CGS, c_tone zero.

    Args:
        d0_um: D0 per vessel (um), any shape.

    Returns:
        The Wall (fields broadcast to the shape of d0_um).
    """
    ones = np.ones_like(d0_um)
    return Wall(
        d0=d0_um * UM,
        c_pass=1.67 * d0_um,
        c_pass_prime=-0.027 * d0_um + 12.52,
        c_act=1.30 * d0_um**1.48,
        c_act_prime=-0.00146 * d0_um + 1.13,
        c_act_dprime=-0.00146 * d0_um + 0.308,
        c_myo=1.37 / d0_um,
        c_shear=0.0258 * ones,
        c_meta=1000.0 * ones,
        c_tone=0.0 * ones,
    )


def control_state(folder: str | Path, p_out_mmhg: float = 4.0, s_meta: np.ndarray | None = None) -> ControlNetwork:
    """Read a folder written by scripts/set_end_boundaries.py as the control state (spec section 7.1).

    The conductance law is `viscosity` with netflow's lengths and factor; netflow itself rounds diameters, lengths
    and the viscosity to float32, so its conductances differ from this law by up to about 1e-6 (relative).

    Args:
        folder: Folder with Network.dat, RheolParams.dat, end_boundaries.csv and end_boundaries.json.
        p_out_mmhg: Pressure outside the vessel wall (mmHg).
        s_meta: Control metabolic signal per segment (cm); None: zero. It sets C_tone, so that a later `solve` with
            the same signal has no metabolic stimulus.

    Returns:
        The ControlNetwork.

    Raises:
        ValueError: If a file is missing or inconsistent, phase separation is on, the inlets do not share one
            pressure, a pressure or the signal is not finite, or a part of the network is not a tree.
    """
    folder = Path(folder)
    for name in ("Network.dat", "RheolParams.dat", "end_boundaries.csv", "end_boundaries.json"):
        if not (folder / name).is_file():
            raise ValueError(f"{folder / name} is missing (not a folder of scripts/set_end_boundaries.py)")
    if not np.isfinite(p_out_mmhg):
        raise ValueError(f"outside pressure must be finite, not {p_out_mmhg}")
    network = netflow.Network.from_file(folder / "Network.dat")
    rheology = netflow.RheolParams.from_file(folder / "RheolParams.dat")
    if rheology.phaseseparation:
        raise ValueError("phase separation is on: the conductances would depend on the flows (not supported)")
    p_venous = float(json.loads((folder / "end_boundaries.json").read_text(encoding="utf-8"))["venous_pressure_mmhg"])
    node_name = np.asarray(network.nodname, dtype=np.int64)
    order = np.argsort(node_name)
    index = {int(n): i for i, n in enumerate(node_name)}
    ends = order[np.searchsorted(node_name[order], np.asarray(network.segnodname, dtype=np.int64))]
    n, nseg = len(node_name), len(ends)
    if nseg != n - connected_components(coo_matrix((np.ones(nseg), tuple(ends.T)), shape=(n, n)))[0]:
        raise ValueError(f"{folder / 'Network.dat'}: the network is not a set of trees")
    pressure_bc = np.asarray(network.bctyp) == 0
    inlets = np.array([index[int(v)] for v in np.asarray(network.bcnodname)[pressure_bc]])
    inlet_p = np.asarray(network.bcprfl, dtype=float)[pressure_bc]
    if len(inlets) == 0 or not np.all(inlet_p == inlet_p[0]) or not inlet_p[0] > p_venous:
        raise ValueError(f"the inlets must share one pressure above the venous {p_venous} mmHg, not {inlet_p}")
    with open(folder / "end_boundaries.csv", encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["kind"] == "outlet"]
    outlets = np.array([index[int(r["node"])] for r in rows])
    g = np.array([float(r["conductance_nl_min_mmhg"]) for r in rows])
    if len(outlets) == 0 or not (np.isfinite(g).all() and (g > 0).all()):
        raise ValueError(f"{folder / 'end_boundaries.csv'}: no outlets or a conductance not positive and finite")

    reference = netflow.simulate(network, rheology, solver="direct")

    # sparse system for the pressures of the nodes that are not inlets: fixed pattern, values summed into slots
    row = np.full(n, -1)
    free = np.setdiff1d(np.arange(n), inlets)
    row[free] = np.arange(len(free))
    a, b = ends.T
    rows, cols = row[np.concatenate([a, b, a, b])], row[np.concatenate([a, b, b, a])]
    segment = np.tile(np.arange(nseg), 4)
    sign = np.repeat([1.0, 1.0, -1.0, -1.0], nseg)
    keep = (rows >= 0) & (cols >= 0)
    to_inlet = (rows >= 0) & (cols < 0)
    keys = np.concatenate([cols[keep], row[outlets]]) * len(free) + np.concatenate([rows[keep], row[outlets]])
    unique, slot = np.unique(keys, return_inverse=True)
    system = {
        "free": free,
        "shape": (len(free), len(free)),
        "entry_segment": segment[keep],
        "entry_sign": sign[keep],
        "slot": slot,
        "nnz": len(unique),
        "indices": unique % len(free),
        "indptr": np.searchsorted(unique // len(free), np.arange(len(free) + 1)),
        "rhs_row": rows[to_inlet],
        "rhs_segment": segment[to_inlet],
        "rhs_venous": np.bincount(row[outlets], g * p_venous, len(free)),
        "factor": np.pi * 1333.0 / 128.0 / 0.01 * 60.0 / 1e6,  # netflow's facfp: nl/min/mmHg from um and cP
    }
    d_cs = np.asarray(network.diam, dtype=float)
    net = ControlNetwork(
        folder=folder.resolve(),
        segment_name=np.asarray(network.segname, dtype=np.int64),
        node_name=node_name,
        ends=ends,
        length_um=np.asarray(reference.lseg, dtype=float),
        d_cs_um=d_cs,
        rheology=rheology,
        inlets=inlets,
        outlets=outlets,
        end_conductance=g,
        p_cs_mmhg=float(inlet_p[0]),
        p_venous_mmhg=p_venous,
        p_out_mmhg=float(p_out_mmhg),
        **{k: np.zeros(0) for k in ("node_pressure", "segment_pressure", "flow", "shear", "inflow")},
        **{k: np.zeros(0) for k in ("d0_um", "roots", "stable", "regulating", "s_meta", "upstream", "downstream")},
        wall=_fits(np.zeros(0)),
        control=Control(*(np.zeros(0),) * 4),
        system=system,
    )
    node_p, seg_p, q, shear, inflow = _flow(net, d_cs, float(inlet_p[0]))

    # D0: roots of T_cs = T_pass + 0.5 T_act_max on a grid of D0, then bisection where there is exactly one
    t_cs = (seg_p - p_out_mmhg) * MMHG * d_cs * UM / 2.0
    grid = np.linspace(*D0_RANGE_UM, 2001)

    def excess(d0: np.ndarray) -> np.ndarray:
        """Wall tension at the control diameter and activation 0.5 minus T_cs, for D0 (um) of shape (k, nseg)."""
        with np.errstate(over="ignore"):  # D_cs / D0 up to 140 on the grid: the passive tension is inf there
            return wall_tension(d_cs * UM, 0.5, _fits(d0)) - t_cs

    f = np.vstack([excess(np.broadcast_to(chunk[:, None], (len(chunk), nseg))) for chunk in np.split(grid, 29)])
    crossing = np.signbit(f[:-1]) != np.signbit(f[1:])
    roots = crossing.sum(axis=0)
    one = roots == 1
    k = np.argmax(crossing, axis=0)
    lo, hi = grid[k], grid[k + 1]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        same = np.signbit(excess(mid[None])[0]) == np.signbit(excess(lo[None])[0])
        lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
    d0 = np.where(one, 0.5 * (lo + hi), np.nan)
    d0_safe = np.where(one, d0, 100.0)
    step = 1e-6 * d_cs * UM
    balance = [
        (seg_p - p_out_mmhg) * MMHG * x / 2 - wall_tension(x, 0.5, _fits(d0_safe))
        for x in (d_cs * UM - step, d_cs * UM + step)
    ]
    stable = one & (balance[1] < balance[0])
    regulating = stable & (d0_safe >= D0_FIT_UM[0]) & (d0_safe <= D0_FIT_UM[1])

    s_meta = np.zeros(nseg) if s_meta is None else np.asarray(s_meta, dtype=float)
    if s_meta.shape != (nseg,) or not np.isfinite(s_meta).all():
        raise ValueError(f"the control signal must be {nseg} finite values")
    r = regulating
    wall = _fits(d0[r])
    control = Control(d=d_cs[r] * UM, t=t_cs[r], tau=shear[r], s_meta=s_meta[r])
    c_tone = -(wall.c_myo * control.t - wall.c_shear * control.tau - wall.c_meta * control.s_meta)
    upstream = np.where(q >= 0, ends[:, 0], ends[:, 1])
    downstream = np.where(q >= 0, ends[:, 1], ends[:, 0])

    # conduction of the metabolic signal: with u_s = (signal at the upstream end of s) d_s and every node the end of
    # at most one segment, u = decay (C u) + b, C[s, c] = 1 where c starts at the end of s (spec section 7.5)
    ratio = reference.lseg * UM / L0_CM
    ending = np.full(n, -1)
    ending[downstream] = np.arange(nseg)
    parent = ending[upstream]
    has_parent = parent >= 0
    children = csr_matrix((np.ones(has_parent.sum()), (parent[has_parent], np.flatnonzero(has_parent))), (nseg, nseg))
    single = np.bincount(downstream, minlength=n).max() <= 1
    system.update(
        decay=np.exp(-ratio),
        gain=-np.expm1(-ratio),
        average=-np.expm1(-ratio) / ratio,  # length average of exp(-x / L0) over the segment
        children=children,
        conduction=splu((identity(nseg) - diags(np.exp(-ratio)) @ children).tocsc()) if single else None,
        terminal=ending[outlets],
    )
    return dataclasses.replace(
        net,
        node_pressure=node_p,
        segment_pressure=seg_p,
        flow=q,
        shear=shear,
        inflow=inflow,
        d0_um=d0,
        roots=roots,
        stable=stable,
        regulating=regulating,
        wall=dataclasses.replace(wall, c_tone=c_tone),
        control=control,
        s_meta=s_meta,
        upstream=upstream,
        downstream=downstream,
    )


def solve(
    net: ControlNetwork,
    inlet_pressure_mmhg: float,
    *,
    active: frozenset[str] = MECHANISMS,
    reg: float = 1.0,
    s_meta: np.ndarray | Feedback | None = None,
    start: NetworkState | None = None,
    tau_d: float = 1.0,
    tau_a: float = 20.0,
    tol: float = 1e-7,
    max_windows: int = 10,
) -> NetworkState:
    """Steady state at one inlet pressure (every inlet), reached by integrating the wall equations in time.

    The unknowns y = (ln(D / D_cs), A) of the regulating segments are integrated with an explicit adaptive
    Runge-Kutta scheme (scipy RK45, rtol RTOL, atol ATOL, no Jacobian); every evaluation of the right-hand side is
    one sparse flow solve followed by `wall.rates`. The state is steady as soon as the largest |T - T_total| / T_cs
    and |A_total - A| are both below tol: at t = 0 (the start is returned at once, without a step) or after an
    accepted step. Stability is implied by having reached the
    state in time from `start`; it is not proven from eigenvalues (the Jacobian of 18,000 unknowns is not formed).
    The result belongs to its start: where several stable states exist, a curve must be walked (`walk`).

    Model time runs in windows of 20 max(tau_d, tau_a). A state that has not settled after max_windows windows is
    returned with steady False, every array being the Hann-weighted average over WINDOW_SAMPLES samples of the last
    window (one extra flow solve per sample) and amplitude the largest peak-to-peak amplitude of D / D_cs there.

    Args:
        net: The control network.
        inlet_pressure_mmhg: Pressure at every inlet; above the venous pressure.
        active: Mechanisms switched on (others frozen at their control value, wall.activation_target).
        reg: Capacity factor 0 to 1 (0: activation stays 0.5, the passive wall).
        s_meta: Metabolic signal per segment (cm), held fixed during the call; None: the control signal; or a
            Feedback, whose signal every evaluation computes from its own diameters and flow solve (a segment whose
            flow turns against its control direction is then a RuntimeError naming it).
        start: State to start from (an earlier result for this network); None: the control state.
        tau_d, tau_a: Time constants of diameter and activation (s).
        tol: Tolerance of both scaled residuals.
        max_windows: Windows of model time before a state counts as not settling.

    Returns:
        The NetworkState.

    Raises:
        ValueError: For a pressure that is not finite or not above the venous pressure, reg outside 0 to 1, an
            unknown mechanism, time constants, tolerance or window count not positive, or a signal or start of the
            wrong shape or not finite.
        RuntimeError: If a segment closes (diameter below CLOSED of its control value; the segment and time are
            named), a value becomes non-finite, or the integrator fails.
    """
    clock = time.perf_counter()
    p_in = float(inlet_pressure_mmhg)
    nseg, r = len(net.d_cs_um), net.regulating
    nreg = int(r.sum())
    if not (np.isfinite(p_in) and p_in > net.p_venous_mmhg):
        raise ValueError(f"inlet pressure must be finite and above {net.p_venous_mmhg} mmHg, not {p_in}")
    if not 0.0 <= reg <= 1.0:
        raise ValueError(f"reg must lie in 0 to 1, not {reg}")
    if not set(active) <= MECHANISMS:
        raise ValueError(f"unknown mechanisms {sorted(set(active) - MECHANISMS)} (known: {sorted(MECHANISMS)})")
    if not (tau_d > 0 and tau_a > 0 and tol > 0 and max_windows >= 1):
        raise ValueError("tau_d, tau_a, tol and max_windows must be positive")
    feedback = s_meta if isinstance(s_meta, Feedback) else None
    signal = None if feedback is not None else net.s_meta if s_meta is None else np.asarray(s_meta, dtype=float)
    if feedback is not None and feedback.net is not net:
        raise ValueError("the Feedback belongs to another network")
    if signal is not None and (signal.shape != (nseg,) or not np.isfinite(signal).all()):
        raise ValueError(f"s_meta must be {nseg} finite values")
    if start is None:
        y0 = np.concatenate([np.zeros(nreg), np.full(nreg, 0.5)])
    else:
        if start.d_um.shape != (nseg,) or not (np.isfinite(start.a).all() and (start.d_um > 0).all()):
            raise ValueError(f"start must hold {nseg} positive diameters and finite activations")
        y0 = np.concatenate([np.log(start.d_um[r] / net.d_cs_um[r]), start.a[r]])
    p_out = net.p_out_mmhg * MMHG
    wall, control = net.wall, net.control
    d_all = net.d_cs_um.copy()
    count = 0

    def evaluate(y: np.ndarray) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
        """Flow solve, signal and wall rates at y; returns the flow tuple of `_flow`, dy/dt and the signal."""
        nonlocal count
        d_all[r] = net.d_cs_um[r] * np.exp(y[:nreg])
        flow = _flow(net, d_all, p_in)
        count += 1
        here = signal
        if feedback is not None:
            turned = np.flatnonzero(np.signbit(flow[2]) != np.signbit(net.flow))
            if len(turned):
                raise RuntimeError(f"segment {net.segment_name[turned[0]]} flows against its control direction: the "
                                   "metabolic signal is undefined")  # fmt: skip
            here = feedback.signal(d_all, flow[2])
        d = d_all[r] * UM
        d_rate, a_rate = rates(d, y[nreg:], flow[1][r] * MMHG, flow[3][r], here[r], wall, control, active, reg,
                               p_out, tau_d, tau_a)  # fmt: skip
        dy = np.concatenate([d_rate / d, a_rate])
        if not np.isfinite(dy).all():
            raise RuntimeError(f"non-finite rates at inlet pressure {p_in} mmHg")
        return flow, dy, here

    def state(y: np.ndarray, solution: tuple, dy: np.ndarray, t: float, **fields) -> NetworkState:
        """The NetworkState at y with its flow solve, rates and signal (fields override arrays and flags)."""
        d, a = net.d_cs_um.copy(), np.full(nseg, 0.5)
        d[r], a[r] = net.d_cs_um[r] * np.exp(y[:nreg]), y[nreg:]
        res_t = float(np.max(np.abs(dy[:nreg]) * np.exp(y[:nreg]), initial=0.0)) * tau_d
        res_a = float(np.max(np.abs(dy[nreg:]), initial=0.0)) * tau_a
        keys = ("node_pressure", "segment_pressure", "flow", "shear", "inflow")
        values = {"d_um": d, "a": a, **dict(zip(keys, solution)), "steady": bool(res_t < tol and res_a < tol)}
        values.update({"amplitude": 0.0, **fields})
        return NetworkState(
            inlet_pressure_mmhg=p_in, active=frozenset(active), reg=float(reg), residual_tension=res_t,
            residual_activation=res_a, time_s=float(t), evaluations=count, seconds=time.perf_counter() - clock,
            **values,
        )  # fmt: skip

    flow, dy, here = evaluate(y0)
    first = state(y0, flow, dy, 0.0, s_meta=here)
    if first.steady or nreg == 0:
        return first
    window = 20.0 * max(tau_d, tau_a)
    sample_t = (np.arange(WINDOW_SAMPLES) + 0.5) / WINDOW_SAMPLES * window
    weight = np.sin(np.pi * (np.arange(WINDOW_SAMPLES) + 0.5) / WINDOW_SAMPLES) ** 2
    weight /= weight.sum()
    cached = {"y": y0, "flow": flow, "dy": dy, "s_meta": here}

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        """dy/dt for the integrator; keeps the last evaluation for the residual check."""
        flow, dy, here = evaluate(y)
        cached.update(y=y.copy(), flow=flow, dy=dy, s_meta=here)
        return dy

    solver = RK45(rhs, 0.0, y0, max_windows * window, rtol=RTOL, atol=ATOL)
    begin, j, sums, low, high = 0.0, 0, None, None, None
    while solver.status == "running":
        message = solver.step()
        if solver.status == "failed":
            raise RuntimeError(f"the integration failed at t = {solver.t:.6g} s: {message}")
        y, t = solver.y, solver.t
        if y[:nreg].min() < math.log(CLOSED):
            k = np.flatnonzero(r)[np.argmin(y[:nreg])]
            raise RuntimeError(
                f"segment {net.segment_name[k]} closes (diameter below {CLOSED:g} of its control value) at "
                f"t = {t:.6g} s, inlet pressure {p_in} mmHg"
            )
        if not np.array_equal(cached["y"], y):
            rhs(t, y)
        now = state(y, cached["flow"], cached["dy"], t, s_meta=cached["s_meta"])
        if now.steady:
            return now
        dense = solver.dense_output()
        while j < WINDOW_SAMPLES and begin + sample_t[j] <= t:
            ys = dense(begin + sample_t[j])
            sample, _, _ = evaluate(ys)
            x = np.exp(ys[:nreg])
            values = [d_all.copy(), np.concatenate([x, ys[nreg:]]), *sample]
            if sums is None:
                sums, low, high = [weight[j] * v for v in values], x, x
            else:
                sums = [s + weight[j] * v for s, v in zip(sums, values)]
                low, high = np.minimum(low, x), np.maximum(high, x)
            j += 1
            if j == WINDOW_SAMPLES and begin + window < solver.t_bound:  # not the last window
                begin, j, sums = begin + window, 0, None
    a = np.full(nseg, 0.5)
    a[r] = sums[1][nreg:]
    keys = ("d_um", "node_pressure", "segment_pressure", "flow", "shear", "inflow")
    mean = dict(zip(keys, [sums[0], *sums[2:]]))
    mean["s_meta"] = signal if feedback is None else feedback.signal(mean["d_um"], mean["flow"])
    return state(y, cached["flow"], cached["dy"], t, a=a, steady=False, amplitude=float(np.max(high - low)), **mean)


def walk(
    net: ControlNetwork,
    pressures: list[float],
    *,
    step_mmhg: float = 2.0,
    start: NetworkState | None = None,
    **options,
) -> list[NetworkState]:
    """States at the given inlet pressures, walked in order: from the start (default: the control state at the
    control pressure) to the first pressure, from there to the second, and so on, in equal steps of at most
    step_mmhg, each `solve` started from the previous state. A curve over pressure is always walked this way, never
    jumped: the state reached depends on the start where several stable states exist. A step that does not settle
    hands its averages on to the next.

    Args:
        net: The control network.
        pressures: Inlet pressures (mmHg) in the order to visit them.
        step_mmhg: Largest pressure step.
        start: State to start from; None: the control state.
        **options: Further arguments of `solve` (active, reg, s_meta, tau_d, tau_a, tol, max_windows).

    Returns:
        The states at the given pressures.

    Raises:
        ValueError: If step_mmhg is not positive and finite; as `solve` otherwise.
        RuntimeError: As `solve`.
    """
    if not 0 < step_mmhg < np.inf:
        raise ValueError(f"the pressure step must be positive and finite, not {step_mmhg}")
    current = start
    pressure = net.p_cs_mmhg if start is None else start.inlet_pressure_mmhg
    states = []
    for target in pressures:
        steps = max(1, math.ceil(abs(target - pressure) / step_mmhg - 1e-9))
        for k in range(1, steps + 1):
            current = solve(net, pressure + (target - pressure) * k / steps, start=current, **options)
        pressure = target
        states.append(current)
    return states


def _tips(
    net: ControlNetwork,
    segment_po2: np.ndarray,
    tip_node: np.ndarray,
    tip_po2_in: np.ndarray,
    tip_po2_venous: np.ndarray,
    capillary_length_um: float,
    p50: float | None,
    hill: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Check an oxygen run's arrays and give the local signal per segment and the entering and venous Hill saturation
    per outlet (an outlet without territory, or with NaN entering tension, takes its segment's PO2 for both; one with
    a NaN venous tension its entering tension for both).

    Args:
        net: The control network.
        segment_po2: (nseg,) blood PO2 per segment (mmHg).
        tip_node, tip_po2_in, tip_po2_venous: The run's tips (node indices) and their tensions (mmHg).
        capillary_length_um: Length of the capillary path (checked only).
        p50, hill: Hill curve; None: the values of scripts/oxygen_defaults.py.

    Returns:
        s_loc (nseg,), sat_in and sat_venous (per outlet of net.outlets), p50, hill.

    Raises:
        ValueError: For arrays of the wrong shape, a segment PO2 not finite or negative, a negative tip tension, a
            tip that is not an outlet, a capillary length that is not positive and finite, or a network where a node
            ends two segments.
    """
    if p50 is None or hill is None:
        from scripts.oxygen_defaults import NERVE_PARAMS

        p50 = NERVE_PARAMS.p50 if p50 is None else p50
        hill = NERVE_PARAMS.fn if hill is None else hill
    nseg = len(net.d_cs_um)
    segment_po2 = np.asarray(segment_po2, dtype=float)
    tip_node = np.asarray(tip_node, dtype=np.int64)
    tips = [np.asarray(v, dtype=float) for v in (tip_po2_in, tip_po2_venous)]
    if segment_po2.shape != (nseg,) or any(v.shape != tip_node.shape for v in tips):
        raise ValueError(f"segment_po2 must have {nseg} values, the tip arrays one per tip node")
    if not (np.isfinite(segment_po2).all() and (segment_po2 >= 0).all()):
        raise ValueError("segment_po2 must be finite and not negative for every segment")
    if any((v < 0).any() for v in tips):
        raise ValueError("a tip tension is negative")
    if not 0 < capillary_length_um < np.inf:
        raise ValueError(f"capillary length must be positive and finite, not {capillary_length_um}")
    if net.system["conduction"] is None:
        raise ValueError("a node is the end of two segments (two inlets in one tree): the conduction is undefined")
    outlet_row = np.full(len(net.node_name), -1)
    outlet_row[net.outlets] = np.arange(len(net.outlets))
    if len(tip_node) and (tip_node.min() < 0 or tip_node.max() >= len(outlet_row) or (outlet_row[tip_node] < 0).any()):
        raise ValueError("every tip node must be an outlet of the network")
    entering = segment_po2[net.system["terminal"]]
    venous = entering.copy()
    has = np.isfinite(tips[0])
    entering[outlet_row[tip_node[has]]] = tips[0][has]
    venous[outlet_row[tip_node]] = np.where(np.isfinite(tips[1]) & has, tips[1], entering[outlet_row[tip_node]])
    sat_in, sat_venous = (p**hill / (p**hill + p50**hill) for p in (entering, venous))
    return P0_MMHG / (P0_MMHG + segment_po2), sat_in, sat_venous, float(p50), float(hill)


def _conduct(
    net: ControlNetwork,
    d_um: np.ndarray,
    s_loc: np.ndarray,
    sat_in: np.ndarray,
    sat_venous: np.ndarray,
    capillary_length_um: float,
    p50: float,
    hill: float,
) -> np.ndarray:
    """The conducted signal per segment (cm) at diameters d_um: the capillary path signal T of every outlet (64-point
    Gauss-Legendre in t with y = L_C (1 - t^3), saturation linear from sat_in to sat_venous; about 1e-15 even with a
    venous saturation of 0), then one solve of (I - diag(decay) C) u = b with
    b_s = (s_loc L0 gain + [s ends at an outlet] T decay) d_s (see control_state), down_s = (C u)_s / d_s (T at an
    outlet) and signal_s = down_s average_s + s_loc_s L0 (1 - average_s).

    Args:
        net: The control network (its conduction operator must exist).
        d_um: (nseg,) diameters (um).
        s_loc: (nseg,) local signal P0 / (P0 + PO2).
        sat_in, sat_venous: Saturation at the start and the end of every outlet's capillary path.
        capillary_length_um: Path length.
        p50, hill: Hill curve.

    Returns:
        (nseg,) signal in cm.
    """
    s = net.system
    x, w = np.polynomial.legendre.leggauss(64)
    t, length = 0.5 * (x + 1.0), capillary_length_um * UM
    y = length * (1.0 - t**3)  # graded towards the venous end, where PO2 ~ S^(1/hill) is not smooth at S = 0
    sat = sat_in[:, None] + (sat_venous - sat_in)[:, None] * (y / length)[None]
    with np.errstate(divide="ignore"):
        po2 = p50 * (sat / (1.0 - sat)) ** (1.0 / hill)
    path = (P0_MMHG / (P0_MMHG + po2) * np.exp(-y / L0_CM)) @ (1.5 * length * t**2 * w)
    t = s["terminal"]
    b = s_loc * L0_CM * s["gain"] * d_um
    b[t] += path * s["decay"][t] * d_um[t]
    down = s["children"] @ s["conduction"].solve(b) / d_um
    down[t] = path
    return down * s["average"] + s_loc * L0_CM * (1.0 - s["average"])


def metabolic_signal(
    net: ControlNetwork,
    d_um: np.ndarray,
    segment_po2: np.ndarray,
    tip_node: np.ndarray,
    tip_po2_in: np.ndarray,
    tip_po2_venous: np.ndarray,
    capillary_length_um: float = 500.0,
    p50: float | None = None,
    hill: float | None = None,
) -> np.ndarray:
    """Conducted metabolic signal per segment (cm) of spec section 7.5, at diameters d_um.

    Along a segment of length L the local signal S_loc = P0 / (P0 + PO2) is constant (its blood PO2). The signal
    travels against the control flow and decays with L0: S_up = S_down exp(-L/L0) + S_loc L0 (1 - exp(-L/L0)); the
    segment's value is the length average of the signal over it (spec section 2, item 6). At every node the signal
    times diameter arriving at the end of the upstream segment equals the sum over the downstream segments of their
    upstream signal times diameter (at a node of degree 2 the signal is scaled by the diameter ratio). At an outlet
    S_down is the signal of the capillary path: the integral of S_loc exp(-y/L0) over y from 0 to L_C, with the
    saturation (Hill curve) falling linearly from that of the entering tension to that of the venous tension and
    nothing entering at the venous end (64-point Gauss-Legendre, graded towards the venous end). An outlet without a
    territory (not in tip_node, or NaN entering tension) takes the PO2 of its segment, one with a NaN venous tension
    its entering tension, for the whole path. The conduction is one sparse solve with an operator factorised in
    `control_state`.

    Upstream is against the control flow. All inlets share one pressure, so flow directions at given diameters do
    not depend on it; they are checked with one flow solve at d_um, and a segment whose flow has turned is an error
    (the order of the conduction would be undefined).

    Args:
        net: The control network.
        d_um: (nseg,) current diameters (um).
        segment_po2: (nseg,) blood PO2 of every segment (mmHg), finite.
        tip_node: Node indices of the outlets with a territory (oxygen run's tip_node).
        tip_po2_in, tip_po2_venous: Entering and venous tension of each of them (mmHg, NaN allowed).
        capillary_length_um: Length L_C of the capillary path.
        p50, hill: Hill curve (mmHg, exponent); None: the values of scripts/oxygen_defaults.py.

    Returns:
        (nseg,) signal in cm.

    Raises:
        ValueError: For arrays of the wrong shape, a segment PO2 not finite or negative, a negative tip tension, a
            diameter not positive, a tip that is not an outlet, a capillary length that is not positive and finite, or
            a node that ends two segments.
        RuntimeError: If a segment flows against its control direction at d_um.
    """
    d_um = np.asarray(d_um, dtype=float)
    if d_um.shape != net.d_cs_um.shape or not (d_um > 0).all():
        raise ValueError(f"d_um must hold {len(net.d_cs_um)} positive diameters")
    tips = _tips(net, segment_po2, tip_node, tip_po2_in, tip_po2_venous, capillary_length_um, p50, hill)
    q = _flow(net, d_um, net.p_cs_mmhg)[2]
    turned = np.flatnonzero(np.signbit(q) != np.signbit(net.flow))
    if len(turned):
        raise RuntimeError(f"segment {net.segment_name[turned[0]]} flows against its control direction ({len(turned)} "
                           "segments): the upstream conduction of the signal is undefined")  # fmt: skip
    s_loc, sat_in, sat_venous, p50, hill = tips
    return _conduct(net, d_um, s_loc, sat_in, sat_venous, capillary_length_um, p50, hill)


@dataclass(frozen=True)
class Feedback:
    """Estimate of the metabolic signal at other diameters and flows from one oxygen run (see `oxygen_feedback`).

    net: the control network. s_loc: local signal per segment of the run. sat_in, sat_venous, q_ref: entering and
    venous saturation and the outlet flow (nl/min) of the run's state, per outlet of net.outlets.
    capillary_length_um, p50, hill: as in `metabolic_signal`.
    """

    net: ControlNetwork
    s_loc: np.ndarray
    sat_in: np.ndarray
    sat_venous: np.ndarray
    q_ref: np.ndarray
    capillary_length_um: float
    p50: float
    hill: float

    def signal(self, d_um: np.ndarray, segment_flow: np.ndarray) -> np.ndarray:
        """Signal per segment (cm) at diameters d_um and segment flows (nl/min): each territory's oxygen uptake held
        fixed, the venous saturation is S_in - (S_in - S_ven) Q_ref / Q, limited to 0 .. S_in for a territory that
        takes oxygen up and to S_in .. 1 for one that loads its blood (S_ven above S_in in the run, from oxygen
        diffusing in from other vessels), with Q the absolute flow of the segment ending at the outlet; segment tensions
        and entering tensions stay those of the run.

        Args:
            d_um: (nseg,) diameters (um).
            segment_flow: (nseg,) segment flows (nl/min, any sign convention).

        Returns:
            (nseg,) signal in cm.
        """
        q = np.abs(segment_flow[self.net.system["terminal"]])
        drop = self.sat_in - self.sat_venous
        with np.errstate(divide="ignore", invalid="ignore"):
            venous = self.sat_in - drop * self.q_ref / q
        venous = np.where(drop == 0, self.sat_in, np.clip(venous, np.where(drop > 0, 0.0, self.sat_in),
                                                          np.where(drop > 0, self.sat_in, 1.0)))  # fmt: skip
        return _conduct(self.net, d_um, self.s_loc, self.sat_in, venous, self.capillary_length_um, self.p50, self.hill)


def oxygen_feedback(
    net: ControlNetwork,
    state: NetworkState,
    segment_po2: np.ndarray,
    tip_node: np.ndarray,
    tip_po2_in: np.ndarray,
    tip_po2_venous: np.ndarray,
    capillary_length_um: float = 500.0,
    p50: float | None = None,
    hill: float | None = None,
) -> Feedback:
    """The Feedback of an oxygen run solved on the network at `state` (its diameters and flows). At state.d_um and
    state.flow its signal equals `metabolic_signal` of the run to rounding.

    Segment tensions that follow the flow (each segment's wall loss held fixed) were tried on 2026-12-14 and made the
    estimate worse on the real check at 60 mmHg (C_meta |dS| max 18.6 and 99th percentile 6.9 against 4.4 and 1.7):
    the true wall losses scale as about (Q_ref / Q)^0.35, with a correlation of 0.32 to the prediction.

    Args:
        net: The control network.
        state: The state the oxygen run was solved at.
        segment_po2, tip_node, tip_po2_in, tip_po2_venous: The run's arrays (as `metabolic_signal`).
        capillary_length_um: Length of the capillary path.
        p50, hill: Hill curve; None: the values of scripts/oxygen_defaults.py.

    Returns:
        The Feedback.

    Raises:
        ValueError: As `metabolic_signal`, or if the state does not belong to the network (another shape, rigid
            diameters other than the control ones, or inlet node pressures other than its inlet pressure).
    """
    rigid = ~net.regulating
    if not (
        state.flow.shape == net.d_cs_um.shape
        and np.allclose(state.d_um[rigid], net.d_cs_um[rigid], rtol=1e-12, atol=0.0)
        and np.allclose(state.node_pressure[net.inlets], state.inlet_pressure_mmhg, rtol=1e-12, atol=0.0)
    ):
        raise ValueError("the state does not belong to this network (shape, rigid diameters or inlet pressures)")
    s_loc, sat_in, sat_venous, p50, hill = _tips(
        net, segment_po2, tip_node, tip_po2_in, tip_po2_venous, capillary_length_um, p50, hill
    )
    q_ref = np.abs(state.flow[net.system["terminal"]])
    return Feedback(net, s_loc, sat_in, sat_venous, q_ref, float(capillary_length_um), p50, hill)


def write_network(net: ControlNetwork, state: NetworkState, folder: str | Path) -> Path:
    """Write the network at the state's diameters as a new tree folder with equivalent netflow boundaries.

    Network.dat is the control folder's with the state's diameters, the inlets as pressure boundaries at the state's
    inlet pressure and the outlets as flow boundaries (bctyp 2, outflow negative) equal to the flows through the end
    conductances, from one flow solve at the state's diameters (for a steady state that is the state itself; for one
    that did not settle, the network at its mean diameters). RheolParams.dat and ContourParams.dat are copied;
    regulation.json and regulation.segments.csv describe the state (floats in full precision). Self-check: netflow on
    the written folder gives the node pressures of that flow solve within 1e-6 of the inlet minus venous pressure.

    Args:
        net: The control network.
        state: A state of this network.
        folder: The new folder; must not exist.

    Returns:
        The folder.

    Raises:
        FileExistsError: If the folder exists.
        ValueError: If the state does not belong to the network.
        RuntimeError: If the self-check fails (the folder is removed).
    """
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(f"{folder} exists")
    if state.d_um.shape != net.d_cs_um.shape:
        raise ValueError("the state does not belong to this network")
    p_in = state.inlet_pressure_mmhg
    node_p, _, _, _, inflow = _flow(net, state.d_um, p_in)
    network = netflow.Network.from_file(net.folder / "Network.dat")
    network.diam = state.d_um.copy()
    index = {int(n): i for i, n in enumerate(net.node_name)}
    bc = np.array([index[int(v)] for v in network.bcnodname])
    outflow = np.zeros(len(net.node_name))
    outflow[net.outlets] = net.end_conductance * (node_p[net.outlets] - net.p_venous_mmhg)
    is_inlet = np.isin(bc, net.inlets)
    if not np.all(is_inlet | np.isin(bc, net.outlets)):
        raise ValueError("a boundary node of Network.dat is neither an inlet nor an outlet")
    network.bctyp = np.where(is_inlet, 0, 2)
    network.bcprfl = np.where(is_inlet, p_in, -outflow[bc])
    folder.mkdir(parents=True)
    try:
        network.to_file(folder / "Network.dat")
        for name in ("RheolParams.dat", "ContourParams.dat"):
            shutil.copyfile(net.folder / name, folder / name)
        check = netflow.simulate(
            netflow.Network.from_file(folder / "Network.dat"),
            netflow.RheolParams.from_file(folder / "RheolParams.dat"),
            solver="direct",
        )
        error = np.abs(check.nodpress - node_p)
        allowed = 1e-6 * (p_in - net.p_venous_mmhg)
        if not (check.converged and error.max() <= allowed):
            raise RuntimeError(
                f"netflow's pressure at node {net.node_name[np.argmax(error)]} differs from the regulated network's "
                f"by {error.max():.3g} mmHg (allowed {allowed:.3g}, converged {check.converged})"
            )
        summary = {
            "source_folder": str(net.folder),
            "inlet_pressure_mmhg": p_in,
            "venous_pressure_mmhg": net.p_venous_mmhg,
            "outside_pressure_mmhg": net.p_out_mmhg,
            "mechanisms": sorted(state.active),
            "reg": state.reg,
            "steady": state.steady,
            "residual_tension": state.residual_tension,
            "residual_activation": state.residual_activation,
            "amplitude": state.amplitude,
            "model_time_s": state.time_s,
            "inlets": [int(v) for v in net.node_name[net.inlets]],
            "inflow_nl_min": inflow.tolist(),
            "control_inflow_nl_min": net.inflow.tolist(),
            "segments": len(net.d_cs_um),
            "regulating_segments": int(net.regulating.sum()),
            "self_check_max_pressure_difference_mmhg": float(error.max()),
        }
        (folder / "regulation.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        columns = [net.segment_name, net.d_cs_um, state.d_um, state.a, state.segment_pressure, state.flow, state.shear,
                   net.regulating.astype(int), net.d0_um]  # fmt: skip
        with open(folder / "regulation.segments.csv", "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["segment", "control_diameter_um", "diameter_um", "activation", "pressure_mmhg",
                             "flow_nl_min", "shear_dyn_cm2", "regulating", "d0_um"])  # fmt: skip
            for row in zip(*columns):
                writer.writerow([repr(float(v)) if isinstance(v, (float, np.floating)) else int(v) for v in row])
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return folder
