"""Tests of the whole-field oxygen solver (`oxygen_field`).

Correctness is shown against closed forms, independent references and conservation, not against the code itself:
  - physics: blood content, slope and inverse against values printed by the compiled upstream blood.cpp;
  - multigrid: solves of a manufactured Poisson problem against scipy's sparse direct solver;
  - blood pass: oxygen conservation and mixing at junctions, stiff low-flow pieces and convergence in the piece
    length, depletion along a vessel against scipy.integrate;
  - ring-kernel equivalent radius: re-measured on the screened lattice Green function (cosine transform solve);
  - vessels on the grid, thin (line source) and resolved (lumen cells), at random orientations and offsets in an
    explicit box (so the offset really moves the vessel relative to the grid): first-order consumption (Bessel
    solution), zero-order consumption (Krogh-Erlang solution) and the default Michaelis-Menten law (radial boundary
    value problem solved with scipy.integrate.solve_bvp), the switch between the two treatments, independence of
    how a vessel is cut into segments and of the blood piece length;
  - results: mass balance, non-negativity, convergence flags, the location of the field in space, flow direction,
    hematocrit, and that every flowing segment takes part;
  - tissue mask: against a brute-force distance, and a consuming sleeve around one vessel against the Krogh-Erlang
    solution of a closed box.
Tolerances state their basis in the docstrings: the measured worst case of the sweep in `tests/` history (random
orientations and offsets, see the module docstring of `oxygen_field/coupling.py`) with a margin of about 1.5.
"""

from __future__ import annotations

import numpy as np
import pytest
from greens import Resistance, SoluteParams
from netflow import FlowResult, Network
from scipy import sparse
from scipy.fft import dctn, idctn
from scipy.integrate import solve_bvp, solve_ivp
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq
from scipy.sparse.linalg import spsolve
from scipy.special import k0, k1

from oxygen_field import solve, tissue_mask
from oxygen_field.blood import BloodPass
from oxygen_field.coupling import (
    LAMBDA_OVER_H,
    RHO_E_EXCESS,
    RHO_OVER_H,
    build_exchange,
    ring_weights,
    voxelize_lumen,
)
from oxygen_field.multigrid import Multigrid
from oxygen_field.physics import Blood, wall_resistance

# (hd, P mmHg, content cm3/cm3, slope cm3/cm3/mmHg) printed by upstream blood.cpp / bloodconc / bloodconcp compiled
# with g++ (float32 arithmetic) for the default SoluteParams.dat; the pieces of the curve are the linear extension
# below 0.1 P50, the Hill curve, and the linear extension above 5 P50.
UPSTREAM_BLOOD = [
    (0.0, 10.0, 0.000310000003, 3.09999996e-05),
    (0.0, 250.0, 0.00774999987, 3.09999996e-05),
    (0.2, 4.1, 0.000405501283, 0.000206393684),
    (0.2, 40.2, 0.052846197, 0.00169323862),
    (0.2, 100.0, 0.0973987356, 0.00024165769),
    (0.2, 201.0, 0.107858188, 5.0957744e-05),
    (0.2, 400.0, 0.117998771, 5.0957744e-05),
    (0.45, 0.0, 0.0, 0.000179088471),
    (0.45, 4.1, 0.000753502885, 0.000425635808),
    (0.45, 40.2, 0.11734619, 0.00377103686),
    (0.45, 201.0, 0.234892145, 7.59049217e-05),
]


def test_blood_matches_upstream_values() -> None:
    """Content and slope agree with upstream to float32 round-off, and the inverse returns the tension."""
    blood = Blood(SoluteParams())
    hd, p, c, s = np.array(UPSTREAM_BLOOD).T
    assert np.allclose(blood.content(p, hd), c, rtol=2e-7, atol=1e-12)
    assert np.allclose(blood.slope(p, hd), s, rtol=2e-6)
    assert np.allclose(blood.po2(c, hd), p, atol=2e-3)


def test_blood_inverse_roundtrip_and_extensions() -> None:
    """po2(content(p)) = p to machine precision on all three pieces, for negative tension and for hd = 0."""
    blood = Blood(SoluteParams())
    p = np.concatenate([[-3.0, 0.0, 1e-3], np.linspace(0.5, 300.0, 400)])
    for hd in (0.0, 0.05, 0.4, 0.9):
        assert np.allclose(blood.po2(blood.content(p, hd), hd), p, atol=1e-9)
    # monotone and continuous across the junctions of the pieces at 0.1 P50 and 5 P50
    pp = np.linspace(-1, 250, 100001)
    c = blood.content(pp, 0.4)
    assert (np.diff(c) > 0).all() and np.abs(np.diff(c)).max() < 1e-4


def test_wall_resistance_interpolates_and_holds_ends() -> None:
    """Linear interpolation in diameter, first value below the table, last value above it (upstream gamma1)."""
    k = wall_resistance(Resistance(), np.array([1.0, 4.0, 7.0, 50.0, 800.0]))
    assert np.allclose(k, [2.45, 2.45, 1.59, 0.73, 0.73])


def test_wall_resistance_of_an_empty_table_is_zero() -> None:
    """An empty table is upstream's nresis = 0: no wall resistance, for any shape of the diameters."""
    for diameter in (np.array([4.0, 800.0]), np.array([]), np.array([[6.0], [8.0]])):
        k = wall_resistance(Resistance((), ()), diameter)
        assert k.shape == diameter.shape and k.dtype == np.float64 and not k.any()


def test_the_grid_solver_still_refuses_an_empty_resistance_table() -> None:
    """solve() needs a wall resistance (its wall faces divide by it), so the empty table stays an error there."""
    net, fr = make_vessels([[0, 0, 0], [0, 0, 100]], [[0, 1]], 8.0, 10.0)
    with pytest.raises(ValueError, match="resistance table must not be empty"):
        solve(net, fr, resistance=Resistance((), ()), spacing=10.0, margin=30.0, device="cpu")


def make_vessels(
    points: list | np.ndarray,
    segments: list | np.ndarray,
    diam: float | list,
    flow: float | list,
    hd: float | list = 0.4,
) -> tuple[Network, FlowResult]:
    """Network and FlowResult of a directed vessel graph with prescribed flows.

    Args:
        points: Node coordinates (um), shape (nnode, 3).
        segments: Node index pairs (start, end), shape (nseg, 2).
        diam: Diameter (um), one value or one per segment.
        flow: Flow (nl/min, positive from the start to the end node), one value or one per segment.
        hd: Discharge hematocrit, one value or one per segment.

    Returns:
        (Network, FlowResult) with every segment flowing.
    """
    points, segments = np.asarray(points, float), np.asarray(segments)
    nseg, nnode = len(segments), len(points)
    names = np.arange(1, nnode + 1)
    q = np.asarray(flow, float) * np.ones(nseg)
    hd = np.asarray(hd, float) * np.ones(nseg)
    net = Network(
        title="t",
        box=(1, 1, 1),
        grid=(2, 2, 2),
        lb=0.0,
        maxl=100.0,
        nodsegm=3,
        segname=np.arange(1, nseg + 1),
        segtyp=np.full(nseg, 5),
        segnodname=segments + 1,
        diam=np.asarray(diam, float) * np.ones(nseg),
        q=q,
        hd=hd,
        nodname=names,
        cnode=points,
        bcnodname=np.array([1, nnode]),
        bctyp=np.array([2, 2]),
        bcprfl=np.array([q[0], -q[0]]),
        bchd=np.array([hd[0], hd[-1]]),
    )
    result = FlowResult(
        network=net,
        flowing=np.ones(nseg, bool),
        ista=segments[:, 0],
        iend=segments[:, 1],
        nodpress=np.zeros(nnode),
        segpress=np.zeros(nseg),
        lseg=np.linalg.norm(points[segments[:, 1]] - points[segments[:, 0]], axis=1),
        cond=np.ones(nseg),
        tau=np.zeros(nseg),
        velocity=np.zeros(nseg),
        viscosity=np.zeros(nseg),
        converged=True,
        iterations=1,
        warnings=[],
        log="",
    )
    return net, result


def linear_params(h: float, lam_cells: float) -> SoluteParams:
    """Parameters with first-order consumption k P, k = D alpha / lambda^2, lambda = lam_cells * h (um)."""
    km = 1.0e9
    k = SoluteParams().diff * 1.0e8 / (lam_cells * h) ** 2  # U / um3 / mmHg, equal to cm3 O2 / cm3 / s / mmHg
    return SoluteParams(tissparam=(k * km, km, 0.0))


def line_uptake(d: float, lam: float, k_wall: float, p_blood: np.ndarray, d_alpha: float) -> np.ndarray:
    """Oxygen leaving a straight vessel per unit length (U / um) for first-order consumption (see below).

    In an infinite tissue with D alpha laplacian(P) = k P, lambda = sqrt(D alpha / k), the radial solution outside a
    vessel of radius a is P = A K0(r / lambda) (K0 the modified Bessel function, decaying). The flux per length is
    q = -2 pi a D alpha P'(a) = 2 pi D alpha A x K1(x), x = a / lambda, and the wall relation is
    P_blood - A K0(x) = K q. Eliminating A gives q = P_blood / (K + K0(x) / (2 pi D alpha x K1(x))).
    """
    x = d / 2.0 / lam
    return p_blood / (k_wall + k0(x) / (2.0 * np.pi * d_alpha * x * k1(x)))


def radial_mm_uptake(
    d: float, p_blood: float, params: SoluteParams, resistance: Resistance, radius: float = 3000.0
) -> float:
    """Oxygen leaving a straight vessel per unit length (U / um) for Michaelis-Menten consumption.

    Radially symmetric steady state of  D alpha (P'' + P' / r) = M0 P / (P + Km)  for a < r < radius with zero flux
    at r = radius and the wall condition P_blood - P(a) = K q, q = -2 pi a D alpha P'(a) (the flux per length),
    solved as a boundary value problem for y = (P, r P') with scipy.integrate.solve_bvp (independent of the grid).

    Args:
        d: Vessel diameter (um).
        p_blood: Blood tension (mmHg).
        params: Oxygen parameters (diff and tissparam are used).
        resistance: Wall resistance table.
        radius: Outer radius of the tissue cylinder (um), far beyond the decay length.

    Returns:
        Uptake per length (U / um).
    """
    a, d_alpha = d / 2.0, params.diff * 1.0e8
    m0, km = params.tissparam[0], params.tissparam[1]
    k_wall = float(wall_resistance(resistance, np.array([d]))[0])

    def rhs(r: np.ndarray, y: np.ndarray) -> np.ndarray:
        p = np.maximum(y[0], 0.0)
        return np.vstack([y[1] / r, r * m0 * p / (p + km) / d_alpha])

    def bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.array([p_blood - ya[0] - k_wall * (-2.0 * np.pi * d_alpha * ya[1]), yb[1]])

    r = np.geomspace(a, radius, 400)
    lam = np.sqrt(d_alpha * km / m0)
    decay = np.exp(-(r - a) / lam * 0.3)
    sol = solve_bvp(
        rhs, bc, r, np.vstack([p_blood * decay, -p_blood * 0.3 / lam * r * decay]), tol=1e-8, max_nodes=200000
    )
    assert sol.success
    return float(-2.0 * np.pi * d_alpha * sol.y[1, 0])


def vessel_in_box(
    h: float, d: float, params: SoluteParams, seed: int, length_cells: int = 24, reach: float = 120.0, **kw: float
) -> tuple[float, object, np.ndarray, np.ndarray]:
    """Solve one straight vessel of random orientation and offset in a box fixed in space.

    The vessel (blood at 80 mmHg, huge flow) is centered up to half a cell off the box center, so the position
    relative to the grid changes with the seed (seed 0 is axis-aligned along z); the box reaches `reach` um beyond
    the vessel ends and sides (several decay lengths).

    Args:
        h: Cell size (um).
        d: Vessel diameter (um).
        params: Oxygen parameters.
        seed: Random seed of orientation and offset.
        length_cells: Vessel length in cells.
        reach: Distance from the vessel to the box faces (um).
        **kw: Further arguments of `solve`.

    Returns:
        (uptake per length of the middle part (U / um), FieldResult, axis, center).
    """
    rng = np.random.default_rng(seed)
    u = rng.normal(size=3) if seed else np.array([0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    c = rng.uniform(-0.5, 0.5, 3) * h
    half = length_cells * h / 2.0
    w = np.ceil((half + reach) / h) * h
    net, fr = make_vessels([c - u * half, c + u * half], [[0, 1]], d, 1.0e7)
    r = solve(net, fr, params, spacing=h, box=((-w,) * 3, (w,) * 3), device="cpu", tol=1e-6, balance_tol=1e-5, **kw)
    assert r.converged
    mid = np.abs((r.piece_position - c) @ u) < 4 * h
    return float(np.mean((r.piece_flux * 1e12 / r.piece_length)[mid])), r, u, c


def first_order_ratio(h: float, d: float, lam_cells: float, seed: int, **kw: float) -> float:
    """Uptake per length of `vessel_in_box` for first-order consumption divided by the Bessel solution."""
    params = linear_params(h, lam_cells)
    _, r, u, c = vessel_in_box(h, d, params, seed, reach=max(4.0 * lam_cells * h, 4.0 * h), **kw)
    k_wall = float(wall_resistance(Resistance(), np.array([d]))[0])
    mid = np.abs((r.piece_position - c) @ u) < 4 * h
    exact = line_uptake(d, lam_cells * h, k_wall, r.piece_po2[mid], params.diff * 1e8)
    return float(np.mean((r.piece_flux * 1e12 / r.piece_length)[mid] / exact))


@pytest.mark.parametrize("lam_cells", [1.0, 3.0])
@pytest.mark.parametrize("d_over_h", [0.1, 0.5, 1.0, 1.9, 2.1, 4.0])
def test_first_order_vessel_worst_case_error(d_over_h: float, lam_cells: float) -> None:
    """Thin (line source, d < 2 h) and resolved (lumen cells) vessels of 0.1 to 4 cells per diameter, decay length 1
    and 3 cells, three random orientations and offsets (seeds 0 to 2): the uptake per length is within 4% (thin)
    and 8% (resolved) of the analytic Bessel solution `line_uptake` in the worst case. Basis: the worst cases
    measured on exactly these draws are 1.3% (thin) and 5.2% (resolved). Three draws are a smoke test, not the
    accuracy statement: the sweep over decay lengths of 0.5 to 8 cells on six draws
    (`test_first_order_worst_case_through_the_switch`) gives 3.3% and 6.8%, and over 120 draws resolved vessels
    reach -10% and +18% (`test_resolved_vessel_random_orientation_scan`)."""
    ratios = [first_order_ratio(10.0, d_over_h * 10.0, lam_cells, seed) for seed in range(3)]
    assert max(abs(np.array(ratios) - 1.0)) < (0.04 if d_over_h < 2.0 else 0.08)


def test_resolved_vessel_quasi_2d_converges() -> None:
    """Resolved vessel in a quasi-2D box (the vessel runs through the whole box along z, no end effects), d = 40 um,
    lambda = 30 um, at 4, 8 and 16 cells per diameter with random offsets: the worst error is below 3% and the
    error on the finest grid is below 1% (measured worst cases 1.7%, 0.7%, 0.4%: the error falls with h)."""
    errors = []
    for h in (10.0, 5.0, 2.5):
        params, worst = linear_params(h, 30.0 / h), 0.0
        k_wall = float(wall_resistance(Resistance(), np.array([40.0]))[0])
        exact = line_uptake(40.0, 30.0, k_wall, 80.0, params.diff * 1e8)
        for seed in range(3):
            c = np.random.default_rng(seed).uniform(-0.5, 0.5, 2) * h
            net, fr = make_vessels([[c[0], c[1], -2 * h], [c[0], c[1], 2 * h]], [[0, 1]], 40.0, 1.0e9)
            w = np.ceil(160.0 / h) * h
            r = solve(net, fr, params, spacing=h, box=((-w, -w, -2 * h), (w, w, 2 * h)), device="cpu", tol=1e-6)
            worst = max(worst, abs(r.uptake * 1e12 / (4 * h) / exact - 1.0))
        errors.append(worst)
    assert max(errors) < 0.03 and errors[2] < 0.01 and errors[2] < errors[0]


@pytest.mark.parametrize("d", [8.0, 40.0])
def test_zero_order_krogh_thin_and_resolved(d: float) -> None:
    """Zero-order consumption (Michaelis-Menten with Km = 1e-4 mmHg) around one vessel: the Krogh-Erlang solution.

    For constant consumption M the radial profile with zero flux at the outer radius R is
        P(r) = P_w + M (r^2 - a^2) / (4 D alpha) - M R^2 ln(r / a) / (2 D alpha),
    the flux per length is q = M pi (R^2 - a^2) and P_w = P_blood - K q. Without zero-order oxygen to spare the tissue
    ends where P falls to zero: R follows from P(R) = 0 (solved with brentq), so the box size does not matter. The
    vessel is thin (d = 8 um, 0.8 cells) or resolved (40 um, 4 cells); the uptake per length of the solver is within
    2% of q (measured 0.8% and 0.9% worst case at h = 10 um, random offsets)."""
    h, res = 10.0, Resistance()
    params = SoluteParams(tissparam=(SoluteParams().tissparam[0], 1.0e-4, 0.0))
    k_wall = float(wall_resistance(res, np.array([d]))[0])
    d_alpha, m0, a = params.diff * 1e8, params.tissparam[0], d / 2

    def profile(radius: float, r: float) -> float:
        p_wall = 80.0 - k_wall * m0 * np.pi * (radius**2 - a**2)
        return p_wall + m0 * (r**2 - a**2) / (4 * d_alpha) - m0 * radius**2 * np.log(r / a) / (2 * d_alpha)

    radius = brentq(lambda rr: profile(rr, rr), a * 1.0001, 5000.0)
    q_exact = m0 * np.pi * (radius**2 - a**2)
    w = np.ceil((radius + 60.0) / h) * h
    for seed in range(2):
        c = np.random.default_rng(seed).uniform(-0.5, 0.5, 2) * h
        net, fr = make_vessels([[c[0], c[1], -2 * h], [c[0], c[1], 2 * h]], [[0, 1]], d, 1.0e9)
        r = solve(net, fr, params, res, spacing=h, box=((-w, -w, -2 * h), (w, w, 2 * h)), device="cpu", max_outer=400)
        assert r.converged
        assert abs(r.uptake * 1e12 / (4 * h) / q_exact - 1.0) < 0.02


@pytest.mark.parametrize(("h", "d"), [(50.0, 30.0), (50.0, 99.0), (50.0, 101.0), (50.0, 200.0), (25.0, 101.0)])
def test_michaelis_menten_vessel_matches_radial_reference(h: float, d: float) -> None:
    """Default Michaelis-Menten consumption (decay length 0.6 to 1.6 cells at 50 um) against `radial_mm_uptake`, at
    random offsets in a fixed box: thin within 4%, resolved within 9% (measured worst cases on these draws 1.5% and
    6.2%, and 3.4% for thin and 6.6% for resolved vessels in the full sweep)."""
    params, res = SoluteParams(), Resistance()
    exact = radial_mm_uptake(d, 80.0, params, res)
    for seed in range(3):
        c = np.random.default_rng(seed).uniform(-0.5, 0.5, 2) * h
        w = np.ceil((d / 2 + 300.0) / h) * h
        net, fr = make_vessels([[c[0], c[1], -2 * h], [c[0], c[1], 2 * h]], [[0, 1]], d, 1.0e9)
        r = solve(net, fr, params, res, spacing=h, box=((-w, -w, -2 * h), (w, w, 2 * h)), device="cpu")
        assert r.converged
        assert abs(r.uptake * 1e12 / (4 * h) / exact - 1.0) < (0.04 if d < 2 * h else 0.09)


def test_switch_between_thin_and_resolved_is_continuous() -> None:
    """A vessel of 99 um (thin, line source) and one of 101 um (resolved) at h = 50 um, same offsets, default
    consumption: the uptakes differ by less than 9% in every case (measured 5.6% worst case, from the 6% error of
    the resolved treatment at one offset against 1% of the thin one)."""
    params, res, h = SoluteParams(), Resistance(), 50.0
    for seed in range(3):
        c = np.random.default_rng(seed).uniform(-0.5, 0.5, 2) * h
        up = []
        for d in (99.0, 101.0):
            net, fr = make_vessels([[c[0], c[1], -2 * h], [c[0], c[1], 2 * h]], [[0, 1]], d, 1.0e9)
            r = solve(net, fr, params, res, spacing=h, box=((-400,) * 2 + (-2 * h,), (400, 400, 2 * h)), device="cpu")
            up.append(r.uptake)
        assert abs(up[1] / up[0] - 1.0) < 0.09


def test_uptake_does_not_depend_on_how_a_vessel_is_cut() -> None:
    """One straight resolved vessel (d = 101 um, h = 50 um, default consumption) cut into 1, 4 and 20 segments at
    random points: the uptake per length agrees to 0.5% (measured: identical to 3 digits; before the chain
    normalization short pieces gave 0.86 to 0.98 of the reference)."""
    params, h, c = SoluteParams(), 50.0, np.array([0.3, -0.2]) * 50.0
    rng, out = np.random.default_rng(3), []
    for pieces in (1, 4, 20):
        z = np.concatenate([[-400.0], np.sort(rng.uniform(-400, 400, pieces - 1)), [400.0]])
        pts = np.stack([np.full(len(z), c[0]), np.full(len(z), c[1]), z], axis=1)
        segs = np.stack([np.arange(len(z) - 1), np.arange(1, len(z))], axis=1)
        net, fr = make_vessels(pts, segs, 101.0, 1.0e9)
        r = solve(net, fr, params, spacing=h, box=((-400, -400, -400), (400, 400, 400)), device="cpu")
        assert r.converged and not r.warnings
        out.append(r.uptake)
    assert np.ptp(out) / out[0] < 0.005


def test_thin_vessel_uptake_does_not_depend_on_piece_length() -> None:
    """A thin vessel (d = 30 um, h = 50 um) with blood pieces from 12.5 to 400 um (up to 8 cells): the uptake is the
    same to 1% (basis: the exchange of a piece is spread from rings every h or less along it)."""
    out = []
    for max_length in (12.5, 50.0, 200.0, 400.0):
        net, fr = make_vessels([[10, 15, -200], [10, 15, 200]], [[0, 1]], 30.0, 1.0e9)
        r = solve(net, fr, spacing=50.0, box=((-400, -400, -200), (400, 400, 200)), device="cpu", max_length=max_length)
        out.append(r.uptake)
    assert np.ptp(out) / out[0] < 0.01


def test_ring_equivalent_radius_table() -> None:
    """The tabulated equivalent radius of the ring kernel reproduces a fresh lattice measurement.

    A unit line source (strength 1 per length, D alpha = 1 / 2 pi) with first-order consumption of decay length
    lambda cells in a 64^3 Neumann box is solved exactly by a cosine transform (eigenvalues 2 - 2 cos(pi m / n) per
    axis). The ring average of the lattice solution on the source line equals K0(r_e / lambda) of the continuum
    solution; this gives r_e for random orientations and offsets, which must lie within 5% of the table in
    `coupling.py` (its own spread over orientation and offset is 2 to 5%).
    """
    n = 64
    eig = sum(np.meshgrid(*[2 - 2 * np.cos(np.pi * np.arange(n) / n)] * 3, indexing="ij"))
    table = RegularGridInterpolator((RHO_OVER_H, np.log(LAMBDA_OVER_H)), RHO_E_EXCESS)
    rng = np.random.default_rng(0)
    for rho, lam in ((0.5, 1.0), (1.0, 1.0), (0.5, 3.0), (1.0, 3.0)):
        for _ in range(2):
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            t = np.arange(-30.0, 30.0, 0.5) + 0.25
            mid = np.full(3, n / 2) + rng.uniform(-0.5, 0.5, 3) + t[:, None] * u
            inside = ((mid > 1) & (mid < n - 1)).all(axis=1)
            mid, t = mid[inside], t[inside]
            g, c, w = ring_weights(mid, np.tile(u, (len(mid), 1)), np.full(len(mid), rho), np.zeros(3), (n,) * 3, 1.0)
            source = np.bincount(c, weights=w * 0.5, minlength=n**3).reshape(n, n, n)
            field = idctn(dctn(source, norm="ortho") / (eig / (2 * np.pi) + 1 / (2 * np.pi * lam**2)), norm="ortho")
            centre = np.abs(t) < 6
            mean = (w * field.reshape(-1)[c])[centre[g]].sum() / centre.sum()
            r_e = brentq(lambda r, m=mean, lam=lam: k0(r / lam) - m, 1e-6, 5.0)
            assert abs(r_e - (rho + table([[rho, np.log(lam)]])[0])) < 0.05 * r_e


def test_wall_face_conductance_limits() -> None:
    """Wall-face conductance of a resolved vessel tends to the unscreened annulus  length / (K + ln(r_c / a) /
    (2 pi D alpha))  for vanishing consumption, and equals the screened annulus  length / (K + lambda (K0(a / lambda)
    - K0(r_c / lambda)) / (2 pi a D alpha K1(a / lambda)))  (written here with scipy.special) at a finite
    consumption, where it is never below and at some faces more than 5% above the unscreened value."""
    h, d_alpha = 10.0, 0.0937
    cpl = build_exchange(
        np.array([[0.0, 0.0, -100.0]]),
        np.array([[0.0, 0.0, 100.0]]),
        np.array([40.0]),
        np.array([0.9]),
        np.array([0]),
        np.array([1]),
        np.array([-100.0, -100.0, -120.0]),
        (20, 20, 24),
        h,
        2.0,
        h,
        d_alpha,
    )
    faces = cpl.group_face
    g0 = cpl.conductance(np.full(len(faces), 1.0e-12))
    a, r_c = cpl.group_radius[faces], cpl.group_reach[faces]
    expected = cpl.group_length[faces] / (0.9 + np.log(np.maximum(r_c, 1.0001 * a) / a) / (2 * np.pi * d_alpha))
    assert np.allclose(g0[faces], expected, rtol=1e-6)
    k = np.full(len(faces), 1.0e-2)
    lam = np.sqrt(d_alpha / k[faces])
    screened = cpl.group_length[faces] / (
        0.9 + lam * (k0(a / lam) - k0(r_c / lam)) / k1(a / lam) / (2 * np.pi * a * d_alpha)
    )
    assert np.allclose(cpl.conductance(k)[faces], screened, rtol=1e-9)
    assert (screened >= g0[faces]).all() and (screened > 1.05 * g0[faces]).any()


def test_multigrid_matches_direct_solve_on_odd_grid_with_lumen() -> None:
    """PCG with the multigrid preconditioner agrees with a sparse direct solve (7 x 9 x 11 cells, a lumen block, a
    random diagonal spanning four decades), and reaches the tolerance within a generous 100 iterations on 16^3 to
    64^3 grids (the iteration counts themselves are not asserted: they depend on round-off)."""
    shape = (7, 9, 11)
    rng = np.random.default_rng(1)
    active = np.ones(shape, bool)
    active[2:4, 3:6, :] = False
    diag = np.where(active, 10.0 ** rng.uniform(-3, 1, shape), 0.0)
    rhs = np.where(active, rng.normal(size=shape), 0.0)
    ids = np.arange(active.size).reshape(shape)
    rows, cols = [], []
    for ax in range(3):
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[ax], hi[ax] = slice(None, -1), slice(1, None)
        ok = active[tuple(lo)] & active[tuple(hi)]
        rows.append(ids[tuple(lo)][ok])
        cols.append(ids[tuple(hi)][ok])
    r, c = np.concatenate(rows), np.concatenate(cols)
    adj = sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(active.size,) * 2)
    adj = adj + adj.T
    laplace = sparse.diags(np.asarray(adj.sum(1)).ravel()) - adj
    a = (laplace + sparse.diags(diag.ravel())).tocsr()
    keep = np.flatnonzero(active.ravel())
    exact = np.zeros(active.size)
    exact[keep] = spsolve(a[keep][:, keep].tocsc(), rhs.ravel()[keep])
    mg = Multigrid(np, active, coarsest=20)
    mg.set_diag(diag)
    x, _, res = mg.solve(rhs, np.zeros(shape), 1e-12, 100)
    assert res < 1e-12 and np.abs(x.ravel() - exact).max() < 1e-9 * np.abs(exact).max()
    for n in (16, 32, 64):
        mg = Multigrid(np, np.ones((n, n, n), bool), coarsest=64)
        mg.set_diag(np.full((n, n, n), 1e-2))
        assert mg.solve(rng.normal(size=(n, n, n)), np.zeros((n, n, n)), 1e-8, 100)[2] <= 1e-8


@pytest.mark.parametrize("hd", [0.2, 0.6])
def test_blood_depletion_matches_ode(hd: float) -> None:
    """Blood depletion along a vessel against an independent 1D integration, at two hematocrits.

    When the oxygen tension varies slowly along the vessel (length 20 lambda), axial tissue diffusion is
    negligible and the uptake per length is the radial solution `line_uptake` at the local blood tension, so the blood
    tension follows  Q C'(P) dP/dz = -q(P)  (Hill curve, starting at the inlet value), integrated here with
    scipy.integrate.solve_ivp. The solver's profile away from the two ends (3 lambda) must agree within 0.6 mmHg
    (measured worst cases 0.39 mmHg at hd = 0.2, where the curve is steepest, and 0.03 mmHg at 0.6, while the blood
    loses 80 and 60 mmHg: the line source takes up within 1% of the Bessel value, see
    test_first_order_vessel_worst_case_error). The hematocrit enters the content, so a solver that ignored the flow
    result's hematocrit would be off by tens of mmHg.
    """
    h, lam, d, length, flow = 10.0, 30.0, 6.0, 600.0, 1.0
    params, res, blood = linear_params(h, lam / h), Resistance(), Blood(SoluteParams())
    net, fr = make_vessels([[0, 0, 0], [0, 0, length]], [[0, 1]], d, flow, hd)
    r = solve(net, fr, params, res, spacing=h, margin=(120.0, 120.0, -d / 2), device="cpu", tol=1e-6, balance_tol=1e-5)
    assert r.converged
    k_wall, d_alpha, q_um3 = float(wall_resistance(res, np.array([d]))[0]), params.diff * 1e8, flow * 1e6 / 60.0

    def rate(z: float, p: np.ndarray) -> float:
        return -line_uptake(d, lam, k_wall, p[0], d_alpha) / (q_um3 * blood.slope(p[0], hd))

    ref = solve_ivp(rate, [0, length], [80.0], t_eval=r.piece_position[:, 2], rtol=1e-9, atol=1e-9).y[0]
    inner = (r.piece_position[:, 2] > 3 * lam) & (r.piece_position[:, 2] < length - 3 * lam)
    assert 20.0 < 80.0 - ref[-1] and np.abs(r.piece_po2 - ref)[inner].max() < 0.6


def diamond_pass(pieces: np.ndarray, rng: np.random.Generator) -> tuple[BloodPass, np.ndarray, np.ndarray, tuple]:
    """BloodPass of a diamond graph with random wall conductances, consistent flows and hematocrits.

    Nodes 0 and 1 are inflow nodes, merging in node 2 (segments 0, 1 -> 2), which feeds segment 2 to node 3, where
    it splits into segments 3 and 4 that rejoin in node 6 through nodes 4 and 5 (segments 5, 6). Hematocrits
    conserve red cells at every node (so oxygen is conserved at the junctions).

    Returns:
        (BloodPass, results of run(), first piece index of each segment, (node_from, node_to, flow, hd)).
    """
    nf, nt = np.array([0, 1, 2, 3, 3, 4, 5]), np.array([2, 2, 3, 4, 5, 6, 6])
    q = np.array([3.0, 1.0, 4.0, 2.5, 1.5, 2.5, 1.5]) * 1.0e4
    hmix = (3 * 0.3 + 1 * 0.5) / 4
    h3 = hmix * 1.1
    h4 = (4 * hmix - 2.5 * h3) / 1.5
    hd = np.array([0.3, 0.5, hmix, h3, h4, h3, h4])
    bp = BloodPass(Blood(SoluteParams()), nf, nt, q, hd, pieces, 80.0)
    n = int(pieces.sum())
    out = bp.run(rng.uniform(0.0, 300.0, n), rng.uniform(0.0, 30.0, n))
    return bp, out, np.cumsum(pieces) - pieces, (nf, nt, q, hd)


def test_blood_pass_conserves_oxygen_and_mixes_at_junctions() -> None:
    """Diamond graph with random wall losses: (1) inflow minus outflow equals the total loss to the walls, (2) the
    flux leaving a merge node equals the sum of the incoming fluxes (hematocrits conserve red cells), (3) the two
    branches leaving a split node start at the same tension (flow-weighted mixing at the node, whatever their
    hematocrits), and (4) a node fed by two branches of different tension passes on their mix, not either one."""
    pieces = np.array([3, 1, 5, 2, 7, 4, 6])
    bp, (_, _, f_in, f_out), first, _ = diamond_pass(pieces, np.random.default_rng(0))
    last = first + pieces - 1
    inflow, outflow = f_in[first[[0, 1]]].sum(), f_out[last[[5, 6]]].sum()
    assert abs(inflow - outflow - (f_in - f_out).sum()) < 1e-10 * inflow
    assert abs(f_in[first[2]] - f_out[last[0]] - f_out[last[1]]) < 1e-10 * inflow
    blood, hd = bp.blood, bp.hd
    start = [blood.po2(f_in[first[s]] / bp.flow[s], hd[s]) for s in (3, 4)]
    assert abs(start[0] - start[1]) < 1e-7
    end = [blood.po2(f_out[last[s]] / bp.flow[s], hd[s]) for s in (0, 1)]
    mixed = blood.po2(f_in[first[2]] / bp.flow[2], hd[2])
    assert min(end) + 0.5 < mixed < max(end) - 0.5


def test_blood_pass_stiff_low_flow_pieces_are_monotone_and_converge_in_piece_length() -> None:
    """Low flow with strong wall exchange (a stiff piece: G / (Q C') up to 1e3): the tension relaxes monotonically
    to the tissue value without overshoot or alternation (the implicit midpoint rule gave 9, 47, 13, 45 ... here),
    and the tension at the vessel end changes by less than 0.05 mmHg between 20 and 80 pieces (the exponential step
    is exact for a linear curve; basis: measured 0.010 mmHg worst case over the flows below, limit 5 times that)."""
    blood = Blood(SoluteParams())
    for q in (30.0, 300.0, 3000.0):
        ends = []
        for n in (5, 20, 80):
            bp = BloodPass(blood, np.array([0]), np.array([1]), np.array([q]), np.array([0.4]), np.array([n]), 50.0)
            f_out = bp.run(np.full(n, 50.0 / n), np.full(n, 30.0))[3]
            tension = blood.po2(f_out / q, 0.4)
            assert (np.diff(tension) <= 1e-9).all() and tension.min() >= 30.0 - 1e-9
            ends.append(tension[-1])
        assert abs(ends[1] - ends[2]) < 0.05


@pytest.mark.parametrize("p_in, p_cell", [(80.0, 0.0), (20.0, 0.0), (80.0, 5.0), (20.0, 60.0), (5.0, 60.0)])
def test_blood_pass_stiff_pieces_keep_oxygen_nonnegative_and_match_ode(p_in: float, p_cell: float) -> None:
    """One segment with very stiff pieces (G_total up to 1e5 against Q = 1e4 um3/s, hypoxic tissue at 0 mmHg or
    reoxygenating tissue at 60), both directions: the outflow oxygen flux is never negative, the tension handed on
    stays between the inlet and tissue values (the Simpson secant removed 8% too much oxygen and handed on -517 mmHg),
    and the total exchange agrees with an accurate ODE integration  Q C'(P) dP/ds = -G (P - P_cell)  within
    0.03 / n^1.5 of the full swing  Q |C(P_in) - C(P_cell)|  for n pieces (measured worst 1.9e-2 for one piece, 1.0e-3
    for 4 and 1.7e-4 for 16, all at the soft G = 1e2 where the secant step is the limit; stiff cases agree to 1e-12)."""
    blood, hd, q = Blood(SoluteParams()), 0.45, 1.0e4
    for g_total in (1.0e2, 1.0e3, 1.0e4, 1.0e5):
        ode = solve_ivp(
            lambda s, p, g=g_total: -g * (p - p_cell) / (q * blood.slope(p, hd)),
            (0.0, 1.0),
            [p_in],
            rtol=1e-11,
            atol=1e-13,
            method="LSODA",
        ).y[0, -1]
        total = q * (blood.content(p_in, hd) - blood.content(ode, hd))
        swing = q * abs(blood.content(p_in, hd) - blood.content(p_cell, hd))
        for n in (1, 4, 16):
            bp = BloodPass(blood, np.array([0]), np.array([1]), np.array([q]), np.array([hd]), np.array([n]), p_in)
            _, _, f_in, f_out = bp.run(np.full(n, g_total / n), np.full(n, p_cell))
            tension = blood.po2(f_out / q, hd)
            assert f_out.min() >= 0.0
            assert tension.min() >= min(p_in, p_cell) - 1e-6 and tension.max() <= max(p_in, p_cell) + 1e-6
            assert abs((f_in[0] - f_out[-1]) - total) < 0.03 / n**1.5 * swing


def test_hematocrit_not_conserved_at_a_junction_is_reported() -> None:
    """Two branches (hd 0.3 and 0.5, flows 30 and 10 nl/min) merge into a vessel; conserving hd is 0.35. A 29 percent
    mismatch (hd 0.45) is rejected with a ValueError; a 0.14 percent mismatch (hd 0.3505, below the 1 percent limit)
    solves with a warning and the created oxygen reported; hd 0.35 gives no warning and zero created oxygen to
    round-off."""
    pts = [[-100, 0, 0], [100, 0, 0], [0, 0, 80], [0, 0, 240]]
    segs = [[0, 2], [1, 2], [2, 3]]
    out = []
    for hd_out in (0.45, 0.3505, 0.35):
        net, fr = make_vessels(pts, segs, 8.0, [30.0, 10.0, 40.0], [0.3, 0.5, hd_out])
        if hd_out == 0.45:
            with pytest.raises(ValueError, match="hematocrit"):
                solve(net, fr, spacing=10.0, margin=60.0, device="cpu")
        else:
            out.append(solve(net, fr, spacing=10.0, margin=60.0, device="cpu"))
    assert any("hematocrit" in w for w in out[0].warnings) and out[0].junction_source != 0.0
    assert not any("hematocrit" in w for w in out[1].warnings) and abs(out[1].junction_source) < 1e-9 * out[1].uptake
    assert abs(out[1].inflow - out[1].outflow - out[1].uptake) < 1e-9 * out[1].uptake


def test_every_flowing_segment_takes_part_and_flow_direction_is_followed() -> None:
    """A series of three thin segments 0 -> 1 -> 2 -> 3 along z whose last segment is stored backwards (start node
    3, end node 2) with negative flow, so the solver must re-orient it: every flowing segment, the last one
    included, takes up oxygen, the segment fluxes add up to the total uptake, and the blood tension falls along
    the flow (with increasing z), not along the stored direction of the last segment (3 nl/min: the depletion
    dominates the re-oxygenation from tissue that is fed upstream)."""
    pts = [[0, 0, 0], [0, 0, 200], [0, 0, 400], [0, 0, 600]]
    net, fr = make_vessels(pts, [[0, 1], [1, 2], [3, 2]], 6.0, [3.0, 3.0, -3.0])
    r = solve(net, fr, spacing=10.0, margin=80.0, device="cpu", inlet_po2=80.0)
    assert r.converged and np.isfinite(r.segment_flux).all() and (r.segment_flux > 0).all()
    assert abs(r.segment_flux.sum() - r.uptake) < 1e-9 * r.uptake
    order = np.argsort(r.piece_position[:, 2])
    assert (np.diff(r.piece_po2[order]) < 1e-9).all()
    assert r.segment_po2[0] > r.segment_po2[1] > r.segment_po2[2]


def test_result_grid_origin_and_spacing_locate_the_field() -> None:
    """The tissue field sits where the vessel is: a thin vessel along z at (30, 10) um in an off-center box
    (x from -170 to 230, y from -190 to 210, 10 um cells, 200 um from the walls on both sides of each axis), whose
    field decays within 30 um so that it is symmetric about the vessel: the tension-weighted centroid of the field
    computed from
    `origin + (index + 0.5) * spacing` is within 2.5 um (a quarter cell) of the vessel in x and y; a grid origin that
    is wrong by one cell would move it by 10 um."""
    h = 10.0
    net, fr = make_vessels([[30, 10, -20], [30, 10, 20]], [[0, 1]], 6.0, 1.0e7)
    r = solve(net, fr, linear_params(h, 3.0), spacing=h, box=((-170, -190, -20), (230, 210, 20)), device="cpu")
    ix, iy, iz = np.indices(r.po2.shape)
    centre = r.origin[:, None, None, None] + (np.array([ix, iy, iz]) + 0.5) * r.spacing
    weight = np.nan_to_num(r.po2)
    mid = (weight * centre[0]).sum() / weight.sum(), (weight * centre[1]).sum() / weight.sum()
    assert abs(mid[0] - 30.0) < 2.5 and abs(mid[1] - 10.0) < 2.5
    assert r.po2.shape == (40, 40, 4) and np.allclose(r.origin, [-170, -190, -20])


def test_mass_balance_and_nonnegative_on_branching_network_in_hypoxia() -> None:
    """A branching network (thin parent, one thick resolved child, one thin child) in strongly hypoxic tissue
    (Michaelis-Menten consumption 10 times the default): uptake equals consumption, oxygen tension is nowhere
    negative, the clamp at zero is below the convergence tolerance, and the solver converges."""
    pts = [[0, 0, 0], [0, 0, 200], [150, 0, 330], [-100, 60, 330]]
    segs = [[0, 1], [1, 2], [1, 3]]
    net, fr = make_vessels(pts, segs, [8.0, 30.0, 8.0], [0.2, 0.15, 0.05])
    params = SoluteParams(tissparam=(10 * SoluteParams().tissparam[0], SoluteParams().tissparam[1], 0.0))
    r = solve(net, fr, params, spacing=10.0, margin=60.0, device="cpu")
    assert r.converged and r.mass_balance_error < 1e-3 and r.clamped < 1e-2 * params.pref
    assert np.nanmin(r.po2) >= 0.0 and r.piece_po2.min() >= 0.0 and r.overshoot < 1.0
    assert (r.po2[~r.lumen] < 5.0).mean() > 0.05  # a real hypoxic region exists


def test_unreachable_linear_tolerance_blocks_convergence() -> None:
    """A linear solve stopped by its iteration limit (one CG iteration) before reaching the tolerance must not
    report convergence, and the residual it stopped at is reported."""
    net, fr = make_vessels([[0, 0, 0], [0, 0, 100]], [[0, 1]], 8.0, 1.0e3)
    r = solve(net, fr, linear_params(10.0, 3.0), spacing=10.0, margin=60.0, device="cpu", linear_maxit=1, max_outer=3)
    assert not r.converged and any("did not converge" in w for w in r.warnings) and r.linear_residuals[-1] > 1e-6


def test_linear_residual_above_tolerance_blocks_convergence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever the changes between outer iterations, a linear solve that reports a residual above its tolerance
    (forced here by wrapping `Multigrid.solve`, so the physics converges normally) means `converged` is False."""
    original = Multigrid.solve

    def poor(self: Multigrid, *args: object, **kw: object) -> tuple:
        x, iterations, _ = original(self, *args, **kw)
        return x, iterations, 0.5

    monkeypatch.setattr(Multigrid, "solve", poor)
    net, fr = make_vessels([[0, 0, 0], [0, 0, 100]], [[0, 1]], 8.0, 1.0e3)
    r = solve(net, fr, linear_params(10.0, 3.0), spacing=10.0, margin=60.0, device="cpu", max_outer=30)
    assert not r.converged and max(r.history[-1][:2]) < 1e-4 * SoluteParams().pref and r.linear_residuals[-1] == 0.5


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_finite_resolved_vessel_end_caps_take_no_wall_area(seed: int) -> None:
    """A finite resolved vessel (d = 40 um, 4 cells, length 30 cells, lambda = 3 cells, axis-aligned and two
    oblique orientations at random offsets): the middle takes up the Bessel value within 2% (measured 0.7%). The two
    end caps would otherwise take 2 pi a^2 of the wall area pi d L the faces share, 6% of it, and lower the uptake of
    the side wall by about 4% (measured before the cap rule)."""
    assert abs(first_order_ratio(10.0, 40.0, 3.0, seed, length_cells=30) - 1.0) < 0.02


def test_short_wide_segment_falls_back_to_line_source_and_box_is_used() -> None:
    """A wide segment too short to hold a lumen cell (30 um wide, 4 um long, 10 um cells) is not dropped: it exchanges
    oxygen as a line source and the solver says so; an explicit box sets the grid (60 x 60 x 80 um)."""
    net, fr = make_vessels([[30, 30, 20], [30, 30, 24]], [[0, 1]], 30.0, 1.0e3)
    r = solve(net, fr, linear_params(10.0, 3.0), spacing=10.0, box=((0, 0, 0), (60, 60, 80)), device="cpu")
    assert r.converged and r.po2.shape == (6, 6, 8) and r.uptake > 0.0
    assert any("treated as line sources" in w for w in r.warnings)


@pytest.mark.parametrize("d", [8.0, 40.0])
def test_vessel_pieces_outside_an_explicit_box_exchange_nothing(d: float) -> None:
    """A thin (8 um) and a resolved (40 um) vessel along z that runs from -300 to 300 um through a box from -100 to
    100 um takes up the same oxygen (relative difference below 1e-2) as the same vessel cut at the box faces (the
    faces at 105 um fall inside blood pieces of 10 um, so a partly outside piece is tested), since
    the pieces outside exchange nothing and their blood keeps the inlet tension (clamping them onto the edge cells
    deposited their exchange in the face cells: -12% uptake and +10 mmHg near the faces on a cut_box network). The
    result says how many pieces are outside, and the cut vessel gives no such warning."""
    h, params = 10.0, linear_params(10.0, 3.0)
    box = ((-105.0, -105.0, -105.0), (105.0, 105.0, 105.0))
    out = []
    for half in (105.0, 300.0):
        net, fr = make_vessels([[1.3, -2.2, -half], [1.3, -2.2, half]], [[0, 1]], d, 1.0e7)
        out.append(solve(net, fr, params, spacing=h, box=box, device="cpu", tol=1e-6, balance_tol=1e-5))
    inner, outer = out
    assert inner.converged and outer.converged and not inner.warnings
    assert abs(outer.uptake / inner.uptake - 1.0) < 1e-2
    assert any("40 of 60 blood pieces lie partly or fully outside the box" in w for w in outer.warnings)
    far = np.abs(outer.piece_position[:, 2]) > 110.0
    assert (outer.piece_flux[far] == 0.0).all() and np.allclose(outer.piece_po2[far][0], 80.0, atol=1e-6)


@pytest.mark.parametrize("direction", [[0.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 2.0, 0.3]])
def test_short_segments_of_a_resolved_vessel_get_their_share_of_the_wall_exchange(direction: list) -> None:
    """A straight resolved vessel (d = 40 um, h = 10 um, 400 um long) cut into 80 segments of 5 um, half a cell, axis
    aligned and oblique: every segment away from the two ends carries between 0.8 and 1.2 times the median
    segment flux (measured 0.88 to 1.11 oblique, 1.00 to 1.02 aligned; before, owning the lumen cell next to a wall
    face decided which segment got the face: 0 to 2 times the median, 17 of 97 short segments with exactly zero
    flux on the real tree), and the total uptake equals that of the vessel as one segment to 3% (measured 1.6 to 2.6%:
    the joint balls of segments shorter than the radius poke out past the free ends)."""
    u = np.array(direction) / np.linalg.norm(direction)
    n, c = 80, np.array([1.3, -2.2, 0.7])
    z = np.linspace(-200.0, 200.0, n + 1)
    pts = z[:, None] * u + c
    cut = solve(
        *make_vessels(pts, np.stack([np.arange(n), np.arange(1, n + 1)], 1), 40.0, 1.0e7),
        linear_params(10.0, 3.0),
        spacing=10.0,
        margin=100.0,
        device="cpu",
        tol=1e-6,
        balance_tol=1e-5,
    )
    whole = solve(
        *make_vessels(pts[[0, -1]], [[0, 1]], 40.0, 1.0e7),
        linear_params(10.0, 3.0),
        spacing=10.0,
        margin=100.0,
        device="cpu",
        tol=1e-6,
        balance_tol=1e-5,
    )
    middle = cut.segment_flux[8:-8]
    assert cut.converged and whole.converged
    assert middle.min() > 0.8 * np.median(middle) and middle.max() < 1.2 * np.median(middle)
    assert abs(cut.uptake / whole.uptake - 1.0) < 0.03


def test_solver_warns_about_unreliable_regimes() -> None:
    """Default Michaelis-Menten consumption has a hypoxic decay length of 28 um: a warning appears at h = 100 um (below
    0.5 cells) and not at h = 50 um; a first-order decay of 0.1 cells (below the ring table range) warns about the
    table."""
    net, fr = make_vessels([[0, 0, 0], [0, 0, 200]], [[0, 1]], 30.0, 1.0e7)
    coarse = solve(net, fr, spacing=100.0, margin=200.0, device="cpu")
    fine = solve(net, fr, spacing=50.0, margin=200.0, device="cpu")
    assert any("hypoxic decay length" in w for w in coarse.warnings)
    assert not any("hypoxic decay length" in w for w in fine.warnings)
    thin_net, thin_fr = make_vessels([[0, 0, 0], [0, 0, 200]], [[0, 1]], 8.0, 1.0e7)
    short = solve(thin_net, thin_fr, linear_params(10.0, 0.1), spacing=10.0, margin=60.0, device="cpu")
    assert any("ring table range" in w for w in short.warnings)
    # the same hypoxic decay length of 20 um at h = 100 um warns for Km = 10 mmHg but not for Km = 100 mmHg, above
    # the inlet tension of 80 mmHg (the tissue at the wall is not saturated there); max_outer 2 keeps it short
    for km, expected in ((10.0, True), (100.0, False)):
        m0 = SoluteParams().diff * 1.0e8 * km / 20.0**2
        hyp = solve(
            net, fr, SoluteParams(tissparam=(m0, km, 0.0)), spacing=100.0, margin=200.0, device="cpu", max_outer=2
        )
        assert any("hypoxic decay length" in w for w in hyp.warnings) == expected


BENDS = {
    "bend90": ([[0, 0, 0], [0, 0, 100], [100, 0, 100]], [[0, 1], [1, 2]], [40.0, 40.0], [1e7, 1e7]),
    "bend140": ([[0, 0, 0], [0, 0, 100], [64.3, 0, 176.6]], [[0, 1], [1, 2]], [40.0, 40.0], [1e7, 1e7]),
    "Y": (
        [[0, 0, 0], [0, 0, 100], [80, 0, 180], [-80, 0, 180]],
        [[0, 1], [1, 2], [1, 3]],
        [50.0, 36.0, 36.0],
        [1e7, 5e6, 5e6],
    ),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", list(BENDS))
def test_bent_and_branched_wide_vessels_agree_with_a_grid_four_times_finer(name: str) -> None:
    """Bends (90 and 140 degrees) and a Y junction of resolved vessels (36 to 50 um, 3.6 to 5 cells wide at h = 10 um,
    first-order decay length 30 um): the total uptake on 10 um cells is within 5% of the uptake on 2.5 um cells (16
    to 20 cells per diameter, converged: 5 um cells are within 2% of those). Measured 1.4%, 1.8% and 3.7%. The
    wall-area factors stay below 3, and no cell whose center lies inside a vessel (union of the cylinders and the
    ball at the joint) is left as tissue."""
    pts, segs, diam, flow = BENDS[name]
    net, fr = make_vessels(pts, segs, diam, flow)
    up = {}
    for h in (10.0, 2.5):
        r = solve(net, fr, linear_params(h, 30.0 / h), spacing=h, margin=90.0, device="cpu", tol=1e-6, balance_tol=1e-5)
        assert r.converged
        up[h] = r.uptake
    assert abs(up[10.0] / up[2.5] - 1.0) < 0.05 and r.wall_factor.max() < 3.0
    coarse = solve(net, fr, linear_params(10.0, 3.0), spacing=10.0, margin=90.0, device="cpu")
    centers = coarse.origin + (np.indices(coarse.po2.shape).reshape(3, -1).T + 0.5) * 10.0
    pts, nodes = np.asarray(pts, float), np.asarray(segs)
    inside = np.zeros(len(centers), bool)
    for (a, b), d in zip(nodes, diam):
        axis, length = pts[b] - pts[a], np.linalg.norm(pts[b] - pts[a])
        v, along = centers - pts[a], (centers - pts[a]) @ axis / length
        radial = np.linalg.norm(v - along[:, None] * axis / length, axis=1)
        inside |= (radial <= d / 2.0) & (along >= 0) & (along <= length)
    inside |= np.linalg.norm(centers - pts[1], axis=1) <= max(diam) / 2.0  # the joint ball
    assert coarse.lumen.reshape(-1)[inside].all()


def test_face_areas_follow_the_staircase_rule() -> None:
    """The faces of one chain carry areas h^2 / |n|_1 (n the unit radial direction at the face), scaled to the true
    wall area: for a vessel along z with all faces in one piece the group lengths of the faces differ by the ratio of
    the largest to the smallest |n|_1 of the faces, between 1.15 and 1.42 (measured 1.23; a replacement of the area
    by h^2 gives 1), and their sum is the length of the vessel."""
    h = 10.0
    cpl = build_exchange(
        np.array([[0.3, -0.2, -100.0]]),
        np.array([[0.3, -0.2, 100.0]]),
        np.array([60.0]),
        np.array([0.9]),
        np.array([0]),
        np.array([1]),
        np.array([-100.0, -100.0, -120.0]),
        (20, 20, 24),
        h,
        2.0,
        1000.0,
        0.0937,
    )
    length = cpl.group_length[cpl.group_face]
    assert 1.15 < length.max() / length.min() < 1.42 and abs(length.sum() / 200.0 - 1.0) < 1e-9


@pytest.mark.parametrize("d", [8.0, 40.0])
def test_wall_tension_and_segment_tension_outputs(d: float) -> None:
    """`piece_wall_po2` is the tension just outside the vessel wall: for a vessel along z at first-order consumption
    (thin 8 um, resolved 40 um, 10 um cells, decay length 30 um) it agrees within 10% of the analytic value
    A K0(x) = q K0(x) / (2 pi D alpha x K1(x)) of the radial solution at the measured flux per length q (a wall
    resistance counted twice would shift it by tens of mmHg); `segment_po2` is the length-weighted mean of the piece
    tensions (the flow is low enough for the blood to lose oxygen along the vessel), and `segment_flux` their sum."""
    h, lam, params = 10.0, 30.0, linear_params(10.0, 3.0)
    pts = [[1.3, -2.2, -100.0], [1.3, -2.2, 0.0], [1.3, -2.2, 100.0]]
    net, fr = make_vessels(pts, [[0, 1], [1, 2]], d, 30.0)
    r = solve(
        net, fr, params, spacing=h, box=((-150, -150, -100), (150, 150, 100)), device="cpu", tol=1e-6, balance_tol=1e-5
    )
    mid = np.abs(r.piece_position[:, 2]) < 40.0
    x, d_alpha = d / 2.0 / lam, params.diff * 1e8
    q = (r.piece_flux * 1e12 / r.piece_length)[mid]
    expected = q * k0(x) / (2 * np.pi * d_alpha * x * k1(x))
    assert r.converged and np.allclose(r.piece_wall_po2[mid], expected, rtol=0.10)
    for s in range(2):
        own = r.piece_segment == s
        assert np.isclose(r.segment_po2[s], np.average(r.piece_po2[own], weights=r.piece_length[own]), rtol=1e-12)
        assert np.isclose(r.segment_flux[s], r.piece_flux[own].sum(), rtol=1e-12)


def test_clamp_at_zero_counts_as_a_change(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tissue solution that undershoots zero in every iteration (forced here by lowering the linear solution of one
    corner cell by 5 mmHg in a wrapped `Multigrid.solve`, so that the balance error is unaffected) must not be
    reported as converged although the clamped field stops changing, and the size of the clamp is reported."""
    original = Multigrid.solve

    def shifted(self: Multigrid, *args: object, **kw: object) -> tuple:
        x, iterations, res = original(self, *args, **kw)
        x = x.copy()
        x[0, 0, 0] -= 5.0
        return x, iterations, res

    monkeypatch.setattr(Multigrid, "solve", shifted)
    net, fr = make_vessels([[0, 0, 0], [0, 0, 100]], [[0, 1]], 8.0, 1.0e3)
    r = solve(net, fr, linear_params(10.0, 3.0), spacing=10.0, margin=60.0, device="cpu", max_outer=15)
    assert not r.converged and r.clamped > 1.0 and max(r.history[-1][:2]) < 1e-4 * SoluteParams().pref


def test_resolved_vessel_dense_offset_scan_worst_case() -> None:
    """Quasi-2D resolved vessel (along z through the whole box, 10 um cells) at 2.01 to 3.5 cells per diameter, decay
    length 0.5, 1 and 3 cells, 21 offsets of the axis in the cell: the uptake per length is between 0.90 and 1.18 of
    the Bessel value (measured 0.96 to 1.15; the error follows the number of cell centers inside the lumen
    cross-section, e.g. at d/h = 3.0, 4 cells give +12% and 9 cells -3.6%; the mean is +1%). Random orientations
    widen the range to 0.90 to 1.18 at the tails (`test_resolved_vessel_random_orientation_scan`)."""
    h = 10.0
    for lam_cells in (0.5, 1.0, 3.0):
        params = linear_params(h, lam_cells)
        for doh in (2.01, 2.2, 2.5, 3.0, 3.5):
            d = doh * h
            k_wall = float(wall_resistance(Resistance(), np.array([d]))[0])
            exact = line_uptake(d, lam_cells * h, k_wall, 80.0, params.diff * 1e8)
            w = (max(4 * lam_cells, 4) + 6) * h
            for ox in np.linspace(0.0, 0.5, 6):
                for oy in np.linspace(0.0, ox, round(ox / 0.1) + 1):
                    c = np.array([ox, oy]) * h
                    net, fr = make_vessels([[c[0], c[1], -2 * h], [c[0], c[1], 2 * h]], [[0, 1]], d, 1.0e9)
                    box = ((-w, -w, -2 * h), (w, w, 2 * h))
                    r = solve(net, fr, params, spacing=h, box=box, device="cpu", tol=1e-6, balance_tol=1e-5)
                    ratio = r.uptake * 1e12 / (4 * h) / exact
                    assert 0.90 < ratio < 1.18, (lam_cells, doh, ox, oy, ratio)


@pytest.mark.slow
@pytest.mark.parametrize("lam_cells", [0.5, 1.0, 3.0])
def test_resolved_vessel_random_orientation_scan(lam_cells: float) -> None:
    """Resolved vessels of 2.2, 2.5 and 3.0 cells per diameter at a decay length of `lam_cells` cells, 120 random
    orientations and offsets each (seeds 6 to 125, 10 um cells, length 30 cells): the uptake per length over the
    Bessel value has, per case, its 5th to 95th percentile within 0.93 to 1.11, its mean within 0.97 to 1.05 and
    its extremes within 0.88 to 1.22. Measured on these draws over the nine cases: percentiles 0.956 to 1.087, mean
    0.997 to 1.026, worst case 0.903 to 1.178. The upper tail (1.125 to 1.178) is at d/h 2.2 and 2.5 with decay
    0.5 and 1 cells, mostly vessels lying within a few degrees of a coordinate plane; at decay 3 cells or d/h 3.0
    the range is 0.938 to 1.081. A scan of 24 draws (the earlier test) saw 0.945 to 1.076 and hid the tail."""
    for d_over_h in (2.2, 2.5, 3.0):
        ratios = np.array(
            [first_order_ratio(10.0, d_over_h * 10.0, lam_cells, seed, length_cells=30) for seed in range(6, 126)]
        )
        low, high = np.percentile(ratios, [5, 95])
        assert 0.88 < ratios.min() and ratios.max() < 1.22, (d_over_h, ratios.min(), ratios.max())
        assert 0.93 < low and high < 1.11 and 0.97 < ratios.mean() < 1.05, (d_over_h, low, high, ratios.mean())


@pytest.mark.slow
@pytest.mark.parametrize("lam_cells", [0.5, 1.0, 3.0, 8.0])
def test_first_order_worst_case_through_the_switch(lam_cells: float) -> None:
    """Worst-case error against d/h from 0.05 to 16 in fine steps through the switch at d/h = 2 (six random
    orientations and offsets each, seeds 0 to 5), first-order consumption at decay length 0.5, 1, 3 and 8 cells:
    thin within 4%, resolved within 8% (measured worst cases on these draws: 3.3% and 6.8% at decay 0.5, 2.1% and
    5.0% at 1, 1.5% and 3.7% at 3, 1.6% and 4.6% at 8 cells), and the jump across the switch is below 9% (measured
    3.5% at most). Six draws do not show the tail of resolved vessels at 2.2 to 3 cells per diameter that
    `test_resolved_vessel_random_orientation_scan` measures over 120 draws."""
    doh = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 1.9, 1.98, 2.02, 2.1, 2.2, 2.5, 3.0, 4.0, 6.0, 8.0]
    if lam_cells < 4:
        doh += [12.0, 16.0]
    worst, mean = {}, {}
    for x in sorted(doh):
        ratios = np.array([first_order_ratio(10.0, x * 10.0, lam_cells, seed, length_cells=30) for seed in range(6)])
        worst[x], mean[x] = np.abs(ratios - 1.0).max(), ratios.mean()
        assert worst[x] < (0.04 if x < 2 else 0.08), (x, ratios)
    assert abs(mean[2.02] / mean[1.98] - 1.0) < 0.09


def test_voxelize_lumen_joint_ball_has_the_radius_of_the_thickest_incident_segment() -> None:
    """A bend of a wide (50 um) and a narrower (20 um) segment on 2.5 um cells: the lumen cells are exactly the
    cells whose center lies in one of the two cylinders or in the ball at the joint, whose radius is that of the
    thickest incident segment (25 um). The cells only the ball holds (outer side of the bend, beyond the cap of the
    wide segment) are many, so dropping the ball or giving it the thinnest radius (10 um) changes the result."""
    h, origin, shape = 2.5, np.array([-60.0, -60.0, -30.0]), (72, 48, 68)
    pts, radius = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 100.0], [100.0, 0.0, 100.0]]), np.array([25.0, 10.0])
    owner = voxelize_lumen(
        pts[:-1], pts[1:], 2 * radius, np.array([0, 1]), np.array([1, 2]), np.ones(2, bool), origin, h, shape
    )
    centers = origin + (np.indices(shape).reshape(3, -1).T + 0.5) * h
    cylinders = np.zeros(len(centers), bool)
    for a, b, r in zip(pts[:-1], pts[1:], radius):
        axis = (b - a) / np.linalg.norm(b - a)
        along = (centers - a) @ axis
        radial = np.linalg.norm((centers - a) - along[:, None] * axis, axis=1)
        cylinders |= (radial <= r) & (along >= 0) & (along <= 100)
    ball = np.linalg.norm(centers - pts[1], axis=1) <= radius.max()
    assert np.array_equal(owner.reshape(-1) >= 0, cylinders | ball)
    assert (ball & ~cylinders).sum() > 100


def test_thin_pieces_with_the_midpoint_outside_the_grid_exchange_nothing() -> None:
    """A thin vessel along z from -302 to 298 um through a grid from -105 to 105 um in 10 um pieces: exactly the
    pieces whose midpoint lies inside the grid (z from -97 to 103 um) hold a valid exchange group. The piece from
    -112 to -102 um lies partly inside (3 um), but its midpoint does not, so it is dropped as the pieces outside
    are; without the midpoint filter the rings of all of them would be clamped onto the edge cells."""
    h = 10.0
    cpl = build_exchange(
        np.array([[0.3, 0.2, -302.0]]),
        np.array([[0.3, 0.2, 298.0]]),
        np.array([8.0]),
        np.array([0.9]),
        np.array([0]),
        np.array([1]),
        np.array([-105.0, -105.0, -105.0]),
        (21, 21, 21),
        h,
        2.0,
        h,
        0.0937,
    )
    middle = -302.0 + h * (np.arange(60) + 0.5)
    valid = np.zeros(60, bool)
    valid[cpl.group_piece[cpl.group_valid & ~cpl.group_face]] = True
    assert (valid == (np.abs(middle) <= 105.0)).all()


def test_thin_piece_conductance_is_scaled_by_the_weight_that_falls_on_tissue() -> None:
    """A thin vessel (4 um) 3 um outside the wall of a wide one (60 um, 10 um cells): its ring (radius 5 um)
    reaches into lumen cells, whose weight is dropped. The group length of every piece is the piece length times
    the share of the ring weight that falls on tissue cells, computed here from `ring_weights` and the lumen;
    without that scale the thin piece would exchange its whole length with the few tissue cells it reaches."""
    h, origin, shape = 10.0, np.array([-100.0, -100.0, -120.0]), (30, 20, 24)
    start, end = np.array([[0.0, 0.0, -100.0], [33.0, 0.0, -100.0]]), np.array([[0.0, 0.0, 100.0], [33.0, 0.0, 100.0]])
    cpl = build_exchange(
        start,
        end,
        np.array([60.0, 4.0]),
        np.array([0.9, 0.9]),
        np.array([0, 2]),
        np.array([1, 3]),
        origin,
        shape,
        h,
        2.0,
        h,
        0.0937,
    )
    thin = np.flatnonzero(cpl.piece_segment == 1)
    mid = start[1] + cpl.piece_t[thin, None] * (end[1] - start[1])
    g, c, w = ring_weights(mid, np.tile([0.0, 0.0, 1.0], (len(thin), 1)), np.full(len(thin), 5.0), origin, shape, h)
    share = np.bincount(g, weights=w * (cpl.owner.reshape(-1)[c] < 0), minlength=len(thin))
    own = np.isin(cpl.group_piece, thin) & ~cpl.group_face
    assert 0.3 < share.min() and share.max() < 0.95
    assert np.allclose(cpl.group_length[own], cpl.piece_length[thin] * share, rtol=1e-9)


def test_tissue_mask_matches_a_brute_force_distance() -> None:
    """`tissue_mask` against a brute-force distance of every cell center to 5 random oblique segments with ends in
    the grid (diameters 4 to 90 um, so some radii exceed the distance, and many cells lie beyond the ends): a cell is
    tissue when its distance to the finite axis is at most radius + 25 um for some segment and below the radius for
    none. The reference uses the cross product for the perpendicular distance and the end points beyond the ends,
    not the clipped projection of the code, and it differs from a version with infinite cylinders in 115 cells."""
    rng = np.random.default_rng(5)
    shape, h, origin, distance = (16, 14, 12), 10.0, np.array([-20.0, 5.0, -35.0]), 25.0
    lo, hi = origin, origin + np.array(shape) * h
    start, end, diam = rng.uniform(lo, hi, (5, 3)), rng.uniform(lo, hi, (5, 3)), rng.uniform(4.0, 90.0, 5)
    centers = origin + (np.indices(shape).reshape(3, -1).T + 0.5) * h
    near, inside, near_line = (np.zeros(len(centers), bool) for _ in range(3))
    for a, b, r in zip(start, end, diam / 2.0):
        length = np.linalg.norm(b - a)
        axis, v = (b - a) / length, centers - a
        along, perpendicular = v @ axis, np.linalg.norm(np.cross(v, axis), axis=1)
        beyond = np.where(along > length, np.linalg.norm(centers - b, axis=1), perpendicular)
        dist = np.where(along < 0, np.linalg.norm(v, axis=1), beyond)
        near |= dist <= r + distance
        inside |= dist < r
        near_line |= perpendicular <= r + distance
    mask = tissue_mask(start, end, diam, origin, shape, h, distance)
    assert np.array_equal(mask.reshape(-1), near & ~inside)
    reach = tissue_mask(start, end, diam, origin, shape, h, distance, exclude_lumen=False)
    assert np.array_equal(reach.reshape(-1), near)
    assert 100 < mask.sum() < mask.size and (near_line & ~near).sum() == 115


def test_tissue_distance_restricts_consumption_to_a_sleeve_around_the_vessel() -> None:
    """One resolved vessel (40 um) with consumption only within 60 um of its wall, 10 um cells, quasi-2D closed box,
    zero-order consumption (Km = 1e-4 mmHg), random offsets. (1) `tissue` is exactly the annulus of cell centers
    between the wall and 60 um beyond it. (2) In steady state all uptake is consumed in the sleeve (balance below
    1e-3, and the consumption equals h^3 times the Michaelis-Menten rate summed over `tissue`). (3) With zero flux
    through the closed box the sleeve is a Krogh cylinder with outer radius R = a + 60: the uptake is within 3% of
    q = M pi (R^2 - a^2) (measured 0.987 to 1.008) and outside the sleeve (beyond R + 2 cells) the field is flat,
    its mean within 2.5 mmHg of the Krogh-Erlang tension at R (measured 0.2 to 1.7) with a spread below 5% of the
    drop across the sleeve (measured 2.7% worst), not zero as for cells removed from the domain. A negative
    distance is rejected."""
    h, d, width, res = 10.0, 40.0, 60.0, Resistance()
    params = SoluteParams(tissparam=(SoluteParams().tissparam[0], 1.0e-4, 0.0))
    k_wall, d_alpha = float(wall_resistance(res, np.array([d]))[0]), params.diff * 1e8
    m0, a = params.tissparam[0], d / 2
    big_r = a + width
    q_exact = m0 * np.pi * (big_r**2 - a**2)
    p_wall = 80.0 - k_wall * q_exact
    p_edge = p_wall + m0 * (big_r**2 - a**2) / (4 * d_alpha) - m0 * big_r**2 * np.log(big_r / a) / (2 * d_alpha)
    assert p_edge > 10.0
    w = np.ceil((big_r + 60.0) / h) * h
    for seed in range(3):
        c = np.random.default_rng(seed).uniform(-0.5, 0.5, 2) * h
        net, fr = make_vessels([[c[0], c[1], -2 * h], [c[0], c[1], 2 * h]], [[0, 1]], d, 1.0e9)
        r = solve(
            net,
            fr,
            params,
            res,
            spacing=h,
            box=((-w, -w, -2 * h), (w, w, 2 * h)),
            device="cpu",
            tissue_distance=width,
            max_outer=400,
        )
        ix, iy, _ = np.indices(r.po2.shape)
        radial = np.hypot(r.origin[0] + (ix + 0.5) * h - c[0], r.origin[1] + (iy + 0.5) * h - c[1])
        assert r.converged and np.array_equal(r.tissue, (radial <= big_r) & (radial > a))
        rate = m0 * r.po2[r.tissue] / (r.po2[r.tissue] + 1.0e-4)
        assert abs(r.consumption * 1e12 - rate.sum() * h**3) < 1e-9 * r.consumption * 1e12
        assert r.mass_balance_error < 1e-3 and abs(r.uptake * 1e12 / (4 * h) / q_exact - 1.0) < 0.03
        flat = r.po2[radial > big_r + 2 * h]
        assert abs(flat.mean() - p_edge) < 2.5 and np.ptp(flat) < 0.05 * (80.0 - p_edge)
    with pytest.raises(ValueError, match="tissue_distance"):
        solve(net, fr, params, res, spacing=h, device="cpu", tissue_distance=-1.0)


def test_a_large_tissue_distance_gives_the_whole_box_result_exactly() -> None:
    """A resolved (40 um) and a thin (8 um) segment in a closed box: `tissue_distance` of 1e6 um returns the same
    field, uptake and `tissue` (every cell outside the lumen) as no distance at all, bit for bit, and a distance of
    30 um consumes less."""
    net, fr = make_vessels([[0, 0, 0], [0, 0, 100], [80, 0, 180]], [[0, 1], [1, 2]], [40.0, 8.0], 1.0e6)
    kw = {"spacing": 10.0, "margin": 60.0, "device": "cpu"}
    whole, big = solve(net, fr, **kw), solve(net, fr, tissue_distance=1.0e6, **kw)
    small = solve(net, fr, tissue_distance=30.0, **kw)
    assert np.array_equal(whole.po2, big.po2, equal_nan=True) and whole.uptake == big.uptake
    assert np.array_equal(big.tissue, ~big.lumen) and 0 < small.tissue.sum() < big.tissue.sum()
    assert small.consumption < whole.consumption and small.mass_balance_error < 1e-3


def test_overshoot_is_reported_and_warned_about(monkeypatch: pytest.MonkeyPatch) -> None:
    """The overshoot is the largest tissue tension above the highest blood tension. A converged vessel has none (0.0,
    no warning); with one cell raised by 100 mmHg in a wrapped `Multigrid.solve` (an exaggerated ring-coupling
    artifact) `overshoot` equals the excess of that cell over the inlet value and the result warns that 1 cell is
    more than 1 mmHg above the blood."""
    net, fr = make_vessels([[0, 0, 0], [0, 0, 100]], [[0, 1]], 8.0, 1.0e3)
    kw = {"spacing": 10.0, "margin": 60.0, "device": "cpu", "max_outer": 3}
    clean = solve(net, fr, linear_params(10.0, 3.0), **kw)
    assert clean.overshoot == 0.0 and not any("above the highest blood" in w for w in clean.warnings)
    original = Multigrid.solve

    def raised(self: Multigrid, *args: object, **kw: object) -> tuple:
        x, iterations, res = original(self, *args, **kw)
        x = x.copy()
        x[0, 0, 0] += 100.0
        return x, iterations, res

    monkeypatch.setattr(Multigrid, "solve", raised)
    r = solve(net, fr, linear_params(10.0, 3.0), **kw)
    assert r.overshoot > 10.0 and np.isclose(r.overshoot, np.nanmax(r.po2) - max(80.0, r.piece_po2.max()), rtol=1e-12)
    assert any(w.startswith("1 of ") and "mmHg above the highest blood tension" in w for w in r.warnings)


def test_clamped_is_zero_without_negative_tensions() -> None:
    """`clamped` is the magnitude of the most negative tension before the clamp, so 0.0 for a field that is positive
    everywhere, also for a network without any lumen cell (it was the negative of the smallest tension there)."""
    net, fr = make_vessels([[0, 0, 0], [0, 0, 100]], [[0, 1]], 8.0, 1.0e3)
    r = solve(net, fr, linear_params(10.0, 3.0), spacing=10.0, margin=60.0, device="cpu")
    assert not r.lumen.any() and np.nanmin(r.po2) > 0.0 and r.clamped == 0.0


def test_stalled_iteration_stops_early_and_says_how_to_continue() -> None:
    """A single thin vessel with q = 1e-6 nl/min (an uptake of 3e-14 cm3/s, tissue tensions of 3e-4 mmHg, far below
    the absolute tolerance) stops after 24 outer iterations as stalled, with a message that names both remedies:
    `linear_rtol` for a linear residual that is too high and `tol` for a vanishing uptake (here the cause: the
    linear residual is at its tolerance). Lowering `tol` to 1e-6 converges without warnings."""
    net, fr = make_vessels([[0, 0, 0], [0, 0, 100]], [[0, 1]], 8.0, 1.0e-6)
    stalled = solve(net, fr, spacing=10.0, margin=60.0, device="cpu")
    assert not stalled.converged and stalled.iterations < 200 and stalled.linear_residuals[-1] < 1e-7
    message = [w for w in stalled.warnings if "no longer changes the solution" in w]
    assert len(message) == 1 and "`linear_rtol`" in message[0] and "`tol`" in message[0]
    assert solve(net, fr, spacing=10.0, margin=60.0, device="cpu", tol=1e-6).converged


@pytest.mark.slow
def test_gpu_matches_cpu() -> None:
    """The CuPy path gives the CPU result to round-off on an oblique resolved vessel (skipped without CuPy)."""
    pytest.importorskip("cupy")
    u = np.array([1.0, 2.0, 0.3]) / np.linalg.norm([1.0, 2.0, 0.3])
    net, fr = make_vessels([-150 * u, 150 * u], [[0, 1]], 40.0, 1.0e7)
    out = [solve(net, fr, linear_params(10.0, 3.0), spacing=10.0, margin=120.0, device=d) for d in ("cpu", "gpu")]
    assert np.nanmax(np.abs(out[0].po2 - out[1].po2)) < 1e-8 and abs(out[0].uptake / out[1].uptake - 1) < 1e-10
