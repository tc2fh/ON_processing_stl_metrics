"""Tests of greens_fft.problem, greens_fft.solver and greens_fft.whole_tree (FFT Green's function solver).

Fast tests (CPU, seconds) build a small branched network with real gradients and compare GreensProblem and solve with
greens.simulate (CPU) point by point: two inflows with different hematocrit and PO2 meeting at a junction, a low-flow
branch, blood PO2 falling from 100 to 16 mmHg, tissue PO2 between 13 and 51 mmHg. Upstream's own fixed-point
iteration does not converge on this network once the tissue falls below about 10 mmHg (measured: 400 to 5000
iterations without convergence at consumption factors of 0.55 and up), so the comparison with it stays above that;
the starved regime (negative PO2, consumption switched off) is tested against the equations themselves.

Running notes (verified on the 1.5 mm box of the real tree and on the shipped sample, consumption 0.1 times the
default, against greens.simulate with errfac 1e-6 on the GPU):
- The rebuilt vessel points, wall resistance, hull and convective march agree with upstream (cv to 1e-6, pv to the
  1e-3 mmHg tolerance of upstream's own root finder). At upstream's converged solution the residual of the equations
  is 5e-3 mmHg (vessel rows), 5e-4 mmHg equivalent (tissue rows), 1e-6 relative (mass): the F1 level.
- The tangent of the march and the Jacobian agree with central differences to 1e-8 relative.
- Newton-Krylov from upstream's cold start converges in 6 steps (box, 57 GMRES iterations) and 4 steps (sample, 12
  GMRES iterations); pt differs from upstream by 6e-3 mmHg (box) and 8e-4 mmHg (sample), g0 by 3e-4 and 1e-3 mmHg.
- The shipped sample at the default consumption (1.25e-3, 1141 low-flow points) converges in 7 steps (GPU, about 47 s;
  upstream's own iteration does not converge in 350 s). It failed before the Newton direction was checked: GMRES
  returned a direction with a true residual of 450 at step 3 and the stale vessel factorization was never refreshed.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

import greens_fft.problem as problem_module
from greens_fft.problem import GreensProblem
from greens_fft.solver import solve

try:
    import cupy

    GPU = cupy.cuda.runtime.getDeviceCount() > 0
except Exception:  # noqa: BLE001 - any import or driver failure means no GPU test
    GPU = False

TREE = Path(__file__).resolve().parents[1] / "Harvard_Manual_Optic_decimated_1mfaces" / "netflow_largest_tree"
LOW = np.array([4500.0, 6000.0, 1500.0])
# Branched test network: nodes (um) and segments (start, end, flow in nl/min, hematocrit, diameter in um). Segments 0
# and 1 flow into node 3 with hematocrit 0.45 and 0.20 (flow weighted 0.33 / 0.9 after it); segment 4 is a low-flow
# branch that leaves node 4 with a tenth of a nl/min. Node 0, an outflow, comes before the inflow nodes 1 and 2 in the
# boundary node order so that the inlet tensions cannot be taken from the wrong boundary nodes unnoticed.
POINTS = [(380, 150, 75), (20, 60, 75), (20, 240, 75), (150, 150, 75), (250, 150, 75), (250, 260, 75)]
INLETS = (1, 2)  # the inflow nodes
SEGMENTS = [
    (1, 3, 6.0, 0.45, 12.0),
    (2, 3, 3.0, 0.20, 10.0),
    (3, 4, 9.0, 0.33 / 0.9, 14.0),
    (4, 0, 8.9, 0.33 / 0.9, 12.0),
    (4, 5, 0.1, 0.33 / 0.9, 6.0),
]
BOX = np.array([500.0, 400.0, 200.0])  # explicit tissue box of the upstream comparisons: 10 x 8 x 4 cells of 50 um


def branched(scale: float = 1.0, hd: float | None = None) -> tuple:
    """Build the branched test network and its flow result.

    Args:
        scale: Factor on all diameters (10 gives vessels wider than two cells at 50 um).
        hd: Hematocrit of every segment instead of the SEGMENTS values (0 gives plasma only).

    Returns:
        The input network (q = 0) and a netflow.FlowResult whose network carries the flows and hematocrits.
    """
    netflow = pytest.importorskip("netflow")
    ends = np.array([[a, b] for a, b, *_ in SEGMENTS])
    count = len(SEGMENTS)
    degree = np.bincount(ends.ravel(), minlength=len(POINTS))
    boundary = np.flatnonzero(degree == 1)
    network = netflow.Network(
        title="branched",
        box=(1.0, 1.0, 1.0),
        grid=(1, 1, 1),
        lb=50.0,
        maxl=50.0,
        nodsegm=int(degree.max()),
        segname=np.arange(1, count + 1) * 10,
        segtyp=np.full(count, 5),
        segnodname=ends + 1,
        diam=scale * np.array([s[4] for s in SEGMENTS]),
        q=np.zeros(count),
        hd=np.full(count, 0.4),
        nodname=np.arange(1, len(POINTS) + 1),
        cnode=np.array(POINTS, dtype=float),
        bcnodname=boundary + 1,
        bctyp=np.full(len(boundary), 2),
        bcprfl=np.zeros(len(boundary)),
        bchd=np.full(len(boundary), 0.4),
    )
    nan = np.full(count, np.nan)
    result = netflow.FlowResult(
        network=dataclasses.replace(
            network,
            q=np.array([s[2] for s in SEGMENTS]),
            hd=np.array([s[3] if hd is None else hd for s in SEGMENTS]),
            segtyp=np.full(count, 4),
        ),
        flowing=np.ones(count, dtype=bool),
        ista=ends[:, 0],
        iend=ends[:, 1],
        nodpress=np.array(POINTS, dtype=float) @ np.array([0.01, 0.02, 0.03]),
        segpress=nan,
        lseg=nan,
        cond=nan,
        tau=nan,
        velocity=nan,
        viscosity=nan,
        converged=True,
        iterations=1,
        warnings=[],
        log="",
    )
    return network, result


def branched_problem(
    factor: float = 0.5,
    inlets: tuple[float, float] = (100.0, 100.0),
    hd: float | None = None,
    lowflowcrit: float = 150.0,
    scale: float = 1.0,
) -> tuple:
    """Build the Green's problem of the branched network in the explicit box with upstream's hull.

    Args:
        factor: Consumption relative to the default.
        inlets: Blood PO2 (mmHg) at the inflow nodes of segment 0 and segment 1.
        hd: Hematocrit of every segment instead of the SEGMENTS values.
        lowflowcrit: Low-flow criterion of the parameters (150 makes only segment 4 low flow).
        scale: Factor on all vessel diameters.

    Returns:
        (network, boundary PO2, SoluteParams, Resistance, GreensProblem).
    """
    greens = pytest.importorskip("greens")
    from scripts.netflow_to_greens import cut_box

    network, flow = branched(scale, hd)
    cut, po2 = cut_box(network, flow, np.zeros(3), BOX, 50.0, 1.0)
    at = {int(n): i for i, n in enumerate(cut.nodname)}
    for i, name in enumerate(cut.bcnodname):
        for inlet, node in zip(inlets, INLETS):
            if po2[i] > 0.0 and np.allclose(cut.cnode[at[int(name)]], POINTS[node]):
                po2[i] = inlet
    base = greens.SoluteParams()
    params = dataclasses.replace(
        base,
        errfac=1e-6,
        nmax=800,
        lowflowcrit=lowflowcrit,
        tissparam=(base.tissparam[0] * factor, *base.tissparam[1:]),
    )
    resistance = greens.Resistance()
    return cut, po2, params, resistance, GreensProblem(cut, po2, params, resistance)


def wall_gap(origin: np.ndarray, shape: tuple, spacing: float, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Brute force, for the cell centers of a lattice: distance to the nearest vessel wall and inside-a-lumen flag.

    Args:
        origin: Low corner of the lattice (um). shape: Cells per axis. spacing: Cell size (um).
        scale: The factor on the diameters of SEGMENTS that the network was built with.

    Returns:
        Two arrays of the lattice shape: the smallest distance of the cell center to a segment axis minus its radius
        (negative inside a lumen), and whether the center is closer to an axis than its radius.
    """
    centers = [origin[a] + (np.arange(shape[a]) + 0.5) * spacing for a in range(3)]
    cells = np.stack(np.meshgrid(*centers, indexing="ij"), axis=-1)
    gap, inside = np.full(shape, np.inf), np.zeros(shape, dtype=bool)
    for a, b, _, _, diameter in SEGMENTS:
        start = np.array(POINTS[a], dtype=float)
        axis = np.array(POINTS[b], dtype=float) - start
        along = np.clip(((cells - start) @ axis) / (axis @ axis), 0.0, 1.0)
        distance = np.linalg.norm(cells - start - along[..., None] * axis, axis=-1)
        gap, inside = np.minimum(gap, distance - scale * diameter / 2.0), inside | (distance < scale * diameter / 2.0)
    return gap, inside


def box_problem(size: float, spacing: float, factor: float = 0.1) -> tuple:
    """Build the Green's problem for a box of the real largest tree.

    Args:
        size: Edge length of the cubic box (um). spacing: Tissue grid spacing (um).
        factor: Consumption relative to the default.

    Returns:
        (network, boundary PO2, SoluteParams, Resistance, GreensProblem); skips when greens or the tree is missing.
    """
    greens = pytest.importorskip("greens")
    netflow = pytest.importorskip("netflow")
    from scripts.netflow_to_greens import cut_box

    if not (TREE / "Network.dat").exists():
        pytest.skip("the real largest tree is not available")
    full = netflow.Network.from_file(TREE / "Network.dat")
    flow = netflow.simulate(full, netflow.RheolParams.from_file(TREE / "RheolParams.dat"), solver="direct")
    network, po2 = cut_box(full, flow, LOW, LOW + size, spacing, 40.0)
    base = greens.SoluteParams()
    params = dataclasses.replace(
        base,
        errfac=1e-6,
        nmax=400,
        tissparam=(base.tissparam[0] * factor, *base.tissparam[1:]),
    )
    resistance = greens.Resistance()
    return network, po2, params, resistance, GreensProblem(network, po2, params, resistance)


@pytest.mark.parametrize(("inlets", "scale"), [((100.0, 100.0), 1.0), ((100.0, 60.0), 1.0), ((100.0, 60.0), 10.0)])
def test_problem_and_solver_reproduce_greens_simulate_on_a_branched_network(
    inlets: tuple[float, float], scale: float
) -> None:
    """Same hull, equations, blood PO2 at every point (also low flow) and field as greens.simulate (CPU).

    The network has a junction of unequal hematocrits, a low-flow branch, unequal inlet tensions in the second and
    third case, and blood falling by 60 to 80 mmHg. In the third case the vessels are 60 to 140 um wide, so points of
    neighboring segments are within upstream's near-field distance. Tolerances: the residual of the equations at
    upstream's solution is 5e-3 mmHg (its root finder's tolerance); the solutions agree to 5e-3 (measured 1.2e-3 on pt,
    2.2e-3 on pv).
    """
    greens = pytest.importorskip("greens")
    network, po2, params, resistance, problem = branched_problem(inlets=inlets, scale=scale)
    ref = greens.simulate(network, po2, params, resistance, device="cpu")
    assert ref.converged
    assert (problem.tisspoints == ref.tisspoints).all()
    assert ref.pv.max() - ref.pv.min() > 40.0 and ref.pt.min() < 20.0  # gradients; tissue near the Michaelis constant
    low = problem.lowflow[problem.seg]
    assert problem.lowflow.sum() == 1 == np.asarray(ref.lowflow).sum() and low.sum() == 3
    kref = problem.vol * params.tissparam[0] / params.tissparam[1]
    res = problem.residual(ref.qv, ref.qt, ref.g0)
    assert np.abs(res["vessel"][~low]).max() < 5e-3
    assert np.abs(res["vessel"][low]).max() < 1e-3 * np.abs(ref.qv).max()
    assert np.abs(res["tissue"]).max() / kref < 1e-3
    assert abs(float(res["mass"])) < 1e-5 * np.abs(ref.qt).sum()
    assert np.abs(res["pv"] - ref.pv).max() < 5e-3
    solution = solve(problem, tol=1e-6)
    assert solution.converged
    assert np.abs(solution.pt - ref.pt).max() < 5e-3
    assert np.abs(solution.pv - ref.pv).max() < 5e-3
    assert abs(solution.g0 - ref.g0) < 2e-3
    assert np.abs(solution.qv - ref.qv).max() < 5e-3 * np.abs(ref.qv).max()


@pytest.mark.skipif(not GPU, reason="no CuPy or CUDA device")
def test_gpu_path_matches_the_cpu_path_on_the_branched_network() -> None:
    """The GPU sums and FFTs give the CPU solution (the kernel's float32 arithmetic costs about 1e-4 mmHg)."""
    *_, problem = branched_problem()
    cpu, gpu = solve(problem, tol=1e-6), solve(problem, tol=1e-6, device="gpu")
    assert gpu.converged
    assert np.abs(gpu.pt - cpu.pt).max() < 1e-2 and abs(gpu.g0 - cpu.g0) < 1e-2


def test_starved_tissue_consumes_nothing_where_the_tension_is_negative() -> None:
    """At four times the default consumption part of the tissue is anoxic: it must stay at zero source strength.

    Checked against the Michaelis-Menten law written out here, and with the residual and the mass balance at the end.
    """
    *_, params, _, problem = branched_problem(factor=4.0)
    solution = solve(problem, tol=1e-6)
    assert solution.converged
    negative = solution.pt < 0.0
    assert negative.any() and solution.pt.min() < -1.0
    m0, pcr = params.tissparam[0], params.tissparam[1]
    expected = np.where(negative, 0.0, -m0 * problem.vol * solution.pt / (np.abs(solution.pt) + pcr))
    assert np.abs(solution.qt - expected).max() < 1e-6 * np.abs(expected).max()
    res = problem.residual(solution.qv, solution.qt, solution.g0)
    assert np.abs(res["vessel"][~problem.lowflow[problem.seg]]).max() < 1e-5
    assert abs(solution.qv.sum() + solution.qt.sum()) < 1e-6 * np.abs(solution.qt).sum()


@pytest.mark.parametrize("tol", [1e-5, 1e-4, 1e-3, 1e-2])
def test_the_final_stage_of_a_ramp_meets_the_full_tolerance(tol: float) -> None:
    """With ramp (0.5, 1.0) the last stage converges to `tol`, not to the tenfold tolerance of the first stage."""
    *_, params, _, problem = branched_problem(factor=0.4)
    solution = solve(problem, tol=tol, ramp=(0.5, 1.0))
    assert solution.converged
    low = problem.lowflow[problem.seg]
    kref = problem.vol * params.tissparam[0] / params.tissparam[1]
    res = problem.residual(solution.qv, solution.qt, solution.g0)
    assert np.abs(res["vessel"][~low]).max() < tol
    assert np.abs(res["tissue"]).max() / kref < tol


def test_a_ramp_must_end_at_one() -> None:
    """A ramp that is empty, has a fraction that is not positive, or does not end at 1.0 is refused."""
    *_, problem = branched_problem()
    for ramp in [(), (0.5,), (0.0, 1.0), (-1.0, 1.0), (1.0, 0.5)]:
        with pytest.raises(ValueError, match="ramp"):
            solve(problem, ramp=ramp)


def test_an_interrupted_ramp_restores_the_consumption(monkeypatch: pytest.MonkeyPatch) -> None:
    """KeyboardInterrupt in the middle of the first stage leaves the problem at its own consumption."""
    *_, problem = branched_problem()
    real, calls = problem.linearize, []

    def interrupt(*args: object, **kwargs: object) -> dict:
        """linearize() that raises KeyboardInterrupt on its second call."""
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(problem, "linearize", interrupt)
    with pytest.raises(KeyboardInterrupt):
        solve(problem, ramp=(0.5, 1.0))
    assert problem.params.tissparam == problem.target_params.tissparam


def test_a_stale_vessel_factorization_that_fails_is_refreshed(monkeypatch: pytest.MonkeyPatch) -> None:
    """When every reused factorization is garbage GMRES fails, the factorization is rebuilt and the run converges."""
    *_, problem = branched_problem()
    real, fresh = problem.linearize, []

    def poisoned(qv: np.ndarray, qt: np.ndarray, g0: float, device: str = "cpu", lu: tuple | None = None) -> dict:
        """linearize() that replaces a reused vessel factorization by NaN."""
        fresh.append(lu is None)
        return real(qv, qt, g0, device, None if lu is None else (np.full_like(lu[0], np.nan), lu[1]))

    monkeypatch.setattr(problem, "linearize", poisoned)
    solution = solve(problem, tol=1e-6)
    assert solution.converged
    assert sum(fresh) >= 2  # the first factorization and at least one refresh after a failed solve


def test_a_linear_failure_is_reported_as_such(monkeypatch: pytest.MonkeyPatch) -> None:
    """If GMRES fails even with a fresh factorization the run stops with status linear_failure, not a line search."""
    *_, problem = branched_problem()
    real = problem.factorize

    def broken(qv: np.ndarray, dcdp: np.ndarray) -> tuple:
        """factorize() whose result is NaN."""
        lu, piv = real(qv, dcdp)
        return np.full_like(lu, np.nan), piv

    monkeypatch.setattr(problem, "factorize", broken)
    solution = solve(problem)
    assert not solution.converged and solution.status == "linear_failure" and solution.iterations == 0
    assert "GMRES" in solution.message and "stage 1 step 1" in solution.message


def test_running_out_of_steps_and_a_failed_line_search_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """status max_steps names the stage and the residuals; status line_search when no damping helps."""
    *_, problem = branched_problem()
    one = solve(problem, tol=1e-12, max_steps=1)
    assert one.status == "max_steps" and "1 Newton steps" in one.message and not one.converged
    real = problem.residual

    def poisoned(qv: np.ndarray, qt: np.ndarray, g0: float, device: str = "cpu") -> dict:
        """residual() that returns NaN away from the cold start (g0 = 10)."""
        res = real(qv, qt, g0, device)
        if abs(g0 - 10.0) > 1e-12:
            res["vessel"] = res["vessel"] * np.nan
        return res

    monkeypatch.setattr(problem, "residual", poisoned)
    stuck = solve(problem)
    assert stuck.status == "line_search" and not stuck.converged and "merit" in stuck.message


def test_cold_start_without_red_cells_is_finite() -> None:
    """With zero hematocrit everywhere the cold start spreads the efflux by length and flow instead of dividing by 0."""
    *_, problem = branched_problem(hd=0.0, lowflowcrit=1e-6)
    solution = solve(problem, max_steps=1)
    assert np.isfinite(solution.qv).all() and np.isfinite(solution.qt).all() and solution.qv.sum() > 0.0


def test_empty_or_out_of_lattice_tissue_is_a_value_error() -> None:
    """An empty tissue domain, or an index outside the lattice, raises ValueError."""
    network, po2, params, resistance, _ = branched_problem()
    for bad in (np.empty((0, 3), dtype=int), np.array([[0, 0, 99]]), np.array([[-1, 0, 0]])):
        with pytest.raises(ValueError, match="tissue|lattice"):
            GreensProblem(network, po2, params, resistance, bad)


def diamond(grid: tuple[int, int, int] = (8, 8, 4), flows: tuple[float, ...] = (1.0, 0.5, 0.5, 0.5, 0.5, 1.0)) -> tuple:
    """Build the six segment network of docs/greens_audit.md: one vessel that splits in two, which merge again.

    Args:
        grid: Tissue points along x, y, z of the 200 x 200 x 100 um box.
        flows: Flow of each segment (nl/min).

    Returns:
        (network with flows and hematocrit 0.4 on 8 um vessels, boundary PO2 with the inlet at 60 mmHg).
    """
    netflow = pytest.importorskip("netflow")
    network = netflow.Network(
        title="diamond",
        box=(200.0, 200.0, 100.0),
        grid=grid,
        lb=30.0,
        maxl=40.0,
        nodsegm=3,
        segname=np.arange(1, 7),
        segtyp=np.full(6, 5),
        segnodname=np.array([[1, 2], [2, 3], [2, 4], [3, 5], [4, 5], [5, 6]]),
        diam=np.full(6, 8.0),
        q=np.array(flows),
        hd=np.full(6, 0.4),
        nodname=np.arange(1, 7),
        cnode=np.array(
            [[10, 100, 50], [60, 100, 50], [100, 70, 50], [100, 130, 50], [140, 100, 50], [190, 100, 50]], float
        ),
        bcnodname=np.array([1, 6]),
        bctyp=np.array([5, 5]),
        bcprfl=np.array([1.0, 1.0]),
        bchd=np.array([0.4, 0.4]),
    )
    return network, np.array([60.0, 0.0])


def assert_solver_matches_upstream(network, po2: np.ndarray, params, resistance) -> tuple:
    """Solve with greens.simulate (CPU) and with greens_fft and require the agreement of the audit's table.

    Args:
        network: The netflow.Network. po2: (nbc,) boundary PO2 (mmHg).
        params: greens.SoluteParams (errfac 1e-6). resistance: greens.Resistance.

    Returns:
        (upstream OxygenResult, greens_fft Solution, GreensProblem), after asserting that both converged with the
        same tissue points and low-flow segments, tissue and blood PO2 within 5e-3 mmHg and g0 within 2e-3 mmHg.
    """
    greens = pytest.importorskip("greens")
    reference = greens.simulate(network, po2, params, resistance, device="cpu")
    problem = GreensProblem(network, po2, params, resistance)
    solution = solve(problem, tol=1e-6)
    assert reference.converged and solution.converged
    assert (problem.tisspoints == reference.tisspoints).all()
    assert np.array_equal(problem.lowflow, np.asarray(reference.lowflow)[problem.flowing] == 1.0)
    assert np.abs(solution.pt - reference.pt).max() < 5e-3
    assert np.abs(solution.pv - reference.pv).max() < 5e-3
    assert abs(solution.g0 - reference.g0) < 2e-3
    return reference, solution, problem


@pytest.mark.parametrize(("q0fac", "pmeant"), [(0.5, 27.6815), (2.0, 41.8104)])
def test_flows_are_scaled_by_q0fac_as_upstream(q0fac: float, pmeant: float) -> None:
    """params.q0fac multiplies every flow (upstream greens.cpp: q = qdata * q0fac); it was ignored before.

    The mean tissue PO2 values are upstream's from docs/greens_audit.md (36.3055 at q0fac 1; the solver stayed there
    and was off by up to 9.7 mmHg in the tissue).
    """
    greens = pytest.importorskip("greens")
    params = dataclasses.replace(greens.SoluteParams(), errfac=1e-6, q0fac=q0fac)
    reference, solution, problem = assert_solver_matches_upstream(*diamond(), params, greens.Resistance())
    assert reference.pmeant == pytest.approx(pmeant, abs=1e-3)
    assert solution.pt.mean() == pytest.approx(pmeant, abs=2e-3)
    assert np.allclose(problem.qq, q0fac * np.array([1.0, 0.5, 0.5, 0.5, 0.5, 1.0]))


def test_the_low_flow_criterion_uses_the_scaled_flows() -> None:
    """Upstream tests |q| q0fac (hd + 0.01) < lowflowcrit m0: the low-flow branch of the branched network (0.1 nl/min)
    is an ordinary segment at q0fac 3, in upstream and here, and the two solutions agree."""
    network, po2, params, resistance, unscaled = branched_problem()
    assert unscaled.lowflow.tolist() == [False, False, False, False, True]
    scaled = dataclasses.replace(params, q0fac=3.0)
    reference, _, problem = assert_solver_matches_upstream(network, po2, scaled, resistance)
    assert not problem.lowflow.any() and not np.asarray(reference.lowflow).any()


def test_a_two_dimensional_grid_is_refused() -> None:
    """One point along z is upstream's 2D case (logarithmic kernels), which the 3D kernels solved wrongly before."""
    greens = pytest.importorskip("greens")
    network, po2 = diamond(grid=(8, 8, 1))
    with pytest.raises(ValueError, match="three-dimensional"):
        GreensProblem(network, po2, greens.SoluteParams(), greens.Resistance())


def test_a_flowing_segment_without_flow_is_refused() -> None:
    """A segment of type 4 or 5 with q = 0 (or NaN) would divide by zero in the convective march."""
    greens = pytest.importorskip("greens")
    for flow in (0.0, np.nan):
        network, po2 = diamond(flows=(1.0, 1.0, flow, 1.0, flow, 1.0))
        with pytest.raises(ValueError, match=r"finite nonzero flow.*\[3, 5\]"):
            GreensProblem(network, po2, greens.SoluteParams(), greens.Resistance())


def test_a_non_positive_flow_scale_is_refused() -> None:
    """q0fac of zero or below is refused as upstream's reader does (it gave a meaningless field before)."""
    greens = pytest.importorskip("greens")
    for q0fac in (0.0, -1.0):
        network, po2 = diamond()
        params = dataclasses.replace(greens.SoluteParams(), q0fac=q0fac)
        with pytest.raises(ValueError, match="q0fac must be positive"):
            GreensProblem(network, po2, params, greens.Resistance())


@pytest.mark.parametrize("empty_table", [False, True])
def test_without_consumption_the_field_is_the_inlet_tension(empty_table: bool) -> None:
    """m0 = 0 (the solver returned NaN before): no tissue sources, blood and tissue at the 60 mmHg of the inlet.

    Upstream reaches 60.0008 mmHg mean tissue PO2 at errfac 1e-6 (59.9615 at its default 1e-4, the number in the
    first version of docs/greens_audit.md); also with an empty resistance table.
    """
    greens = pytest.importorskip("greens")
    params = dataclasses.replace(greens.SoluteParams(), errfac=1e-6, tissparam=(0.0, 10.5, 0.0))
    resistance = greens.Resistance((), ()) if empty_table else greens.Resistance()
    reference, solution, problem = assert_solver_matches_upstream(*diamond(), params, resistance)
    assert reference.pmeant == pytest.approx(60.0008, abs=1e-3)
    assert not solution.qt.any() and np.abs(solution.qv).max() < 1e-9
    assert np.abs(solution.pt - 60.0).max() < 1e-9 and np.abs(solution.pv - 60.0).max() < 1e-9
    assert abs(solution.g0 - 60.0) < 1e-9 and not problem.lowflow.any()


def test_an_empty_resistance_table_means_no_wall_resistance() -> None:
    """Resistance((), ()) is upstream's nresis = 0 (gamma1 = 0); GreensProblem raised on it before.

    Upstream's mean tissue PO2 is 39.6871 mmHg at errfac 1e-6 (39.6703 at 1e-4, the number in docs/greens_audit.md),
    against 36.3055 with the default table.
    """
    greens = pytest.importorskip("greens")
    params = dataclasses.replace(greens.SoluteParams(), errfac=1e-6)
    reference, solution, problem = assert_solver_matches_upstream(*diamond(), params, greens.Resistance((), ()))
    assert not problem.gamma.any() and not np.asarray(reference.gamma1).any()
    assert reference.pmeant == pytest.approx(39.6871, abs=1e-3) and solution.pt.mean() == pytest.approx(
        39.6871, abs=2e-3
    )


def test_every_tissue_sum_runs_on_the_requested_device_with_one_convolver(monkeypatch: pytest.MonkeyPatch) -> None:
    """Residual, Jacobian and preconditioner all pass the device on, and the tissue convolver is built once.

    The sums and the FFT are replaced by CPU stand-ins that record the device they were asked for, so this runs
    without a GPU: before the fix the residual and the Jacobian always summed the tissue on the CPU and the
    convolver was rebuilt each time the device alternated.
    """
    *_, problem = branched_problem()
    calls = []
    real_sum, real_cls = problem_module.point_source_potential, problem_module.TissueConvolver

    def spy_sum(targets: np.ndarray, sources: np.ndarray, strength: np.ndarray, req: float, device: str = "cpu"):
        """point_source_potential that records the device and computes on the CPU."""
        calls.append(("sum", device, None))
        return real_sum(targets, sources, strength, req, "cpu")

    class SpyConvolver(real_cls):
        """TissueConvolver that records the device and decay it was built for and runs on the CPU."""

        def __init__(self, axes: tuple, req: float, dtype: str = "float64", device: str = "cpu", decay=None) -> None:
            """Record the request, build for the CPU."""
            calls.append(("build", device, decay))
            super().__init__(axes, req, dtype, "cpu", decay)

    monkeypatch.setattr(problem_module, "point_source_potential", spy_sum)
    monkeypatch.setattr(problem_module, "TissueConvolver", SpyConvolver)
    nnv, nnt = len(problem.ax), len(problem.tisspoints)
    qv, qt = np.full(nnv, 5.0), np.full(nnt, -0.5)
    lin = problem.linearize(qv, qt, 30.0, "gpu")
    problem.jacobian(lin, qv, qt, 1.0, "gpu")
    problem.precondition(lin, qv, qt, 1.0, "gpu")
    problem.residual(qv, qt, 30.0, "gpu")
    assert {device for _, device, _ in calls} == {"gpu"}
    builds = [decay for kind, _, decay in calls if kind == "build"]
    assert len(builds) == 2 and builds.count(None) == 1  # one plain convolver for every call, one screened one


@pytest.mark.parametrize("distance", [40.0, 150.0])
def test_domain_lattice_and_mask_coincide_with_the_grid_solver(distance: float) -> None:
    """build_problem has the grid, cell centers and near-vessel cells of oxygen_field.solve, cell by cell.

    The mask is also checked against a brute-force distance to the nearest segment axis (center within distance of
    a wall, outside every lumen). The grid solver keeps a thin vessel's own cells as consuming (partial volume), the
    shared mask leaves out every cell whose center is inside a lumen: the two differ in exactly those cells (here
    the cell centered 5 um from the inflow node of the 12 um wide segment 0).
    """
    greens = pytest.importorskip("greens")
    import oxygen_field
    from greens_fft.whole_tree import build_problem

    network, flow = branched()
    params = greens.SoluteParams()
    problem, origin, is_tissue = build_problem(network, flow, params, 50.0, 100.0, "near", distance, 60.0)
    field = oxygen_field.solve(
        network, flow, spacing=50.0, margin=100.0, tissue_distance=distance, device="cpu", inlet_po2=60.0
    )
    assert problem.shape == field.po2.shape
    assert np.allclose(origin, field.origin, atol=1e-9, rtol=0.0)
    for axis in range(3):  # greens keeps its plane coordinates in float32
        centers = origin[axis] + (np.arange(problem.shape[axis]) + 0.5) * 50.0
        assert np.abs(problem.axes[axis] + origin[axis] - centers).max() < 1e-3
    domain = np.zeros(problem.shape, dtype=bool)
    domain[tuple(problem.tisspoints.T)] = True
    assert is_tissue.all() and 0 < domain.sum() < domain.size
    nearest, inside = wall_gap(origin, problem.shape, 50.0)
    assert (domain == ((nearest <= distance) & ~inside)).all()
    assert (field.tissue == (nearest <= distance)).all()
    assert (domain != field.tissue).sum() == (inside & (nearest <= distance)).sum() == 1


def test_domain_other_than_near_hull_or_box_raises_and_all_domains_share_the_lattice() -> None:
    """An unknown DOMAIN is an error (it used to become the hull); hull, box and near have one lattice."""
    greens = pytest.importorskip("greens")
    from greens_fft.whole_tree import build_problem

    network, flow = branched()
    params = greens.SoluteParams()
    for domain, distance in (("Hull", 150.0), ("near ", 150.0), ("", 150.0), ("near", None), ("near", -1.0)):
        with pytest.raises(ValueError, match="domain|distance"):
            build_problem(network, flow, params, 50.0, 100.0, domain, distance)
    near, origin, _ = build_problem(network, flow, params, 50.0, 100.0, "near", 100.0)
    box, box_origin, _ = build_problem(network, flow, params, 50.0, 100.0, "box")
    hull, _, _ = build_problem(network, flow, params, 50.0, 100.0, "hull")
    assert near.shape == box.shape == hull.shape and np.array_equal(origin, box_origin)
    assert len(box.tisspoints) == int(np.prod(box.shape)) > max(len(near.tisspoints), len(hull.tisspoints))


def test_statistics_and_arrays_cover_tissue_points_only() -> None:
    """Lumen points of a box-domain run are left out of the statistics and the .npz arrays, whose units add up."""
    greens = pytest.importorskip("greens")
    from greens_fft.whole_tree import build_problem, summarize

    network, flow = branched(scale=10.0)  # 60 to 140 um wide: lumen cells at 50 um
    params = dataclasses.replace(greens.SoluteParams(), errfac=1e-6, nmax=400)
    params = dataclasses.replace(params, tissparam=(params.tissparam[0] * 0.2, *params.tissparam[1:]))
    problem, origin, is_tissue = build_problem(network, flow, params, 50.0, 100.0, "box", None, 100.0)
    solution = solve(problem, tol=1e-4)
    assert solution.converged
    inside = wall_gap(origin, problem.shape, 50.0, 10.0)[1]
    assert 0 < inside.sum() and np.array_equal(~inside[tuple(problem.tisspoints.T)], is_tissue)
    summary, arrays = summarize(problem, solution, origin, is_tissue, 50.0)
    json.dumps(summary)
    pt = solution.pt[is_tissue]
    stats = summary["tissue_po2_mmHg"]
    assert summary["tissue_points_in_statistics"] == is_tissue.sum() < summary["tissue_points_in_problem"]
    assert stats["mean"] == pytest.approx(pt.mean()) and stats["min"] == pt.min() and stats["max"] == pt.max()
    assert stats["median"] == pytest.approx(np.median(pt)) and stats["fraction_below_10"] == (pt < 10.0).mean()
    grid = arrays["tissue_po2"]
    assert np.isnan(grid).sum() == grid.size - is_tissue.sum() and np.array_equal(~np.isnan(grid), ~inside)
    assert np.allclose(grid[tuple(problem.tisspoints[is_tissue].T)], pt, atol=1e-4)  # float32 storage
    assert np.array_equal(arrays["origin"], origin) and tuple(arrays["shape"]) == problem.shape
    assert arrays["spacing"] == 50.0
    assert np.allclose(arrays["point_position"], problem.ax + origin)
    assert arrays["segment_name"].tolist() == [10, 20, 30, 40, 50]
    assert np.array_equal(arrays["point_segment"], arrays["segment_name"][problem.seg])
    assert arrays["point_efflux"].sum() == pytest.approx(solution.qv.sum() * 1e-12)
    assert arrays["segment_efflux"].sum() == pytest.approx(arrays["point_efflux"].sum())
    assert summary["uptake_cm3_O2_per_s"] == pytest.approx(summary["blood_supply_cm3_O2_per_s"], rel=1e-6)
    for name, mean in zip(arrays["segment_name"], arrays["segment_po2"]):
        assert mean == pytest.approx(solution.pv[arrays["point_segment"] == name].mean())


def test_march_tangent_and_jacobian_match_finite_differences() -> None:
    """The exact tangent of the convective march and the Jacobian of residual() equal central differences."""
    *_, problem = box_problem(600.0, 100.0)
    rng = np.random.default_rng(0)
    nnv, nnt = len(problem.ax), len(problem.tisspoints)
    qv = rng.random(nnv) * 20.0 + 5.0
    qt = -rng.random(nnt)
    g0, e = 30.0, 1e-5
    dqv, dqt, dg0 = rng.standard_normal(nnv), rng.standard_normal(nnt) * 0.1, 0.5
    _, dcv = problem.march(qv, dqv)
    fd = (problem.march(qv + e * dqv) - problem.march(qv - e * dqv)) / (2 * e)
    assert np.abs(fd - dcv).max() < 1e-3 * np.abs(dcv).max()
    lin = problem.linearize(qv, qt, g0)
    jac = problem.jacobian(lin, dqv, dqt, dg0)
    plus = problem.residual(qv + e * dqv, qt + e * dqt, g0 + e * dg0)
    minus = problem.residual(qv - e * dqv, qt - e * dqt, g0 - e * dg0)
    for rows, key in zip(jac, ("vessel", "tissue", "mass")):
        fd = (plus[key] - minus[key]) / (2 * e)
        assert np.abs(rows - fd).max() < 1e-5 * max(np.abs(fd).max(), 1e-12)


def test_jacobian_with_low_flow_and_junctions_matches_finite_differences() -> None:
    """The same check on the branched network: low-flow rows, the junction of unequal hematocrits, tissue points."""
    *_, problem = branched_problem()
    rng = np.random.default_rng(3)
    nnv, nnt = len(problem.ax), len(problem.tisspoints)
    qv, qt = rng.random(nnv) * 20.0 + 5.0, -rng.random(nnt)
    dqv, dqt, dg0, g0, e = rng.standard_normal(nnv), rng.standard_normal(nnt) * 0.1, 0.5, 30.0, 1e-5
    lin = problem.linearize(qv, qt, g0)
    jac = problem.jacobian(lin, dqv, dqt, dg0)
    plus = problem.residual(qv + e * dqv, qt + e * dqt, g0 + e * dg0)
    minus = problem.residual(qv - e * dqv, qt - e * dqt, g0 - e * dg0)
    for rows, key in zip(jac, ("vessel", "tissue", "mass")):
        fd = (plus[key] - minus[key]) / (2 * e)
        assert np.abs(rows - fd).max() < 1e-5 * max(np.abs(fd).max(), 1e-12)


def test_newton_solution_has_vanishing_residual_and_closes_the_mass_balance() -> None:
    """From the cold start the solver converges and the residual of the equations vanishes (tissue PO2 in range)."""
    *_, problem = box_problem(600.0, 100.0)
    solution = solve(problem, tol=1e-6)
    assert solution.converged
    res = problem.residual(solution.qv, solution.qt, solution.g0)
    low = problem.lowflow[problem.seg]
    assert np.abs(res["vessel"][~low]).max() < 1e-5
    assert abs(float(res["mass"])) < 1e-6 * np.abs(solution.qt).sum()
    assert solution.pt.min() >= 0.0 or solution.qt[solution.pt < 0].max() == 0.0


def test_continuation_in_consumption_reaches_the_same_solution() -> None:
    """solve(ramp=(0.5, 1.0)) converges to the same field as the direct solve (pt within 1e-3 mmHg)."""
    *_, problem = box_problem(600.0, 100.0)
    direct = solve(problem, tol=1e-6)
    ramped = solve(problem, tol=1e-6, ramp=(0.5, 1.0))
    assert direct.converged and ramped.converged
    assert np.abs(ramped.pt - direct.pt).max() < 1e-3
    assert abs(ramped.g0 - direct.g0) < 1e-3


@pytest.mark.slow
def test_solver_reproduces_greens_simulate_on_the_box_of_f1() -> None:
    """On the 1.5 mm box: same hull, pt within 1e-2 mmHg and g0 within 1e-2 mmHg of the upstream solution."""
    greens = pytest.importorskip("greens")
    network, po2, params, resistance, problem = box_problem(1500.0, 50.0)
    pytest.importorskip("cupy")
    if not greens.has_gpu():
        pytest.skip("needs the GPU for the upstream reference and the solver")
    reference = greens.simulate(network, po2, params, resistance, device="gpu")
    assert reference.converged
    assert (problem.tisspoints == reference.tisspoints).all()
    solution = solve(problem, tol=1e-3, device="gpu")
    assert solution.converged
    assert np.abs(solution.pt - reference.pt).max() < 1e-2
    assert abs(solution.g0 - reference.g0) < 1e-2


@pytest.mark.slow
def test_shipped_sample_at_the_default_consumption_converges() -> None:
    """The shipped sample at 1.25e-3 (1141 low-flow points) converges: it did not while GMRES failures were ignored.

    Reference values of the verified run (GPU, 7 Newton steps): g0 26.1817, tissue PO2 from 6.51 to 64.0.
    """
    greens = pytest.importorskip("greens")
    pytest.importorskip("cupy")
    if not greens.has_gpu():
        pytest.skip("needs the GPU")
    network, po2 = greens.read_network(str(Path(__file__).resolve().parents[1] / "GreensV4_GPU" / "network.dat"))
    params = dataclasses.replace(greens.SoluteParams(), errfac=1e-6, nmax=400)
    solution = solve(GreensProblem(network, po2, params, greens.Resistance()), tol=1e-3, device="gpu")
    assert solution.converged
    assert solution.g0 == pytest.approx(26.1817, abs=2e-3) and solution.pt.min() == pytest.approx(6.51, abs=0.02)


def test_warm_start_from_a_solution_takes_no_step_and_from_a_perturbed_point_finds_the_same_solution() -> None:
    """initial=(qv, qt, g0): the converged solution is accepted at once, a perturbed one converges to it."""
    *_, problem = branched_problem()
    cold = solve(problem, tol=1e-6)
    assert cold.converged
    same = solve(problem, tol=1e-6, initial=(cold.qv, cold.qt, cold.g0))
    assert same.converged and same.iterations == 0 and same.krylov == 0
    assert np.array_equal(same.qv, cold.qv) and same.g0 == cold.g0
    rng = np.random.default_rng(7)
    start = (cold.qv * (1.0 + 0.3 * rng.standard_normal(len(cold.qv))), cold.qt * 0.5, cold.g0 + 5.0)
    warm = solve(problem, tol=1e-6, initial=start)
    assert warm.converged and warm.iterations > 0
    assert np.abs(warm.pt - cold.pt).max() < 1e-4 and abs(warm.g0 - cold.g0) < 1e-4
    assert np.abs(warm.qv - cold.qv).max() < 1e-4 * np.abs(cold.qv).max()
    assert start[0][0] != cold.qv[0]  # the caller's arrays are not overwritten


def test_warm_start_with_wrong_shapes_or_non_finite_values_is_a_value_error() -> None:
    """initial must match the unknowns and be finite."""
    *_, problem = branched_problem()
    nnv, nnt = len(problem.ax), len(problem.tisspoints)
    bad_starts = [
        (np.zeros(nnv - 1), np.zeros(nnt), 1.0),
        (np.zeros(nnv), np.zeros(nnt + 1), 1.0),
        (np.zeros(nnv), np.full(nnt, np.nan), 1.0),
        (np.zeros(nnv), np.zeros(nnt), np.inf),
    ]
    for bad in bad_starts:
        with pytest.raises(ValueError, match="initial"):
            solve(problem, initial=bad)


def test_vessel_point_spacing_is_independent_of_the_lattice_spacing() -> None:
    """max_length sets the vessel points (50 um by default), the lattice stays that of the grid solver."""
    greens = pytest.importorskip("greens")
    from greens_fft.whole_tree import build_problem

    network, flow = branched()
    params = greens.SoluteParams()
    default, origin, _ = build_problem(network, flow, params, 100.0, 100.0, "box")
    fine, fine_origin, _ = build_problem(network, flow, params, 100.0, 100.0, "box", max_length=25.0)
    coarse, _, _ = build_problem(network, flow, params, 100.0, 100.0, "box", max_length=100.0)
    assert fine.shape == default.shape and np.array_equal(origin, fine_origin)
    assert len(fine.ax) > len(default.ax) > len(coarse.ax) and default.ds.max() <= 50.0 and fine.ds.max() <= 25.0
