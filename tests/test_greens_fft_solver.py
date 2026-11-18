"""Tests of greens_fft.problem and greens_fft.solver (FFT Green's function solver), milestone F2a and F2b.

Running notes (verified on the 1.5 mm box of the real tree and on the shipped sample, consumption 0.1 times the
default, against greens.simulate with errfac 1e-6 on the GPU):
- The rebuilt vessel points, wall resistance, hull and convective march agree with upstream (cv to 1e-6, pv to the
  1e-3 mmHg tolerance of upstream's own root finder). At upstream's converged solution the residual of the equations
  is 5e-3 mmHg (vessel rows), 5e-4 mmHg equivalent (tissue rows), 1e-6 relative (mass): the F1 level.
- The tangent of the march and the Jacobian agree with central differences to 1e-8 relative.
- Newton-Krylov from upstream's cold start converges in 6 steps (box, 57 GMRES iterations) and 4 steps (sample, 12
  GMRES iterations); pt differs from upstream by 6e-3 mmHg (box) and 8e-4 mmHg (sample), g0 by 3e-4 and 1e-3 mmHg.
- Step F2c (whole tree at 50 um), notes of 2026-11-17: 18,899 vessel points, 14.0 M lattice points (hull 6.3 M). Direct
  pair sums cost 3.8 s each on an RTX 5090, dense LU 68 s. The tissue residual in the Newton merit must be scaled by
  the constant slope at p = 0 (scaling by the local slope amplified hypoxic rows and collapsed the line search).
  Continuation in consumption (ramp argument of solve) is needed; on a 5 mm cube at 0.1 times the default the last
  stage still stalls at tissue residual about 0.8 mmHg-equivalent (GMRES 65 iterations). Whole tree not converged.
  Even a 2 mm cube at 100 um with 0.3 times the default consumption does not converge in 13 steps (40 percent of the
  points below 1 mmHg; with the ramp 17 percent), so no fast regression test of the merit scaling exists; the
  verified cases (box and sample) below are unchanged by it: g0 27.07217 and 46.93672, pt within 5.6e-3 and 7.9e-4.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

TREE = (
    Path(__file__).resolve().parents[1]
    / "Harvard_Manual_Optic_decimated_1mfaces"
    / "netflow_largest_tree"
)
LOW = np.array([4500.0, 6000.0, 1500.0])


def box_problem(size: float, spacing: float, factor: float = 0.1):
    """Build the Green's problem for a box of the real largest tree.

    Args:
        size: Edge length of the cubic box (um). spacing: Tissue grid spacing (um).
        factor: Consumption relative to the default.

    Returns:
        (network, boundary PO2, SoluteParams, Resistance, GreensProblem); skips when greens or the tree is missing.
    """
    greens = pytest.importorskip("greens")
    netflow = pytest.importorskip("netflow")
    from greens_fft.problem import GreensProblem
    from scripts.netflow_to_greens import cut_box

    if not (TREE / "Network.dat").exists():
        pytest.skip("the real largest tree is not available")
    full = netflow.Network.from_file(TREE / "Network.dat")
    flow = netflow.simulate(
        full, netflow.RheolParams.from_file(TREE / "RheolParams.dat"), solver="direct"
    )
    network, po2 = cut_box(full, flow, LOW, LOW + size, spacing, 40.0)
    base = greens.SoluteParams()
    params = dataclasses.replace(
        base,
        errfac=1e-6,
        nmax=400,
        tissparam=(base.tissparam[0] * factor, *base.tissparam[1:]),
    )
    resistance = greens.Resistance()
    return (
        network,
        po2,
        params,
        resistance,
        GreensProblem(network, po2, params, resistance),
    )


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


def test_newton_solution_has_vanishing_residual_and_closes_the_mass_balance() -> None:
    """From the cold start the solver converges and the residual of the equations vanishes (tissue PO2 in range)."""
    from greens_fft.solver import solve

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
    from greens_fft.solver import solve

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
    from greens_fft.solver import solve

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
