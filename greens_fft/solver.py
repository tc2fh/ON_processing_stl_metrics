"""Newton-Krylov solver for the Green's function oxygen problem of greens_fft.problem (milestone F2b).

solve() finds (qv, qt, g0) with zero residual of upstream's equations: damped Newton steps, each linear system
solved by GMRES on the exact Jacobian with the block preconditioner of GreensProblem.precondition (dense vessel
block with the bordered g0 row, screened-Yukawa tissue inverse by FFT). Unlike upstream's relaxed fixed point, the
iteration count does not depend on the relaxation factors and the tissue and vessel unknowns are solved together.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from greens_fft.problem import GreensProblem


@dataclass
class Solution:
    """Result of solve().

    Attributes:
        qv, qt, g0: the solution (flux units; mmHg for g0). pt, pv: tissue and blood PO2 at the solution (mmHg).
        converged: whether the weighted residual fell below the tolerance. iterations: Newton steps taken.
        krylov: GMRES iterations summed over the steps. seconds: wall time. history: per step
        (vessel max mmHg, tissue max mmHg-equivalent, mass relative) after the step.
    """

    qv: np.ndarray
    qt: np.ndarray
    g0: float
    pt: np.ndarray
    pv: np.ndarray
    converged: bool
    iterations: int
    krylov: int
    seconds: float
    history: list[tuple[float, float, float]] = field(default_factory=list)


def solve(
    problem: GreensProblem,
    tol: float = 1e-3,
    max_steps: int = 40,
    device: str = "cpu",
    verbose: bool = False,
    ramp: tuple[float, ...] = (1.0,),
) -> Solution:
    """Solve the problem from upstream's cold start (uniform tissue sink at g0, vessel efflux by length and flow).

    The consumption can be ramped (continuation): each fraction in `ramp` of the problem's own maximum consumption is
    solved in turn, starting from the previous solution; the intermediate stages use a tenfold tolerance. A stage that
    does not converge ends the ramp.

    Args:
        problem: The assembled problem (its consumption is restored afterwards).
        tol: Convergence tolerance (mmHg) on the largest vessel residual and on the largest tissue residual
            expressed in mmHg at the largest reaction slope (vol m0 / pcr, constant: scaling by the local slope
            amplified anoxic rows and collapsed the line search); the mass balance must close to tol relative to
            the summed reaction slope (also mmHg).
        max_steps: Newton step limit per stage.
        device: "cpu" or "gpu" for sums and FFTs.
        verbose: Print one line per step.
        ramp: Fractions of the consumption to solve in turn, ending with 1.0 for the full problem.

    Returns:
        The Solution (converged False when a stage ran out of steps or the line search failed).
    """
    started = time.perf_counter()
    seg, nnv = problem.seg, len(problem.ax)
    low = problem.lowflow[seg]
    diff = problem.params.diff * 1e8
    selfscale = np.diag(problem.gvv) / diff + problem.gamma[seg] / problem.ds[seg]
    weight = problem.ds[seg] * problem.qq[seg] * problem.hd[seg]
    g0 = float(problem.params.g0)
    problem.scale_consumption(ramp[0])
    qt = problem.consumption(np.full(len(problem.tisspoints), g0))
    qv = -qt.sum() * weight / weight.sum()
    history, krylov, steps, converged = [], 0, 0, False

    def measure(res: dict, kt: np.ndarray, kref: float) -> np.ndarray:
        """Residual in mmHg: vessel rows (low-flow rows through the self potential), tissue rows at the largest slope."""
        v = np.where(low, res["vessel"] * selfscale, res["vessel"])
        tissue = res["tissue"] / kref
        return np.concatenate([v, tissue, [float(res["mass"]) / max(kt.sum(), 1e-3 * kref)]])

    for stage, fraction in enumerate(ramp):
        problem.scale_consumption(fraction)
        params = problem.params
        stage_tol = tol if stage == len(ramp) - 1 else 10 * tol
        kref = problem.vol * params.tissparam[0] / params.tissparam[1]
        lin = problem.linearize(qv, qt, g0, device)
        f = measure(lin["res"], lin["kt"], kref)
        for step in range(1, max_steps + 1):
            if np.abs(f).max() < stage_tol:
                break
            res, nt = lin["res"], len(qt)

            def apply(x: np.ndarray, lin: dict = lin, nt: int = nt) -> np.ndarray:
                """Jacobian times a stacked direction (vessel, tissue, g0)."""
                a, b, c = problem.jacobian(
                    lin, x[:nnv], x[nnv : nnv + nt], x[-1], device
                )
                return np.concatenate([a, b, [float(c)]])

            def inverse(x: np.ndarray, lin: dict = lin, nt: int = nt) -> np.ndarray:
                """Block preconditioner applied to a stacked right-hand side."""
                a, b, c = problem.precondition(
                    lin, x[:nnv], x[nnv : nnv + nt], x[-1], device
                )
                return np.concatenate([a, b, [c]])

            size = nnv + nt + 1
            count: list[float] = []
            direction, _ = gmres(
                LinearOperator((size, size), matvec=apply),
                -np.concatenate([res["vessel"], res["tissue"], [float(res["mass"])]]),
                M=LinearOperator((size, size), matvec=inverse),
                rtol=1e-3,
                restart=30,
                maxiter=3,
                callback=count.append,
                callback_type="pr_norm",
            )
            krylov += len(count)
            steps += 1
            merit, damping = np.linalg.norm(f), 1.0
            while damping > 1e-3:
                trial = problem.residual(
                    qv + damping * direction[:nnv],
                    qt + damping * direction[nnv:-1],
                    g0 + damping * direction[-1],
                    device,
                )
                ft = measure(trial, problem.slopes(trial["pt"]), kref)
                if (
                    np.isfinite(ft).all()
                    and np.linalg.norm(ft) < (1.0 - 1e-4 * damping) * merit
                ):
                    break
                damping /= 2.0
            else:
                break
            qv, qt, g0 = (
                qv + damping * direction[:nnv],
                qt + damping * direction[nnv:-1],
                g0 + damping * direction[-1],
            )
            # The vessel factorization only preconditions: reuse it while GMRES stays cheap and the steps full.
            stale = lin["lu"] if len(count) <= 20 and damping == 1.0 else None
            lin = problem.linearize(qv, qt, g0, device, stale)
            f = measure(lin["res"], lin["kt"], kref)
            history.append((np.abs(f[:nnv]).max(), np.abs(f[nnv:-1]).max(), abs(f[-1])))
            if verbose:
                print(
                    f"stage {fraction:g} step {step}: damping {damping:.3g} gmres {len(count)} "
                    f"vessel {history[-1][0]:.3e} tissue {history[-1][1]:.3e} mass {history[-1][2]:.3e}",
                    flush=True,
                )
        converged = bool(np.abs(f).max() < stage_tol)
        if not converged:
            break
    problem.scale_consumption(1.0)
    return Solution(
        qv,
        qt,
        g0,
        lin["res"]["pt"],
        lin["res"]["pv"],
        converged,
        steps,
        krylov,
        time.perf_counter() - started,
        history,
    )
