"""Newton-Krylov solver for the Green's function oxygen problem of greens_fft.problem (milestone F2b).

solve() finds (qv, qt, g0) with zero residual of upstream's equations: damped Newton steps, each linear system
solved by GMRES on the exact Jacobian with the block preconditioner of GreensProblem.precondition (dense vessel
block with the bordered g0 row, screened-Yukawa tissue inverse by FFT). Unlike upstream's relaxed fixed point, the
iteration count does not depend on the relaxation factors and the tissue and vessel unknowns are solved together.
The true residual of every Newton direction is checked: when GMRES did not solve its linear system the vessel
factorization is refreshed and the solve retried with more cycles, and a direction that is still useless (relative
residual of 0.5 or more) ends the run with status "linear_failure" instead of being line-searched.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from greens_fft.problem import GreensProblem

# True relative residual |J d + r| / |r| of a Newton direction. Below LINEAR_TOL the linear system counts as solved
# (GMRES itself is asked for 1e-3). Above it the vessel factorization is refreshed and GMRES given more cycles; if the
# residual then is still not below LINEAR_USABLE the direction is not used: any direction with a relative residual
# below 1 is a descent direction of the merit function, but one near or above 1 says nothing (measured: 450 with a
# stale factorization on the shipped sample, 2.3 and 8650 on box domains of the real tree with an anoxic core).
LINEAR_TOL = 1e-2
LINEAR_USABLE = 0.5


@dataclass
class Solution:
    """Result of solve().

    Attributes:
        qv, qt, g0: the solution (flux units; mmHg for g0). pt, pv: tissue and blood PO2 at the solution (mmHg;
            pv at low-flow points is the mean extravascular PO2 of the subsegment, as upstream reports it).
        status: "converged"; "max_steps" (a stage used all its Newton steps); "linear_failure" (GMRES left a
            relative residual of 0.5 or more on a Newton system even with a fresh vessel factorization);
            "line_search" (no damping decreased the merit function).
        message: One sentence saying where a failed run stopped (ramp stage, step, residuals); "" when converged.
        iterations: Newton steps taken. krylov: GMRES iterations summed over the steps. seconds: wall time.
        history: per step (vessel max mmHg, tissue max mmHg-equivalent, mass relative) after the step.
    """

    qv: np.ndarray
    qt: np.ndarray
    g0: float
    pt: np.ndarray
    pv: np.ndarray
    status: str
    message: str
    iterations: int
    krylov: int
    seconds: float
    history: list[tuple[float, float, float]] = field(default_factory=list)

    @property
    def converged(self) -> bool:
        """Whether the weighted residual of the last stage (the full problem) fell below the tolerance."""
        return self.status == "converged"


def solve(
    problem: GreensProblem,
    tol: float = 1e-3,
    max_steps: int = 40,
    device: str = "cpu",
    verbose: bool = False,
    ramp: tuple[float, ...] = (1.0,),
    initial: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> Solution:
    """Solve the problem from upstream's cold start (uniform tissue sink at g0, vessel efflux by length and flow),
    or from a given point.

    The consumption can be ramped (continuation): each fraction in `ramp` of the problem's own maximum consumption is
    solved in turn, starting from the previous solution; the intermediate stages use a tenfold tolerance. A stage that
    does not converge ends the ramp.

    Args:
        problem: The assembled problem (its consumption is restored afterwards, also when the run is interrupted).
        tol: Convergence tolerance (mmHg) on the largest vessel residual and on the largest tissue residual
            expressed in mmHg at the largest reaction slope (vol m0 / pcr, constant: scaling by the local slope
            amplified anoxic rows and collapsed the line search); the mass balance must close to tol relative to
            the summed reaction slope (also mmHg). Without consumption (m0 = 0: the tissue sources are zero and the
            vessels only exchange oxygen with each other) the summed conductance of the vessel points to the tissue,
            sum of 1 / (gvv_ii / diff + gamma_i / ds_i), stands in for the largest reaction slope.
        max_steps: Newton step limit per stage.
        device: "cpu" or "gpu" for sums and FFTs.
        verbose: Print one line per step.
        ramp: Fractions of the consumption to solve in turn, positive and ending with exactly 1.0 (a ramp that stops
            short would report convergence for a reduced problem).
        initial: (qv, qt, g0) to start from instead of the cold start, for example another solver's solution mapped
            to these unknowns; with a ramp it is the start of the first stage. Shapes (nnv,), (nnt,) and a float.

    Returns:
        The Solution; `status` says why a run that did not converge stopped.

    Raises:
        ValueError: If the ramp is empty, has a fraction that is not positive, or does not end at 1.0, or `initial`
            has the wrong shapes or is not finite.
    """
    if not ramp or min(ramp) <= 0.0 or ramp[-1] != 1.0:
        raise ValueError(f"ramp must be positive fractions ending with 1.0, not {ramp!r}")
    started = time.perf_counter()
    seg, nnv = problem.seg, len(problem.ax)
    if initial is not None and (
        np.shape(initial[0]) != (nnv,)
        or np.shape(initial[1]) != (len(problem.tisspoints),)
        or not (np.isfinite(initial[0]).all() and np.isfinite(initial[1]).all() and np.isfinite(initial[2]))
    ):
        raise ValueError("initial must be finite (qv (nnv,), qt (nnt,), g0)")
    low = problem.lowflow[seg]
    diff = problem.params.diff * 1e8
    selfscale = np.diag(problem.gvv) / diff + problem.gamma[seg] / problem.ds[seg]
    weight = problem.ds[seg] * problem.qq[seg] * problem.hd[seg]
    if not weight.sum() > 0.0:  # no red cells anywhere: spread the cold-start efflux by length and flow alone
        weight = problem.ds[seg] * problem.qq[seg]
    g0 = float(problem.params.g0)
    history, krylov, steps, status, message = [], 0, 0, "converged", ""

    def measure(res: dict, kt: np.ndarray, kref: float) -> np.ndarray:
        """Residual in mmHg: vessel rows (low-flow rows through the self potential), tissue rows at largest slope.

        Args:
            res: residual() output. kt: (nnt,) reaction slopes at its tissue PO2. kref: largest reaction slope
                (flux unit per mmHg, positive).

        Returns:
            (nnv + nnt + 1,) vessel, tissue and mass residuals.
        """
        v = np.where(low, res["vessel"] * selfscale, res["vessel"])
        tissue = res["tissue"] / kref
        return np.concatenate([v, tissue, [float(res["mass"]) / max(kt.sum(), 1e-3 * kref)]])

    def describe(f: np.ndarray) -> str:
        """Describe a residual.

        Args:
            f: measure() vector.

        Returns:
            The largest vessel, tissue and mass residual as a phrase.
        """
        return (
            f"vessel {np.abs(f[:nnv]).max():.3g} mmHg, tissue {np.abs(f[nnv:-1]).max():.3g} mmHg-equivalent, "
            f"mass {abs(f[-1]):.3g}"
        )

    def newton_direction(lin: dict, f: np.ndarray, maxiter: int) -> tuple[np.ndarray, int, float]:
        """GMRES on the exact Jacobian for the Newton direction at the linearization `lin`.

        Args:
            lin: linearize() output at the current point. f: measure() of its residual (only to size the unknowns).
            maxiter: GMRES restart cycles (30 iterations each).

        Returns:
            The direction (nnv + nnt + 1,), the GMRES iterations used, and the true relative residual
            |J d + r| / |r| of the linear system (inf when the direction is not finite).
        """
        res, nt = lin["res"], len(f) - nnv - 1
        size = nnv + nt + 1
        rhs = -np.concatenate([res["vessel"], res["tissue"], [float(res["mass"])]])

        def apply(x: np.ndarray) -> np.ndarray:
            """Jacobian times a stacked direction.

            Args:
                x: (nnv + nnt + 1,) vessel, tissue and g0 parts.

            Returns:
                (nnv + nnt + 1,) the Jacobian applied to x.
            """
            a, b, c = problem.jacobian(lin, x[:nnv], x[nnv : nnv + nt], x[-1], device)
            return np.concatenate([a, b, [float(c)]])

        def inverse(x: np.ndarray) -> np.ndarray:
            """Block preconditioner.

            Args:
                x: (nnv + nnt + 1,) stacked right-hand side.

            Returns:
                (nnv + nnt + 1,) the approximate solution of J d = x.
            """
            a, b, c = problem.precondition(lin, x[:nnv], x[nnv : nnv + nt], x[-1], device)
            return np.concatenate([a, b, [c]])

        count: list[float] = []
        direction, _ = gmres(
            LinearOperator((size, size), matvec=apply),
            rhs,
            M=LinearOperator((size, size), matvec=inverse),
            rtol=1e-3,
            restart=30,
            maxiter=maxiter,
            callback=count.append,
            callback_type="pr_norm",
        )
        if not np.isfinite(direction).all():
            return direction, len(count), np.inf
        return direction, len(count), float(np.linalg.norm(apply(direction) - rhs) / np.linalg.norm(rhs))

    try:
        problem.scale_consumption(ramp[0])
        if initial is None:
            qt = problem.consumption(np.full(len(problem.tisspoints), g0))
            qv = -qt.sum() * weight / weight.sum()
        else:
            qv, qt, g0 = np.array(initial[0], dtype=float), np.array(initial[1], dtype=float), float(initial[2])
        for stage, fraction in enumerate(ramp):
            problem.scale_consumption(fraction)
            params = problem.params
            stage_tol = tol if stage == len(ramp) - 1 else 10 * tol
            kref = problem.vol * params.tissparam[0] / params.tissparam[1]
            if kref == 0.0:  # no consumption: no reaction slope to express the flux residuals in mmHg
                kref = (1.0 / selfscale).sum()
            lin = problem.linearize(qv, qt, g0, device)
            fresh = True  # the vessel factorization of `lin` was made at its own point
            f = measure(lin["res"], lin["kt"], kref)
            status = "max_steps"
            for step in range(1, max_steps + 1):
                if np.abs(f).max() < stage_tol:
                    status = "converged"
                    break
                direction, count, linear = newton_direction(lin, f, 3)
                krylov += count
                if linear >= LINEAR_TOL:  # the vessel factorization may be stale: refresh it and solve harder
                    if not fresh:
                        lin, fresh = problem.linearize(qv, qt, g0, device), True
                    direction, count, linear = newton_direction(lin, f, 10)
                    krylov += count
                    if linear >= LINEAR_USABLE:
                        status = "linear_failure"
                        message = (
                            f"stage {fraction:g} step {step}: GMRES left a relative residual {linear:.3g} on the "
                            f"Newton system with a fresh vessel factorization; the iterate has {describe(f)}"
                        )
                        break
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
                    if np.isfinite(ft).all() and np.linalg.norm(ft) < (1.0 - 1e-4 * damping) * merit:
                        break
                    damping /= 2.0
                else:
                    status = "line_search"
                    message = (
                        f"stage {fraction:g} step {step}: no damping down to 1e-3 decreased the merit function "
                        f"{merit:.3g} at an iterate with {describe(f)}"
                    )
                    break
                qv, qt, g0 = (
                    qv + damping * direction[:nnv],
                    qt + damping * direction[nnv:-1],
                    g0 + damping * direction[-1],
                )
                # The vessel factorization only preconditions: reuse it while GMRES stays cheap and the steps full.
                stale = lin["lu"] if count <= 20 and damping == 1.0 else None
                lin = problem.linearize(qv, qt, g0, device, stale)
                fresh = stale is None
                f = measure(lin["res"], lin["kt"], kref)
                history.append((np.abs(f[:nnv]).max(), np.abs(f[nnv:-1]).max(), abs(f[-1])))
                if verbose:
                    print(
                        f"stage {fraction:g} step {step}: damping {damping:.3g} gmres {count} "
                        f"vessel {history[-1][0]:.3e} tissue {history[-1][1]:.3e} mass {history[-1][2]:.3e}",
                        flush=True,
                    )
            else:
                if np.abs(f).max() < stage_tol:
                    status = "converged"
            if status == "max_steps":
                message = f"stage {fraction:g}: {max_steps} Newton steps left {describe(f)} (tolerance {stage_tol:g})"
            if status != "converged":
                break
    finally:
        problem.scale_consumption(1.0)
    return Solution(
        qv,
        qt,
        g0,
        lin["res"]["pt"],
        lin["res"]["pv"],
        status,
        message,
        steps,
        krylov,
        time.perf_counter() - started,
        history,
    )
