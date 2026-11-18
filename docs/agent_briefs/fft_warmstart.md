# Brief: FFT Green's solver, diagnose the stall and compare with the grid solver through a warm start

Read `COMMON.md` in this folder first. You write code. Do not spawn sub-agents. Do not commit (the lead commits; the
fix round is committed as 6027ca4). Touch only `greens_fft/`, `tests/test_greens_fft_solver.py` and the Status section
of `docs/fft_greens_spec.md`. Do not touch `oxygen_field/` or `scripts/`. GPU runs:
`uv run --no-sync --group viewer --with "cupy-cuda13x>=14.2.0" python ...`. One GPU job at a time (stop your own
50 um ramp run first if it is still going and has not progressed; say what it had reached).

Situation: on the shared mask (150 um from the wall, `NERVE_PARAMS`, inlet 75) the whole tree does not converge from
the cold start, so the owner still has no solver-to-solver comparison. The grid solver converges on the same problem
(50 um: 601,295 consuming cells, uptake 1.0376e-5 cm3 O2/s, tissue mean 10.13, median 5.63 mmHg, 2.55% below 1 mmHg,
blood minimum 23.6 mmHg; loading and call in `<scratchpad root>\e2e_mask.py`).

## A. Diagnose before blaming the preconditioner (cheap: your 100 um ramp case stops in about 170 s)
At 5% of the consumption the tissue should sit close to the blood everywhere; that is an easy problem. Yet the line
search stalls at stage 0.05 with vessel 2.5 mmHg, tissue 2.8, tissue PO2 from -125 to +124 and blood up to 124.7 mmHg,
far above the inlet of 75. Find out why, with evidence:
- Where are the offending points (which segments: diameter, flow, hematocrit, length, number of points, low-flow or
  not; which tissue points: distance to the wall)? Is it a handful of vessels or everywhere?
- Is the stalled iterate near a true solution with a few bad rows, or far away? Is the Jacobian there singular or
  nearly so (rows with zero reaction slope where PO2 is negative, vessel points of very small flow just above the
  low-flow criterion, wide vessels whose points are closer together than their radius, tissue points right at a wall
  where the point-source kernel of a wide vessel is not the wall value)?
- Does the same case converge on the hull domain, or with the lumen points left in? That separates "near domain" from
  "parameters".
State the cause you can prove and what you could not determine. Fix it only if the fix is a defect in `greens_fft/`
(not a change of the model); otherwise report options.

## B. Warm start (new argument, tested)
`solve(..., initial: tuple[np.ndarray, np.ndarray, float] | None = None)`: start from the given (qv, qt, g0) instead
of the cold start (with a ramp it is the start of the first stage). Fast CPU test: started from a converged solution
it returns converged with zero Newton steps; started from a perturbed one it returns the same solution as the cold
start.

## C. Compare with the grid solver without relying on the cold start
In a scratch script (not in the package): run `oxygen_field.solve` on the whole tree (50 um, 150 um, `NERVE_PARAMS`,
inlet 75, GPU) and build the Green's problem with `build_problem` on the same lattice. Map the grid solution to
Green's unknowns: qv per vessel point from the grid solver's piece or segment fluxes (state exactly how; check that
the units and the total agree), qt = minus the cell volume times the consumption at the grid tissue tension on the
Green's tissue points, g0 from the mass row or a least-squares fit (say which). Then report:
1. The Green's residual AT the grid solution: vessel rows (mmHg: distribution, the worst segments and what they are),
   tissue rows (mmHg-equivalent), mass. This measures how far the two models are apart, independent of Newton.
2. `solve(initial=...)` from that point: does it converge? Steps, GMRES iterations, time, status and message.
3. If it converges: cell by cell on the Green's tissue points: mean, median and 95th percentile of |difference|, bias,
   the same split by distance to the nearest wall (0 to 50, 50 to 100, 100 to 150 um); per segment: blood tension
   difference (flow-weighted mean and worst) and efflux difference; totals (uptake, tissue mean, median, fractions
   below 1 and 10 mmHg, blood minimum) side by side. Save the JSON and `.npz` and give the paths.
4. If it does not converge: where it stops, and the same comparison at reduced consumption (factor 0.1, both solvers
   at that factor) so the owner gets at least one converged comparison on the shared mask.
Do not loosen tolerances to make anything pass.

## Report
Several short messages (each under 400 words): A findings; B change and tests; C numbers; what you could not do. Fast
tests pass without and with CuPy; `uvx ruff check` clean; spec Status updated truthfully.
