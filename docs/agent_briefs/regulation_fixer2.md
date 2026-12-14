# Brief: fix round 2 for the flow regulation stage 1 (2026-12-13)

For the agent that wrote `flow_regulation/` and `tests/test_flow_regulation.py`. Rules as in rounds before: only those
files, no commit, lint only them, few documented functions, no em dash, `uv run --no-sync --group viewer ...` from the
repo root with `OMP_NUM_THREADS=2`. Other agents are editing `scripts/` and its tests; leave everything else alone.
The lead changed two lines since your round 1 (`solve` rejects a non-number pressure; the test has a NaN case): read
the files again before editing.

The re-review confirmed round 1 for seven of eight findings: walking with `start` in steps of 10, 5, 2 and 1 mmHg
agrees to 2e-11 from 20 to 220 mmHg for all seven combinations, closing is reported cleanly, the states near both
Hopf points are labelled right, Hann means hold to 1.2e-5, and 38 of 40 old mutations are killed. This round is about
the decision logic of `relax`, which got more intricate than it needs to be and still has a hole. The aim is LESS
logic, not more.

## 1. Replace the kick by the eigenvalues of the Jacobian (HIGH)

The kick has a fixed alternating sign pattern, so it can be exactly orthogonal to the unstable direction. Measured:
two identical vessels at 90 mmHg with shear = 30 + K (mean D / D* - 1); the symmetric mode turns unstable at
K = 251.48. At K = 253.5 (growth +8.2e-4 per s) and K = 256.5 (+2.05e-3 per s) `relax`, started on the root, returns
steady = True at 90.2 um, while an integration with a symmetric perturbation of 1e-6 ends at 150.8 and 151.0 um. It is
detected only from a growth of 4.1e-3 per s upwards.

Required: remove the kick and its verdict logic entirely. `polish` already forms the Jacobian of the residuals at the
root; the Jacobian of the ODE follows from it (the time constants and the ln D scaling). The root is a stable
equilibrium exactly when every eigenvalue has a negative real part. Decide with a margin that is justified against the
accuracy of the finite-difference Jacobian (state both numbers in the docstring): stable below minus the margin,
unstable above plus the margin; inside the margin raise the documented "cannot decide" error (this is the onset of
oscillation itself). If the root is unstable, displace the state a small step along the real part of the most unstable
eigenvector and go on integrating. Tests: the two-vessel case above at K = 253.5 and 256.5 (not steady; ends where the
independent integration ends), K = 249 (steady), the single-vessel cases of round 1 unchanged.

## 2. A limit cycle with few periods per window is refused (MEDIUM, regression)

Shear 100, tau_d 40 s, tau_a 60 s (period 191 s, 6.3 periods per window, D 100 to 139.5 um): RuntimeError after 100
windows; before round 1 it was returned. With 5.2 periods per window the Hann mean of A is off by 8.6e-5, at the
acceptance tolerance. Required: the window follows the oscillation: once a period is measured, the window is at least
20 periods long (and never shorter than 20 max(tau_d, tau_a)). Test: the case above returns a cycle whose means agree
with an independent long integration to 1e-4.

## 3. Memory is not bounded (MEDIUM)

Only the returned samples are bounded; the dense output of every window is kept: 22.4 GB at 1600 oscillating vessels,
5.3 GB at 400. Required: no dense output; let the integrator return only the sample times you need (`t_eval`), and
state the resulting memory per window in the docstring (it should be of the order of samples times 2 n numbers).
Check it once in your scratch folder at n = 1600 and report the peak. Do not add a test for memory.

## 4. Every condition of the decision logic earns its place

Five mutations of the new logic survived all tests: all kick signs equal (gone with item 1), the amplitude condition
of the limit cycle removed, the agreement of the means removed, the later-window return threshold 0.5 changed to 1.9
(gone with item 1), the collapse threshold 1e-3 changed to 1e-6. Rule for this round: for each condition that remains
in `relax`, either a test fails when the condition is removed, or the condition is removed. If the amplitude condition
and the agreement of the means do the same job, keep one. The collapse threshold is a convention: say so in its
docstring; no test needed.

## 5. Small things
- `solve`: an infinite arterial pressure gives a RuntimeWarning instead of the ValueError; a negative or non-finite
  oxygen demand is accepted. Reject both with ValueError (one check each) and test them.
- `test_oxygen_demand...`: 0.252 and 1.830 are numbers the code produced, while the docstring says no printed number
  is used. Say plainly that they are regression values of this implementation, or replace them by a property.
- Keep the test file near 60 s in total; say what it takes.

## Report
For each item what you did and the evidence (numbers), the test result, the peak memory of item 3, the final list of
conditions in `relax` with the test that protects each, and the length of `relax` before and after. Under 400 words.
