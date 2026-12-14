# Brief: fix round 3 for the flow regulation stage 1 (2026-12-13)

For the agent that wrote `flow_regulation/` and `tests/test_flow_regulation.py`. Rules as before: only those files, no
commit, lint only them, no em dash, `uv run --no-sync --group viewer ...` from the repo root with `OMP_NUM_THREADS=2`
(these short test runs stay on this machine).

The final check confirmed round 2: the three defects are fixed (two-vessel case ends at 150.778 and 150.968 um like the
independent integration; the long-period cycle agrees to 5e-9; peak memory 405 MB at 1600 oscillating vessels), a scan
of 40 runs around both Hopf points gave no wrong label, residuals of all Table 3 solves are at most 1.6e-15, and the
reviewer calls the code fit to build on. Two defects remain, both in what happens after a root is found unstable.

## 1. Only the most unstable direction is displaced (MEDIUM)

Started exactly on an equilibrium with two uncoupled unstable modes, only the most unstable one is displaced; the
other vessels stay exactly on their unstable equilibrium with amplitude 0 and pass as part of a limit cycle
(`allclose(0, 0)`). Measured: shear [60, 57.5]: vessel 1 at 100.9659 um with amplitude 0, from the control state
102.4733 um with amplitude 71.52; four vessels at shear 60: three at 102.0474 instead of 103.4797 um.

## 2. The displacement ignores the side the state came from (MEDIUM)

Two identical vessels, K = 253.5 (and 252.5, 254.5, 255.5), started 1e-4 to 1e-3 BELOW the root: `relax` polishes
onto the root, displaces with a fixed sign and ends at 150.778 um; an independent integration from the same start
ends at 89.230 um. The state had a side and the code threw it away.

## Required (one mechanism for both)

When the root is unstable, do not displace by a fixed vector. Express the deviation of the current state from the
root in the eigenvectors (solve for the coefficients), and amplify its components along EVERY unstable eigenvector to
a size of 1e-3, keeping their sign and phase; where a component is zero to within the noise (an exact start), use the
eigenvector itself. All stable components are dropped (the state is put back on the root in those directions) or
kept, whichever you can justify in one sentence in the docstring. Tests: the two measured cases of item 1 (every
vessel ends where the run from the control state ends), and item 2 from below and from above the root at K = 253.5
(each ends where the independent integration from the same start ends).

## 3. One survivor to close

Loosening the agreement of the amplitudes between windows from 1e-3 to 0.2 survives all tests. Add a test with a
slowly decaying spiral whose amplitude falls by roughly 10 % per window: it must not be returned as a limit cycle.
Choose time constants that make this test cheap (a few seconds). The other survivors are accepted: the window
threshold of 20 periods, the collapse threshold (a convention), a sine window in place of the Hann window, and Reg
applied to the deviation only (the same thing while S_tone = 0 at control).

## Report
What you did and the numbers for items 1 to 3, the test result with its run time, and the length of `relax`. Under
250 words.
