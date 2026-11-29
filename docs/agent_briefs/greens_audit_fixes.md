# Brief: fix the defects found by the Green's function audit

Read `COMMON.md` first, then `docs/greens_audit.md` (written by another model; the lead verified items 1, 2, 3, 5, 6
against the code by reading and agrees with them). Your job is to fix the items below with tests, and to correct the
audit text where you find it wrong. Verify each claim yourself by REPRODUCING it before fixing (the audit gives the
numbers); if a claim does not reproduce, say so and do not "fix" it.

## Fix list (audit section 4 numbering)
1. `greens_fft/problem.py` ignores `params.q0fac` (upstream `greens.cpp:217` multiplies q by q0fac). Multiply, and
   check every other place that uses the flows (low-flow criterion, any totals) for the same scaling as upstream.
   Test: q0fac 0.5 and 2.0 on the small diamond network agree with `greens.simulate` as the audit's table does.
2. `greens_fft` with a 2D grid (`grid[2] == 1`): reject with a clear `ValueError` in `GreensProblem.__init__` (do not
   implement 2D). Test it.
3. `greens_py`: `g0method == 2` with `linmethod == 3` and the GPU passes `nnv+1` to `bicgstabBLASD` (upstream
   `greens.cpp:490,500`). Reject that combination in `greens_py/src/greens/simulate.py` (and any other Python entry
   that reaches it) with a clear error. Check how the `greens` package is installed: if it is NOT an editable install,
   do not reinstall it (only report that a reinstall by the lead is needed) and test the change against the source.
4. `VaryParams.dat` `p50` and `diff[1]` quirks inherited from upstream: document them in the `run_main()` docstring
   and in `docs/greens_audit.md`; no behaviour change.
5. `greens_fft/solver.py` NaN when `M0 == 0` (kref = 0): handle M0 == 0 (short circuit or guard) so it matches
   `greens.simulate` (a pure-vessel solve). Test against the audit's number (`pmeant` 59.9615 on the diamond case).
6. Empty `Resistance((), ())` crashes `wall_resistance` (`oxygen_field/physics.py`): upstream treats `nresis = 0` as
   zero wall resistance. Verify what upstream does, then return zeros for an empty table, update the docstring (it
   now says at least one entry is required) and test. Check callers in `oxygen_field` still behave.
11. `GreensProblem` with a flowing segment of q == 0: reject with a clear `ValueError`. Test it.

Items 7 to 10 stay as they are (parity or already decided); only make sure each is stated plainly in the audit's
"known limits" wording. Also correct anything else in the audit you find wrong while reproducing (constants, line
numbers, claims), and add a short "Fixes applied" section at the end of `docs/greens_audit.md` listing what changed
and where.

## Rules
- Touch only: `greens_fft/`, `greens_py/src/greens/` (Python files only), `oxygen_field/physics.py`, their tests, and
  `docs/greens_audit.md`. Another agent (`advected-orch`) is editing other parts of `oxygen_field/` (capillary,
  coupling, solver, multigrid, blood) right now: do not edit those files, and do not run the whole suite; run only the
  test files for what you touch plus `tests/test_oxygen_field.py -m "not slow"` once at the end.
- No cluster, no ssh, no commits, no `uv sync`, no reinstalling packages, no GUI windows, no sub-agents.
- Minimal functions, docstrings, no em dashes, `uvx ruff check` clean on touched files.
- Report in messages under 500 words each (part 1/N): per item, reproduced or not, the change, the test, the result.

## Handover notes
(none yet)
