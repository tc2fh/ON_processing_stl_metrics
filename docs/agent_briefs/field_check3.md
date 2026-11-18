# Brief: independent check of the grid solver after its third fix round

Read `COMMON.md` in this folder first. Adversarial: find real defects; do not approve by default. Report only. Do not
spawn sub-agents. Usage is limited: this is a focused check, not a full review.

HARD RULE: never edit, create or delete anything inside the repository (the lead is committing to git while you work).
For mutation tests or experiments copy the package into your scratch subfolder and run it from there, never mutate
files in place.

## Target
`oxygen_field/` and `tests/test_oxygen_field.py`. Spec `docs/whole_field_oxygen_spec.md`. History: the earlier review
brief `field_reviewer.md` and the fix briefs `field_fixer.md`, `field_fixer3.md` in this folder (read their last
handover notes to learn what the third fix round claims). GPU runs need
`uv run --no-sync --group viewer --with "cupy-cuda13x>=14.2.0" python ...`.

## The two conditions the last review set, to verify with your own references
1. The blood pass must not create oxygen. Claimed fix: an L-stable exponential step with an exact secant slope. Check
   on single vessels, chains, bifurcations with unequal flows, near-zero flow, strong uptake (blood nearly emptied in
   one piece), reversed flow, and on the real tree
   (`Harvard_Manual_Optic_decimated_1mfaces/netflow_largest_tree/`): outflow plus uptake equals inflow, no piece above
   its upstream value, `junction_source` and `clamped` truly zero or honestly reported, and convergence of the outer
   loop not bought by a clamp.
2. Accuracy must be stated honestly. Claimed: thin vessels within about 3%; resolved vessels at 2 to 3.5 cells per
   diameter about +-10 to 12% per position (mean +1 to +2%); a warning when the hypoxic decay length is under half a
   cell. Measure against an analytic or finely resolved reference at random sub-cell offsets and oblique directions;
   check that docstrings, spec and test limits say what you measure and that the tests would fail if it got worse.

## Also check (each briefly)
- Other claims of the third round: vessels outside the box exchange nothing; per-segment distribution of uptake; joint
  balls at bends; reduced overshoot. Anything the fixes broke.
- New parameter regime decided by the owner on 2026-11-17 (`docs/oxygen_modeling_notes.md`): human hemoglobin (P50
  26.7, n 2.7), M0 3.75e-4 with Michaelis constant 10.5 (and 2.5e-4 with 1.6), D*alpha 6e-10, inlet 75 mmHg. Does the
  solver behave there (convergence, warnings, the blood curve and its linear extensions with other Hill parameters)?
- A tissue mask (consumption and statistics restricted to grid points within a distance of a vessel; elsewhere no
  consumption) will be added next. Say where in the code it must enter and what could go wrong (multigrid coarsening,
  mass balance, the no-flux box faces).
- Planted bugs in a scratch copy: which survive the tests?

## Report (in parts, each under 500 words)
Findings ranked by severity with reproductions and file:line; evidence for what holds; what you could not verify; a
plain verdict on each of the two conditions.
