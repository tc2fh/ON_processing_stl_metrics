# Brief: grid solver, fourth round: honest accuracy statements, small defects, and the near-vessel tissue mask

Read `COMMON.md` in this folder first. You write code. Do not spawn sub-agents. Do not commit (the lead commits).
Touch only `oxygen_field/`, `tests/test_oxygen_field.py` and, for the statements in part A, `docs/whole_field_oxygen_spec.md`.
Do not touch `greens_fft/` (under review) or `scripts/` (another agent is editing them). Do not reinstall packages.
GPU runs: `uv run --no-sync --group viewer --with "cupy-cuda13x>=14.2.0" python ...`.

Source of part A: the independent check of 2026-11-17 (agent field-check-3). Its scripts and logs are in
`<scratchpad root>\field_check3\` (`acc3d.py` and logs, `tree2.py`, `mut.py`, `maskexp\`); reuse them, verify before
you trust them. Verdict of that check: the blood pass conserves oxygen (no defect); accuracy is mostly stated honestly
but the upper tail of resolved vessels is understated.

## A. Findings to fix
1. Resolved-vessel accuracy is understated. Measured over 120 random orientations and offsets with the test's own
   `first_order_ratio` (h 10, length 30 cells, seeds 6 to 125): decay 0.5 cells, d/h 2.2: 0.947 to 1.178; d/h 2.5:
   0.903 to 1.171; decay 1 cell: up to 1.126; decay 3 cells: 0.943 to 1.073; p5 to p95 0.96 to 1.09, mean +1 to +3%;
   the worst seeds are vessels lying almost in a coordinate plane. Wrong statements: `coupling.py` docstring item 2
   ("random orientations 0.90 to 1.10"), the test docstring near line 229 and the slow test near lines 837-848
   ("within 8%, measured worst 6.6%", true only for seeds 0 to 5), the test near 826-833 (limit 0.88 to 1.12 fails on
   seed 113), and the spec. Re-measure yourself, then state the central range (p5 to p95), the mean and the worst case
   as measured, with the number of draws, everywhere; make the tests pin those numbers on enough seeds that a
   regression fails and a lucky seed choice cannot hide the tail (fast tests stay fast; put the large scan in a slow
   test). Do not tune the model to shrink the tail.
2. Tissue above blood. On the real tree at 50 um with the owner's parameters (below) `overshoot` is 6.3 mmHg (6 cells
   of 17.9 million; worst cell 9.4 mmHg above the nearest blood), not the "1.2 mmHg" the `FieldResult` docstring
   states. State the measured numbers for both parameter sets, add a warning to `FieldResult.warnings` when the
   overshoot exceeds 1 mmHg (how many cells, how much), and a test that pins the `overshoot` field (a mutant setting
   it to 0 survives today). Do not change the coupling to remove it.
3. `FieldResult.clamped` is negative for a network without lumen cells (`solver.py` near line 286: the zero comes only
   from lumen cells). It must be >= 0 as documented. Test.
4. `voxelize_lumen` docstring says the joint ball has the radius of the thinnest incident segment; the code and the Y
   test use the largest. Make the docstring match, and add a FAST test that fails when the balls are removed or use
   the thinnest radius (both mutants survive the fast tests today).
5. Warning texts. The hypoxic warning says "5 to 14 percent too much"; measured with Km 1.6 and M0 2.5e-4 at 50 um
   (0.39 cells): thin at most +2.5%, resolved mean +1.5%, max +4.5%; at 100 um with the human set: thin +6 to +8%,
   resolved +3 to +11%. Word it with the measured ranges and where they were measured. The "stalled" message advises
   lowering `linear_rtol` also when the real cause is a vanishing uptake (single vessel, q <= 1e-4 nl/min): make the
   message true in both cases.
6. `physics.py` `Blood` docstring says value and slope are matched at both junctions; at 0.1 P50 only the value is
   (the slope jumps by a factor 2.3 to 2.4, as upstream). Correct it.
7. Surviving mutants to kill with fast tests where a fast test is possible: the `on_grid` filter (`coupling.py` near
   538; if it is truly redundant, remove it instead), the tissue-weight scaling of thin conductance (near 559), the
   `km < inlet_po2` condition of the hypoxic warning, the stall exit.
8. Style, from the lead's read: docstring lines over 120 characters (`blood.py` near 115, `solver.py` line 12,
   `coupling.py` near 31, 35, 36, 55); redundant parentheses `coupling.py` near 495.

## B. New: tissue mask (owner decision of 2026-11-17, `docs/oxygen_modeling_notes.md`, second decisions table)
Tissue (the cells that consume oxygen) becomes "every cell within a distance of a vessel wall" (150 um; 100 and 250
as sensitivity runs); the rest of the box is "not modelled". Purpose: the first whole-tree comparison with the FFT
Green's solver `greens_fft/`, which has consumption only at its tissue points in an otherwise uniform conducting
medium. So the meaning here is CONSUMPTION-ONLY: cells outside the mask stay active diffusing cells with zero
consumption (the check measured: uptake -2.3%, CG 54 instead of 13 iterations, margin-independent); do not make them
inactive.
- One new public function in `oxygen_field` (exported), usable without running the solver, because the FFT solver
  will call it to build the identical point set:
  `tissue_mask(start, end, diam, origin, shape, spacing, distance) -> bool array of the grid shape`, True where the
  cell center is within `distance` of the WALL of any given segment (axis distance <= radius + distance, measured to
  the finite segment, end caps as spheres) AND not inside a lumen (axis distance < radius). It must be exact (no
  rasterization shortcuts beyond the cell centers) and fast enough for 7,785 segments on an 18 million cell grid
  (windowed per segment like `voxelize_lumen`).
- `solve(..., tissue_distance: float | None = None)`: None keeps today's behaviour (whole box); a number restricts
  consumption to `tissue_mask` of the flowing segments (and never to lumen cells of resolved vessels). The same array
  must feed the diagonal and the reported consumption (mass balance). `FieldResult` gains `tissue` (bool, grid shape:
  the consuming cells); document that `po2` outside it is the value of a non-consuming conductor and must be excluded
  from tissue statistics. Report in the docstring what the reference measured (above) and update the module docstring's
  list of deliberate differences.
- Tests (fast): the mask against a brute-force distance computation on random segments including oblique ones, wide
  ones (radius above the distance), points beyond the ends; `tissue_distance` large equals None exactly; consumption
  is zero outside the mask and the balance still closes; an analytic or finely resolved check of one vessel with a
  finite consuming sleeve in a closed box (steady state: all uptake is consumed inside the sleeve; outside the field
  is flat).
- Whole real tree at 50 um on the GPU with `scripts/oxygen_defaults.py` if it exists by then, otherwise the same
  values typed in: human hemoglobin `p50=26.7`, `fn=2.7`, `diff=6e-10`, `tissparam=(3.75e-4, 10.5, 0.0)`, inlet 75,
  for distances 100, 150, 250 and None: report converged, iterations, time, uptake, consumption, balance, number of
  mask cells and volume, tissue (mask cells only) mean, median, p5, fraction below 1 mmHg and below 10 mmHg, blood
  min and outflow-weighted mean, overshoot. Also inflow of blood (nl/min) divided by the mask volume, in
  ml/100 ml/min: the owner wants it compared with the measured 14 ml/100 g/min. Tree files:
  `Harvard_Manual_Optic_decimated_1mfaces/netflow_largest_tree/` (see `<scratchpad root>\e2e_field.py` for loading).

## Report
Per item: what you changed (file:line), your measured numbers, tests added and which mutants they kill; the whole-tree
table of part B; anything you could not do. Full suite of `tests/test_oxygen_field.py` (fast and slow) passing, ruff
clean.
