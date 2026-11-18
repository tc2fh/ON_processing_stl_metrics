# Brief: adversarial review of the whole-field grid oxygen solver, milestone A

Read `COMMON.md` in this folder first. Find real defects; do not approve by default. Report only: do not edit
repository files, do not reinstall packages. Do not spawn sub-agents. Usage is limited: prioritize by risk.

## Target
`oxygen_field/` (`physics.py`, `coupling.py`, `blood.py`, `multigrid.py`, `solver.py`, `__init__.py`) and
`tests/test_oxygen_field.py`. Spec: `docs/whole_field_oxygen_spec.md`. Background: `docs/oxygen_modeling_notes.md`,
`docs/oxygen_literature_notes.md` sections 1 and 3. Upstream physics it must match: `GreensV4_GPU/` (`blood.cpp`,
`convect.cpp`, `greens.cpp` gamma1 and units, `tissrate.cpp.dat`, `input.cpp` constants). Public entry point:
`oxygen_field.solve(network, flow_result, params, resistance, spacing, inlet_po2, margin, box=None, device, ...)`.
CuPy is not installed in the environment: run GPU code with
`uv run --no-sync --group viewer --with "cupy-cuda13x>=14.2.0" python ...` and `CUDA_PATH` set; a Linux GPU cluster is
available through sbatch only (`docs/cluster.md`; at most two jobs, names `o2_*`).

## The writer's claims (verify independently; trust nothing)
- Physics: blood curve equals upstream including the linear extensions; unit conversions correct.
- Thin vessels (diameter below 2 cells): a Koch-type ring kernel (source and cell average spread over a ring of radius
  max(a, 0.5 h) with trilinear weights; analytic ln(rho_e / a) / (2 pi D alpha) in series with the wall resistance;
  rho_e from a 5-point table "measured on the screened lattice Green function"); uptake per length within 3% of the
  analytic line solution P = A K0(r / lambda) for d/h from 0.1 to 1.9, axis-aligned and oblique and off-center.
- Tissue volume of a cell is reduced by thin-vessel lumen volume.
- Resolved vessels (2 cells or wider): voxel lumen, area-corrected wall faces; error 4 to 7% at 2 to 4 cells per
  diameter, about 1% at 16; oblique noisier per piece (sd 9%), same mean.
- Switch-over at d = 2 h: a 5 to 9% jump in uptake (not tuned; test limit 12%).
- Blood depletion against a scipy ODE within 0.15 mmHg; mass balance to 1e-5; non-negative oxygen in hypoxia.
- Multigrid matches a sparse direct solve to 1e-9; CG iterations 14, 17, 19, 20 for 16^3 to 128^3.
- Against `greens.simulate` on the shipped sample (`GreensV4_GPU/network.dat`), on the Green's box: uptake +1.5%,
  -0.6%, -0.6% at h = 20, 10, 5 um; tissue mean 1.0 to 1.5 mmHg lower; a far-field offset of about -2 mmHg that does
  not shrink with h, which the writer BELIEVES (unverified) comes from the infinite domain with reference level g0
  against a closed box, and from Green's low-flow segments.
- Whole real tree, default brain consumption, inlet 80 mmHg: 50 um, 18.0 M cells, converged in 12 outer iterations,
  52 s (blood pass on the host 46 s), 3.6 GB GPU; tissue mean 0.16 mmHg at 100 um.
- Writer's own doubts: the ring coupling is not an M-matrix and two cells of 18 M exceed the blood value (87.7 against
  80 mmHg next to a 95 um vessel), no clamp; margin effect not measured; outer Picard needs 33 to 55 iterations on the
  sample; blood pass dominates time; 16 wide segments too short to hold a lumen cell fall back to line sources.

## Attack in this order
1. Is the analytic validation itself right? Re-derive the line and cylinder solutions independently (first-order and
   Michaelis-Menten or zero-order Krogh), check the tests compute what they claim, and test cases the writer did not:
   vessels at many random orientations and offsets, d/h across 0.05 to 3 in fine steps (look for the worst case, not
   the average), short segments, a straight vessel split into several pieces inside one cell (must equal one long
   piece), vessels near the box faces, two close parallel vessels, a bifurcation, vessels crossing at a point.
   Is the rho_e table legitimate (derived, or fitted to pass the test it is validated by)? Does it hold for other
   lambda/h, for Michaelis-Menten consumption, for anisotropic or non-cubic situations?
2. The 5 to 9% jump at the switch and the 4 to 7% error of resolved vessels at 2 to 4 cells per diameter: on the real
   tree at 50 um, what fraction of vessel length and of total uptake sits in each regime (thin, near the switch,
   resolved coarse, resolved fine)? Estimate the resulting error in total uptake and in tissue oxygen, and say whether
   50 um results are usable.
3. The far-field offset against the Green's method: test the writer's explanation instead of accepting it (for example
   enlarge the box margin and watch the offset; compare on a case with no low-flow segments; compare total uptake and
   blood exit oxygen, which do not depend on the reference level).
4. Conservation and correctness of the blood pass on general directed graphs: junction mixing, non-flowing segments,
   several inlets, reversed segments (negative flow), segments shorter than a cell, very low flow, hematocrit
   variation; compare with `greens.simulate` vessel values on small cut_box networks where it converges.
5. Solver robustness: values above the blood value (the non-M-matrix issue: how large can the overshoot get, where,
   and does it corrupt statistics?), negative values, convergence criteria (can it report converged when it is not?),
   Picard stalls, sensitivity to `relax`, `tol`, `linear_rtol`, `max_length`, `margin`, `switch_factor`; reproducibility
   CPU against GPU; float32 claims.
6. Scaling claims: time and memory at 100, 50 and, if a cluster job fits, 25 um on the real tree; whether anything is
   quadratic in segments or cells.
7. Tests: would they catch a wrong unit conversion, a transposed axis, a wrong wall area, a dropped segment?
   Mutations on a copy. Platform fragility (two tests failed once on Linux: an iteration-count spread and a 0.5 mmHg
   tolerance).
8. Project rules in COMMON.md, deviations from the spec that are not documented, accurate comments.

## Note added 2026-11-17 10:50: this is now a RE-REVIEW after a fix round (read this first)
The first review judged milestone A not met: resolved vessels 10 to 17% low, a 15 to 21% jump at the switch, single
vessel tests that never tested offsets (the grid was centered on the vessel), five planted bugs undetected, plus the
defects listed in `docs/agent_briefs/field_fixer.md` (read it: it is the checklist, with the first review's numbers).
Its scripts are in scratchpad `review_field\` (`common.py`, `mm2d_b.py` radial Michaelis-Menten reference,
`sweep3d.py`, `split.py`, `pairs.py`, `bloodg2.py`, `gcmp.py`, `gtol.py`, `tree.py`, `mutate.sh`); the fixers' work
is in `field_fixer\` and `field_fixer2\`. Two writer agents then reported (their own measurements, unverified):
- New models, said to be derived with no fitted number: resolved wall = annulus resistance from the measured
  cell-center radius, screened with the local decay length (k from the Picard secant M0/(P+Km), conductances
  recomputed every outer iteration); wall area per face h^2/|n|_1 scaled to the true wall area per CHAIN of wide
  segments joined at degree-2 nodes; end-cap faces get no exchange; a chain too short for any wall face becomes line
  sources as a whole; thin ring table now 2D in (rho/h, lambda/h) plus an analytic hollow-cylinder series resistance;
  thin pieces spread from rings every <= h.
- Claimed worst cases with random orientation and offset in an explicit box: first-order consumption, decay length
  3 cells: 0.979 to 1.022 for all d/h; 1 cell: 0.976 to 1.046; 0.5 cells: 0.967 to 1.066; 8 cells: 0.968 to 1.032.
  Default Michaelis-Menten law at h = 50 um: d = 99 um 0.992 to 1.034, 101: 1.004 to 1.062, 120: 1.015 to 1.044,
  200: 1.004 to 1.048, 400: 1.012 to 1.034, 805: 1.007 to 1.015; at h = 25 all within 0.982 to 1.028. Jump at the
  switch at most about 7%. Zero-order Krogh-Erlang within 0.9% (thin d = 8, resolved d = 40).
- Segmentation and max_length independence to 3 digits; L-stable exponential blood step, converged in piece length;
  `piece_wall_po2` fixed; CG residual recorded and blocking `converged`; clamp recorded; hematocrit mismatch above 1%
  raises ValueError, below warns; new fields inflow, outflow, junction_source.
- All five planted bugs killed by named tests; 47 tests pass; ruff clean including docstring and annotation rules.
- Real tree, default consumption, margin 100 um: 50 um: 18.0 M cells, 19.5 s (blood 13.5 s, said to be bound by 933
  sequential topological levels, not by work), 3.63 GB, 12 outer iterations, uptake 1.9132e-5 cm3/s; 25 um on a B200:
  143.5 M cells, 44 s, 29.0 GB (float64 multigrid; float32 61 s and 29.6 GB), 14 outer iterations, uptake 1.9137e-5
  (0.03% from 50 um); 25 um does not fit a 24 GB slice. Margins 0, 100, 300, 1000 um at 100 um give uptake identical
  to 7 digits; tissue mean 0.12 to 0.19 mmHg, median 0.
Your job now: (1) verify every claimed fix with YOUR OWN references and real offsets, and hunt for the new worst
case (the residual bias for resolved vessels at h = 50 is now positive, up to +6%: why, and is the "derived" model
really free of tuning? check the 2D ring table: how was it produced, does it interpolate sanely, what happens outside
its range and at lambda/h far below 0.5, which is the hypoxic regime of the real tree at 50 and 100 um); the chain
logic at bifurcations, at diameter changes along a chain, for chains that mix wide and thin segments, closed loops,
very short chains; conductances recomputed each outer iteration (convergence, oscillation, dependence on the initial
guess). (2) The suspicious result: uptake identical to 7 digits for any margin and tissue median exactly 0 on the
real tree: is the solve genuinely insensitive, or is something saturating or clamping (how much is clamped, what is
the size of the negative part before the clamp, is "converged" trustworthy in this fully hypoxic regime, does total
uptake respond correctly when consumption is lowered 10 and 100 times, compare with `greens.simulate` on cut_box
boxes at 0.1 times consumption where it converges: this is spec step 3 and has never been done)? (3) 50 against 25
um beyond the total: per-segment uptake and blood values, where do they differ most? (4) Rerun your mutations and add
new ones for the new code. (5) The original attack list below still applies where not yet covered.
Do not spawn sub-agents. Usage is limited: prioritize by risk. The cluster is available (`docs/cluster.md`, sbatch
only, at most two jobs, names `o2_*`; the local machine is often saturated by other agents' tests).

## Report (in parts)
Findings ranked by severity with minimal reproductions and file/line; what you verified with evidence; what you could
not verify; and your judgment on whether milestone A is met.
