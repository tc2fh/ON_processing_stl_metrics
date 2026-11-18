# Brief: fix round for the whole-field grid oxygen solver after adversarial review (writer)

Read `COMMON.md` in this folder first, then `field_writer.md` (the original brief with its handover note) and
`docs/whole_field_oxygen_spec.md`. An adversarial reviewer will check your result again. Do not spawn sub-agents.
Usage is limited: be economical, keep the code recoverable at every step, and send the lead a short progress message
after each numbered group below.

Files: `oxygen_field/` (`physics.py`, `coupling.py`, `blood.py`, `multigrid.py`, `solver.py`),
`tests/test_oxygen_field.py`. The reviewer's scripts are in scratchpad `review_field\` (`common.py`, `mm2d_b.py`,
`sweep3d.py`, `split.py`, `pairs.py`, `bloodg2.py`, `gcmp.py`, `gtol.py`, `tree.py`, `mutate.sh`): reuse them, they
hold the independent references. `greens_fft/` (another writer) imports `oxygen_field.physics`: keep `Blood.content`,
`Blood.slope`, `Blood.po2`, `wall_resistance` and the unit constants stable. CuPy runs with
`uv run --no-sync --group viewer --with "cupy-cuda13x>=14.2.0" python ...` and `CUDA_PATH` set; larger runs can go to
the cluster through sbatch (`docs/cluster.md`, at most two jobs, names `o2_*`).

## Review verdict
Milestone A is not met as claimed. What holds: the code runs, conserves oxygen, GPU equals CPU, the whole-tree runs
reproduce (50 um: 18 M cells, 58 s, 3.6 GB), thin vessels are within 1 to 3% at any orientation and real offset when
the oxygen decay length is 3 cells or more, and the comparison with `greens.simulate` on the shipped sample is met in
substance (uptake within 0.6%; interior tissue within 0.3 to 0.5 mmHg; the -2 mmHg offset lives within 80 um of the
box faces; low-flow segments explain most blood differences; two segments, 1427 and 880, remain unexplained: ours
10.3 and 9.8 mmHg against 33.7 and 32.1).

## Group 1: accuracy of resolved vessels and the switch (the main defect)
- The test "offset" is a no-op: `solve()` centers the grid on the vessel bounding box (solver.py about lines 187-188),
  so moving a single vessel moves the grid. All single-vessel tests saw one vessel-to-grid position. Tests must use an
  explicit `box=` so offsets act, with random orientations and offsets, and assert on the worst case.
- Resolved vessels are 10 to 17% low, always negative, not 4 to 7%: first-order consumption, decay length 3 cells,
  6 random orientations and offsets, uptake / analytic (min, mean, max): d/h 2.02: 0.831, 0.873, 0.908; 2.5: 0.869,
  0.905, 0.925; 3.0: 0.888, 0.912, 0.967; 4.0: 0.872, 0.903, 0.928. With the default Michaelis-Menten law at
  h = 50 um: d = 101 um 0.848 to 0.916; 120: 0.879 to 0.945; 200: 0.897 to 0.942; 400: 0.939 to 0.950; 805 um (16
  cells): 0.958. At h = 25: 0.907 to 0.971.
- The jump at the switch is 15 to 21%, not 5 to 9% (d = 99 um thin 1.015 to 1.058 against d = 101 um resolved 0.848 to
  0.916 at h = 50 with the default law).
- Why it matters (measured on the real tree at 50 um): 58% of total uptake comes from vessels within 20% of the switch
  diameter and 23% from resolved vessels at 2 to 4 cells per diameter. Totals are off by only 2 to 3% because errors
  cancel, but neighbouring vessels of 99 and 101 um differ by +4% against -12%: a spatial artefact in the map.
- `switch_factor` cannot simply be raised: treating wider vessels as ring sources overshoots (d = 120 um 1.075,
  150: 1.157, 200: 1.300 at h = 50).
- REQUIRED: find the cause of the systematic under-uptake of the resolved wall model (candidates to test, not to
  assume: where the tissue value is sampled relative to the true wall, the distance used in the face conductance for
  a stair-stepped wall, the area correction, lumen cells chosen by cell center so the voxel lumen is on average
  smaller or the tissue side starts too far out, missing near-wall log profile between wall and first cell center)
  and fix it with a model that is derived, not fitted to the test. Then make the transition between the two
  treatments continuous (for example a blend over a band of d/h, or one unified treatment), and demonstrate with
  real offsets and random orientations: worst-case error against d/h from 0.05 to 16 in fine steps through the
  switch, for first-order consumption at decay lengths of 0.5, 1, 3 and 8 cells AND for the default
  Michaelis-Menten law (reference: the reviewer's radial ODE with scipy solve_bvp, `mm2d_b.py`). State the achieved
  worst-case error honestly; do not tune a table to one condition.
- The thin-vessel ring table (`RHO_E_EXCESS`) was calibrated and validated at a decay length of 3 cells only; it is
  5 to 10% low at 1 cell or less (hypoxic tissue on a 50 um grid) and 7 to 12% low at h = 100 um with the default
  law. Either derive the dependence or document the validity range and warn when a run is outside it.

## Group 2: correctness defects
- Segmentation changes the answer for resolved vessels (one straight vessel cut into pieces of mean length 200, 89,
  30, 10 um: d = 101 um gives 0.862, 0.879, 0.916, 0.978; d = 200: 0.922, 0.905, 0.985, 1.048): wide segments that
  own no wall face fall back to line sources (coupling.py about lines 238 and 245) and add exchange on top of their
  neighbours' faces. Fix so that the result is independent of how a vessel is cut.
- `max_length` above 2 h silently breaks thin vessels (d = 30 um, h = 50: max_length 200 gives 0.818, 400 gives
  0.545): each piece is spread from one ring at its midpoint. Make it correct for any piece length or enforce the
  limit with a clear error. solver.py lines 21-22 describe cutting at grid planes that does not exist.
- Blood pass oscillates in stiff low-flow segments: the implicit midpoint rule (blood.py about line 164) has
  amplification -1 when G / (2 Q C') is large (reproduction in `bloodg2.py`: piece end tensions 9.0, 47.0, 13.4,
  44.6 ...; the value passed to the next junction depends on the parity of the piece count; also reoxygenation
  overshoot 60.49 in tissue at 60). Use an L-stable step where needed and test it. Blood values are also not
  converged in piece length in low-flow segments (max_length 40 or 5 instead of 20 moves blood by up to 4.9 mmHg).
- `piece_wall_po2` is wrong for resolved vessels (minimum -96.5 mmHg on the tree at 50 um): the flux of a piece is
  assumed spread over pi d L of that piece while faces are assigned by axial slab. Fix or remove the field.
- Hematocrit not conserved at a node creates oxygen silently (0.3 and 0.5 in, 0.45 out: 6283 in, 8050 out):
  upstream `convect.cpp` reports an error; check and raise or report, and make the oxygen balance include the
  convective side (inflow minus outflow equals wall loss).
- The CG residual is discarded (solver.py about line 230): a linear solve that stops at its iteration limit must be
  reported and must block `converged = True`.
- Negative values are clamped silently (solver.py about line 231) and the header claims an M-matrix that the ring
  coupling does not give: say what is true, report how negative the solution was before the clamp, and treat a
  large clamp as non-convergence.

## Group 3: tests (five planted bugs survived; `mutate.sh`)
Add tests that fail for each of: last flowing segment dropped; no junction mixing; flow direction ignored (reversed
segments); hematocrit of the flow result ignored; `FieldResult.origin` shifted by one cell. Add the Michaelis-Menten
radial reference test and a zero-order Krogh test (spec step 1 asked for it) for both treatments. Stop asserting
iteration counts; give tolerances a stated basis instead of sitting at their limit (two tests failed once on Linux:
`test_multigrid_matches_direct_solve_on_odd_grid_with_lumen` and `test_blood_depletion_matches_ode` at 0.5468 against
0.5). Rerun `mutate.sh` and report survivors.

## Group 4: performance and reporting
- The blood pass is a Python loop on the host and takes 88% of the run time at 50 um (51 of 58 s): vectorize it
  over independent pieces per topological level, or move it to the device, without changing results.
- 25 um in double precision is estimated at 29 GB (does not fit a 32 GB card comfortably): measure memory, decide
  float32 or mixed precision from measured accuracy on the real tree, and run 25 um on the cluster (one 24 GB slice
  if it fits, a B200 on the `gpu` partition only if it demonstrably needs more).
- Measure the effect of `margin` on the real tree (the reviewer found on the sample that adding 100 um of tissue per
  side raises uptake 21.6% and that the effect saturates within about 100 um).
- Fix the inaccurate comments (solver.py line 8 and lines 21-22; coupling.py line 25; test header lines about
  junction conservation, "off-center", iteration counts) and the missing docstrings and type hints (`op`, `_pool`,
  `_tot`, `_apply`, `_cycle`, `set_diag`, `solve` in multigrid.py; `BloodPass._solve`; test helpers).

## Finish
Whole suite green without CuPy installed, ruff clean, then report in parts: the cause found for the resolved-wall
bias and the model now used; the worst-case error table through the switch for each consumption case; each defect
before and after; mutation survivors; timings and memory at 50 and 25 um; what you could not fix and why.

## Handover note added 2026-11-17 10:00 (read this first)
A previous agent (field-fixer) worked on this brief for about 80 minutes and was cut off by a usage limit at 07:26.
Its reports (its own measurements, UNVERIFIED by anyone else; original code backed up in scratchpad
`field_fixer\backup_orig`):
- Group 1 done in code, all derived, no fitted numbers: (a) resolved wall: annulus resistance from the measured
  cell-center radius, screened with the local decay length (k from the Picard secant M0/(P+Km); conductances
  recomputed every outer iteration); (b) wall area per face = h^2/|n|_1, scaled to the true wall area per CHAIN of
  wide segments joined at degree-2 nodes, end-cap faces get no exchange, a chain too short for any wall face becomes
  line sources as a whole; (c) thin ring table now 2D in (rho/h, lambda/h) plus an analytic hollow-cylinder series
  resistance; (d) thin pieces of any length are spread from rings every <= h. Reported worst cases (random
  orientation and offset, explicit box): first-order consumption, lambda = 3 cells: all d/h within 0.979 to 1.022;
  lambda = 1: 0.976 to 1.046; lambda = 0.5: 0.967 to 1.066; lambda = 8: 0.968 to 1.032. Default Michaelis-Menten law
  at h = 50 um: d = 99 um (thin) 0.992 to 1.034, 101 (resolved) 1.004 to 1.062, 120: 1.015 to 1.044, 200: 1.004 to
  1.048, 400: 1.012 to 1.034, 805: 1.007 to 1.015; at h = 25 all within 0.982 to 1.028. Jump at the switch at most
  about 7% (was 15 to 21%). Note the residual bias is now POSITIVE for resolved vessels at h = 50: look for its cause.
- Group 2 done in code: segmentation independence (identical to 3 digits), max_length independence, L-stable
  exponential blood step (no oscillation, converges in piece length), `piece_wall_po2` fixed (NaN where a piece
  exchanges nothing), CG residual recorded and blocking `converged`, clamp recorded, hematocrit mismatch reported as a
  warning with new fields inflow, outflow, junction_source.
- Group 3: 39 fast tests green, a slow sweep through the switch, new reference tests (Michaelis-Menten radial ODE,
  zero-order Krogh-Erlang within 0.9%, explicit-box random orientation and offset, junction mixing, stiff pieces,
  hematocrit, direction, last segment, origin, cutting, max_length). The mutation rerun (`mutate.sh`) was in progress:
  results lost.
- Real tree at 100 um on CPU: converged in 11 outer iterations, uptake 1.956e-5 cm3/s (old code 1.815e-5).
REMAINING: (1) verify the state first: run the tests, ruff, and one of the reviewer's scripts with real offsets to
confirm the tree is consistent after the cut-off. (2) Lead's decision on hematocrit: raise a one-line ValueError
when the relative mismatch at a node exceeds 1% (upstream's threshold; `greens.simulate` raises for it too), warn
below it, keep the new fields. (3) Rerun `mutate.sh` and report survivors. (4) Group 4 entirely (blood pass speed,
25 um memory and precision on the cluster, margin effect on the real tree, comments, docstrings, type hints).
(5) The final report.
