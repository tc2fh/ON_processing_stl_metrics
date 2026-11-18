# Spec: FFT-accelerated Green's function oxygen solver (Secomb-equivalent whole-field reference)

Status: requested by the project owner on 2026-11-17, to be built in parallel with the grid solver
(`docs/whole_field_oxygen_spec.md`). Background and sources: `docs/oxygen_literature_notes.md` section 7.

## Purpose

An independent solver that keeps the mathematics of Secomb's Green's function method (same kernels, same sources and
sinks, same answer up to a controlled tolerance) but removes the all-pairs cost, so the method can run on the whole
field (24.7 x 9.6 x 7.2 mm) at 50 um and, memory permitting, finer. Its role is a cross-check for the finite-volume
grid solver: two methods with different weaknesses on the same field. It is not a replacement for the grid solver,
because any Green's formulation treats vessels as thin lines and ours are 12 to 805 um wide.

## The idea (claims to verify first, before building anything on them)

1. In `GreensV4_GPU/greens.cpp` (about lines 287 to 296 and 641) the tissue-to-tissue interaction is a table `dtt`
   indexed by integer lattice offsets (value fac/dist, self term 1.2*fac/req), and the GPU kernels
   (`tissueGPU1.cu` to `tissueGPU4.cu`) sum it over all pairs. That sum is a discrete convolution of the tissue source
   strengths with a fixed kernel on a regular lattice. NOTE: the GPU kernels index a 1D table by
   |dx| + |dy| + |dz|-style offsets (see `d_dtt000[ixyz]` in `tissueGPU4.cu`): establish exactly which table and
   which index the CPU path and each GPU kernel use, and whether they are the same function of the offset vector.
2. A zero-padded FFT convolution with that same table (padding to 2N - 1 per axis) gives the identical sum to
   rounding error. Tissue points are a subset (hull) of the box: lattice points outside the tissue domain get zero
   source strength and their results are ignored.
3. Estimated by the literature search, not measured: under 1 s per evaluation at 50 um (13.7 M points, padded 109 M,
   about 1.5 GB); 5 to 15 s at 20 um (213 M points, padded 1.7 billion, 17 to 22 GB in single precision only).

## Milestones

### F1: prove the equivalence on a problem the existing code can solve (small, decisive)
- A CuPy (and NumPy fallback) function that takes tissue source strengths on the lattice and returns the tissue
  potential by padded FFT convolution with the upstream table.
- Compare against the existing bindings (`greens` package, `greens.simulate`, CPU and GPU) on the shipped sample
  network and on a 1.5 to 3 mm box from our tree (`scripts/netflow_to_greens.py::cut_box`, consumption 0.1 times the
  default so that it converges): given the converged `qt` from `greens.simulate`, the FFT potential plus the vessel
  contribution and g0 must reproduce `pt` at rounding level (float64) and to a stated tolerance in float32.
- Report the cancellation risk: vessel and tissue potentials are each large and cancel to tens of mmHg.
- Deliverable: numbers, and a go or no-go for F2.

### F2: a complete solver at 50 um on the whole tree
- Same unknowns and equations as the upstream method: vessel point sources with intravascular resistance and
  convective coupling along the network (`convect.cpp`), tissue point sinks with Michaelis-Menten consumption, the
  constant g0 fixed by total mass balance, the vessel self and near terms exactly as upstream (`greens.cpp` about
  lines 264 to 280 and 355 to 357).
- Tissue-tissue by FFT. Vessel-tissue and tissue-vessel by direct sums in chunks on the GPU (acceptable at 50 um:
  estimated seconds to a minute or two per evaluation for 1e4 to 1e5 vessel points). Vessel-vessel by matrix-free
  products or a stored matrix while it fits.
- Iteration: the upstream relaxed fixed point is expected NOT to converge in reasonable sweeps on a 25 mm domain
  (contraction worsens with domain size over reaction-diffusion length, squared). Use Newton-Krylov for the tissue
  nonlinearity, one FFT pair per matrix-vector product, with the screened (Yukawa) operator as preconditioner:
  for constant k, (I + k G)^-1 = I - k G_k. g0 and the mass-balance constraint enter as one bordered row and column
  (as in upstream g0method = 1). Demonstrate first that the result equals `greens.simulate` on boxes where both run.
- The outer vessel-tissue coupling may be unstable if each side is solved fully (reported by Lu, Hu, Ying 2021 in a
  related setting): measure, and under-relax or solve monolithically.
- Whole bounding box as tissue (owner decision D) is a difference from upstream's hull domain (`outboun.cpp`):
  support both (the hull for like-for-like comparison on boxes, the full box for comparison with the grid solver)
  and state which is used.
- Tissue lattice points inside vessel lumens: keep them as upstream does for parity runs; offer the lumen mask
  (zero source strength, excluded from statistics) as an option and report its effect.

### F3: finer grids and vessel-tissue acceleration (only after F2 is validated)
- 25 um and 20 um if memory allows (single precision; James' method or multilevel summation as fallbacks if the
  padded FFT does not fit). Ewald-type splitting of the vessel-tissue sums through the same FFT.

## Validation
- Against `greens.simulate` (already byte-identical to the original program) on the shipped sample and on boxes from
  our tree: tissue field, vessel oxygen, source strengths, g0, mass balance.
- Against the grid solver on the whole field at 50 um, where the two are expected to differ: near wide vessels (line
  sources against resolved lumens) and near the box faces (infinite domain against no-flux box). Compare interiors and
  totals.
- Convergence must be reported honestly: at the brain default consumption the upstream method does not converge on our
  boxes (see `docs/oxygen_modeling_notes.md`); the consumption value to use is pending the owner's decision
  (proposal 2.5e-4 cm3 O2/cm3/s for myelinated nerve, see `docs/oxygen_literature_notes.md` section 6).

## Code
- A small pure-Python module or package in the repo (suggested `oxygen_field/greens_fft.py` or a sibling package
  `greens_fft/`), reusing `greens.SoluteParams`, `greens.Resistance`, `netflow.Network` and the physics functions of
  the grid solver package where they exist (one implementation of the blood curve and resistance table, not two).
- Public entry point `solve(network, flow_result or boundary_po2, params, resistance, spacing, domain="hull"|"box",
  device=...) -> result` with the same field names as `greens.OxygenResult` where they mean the same thing.
- Project rules as in every brief: as few functions as possible, docstrings with purpose, typed arguments and outputs,
  a file overview at the top, no em dash, tests in `tests/`, fast CPU tests in the suite and GPU or long runs marked
  slow.

## Known limits that fast summation does not remove
- Line sources against lumens up to 805 um wide (16 to 40 cells at 50 to 20 um).
- Infinite domain: no boundary condition can be imposed at the nerve surface without new dense unknowns.
- One global constant g0 carries the whole mass balance; with supply well below demand this is fragile.

## Status (2026-11-18, after the first fix round following the adversarial review)

Code: `greens_fft/` (`convolution.py`, `problem.py`, `solver.py`, `whole_tree.py`), tests `tests/test_greens_fft.py`
and `tests/test_greens_fft_solver.py`. Fast tests (`-m "not slow"`): 29 pass and 4 skip without CuPy (the 4 skips are the
GPU tests), 33 pass with CuPy; 3 slow tests need the GPU.

Verified
- F1: the CPU table index and the GPU flattened index are the same function of the offset vector; the padded FFT equals
  the all-pairs sum to 6e-16 relative (float64) and 1e-7 to 2e-7 (float32). `pt` rebuilt from converged `greens.simulate`
  source strengths agrees to about 1e-3 mmHg (9e-3 on the GPU path); the rest is upstream's float32 accumulation.
- F2a/F2b: `GreensProblem` and `solve` agree with `greens.simulate` point by point, now also in fast CPU tests on a small
  branched network (junction of unequal hematocrits, low-flow branch, unequal inlet tensions, vessels up to 140 um wide):
  pt to 1.2e-3, blood PO2 at every point (low-flow points included) to 2.2e-3, g0 to 4e-4 mmHg. Upstream's own iteration
  does not converge on that network once the tissue falls below about 10 mmHg, so the comparison stops above it.
- Mutation check of the fast tests (47 planted bugs, `fft_fixer` scratch): all killed except two that change cost, not the
  answer (the vessel factorization refresh policy; the screened preconditioner, which on small domains even costs
  iterations) - killed only on a large domain, which no fast test has.

Fixed in this round
- GMRES failures were ignored (`info` discarded, stale vessel factorization reused while the Jacobian changed): the shipped
  sample at the default consumption failed ("not converged" after 3 steps, GMRES residual 450 at step 3). The true residual
  of every Newton direction is now checked, the factorization is refreshed and GMRES given more cycles on failure, a
  direction still at relative residual 0.5 or more ends the run as `status == "linear_failure"` (never line-searched), and
  `Solution` has `status` and `message`. The sample now converges in 7 steps, 174 GMRES iterations, 47 s on the GPU.
- The domain: unknown `DOMAIN` values raise; `whole_tree.build_problem` builds the grid of `oxygen_field.solve` (same
  origin and shape, cell centers to float32 rounding) and the near-vessel domain is `oxygen_field.tissue_mask` itself, so
  the two fields compare cell by cell; statistics and the `.npz` leave out lumen points.
- A `ramp` must end at exactly 1.0; consumption is restored in a `finally`; `Solution.pv` at low-flow points is upstream's
  (mean extravascular PO2 of the subsegment); empty tissue or an index outside the lattice is a ValueError; a network
  without red cells no longer gives a NaN cold start; the GPU path now runs every tissue FFT on the GPU with one cached
  convolver per (dtype, device) (before: residual and Jacobian always on the CPU and the convolver rebuilt whenever the
  device alternated; whole-tree lattice 514 x 213 x 164, padded 1080 x 432 x 360: CPU FFT 2.8 s per call and 2.0 s to
  build, GPU 0.08 s and 1.4 s).

Earlier results that must be read with care
- The earlier near-vessel results (5 mm cube converged in 4 steps; whole tree "converged in 5 steps, 545 s", tissue PO2 mean
  27.6, g0 23.49) used a domain of lattice points within 150 um of a vessel POINT (centreline, not wall), counted lumen
  points as tissue, took an inlet PO2 of 40 mmHg (the project value is 75) and 0.1 times the default consumption. They are
  not comparable with the shared mask and are superseded.

Cases listed as not converged, re-run with the fixed solver (GPU, tolerance 1e-3)
- Shipped sample, default consumption: was the GMRES bug; converges (direct and with the ramp 0.05, 0.2, 0.5, 1).
- 2 mm cube at 100 um, 0.3 times the default, whole box as tissue: still open. Direct: `linear_failure` at step 2 (GMRES
  residual 6.4 on the Newton system with a fresh factorization, 13 percent of the tissue below 1 mmHg); with the ramp it fails
  at stage 0.5 step 1.
- 5 mm cube at 50 um, 0.1 times the default, whole box, ramp 0.05, 0.2, 0.5, 1: still open, `linear_failure` at stage 0.2.
  (These two ran with the stricter threshold of 1e-2 on the residual; the threshold is now 0.5 after a refresh.)
  The cause is the preconditioner, not the failure bookkeeping: with a large anoxic part the mean-slope Yukawa operator is a
  poor inverse of the tissue block (on the small test network, factor 4, GMRES needs 319 iterations with it and 90 without).

Whole tree on the shared mask, `NERVE_PARAMS` (maximum consumption 3.75e-4), inlet 75 mmHg, 50 um, 150 um from the wall,
margin 100 um, cold start: NOT converged. Lattice 514 x 213 x 164 (17,955,048 cells), 578,995 tissue points, 18,899 vessel
points. Newton step 1 was taken (GMRES 10 iterations, vessel residual 3139 mmHg afterwards, g0 -25.6, blood PO2 down to
-3182); at step 2 GMRES left a relative residual of 5.6e4 with a fresh factorization after 380 iterations and the run
stopped (`linear_failure`), 49 minutes, peak host memory 18.8 GB. A 100 um lattice stops even earlier (step 1, relative
residual 7.7) and with the ramp 0.05, 0.2, 0.5, 1 the line search stalls at stage 0.05 (vessel 2.5 mmHg, tissue 2.8). So the
cold start of the full nerve consumption is outside what the mean-slope preconditioner can handle; the converged
whole-tree results above were at 0.1 times the default.

Second round (2026-11-18): stall diagnosis, warm start, comparison with the grid solver
- The stall at 5 percent consumption on a 100 um lattice (line search at damping 0.004) was a defect of
  `whole_tree.build_problem`, not of the preconditioner: it tied the vessel point spacing to the lattice spacing, which at
  100 um put points 80 to 100 um apart on trunk vessels 95 to 262 um wide. Evidence: 19 of 10,870 vessel points (11 of 7,785
  segments, all trunk segments with q = -93.85 nl/min) carried the residual, with source strengths of +-3e4 and blood
  PO2 up to 125 above the 75 inlet; the vessel blocks are well conditioned; with the same lattice and points 50 um apart
  the case converges in 4 steps. `max_length` (default 50 um, `--max-length`) is now independent of the lattice. At 50 um
  the 5 percent stage always converged (4 steps). Not determined: why keeping lumen points also converges.
- `solve(..., initial=(qv, qt, g0))` starts from a given point (tested: zero steps from a solution, same solution from a
  perturbed start).
- Grid solution mapped to the Green's unknowns (qv from the piece fluxes re-cut per segment, qt from the tension at the
  Green's points, g0 by least squares over the vessel rows), 50 um, 150 um, margin 100, inlet 75, `NERVE_PARAMS`:
  full consumption: the Green's residual at the grid solution is 166 mmHg at worst (p50 8.7, p95 35, widest vessels
  of 550 to 730 um), tissue rows 8.6 mmHg-equivalent, and the warm-started solve fails at step 1 (`linear_failure`,
  GMRES residual 6.5e3 after 2532 s). Factor 0.1 (both solvers): residual at the grid solution 38 mmHg (vessel) and
  0.35 (tissue); the warm start converges in 3 steps, 15 GMRES iterations, 141 s. Differences on the 578,995 shared
  points: |pt| mean 1.65, median 0.85, p95 7.2 mmHg, Green's lower by 1.49 on average; uptake 2.262e-6 against 2.289e-6
  cm3 O2/s. Details: `compare_f01.json` and `.npz` in the scratch folder `fft_warm`.
- The full-consumption whole-tree result is still open; the preconditioner for the anoxic regime remains the first item.

Next attempt, in order
1. A preconditioner that follows the local slope (iterated screened solves with kt weighting) for the anoxic regime; this
   is the blocking item for the whole tree at full consumption (cold start and warm start from the grid solution both fail
   in the first Newton system).
2. Ewald-type split of the vessel-tissue sums through the FFT (smooth part on the lattice, short-range part direct within a
   cutoff), verified against `point_source_potential` on a small case: the direct sums dominate at 50 um.
3. Warm starts at intermediate factors (0.3, 0.5) from the converged 0.1 solution, to find where the Newton iteration stops.
