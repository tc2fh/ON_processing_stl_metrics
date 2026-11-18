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

## Status (2026-11-17, end of the first implementation pass)

Code: `greens_fft/` (`convolution.py`, `problem.py`, `solver.py`, `whole_tree.py`), tests `tests/test_greens_fft.py`
and `tests/test_greens_fft_solver.py` (12 pass with CuPy, 5 skip cleanly without it).

Verified
- F1: the CPU table index and the GPU flattened index are the same function of the offset vector; the padded FFT equals
  the all-pairs sum to 6e-16 relative (float64) and 1e-7 to 2e-7 (float32). `pt` rebuilt from converged `greens.simulate`
  source strengths agrees to about 1e-3 mmHg (9e-3 on the GPU path); the rest is upstream's float32 accumulation.
  The vessel and tissue potentials cancel: about 60 mmHg on the sample, about 200 on a 1.5 mm box.
- F2a: `GreensProblem` reproduces upstream's equations; the residual at the converged `greens.simulate` solution is at most
  5e-3 mmHg (vessel), 1e-3 (tissue), 1e-6 relative (mass).
- F2b: `solve` (damped Newton-Krylov, exact Jacobian, vessel LU plus screened tissue preconditioner) from upstream's cold
  start: 1.5 mm box, 6 steps, g0 27.07217 against 27.07251, pt within 5.6e-3 mmHg; sample, 4 steps, g0 46.93672 against
  46.93806, pt within 7.9e-4 mmHg. Unchanged by the later scaling fix.
- F2c, near-vessel domain (lattice points within 150 um of a vessel point, not upstream's hull), consumption 0.1 times
  the default, cold start, local RTX 5090: 5 mm cube at 50 um (28,633 tissue points, 2,206 vessel points) converges in 4
  steps, 22 GMRES iterations, 19 s. WHOLE TREE at 50 um (373,603 tissue points of 13,996,125 lattice points, 18,899
  vessel points) converges in 5 steps, 54 GMRES iterations, 545 s on a CPU-contended machine (about 110 s per step; the
  dense LU is 68 s of it); tissue PO2 mean 27.6, max 504, min -683 (inside the widest lumens, where the line source
  meets a resolved lumen), g0 23.49, mass balance closed to rounding. Not compared with the grid solver (no common mask).

Not converged: whole bounding box or upstream hull as tissue (14.0 M or 6.3 M points) at 0.1 times the default
consumption. Then 60 to 90 percent of the tissue is anoxic and the problem is hard for Newton:
- Merit scaling bug, fixed: tissue rows were divided by the local reaction slope (zero in anoxic tissue), which amplified
  harmless residuals 1000-fold and collapsed the line search (damping 0.03). They are now divided by the constant slope
  at p = 0 (vol m0 / pcr). Cold start on the 5 mm cube went from vessel residual 2000 to 9 after 5 steps.
- Continuation in consumption (`solve(ramp=...)`, tested) helps: ramp 0.05, 0.2, 0.5, 1 converges the early stages, but
  the last stage still stalls (GMRES 65 iterations, tissue residual about 0.8 mmHg-equivalent after 17 steps, 15 min).
  A 2 mm cube at 0.3 times the default with the whole box as tissue does not converge either (40 percent below 1 mmHg
  without the ramp, 17 percent with it). The cluster jobs of the whole box and hull (23073246, 23073247) ran the old
  scaling, did 4 to 5 steps at damping 0.03 to 0.25 and were cancelled.
- Cost per operation at 50 um, whole tree, RTX 5090: one vessel-tissue direct sum 3.8 s (each of the two directions, in
  every residual, Jacobian product and preconditioner call, so one GMRES iteration is about 16 s on the full box), FFT
  convolution 0.02 s, dense vessel LU 68 s per step (CPU; the factorization is reused while GMRES stays under 20
  iterations), dense gvv 2.9 GB.

Next attempt, in order
1. Ewald-type split of the vessel-tissue sums through the FFT (smooth part on the lattice, short-range part direct within
   a cutoff), verified against `point_source_potential` on a small case: the direct sums dominate at 50 um on the full
   box and scale with nnv times the tissue points.
2. A preconditioner that follows the local slope (iterated screened solves with kt weighting) for the anoxic regime; the
   mean-slope Yukawa operator is poor when 70 percent of the slope is zero.
3. A common tissue mask for both solvers (for example tissue within a stated distance of vessels, lumens excluded), so
   that the grid solver and this solver are compared on the same domain; the near-vessel run above is the natural
   candidate. Add that domain and a lumen mask (zero source strength, excluded from statistics) as tested options of
   `whole_tree.py` (an earlier untested mask was removed).
