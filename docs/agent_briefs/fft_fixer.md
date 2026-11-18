# Brief: FFT Green's solver, first fix round after its adversarial review, and the shared tissue mask

Read `COMMON.md` in this folder first. You write code. Do not spawn sub-agents. Do not commit (the lead commits).
Touch only `greens_fft/`, `tests/test_greens_fft.py`, `tests/test_greens_fft_solver.py` and the Status section of
`docs/fft_greens_spec.md`. Do not touch `oxygen_field/` (another agent, field-fixer-4, is editing it right now) or
`scripts/`. Do not reinstall packages. GPU runs:
`uv run --no-sync --group viewer --with "cupy-cuda13x>=14.2.0" python ...`. The cluster (`docs/cluster.md`) may be used
for long runs: sbatch only, at most two jobs named `o2_*`, 24 GB `gpu-mig` slices or a 40 GB class card on `gpu`,
never a B200.

Source: the review of 2026-11-17. The COMPLETE report, with reproductions, the list of 27 planted bugs and the
evidence files, is `<scratchpad root>\fft_reviewer\report.md`. Read all of it; verify each reproduction before fixing.
The working tree differs from what was reviewed in one place: `greens_fft/whole_tree.py` now takes its parameters from
`scripts/oxygen_defaults.py` (`NERVE_PARAMS`, `INLET_PO2` = 75; the old script had the inlet hard-coded at 40).

## Fix (numbers are the review's finding numbers)
1. HIGH. `solver.py`: the GMRES `info` flag is discarded and the vessel LU is reused while the Jacobian changed, so a
   failed linear solve becomes a Newton direction (reproduced on the shipped sample with default `SoluteParams`: not
   converged after 3 steps; with a fresh LU every step it converges in 7). Check `info` and the true residual,
   refactorize and retry on failure, never line-search a failed direction, and report a linear failure in the result
   instead of a generic "not converged". Then re-run the cases the spec Status lists as not converged (2 mm cube at
   0.3 times, 5 mm cube, the ramp's last stage) and state which were this bug and which are still open.
2. HIGH for the comparison. The near-vessel domain is not in the code and any unknown DOMAIN string silently becomes
   the hull. Required:
   - Unknown DOMAIN values raise.
   - A domain "within DISTANCE um of a vessel wall, lumen points excluded" built by the ONE shared function
     `oxygen_field.tissue_mask(start, end, diam, origin, shape, spacing, distance) -> bool array` (grid shape, True at
     cell centers `origin + (index + 0.5) * spacing` within `distance` of a wall and outside every lumen). field-fixer-4
     is writing it now (brief `field_fixer4.md`, part B); check `oxygen_field/__init__.py` for it, and if it is not
     there yet do the other items first. Do not write a second implementation.
   - The lattice of that domain must coincide point for point with the cell centers of
     `oxygen_field.solve(network, flow, ..., spacing, margin, tissue_distance)` for the same network, spacing and
     margin (read `oxygen_field/solver.py` for how `origin` and `shape` follow from the vessels, radius and margin),
     so that the lead can compare the two fields cell by cell. Say in the docstring how this is guaranteed and test it.
   - `whole_tree.py` statistics (`pt_mean`, `pt_min`, `pt_max`, `pt_below_1`, ...) are over tissue points only (no
     lumen points), and the JSON records the mask definition, the distance, the lattice origin, shape and spacing, and
     every parameter used. It also saves the fields needed for a comparison to an `.npz` next to the JSON: tissue
     tension on the lattice (NaN outside the mask), per vessel point position, segment, blood tension and efflux, and
     per segment mean blood tension and efflux, with units in the docstring.
3. MEDIUM. Tests pin little: 9 of 27 planted bugs die in the fast tests, and the only comparison with upstream needs
   CuPy. Add FAST CPU tests that compare `GreensProblem` and `solve` with `greens.simulate` (CPU) on a small case with
   real gradients (blood far from uniform, low-flow segments, a junction with unequal hematocrits, some tissue near
   zero), small enough for seconds. Kill every survivor in the review's list or say, per survivor, why a fast test is
   impossible and which slow test now kills it.
4. MEDIUM. The GPU path runs the tissue FFT on the CPU and rebuilds the convolver repeatedly. Fix, and report timings
   before and after.
5. MEDIUM. A `ramp` that does not end at 1.0 reports `converged=True` for a reduced problem: reject such a ramp.
6. LOW, all of them: `Solution.pv` at low-flow points against upstream's `pv`; empty tissue raises a TypeError (make it
   a clear ValueError); an interrupted ramp leaves the problem at reduced consumption (restore in a `finally`); NaN
   cold start when all hematocrit is zero; the "5 skip" statement in the spec.
7. Project rules: dead attributes, docstrings without typed Args and Returns, undocumented lambdas, an unused test
   helper argument, lines over 120 characters (also the `whole_tree.py` module docstring).

## Then: the whole tree on the shared mask (the result the owner is waiting for)
With `NERVE_PARAMS` (FACTOR 1), inlet 75, 50 um, distance 150 um from the wall, cold start: report converged or not
(and why), Newton steps, GMRES iterations, time, memory, g0, mass balance, tissue statistics (mean, median, p5,
fraction below 1 and below 10 mmHg), blood minimum, total uptake in cm3 O2/s, and the paths of the JSON and `.npz`.
If it does not converge, say exactly where it stops; do not loosen tolerances to make it pass.

## Report
Per finding: what you changed (file:line), the evidence, tests added and the mutants they kill; the whole-tree result;
what you could not do. Both test files pass without CuPy and with it; ruff clean; update the spec's Status section
truthfully (including that the earlier near-vessel result used centreline distance, counted lumen points and an inlet
of 40 mmHg).

## Appendix: the review's details (added by the lead; `report.md` in the reviewer's folder does NOT exist)
Evidence scripts and logs are in `<scratchpad root>\fft_reviewer\`: finding 1 `e12_fail.py`, `e12.log`,
`e13_fresh_lu.py`, `e13.log`, `e11.log`; finding 2 `e5_mask.py`, `e6_owner.py`, `e6_owner.log`; finding 3 `mutate.py`
(the 27 planted bugs), `mutation_fast.log`, `mutation_slow.log`; finding 4 `e6_owner.log`, `e8_build.py`; findings 5
and 6 `e4_solver.py`, `e10_samplepv.py`; equivalence `e3_equiv.py`, `e9_shapes.py`, `e11_inlets.py`; Jacobian
`e1_jac.py`, `e2_jac_low.py`.

Finding 1: `solver.py:117` discards `info`; `solver.py:152` reuses the LU when the last step was cheap and undamped.
Sample `GreensV4_GPU/network.dat`, default `SoluteParams`, `solve(p, tol=1e-3, device="gpu")`: at step 3 GMRES returns
`info=3` with true relative residual 450 (vessel points with negative blood content went from 12 to 26 between steps).
Finding 2: `whole_tree.py:55` knows only hull and box; the earlier run's 373,603 points are "within 150 um of a vessel
point centre" (14.9% inside lumens); a wall-distance mask has 647,708 points. 2 mm box, owner parameters: centre mask
g0 52.3, mean 33.7 (28.0 without lumen points), max 419; wall mask without lumen g0 45.4, mean 16.1, max 84.6.
Finding 3, survivors of the fast tests: M02 coupling sign flipped consistently, M06 vessel self term 1.298 to 1.0,
M07 wall resistance dropped, M08 mass row sum qv minus sum qt, M09 LU never refreshed, M10 low-flow efflux sign, M11
negative PO2 consumes, M12 hematocrit weighting at junctions dropped, M13 inlet PO2 order, M14 near gvv distance, M15
vessel points shifted half a subsegment, M16 old merit scaling bug, M18 convective half step dropped, M19 hull margin
ignored, M21 GPU kernel core, M22 Yukawa screen removed, M23 low-flow detection off, M25 tissue-tissue potential
doubled, M26 final ramp stage at tenfold tolerance. Still alive with the slow GPU tests: M09, M10, M11, M12, M16, M22,
M23, M26. The fast test box has 38 vessel and 40 tissue points, blood 39.8 to 40 mmHg, no low-flow segments.
Finding 4: `problem.py:416` (residual) and `:526` (jacobian) call `tissue_potential` without the device (CPU float64
even with device "gpu"); `precondition` (`:554`) uses the GPU key, so the one-slot cache at `:344-350` is rebuilt twice
per Krylov iteration (139 to 219 constructions per solve on a 2 mm box). Whole-tree lattice: build 0.9 to 1.7 s, CPU
convolution 2.7 s against 0.07 to 0.12 s on the GPU.
Finding 5: `solve(p, tol=1e-6, ramp=(0.5,))` on a 1 mm box reports converged with g0 35.00 against 32.17
(`solver.py:89-92`, `162`); `whole_tree.py:37` passes RAMP unchecked.
Finding 6: `Solution.pv` at low-flow points is the marched blood value (`problem.py:405`, `solver.py:171`), upstream
reports the mean extravascular value at the subsegment ends (`greens.cpp:514-519`): 1.54 mmHg difference on the sample
at 0.1 times consumption; empty tissue raises `TypeError` at `problem.py:365`; no try/finally around the ramp
(`solver.py:78`, `165`); NaN cold start when `weight.sum() == 0` (`solver.py:80`); the cold start gives low-flow points
non-zero qv (upstream zero; harmless); `whole_tree.py` with fewer than 4 arguments gives a bare IndexError; without
CuPy 4 tests skip, not 5.
Finding 7: dead attributes `self.length` (`problem.py:78`), `self.npoint` (`:89`), `self.diff` (`:130`); docstrings
without typed Args and Returns: `_build_levels` (`problem.py:170`), `_ends` (`:367`), `_rfftn` (`convolution.py:97`);
undocumented lambdas at `problem.py:73` (node), `:265` (wide), `:541` (solve); unused `axes` argument of `all_pairs`
in `tests/test_greens_fft.py`.
Not verified by the review: unequal hematocrit, low-flow against upstream with forced low-flow segments, the sample at
default consumption against upstream (upstream did not converge), memory growth, float32 at 20 um.
