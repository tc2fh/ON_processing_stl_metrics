# Brief: FFT-accelerated Green's function oxygen solver, milestone F1 then F2 (writer)

Read `COMMON.md` in this folder first.

## Read
1. `docs/fft_greens_spec.md` - THE SPEC (repo). Follow it; report deviations.
2. `docs/oxygen_literature_notes.md` section 7, `docs/oxygen_modeling_notes.md`.
3. Upstream, never edit: `GreensV4_GPU/greens.cpp` (whole file; the tissue-tissue table `dtt`, the vessel self and
   near terms, the iteration, g0), `tissueGPU1.cu` to `tissueGPU4.cu`, `tissueGPU*.cpp`, `convect.cpp`, `blood.cpp`,
   `analyzenet.cpp`, `outboun.cpp`, `initgreens.cpp`, `setuparrays*.cpp`.
4. Python to build on, do not edit: `greens_py/src/greens/` (`simulate`, `OxygenResult`, `SoluteParams`,
   `Resistance`; another agent is fixing and will reinstall this package: if an import fails, wait and retry),
   `scripts/netflow_to_greens.py` (`cut_box`), `netflow_py/`. Another agent is writing `oxygen_field/` (grid solver);
   reuse its physics functions if they exist and are tested, do not edit its files, and do not duplicate them
   silently: say what you reused or why not.

## Do, in order
1. Milestone F1 exactly as in the spec. Start by establishing from the source which table and index the CPU path and
   the GPU kernels use for the tissue-tissue sum, and whether an FFT convolution reproduces them exactly. Stop and
   report to the lead with numbers (go or no-go) before starting F2.
2. Milestone F2 only after the lead's go.

CuPy: check `pyproject.toml` for an optional `gpu` dependency group; if the other writer has not added one, look up
the right CuPy wheel for CUDA 13.5 and Python 3.12 on PyPI and use
`uv run --no-sync --group viewer --with <wheel> python ...`; do not run `uv sync`.

Scratch folder: `fft_writer\` under the scratchpad root. Report in parts as COMMON.md says.

## Handover note added 2026-11-17 05:45 (read this first)
A previous agent did the first half of F1 and was cut off by a usage limit. It left `greens_fft/` (`__init__.py`,
`convolution.py`: `TissueConvolver` = padded rfftn convolution with the upstream table, `point_source_potential` =
chunked direct vessel-tissue sum) and `tests/test_greens_fft.py` (7 tests, with running notes in its docstring),
UNVERIFIED by the lead. Its reported findings: the CPU path (`greens.cpp` about lines 638 to 641) uses
`dtt[|dx|+1][|dy|+1][|dz|+1]`; the GPU kernels use a flattened index `|dx| + |dy|*mxx + |dz|*mxx*myy` because
`tissueGPUcopy.cpp` premultiplies the y and z indices, so both are the same function of the offset vector (the spec's
caution about a "|dx|+|dy|+|dz|" index was a misreading); FFT against the all-pairs sum agrees to 6e-16 relative in
float64 and about 1.4e-7 to 2e-7 in float32 on a small anisotropic lattice with a random hull; upstream's own table is
float32, giving 4.6e-8. Scratch probes are in scratchpad `fft_writer\` (`probe_sample.py`, `probe_conv.py`).
The installed `greens` package works again since 05:32 (another agent is still changing it and will reinstall once
more; `OxygenResult` now has an `errors` list). REMAINING for F1: check the existing code and tests briefly, then
run the shipped sample network and one `cut_box` box from our tree (consumption 0.1 times the default so it
converges), reconstruct `pt` from the converged source strengths (tissue part by FFT, vessel part by the direct sum,
plus g0; follow `greens.cpp` exactly for the vessel-tissue kernel including its modified near form), report the
agreement, the size of the cancelling vessel and tissue potentials, float32 against float64, and a go or no-go for F2.
Then STOP and report to the lead; do not start F2. Do not spawn sub-agents. Usage is limited: be economical.

## Handover note added 2026-11-17 10:05 (read this first; it supersedes the 05:45 note)
F1 is complete and accepted (go for F2). A second agent then did F2 steps (a) and (b) and was cut off by a usage
limit at 07:27 while working on step (c). Its reports (its own verification, not yet reviewed):
- F1: reconstruction of `pt` from converged source strengths agrees with `greens.simulate` to about 1e-3 mmHg (up to
  9e-3 on the GPU path); the residual is upstream's own float32 accumulation and lag, not the FFT (float64 and
  float32 FFT agree to 3e-6 mmHg). Whole-field 494 x 192 x 144 lattice at 50 um: 0.02 s per convolution after 0.9 s
  setup, 2.2 GB. Cancelling vessel and tissue potentials about 60 mmHg on the sample, about 200 on a 1.5 mm box.
- F2 (a): `greens_fft/problem.py` (`GreensProblem`: vessel points, convective march with exact tangent, `gvv` with
  upstream's self and near form, wall resistance and blood curve reused from `oxygen_field.physics`, low-flow rows,
  hull = outboun method 1, `residual()`); residual of upstream's equations at the converged `greens.simulate`
  solution: vessel rows at most 4.7e-3 mmHg (box) and 1.6e-3 (sample), tissue rows below 1e-3, mass balance 1e-6.
- F2 (b): `greens_fft/solver.py` (`solve`): damped Newton on (qv, qt, g0), GMRES with exact Jacobian-vector products,
  preconditioner = dense LU of the vessel block bordered by the g0 row + screened-kernel tissue inverse (FFT with
  exp(-d/lambda)) + one more vessel solve; Jacobian against central differences 1e-8. From a cold start: 1.5 mm box
  6 Newton steps, g0 27.07217 against 27.07251, pt max difference 5.6e-3 mmHg; sample 4 steps, pt max difference
  7.9e-4. Tests: `tests/test_greens_fft_solver.py` (3 tests, 1 slow) and `tests/test_greens_fft.py` (8).
- Known limit: dense vessel LU and dense `gvv` are O(nnv^2) memory, fine to about 2e4 vessel points; the whole tree
  (another agent measured 18,804 vessel points for a whole-tree cut at one setting) may need a matrix-free vessel
  block and an accelerated vessel-tissue sum. It was "measuring the size of the whole tree (nnv, nnt)" when cut off;
  `problem.py` and `solver.py` were last written at 07:23 and may hold a half-finished edit.
- Open small item: `test_pt_of_greens_simulate_is_reproduced_from_its_source_strengths` failed in the plain suite
  without CuPy; the lead asked for it to skip cleanly (check whether that was done).
DO NOW: (1) run the two test files and ruff to verify the tree after the cut-off; fix a half-finished edit if there
is one. (2) Step (c) as in the lead's guidance: the whole real tree at 50 um, hull domain and box domain, with and
without the lumen mask, consumption 0.1 times the default (0.000125 cm3 O2/cm3/s); report convergence, mass balance,
time, memory; use the cluster for heavy runs (`docs/cluster.md`, sbatch only, at most two jobs, names `o2_*`).
(3) Compare with the grid solver (`oxygen_field.solve`, being fixed by another agent right now, so use it only if
its tests pass) on the same box domain if time allows; otherwise leave that to the lead. Keep notes current in the
test docstrings; you may be cut off without warning. Do not spawn sub-agents.
