# Brief: first adversarial review of the FFT Green's function oxygen solver

Read `COMMON.md` in this folder first. Find real defects; do not approve by default. Report only. Do not spawn
sub-agents. Usage is limited: prioritize by risk.

HARD RULE: never edit, create or delete anything inside the repository (the lead is committing to git while you work).
For mutation tests or experiments copy the package into your scratch subfolder and run it from there
(`PYTHONPATH` or `sys.path`), never mutate files in place.

## Target
`greens_fft/` (`convolution.py`, `problem.py`, `solver.py`, `whole_tree.py`, `__init__.py`), tests
`tests/test_greens_fft.py`, `tests/test_greens_fft_solver.py`. Spec and the writer's claims:
`docs/fft_greens_spec.md` (read its Status section: every "Verified" line is a claim to test). Upstream it must
reproduce: `GreensV4_GPU/` (`greens.cpp`, `convect.cpp`, `blood.cpp`, `tissrate.cpp.dat`, `initgreens.cpp`,
`tissueGPU*.cu`), reachable through the installed `greens` package (`greens.simulate`, byte-identical to upstream; do
not reinstall it). CuPy is not in the environment: GPU runs need
`uv run --no-sync --group viewer --with "cupy-cuda13x>=14.2.0" python ...`. The cluster (`docs/cluster.md`, sbatch
only, at most two jobs named `o2_*`, 24 GB `gpu-mig` slices; never a B200) is available but should not be needed.

## Attack list
1. Equivalence: is the padded FFT convolution really the upstream all-pairs sum for non-cubic boxes, anisotropic or
   odd/even sizes, the self term, masked tissue (hull against box), float32? Is the claimed agreement of `pt` with
   `greens.simulate` reproduced by you on the shipped sample and on a `cut_box` box at 0.1 times default consumption?
2. `GreensProblem`: every term against upstream source (vessel self and near terms, intravascular resistance,
   convective coupling, g0 row and mass balance, units, Michaelis-Menten and its derivative, the handling of negative
   oxygen, of zero-flow or reversed segments, of several inlets). Is the "exact Jacobian" exact (finite-difference
   check at random states, including anoxic and negative ones)?
3. `solve`: line search and merit function (a scaling bug was fixed late: is the fix right, can the merit accept a
   worse state?), convergence criteria (can it report converged when it is not; what does the result say when it
   fails), GMRES tolerances and restarts, the preconditioner (reuse of the LU while the Jacobian changed), `ramp`
   continuation, determinism, CPU against GPU agreement, memory growth, behaviour on empty tissue or a single vessel.
4. `whole_tree.py`: the near-vessel domain (how is "within 150 um" computed: from vessel points, centerlines or walls?),
   argument handling, what is written to the JSON, honesty of the reported statistics (lumen points with -683 and
   +504 mmHg are included in the mean).
5. Tests: what do they actually pin? Plant bugs in a scratch copy (sign of a coupling term, a wrong index offset in the
   table, dropped self term, wrong mass-balance row, stale LU) and report which survive.
6. Project rules: few functions, docstrings with typed args and outputs, file overview, no em dash, ruff clean, no dead
   code.

## Context for judging severity
Owner decisions of 2026-11-17 (`docs/oxygen_modeling_notes.md`): this solver's next job is a whole-tree comparison
with the grid solver `oxygen_field/` on a shared tissue mask (points within 150 um of a vessel), human hemoglobin,
M0 3.75e-4, D*alpha 6e-10, inlet 75 mmHg. Defects that would corrupt that comparison rank highest.

## Report (in parts, each under 500 words)
Findings ranked by severity with minimal reproductions and file:line; what you verified, with evidence; what you could
not verify; your judgment on whether the solver is fit for that comparison.
