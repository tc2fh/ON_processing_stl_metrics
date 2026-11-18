# Brief: whole-field oxygen solver, milestone A (writer)

Read `COMMON.md` in this folder first. This is numerical-methods work: correctness is proven by analytic solutions and
conservation, not by tests that restate the code. An adversarial reviewer will check everything.

## Read, in this order
1. `docs/whole_field_oxygen_spec.md` - THE SPEC. Follow it; report every deviation.
2. `docs/oxygen_modeling_notes.md`.
3. Upstream physics to match, in `GreensV4_GPU/`: `blood.cpp` (`blood`, `bloodconc`, `bloodconcp`), `input.cpp`
   (constants plow, phigh, clowfac..., around lines 100 to 110), `convect.cpp`, `tissrate.cpp.dat`, `greens.cpp`
   (gamma1 at lines 242 to 250; units: `fac`, `flowfac`, `pi1`, `req`, how `qv`, `qt`, `vol`, `ds` enter),
   `initgreens.cpp`, `analyzenet.cpp`, `SoluteParams.dat`, `IntravascRes.dat`, `README.md`.
4. Python you build on (do not edit): `greens_py/src/greens/` (`SoluteParams`, `Resistance`, `simulate`,
   `OxygenResult`; another agent is fixing and will reinstall this package once), `netflow_py/src/netflow/`
   (`Network`, `FlowResult`), `scripts/netflow_to_greens.py` (`cut_box`).
5. A previous agent may have left partial work in `oxygen_field/`, `tests/test_oxygen_field.py` or
   scratchpad `field_writer\`. Inspect it critically; keep only what you have verified.

## Scope: milestone A only
- Package `oxygen_field/` at the repo root (pytest has `pythonpath = ["."]`): physics, hybrid vessel-to-grid
  coupling, blood pass, multigrid-preconditioned solver, outer coupling loop, `solve(...) -> FieldResult` as in the
  spec, the same code on CuPy (GPU) and NumPy (CPU).
- Validation step 1 (analytic Krogh-type solutions: derive them yourself, put the derivation in the test docstring;
  both coupling treatments at several diameter-to-cell ratios; grid refinement with measured convergence order; the
  switch-over; mass balance; a vessel with blood depletion along its length against a 1D reference computed
  independently, for example with scipy.integrate).
- Validation step 2 (the Green's sample `GreensV4_GPU/network.dat` against `greens.simulate` on the GPU, about 30 s:
  state exactly what is compared given the different domains; report numbers honestly including disagreements and
  your explanation; do not tune anything to force agreement).
- Not in scope: boxes from the real tree, the whole-field production run, viewer integration. But the code must
  already handle a general directed flow graph, non-flowing segments and about 14 million cells without redesign. If
  time allows, smoke-run the whole real tree
  (`Harvard_Manual_Optic_decimated_1mfaces/netflow_largest_tree/{Network.dat,RheolParams.dat}`,
  `netflow.simulate(..., solver="direct")`) at 100 um or 50 um and report time, memory and convergence.

## Method guidance (you own the numerical choices; justify them with measurements)
- Physics functions first, checked against upstream formulas exactly (including the linear extensions of the Hill
  curve); write every unit conversion out in comments with the units of each quantity.
- Line-source coupling: implement a published correction (see the spec), cite it, and show against the analytic
  solution how the error behaves as the vessel gets thinner or wider than the cell. Prefer a simpler scheme if it
  meets the accuracy you measure, and say why.
- Resolved vessels: voxel lumen with area-corrected wall faces; check the stair-step error against the analytic
  solution at 2, 4 and 8 cells per diameter.
- Linear solver: matrix-free PCG with geometric multigrid; handle the Neumann box, lumen cells, the strongly varying
  diagonal from the Robin terms, odd and non-power-of-two grid sizes. Show that the V-cycle count stays roughly
  constant as the grid grows.
- Nonlinearity and coupling: guarantee non-negative oxygen tension and convergence in hypoxic regions.
- Dependency: look up on PyPI the right CuPy wheel for CUDA 13.5 and Python 3.12 (do not guess the name) and add it to
  a new optional dependency group `gpu` in the root `pyproject.toml`. Until the lead says the environment may be
  synced, try CuPy with `uv run --no-sync --group viewer --with <wheel> python ...` and develop on NumPy. Ask the lead
  before any `uv sync`.

## Tests
`tests/test_oxygen_field.py`: fast CPU tests (small grids, seconds) for the suite; GPU and long validations marked
`slow` (marker exists) or skipped without CuPy. The full suite must still pass; report failures you did not cause
separately (another agent is changing `tests/test_greens.py`).

## Report (in parts)
Files and API as built; deviations from the spec; unit conversions; for each validation the setup and numbers
(errors, convergence orders, iteration counts, mass balance, timings, memory) with plain statements of what does not
agree and why; the open points at the end of the spec; doubts; what you could not do.

## Handover note added 2026-11-17 05:30 (read this first)
A previous agent worked on this brief and was cut off by a usage limit. It left `oxygen_field/` (`physics.py`,
`coupling.py`, `blood.py`, `multigrid.py`, `solver.py`) and `tests/test_oxygen_field.py`, UNVERIFIED by the lead.
Its last report (its own numbers):
- Blood curve in `physics.py` matches the compiled upstream; names `Blood.content`, `Blood.slope`, `Blood.po2`,
  `wall_resistance` are meant to be stable because the FFT solver (`greens_fft/`, another writer) reuses them.
- Krogh analytic test converges; resolved vessels match the analytic profile to better than 2% of the drop at 2 to 3
  cells per diameter and improve on finer grids; the Peaceman-corrected line source matches to about 0.5% for
  axis-aligned vessels up to d/h = 0.75.
- OPEN: oblique or off-center line sources are off by 10 to 100% in effective radius, and neither scheme is good for
  d/h between about 0.75 and 2. It was testing a "dilated lumen with annular correction" variant (a "ring test" was
  running; results lost). The lead had sent it literature guidance, summarized in `docs/oxygen_literature_notes.md`
  sections 1 and 3: a Koch-type distributed kernel (radius at least the vessel radius, orientation independent) for
  embedded vessels; the Ventimiglia-Linninger structure (Schur complement for blood, FFT/DCT Poisson preconditioner,
  grid continuation); test oblique vessels and a straight vessel split into several short segments inside one cell.
- CuPy: `cupy-cuda13x` 14.2.0 works with `uv run --no-sync --group viewer --with cupy-cuda13x python ...`; no `gpu`
  dependency group exists in `pyproject.toml` yet.
- Validation step 2 (against `greens.simulate`) was not done: the installed `greens` package is temporarily broken
  (another agent is repairing it; retry later, do step 1 first).
Start by reading and testing what is there; keep what you can verify. Usage is limited: work economically, keep the
code recoverable at every step (you may be cut off without warning), and send the lead a short progress message at
each milestone (coupling choice settled with numbers; step 1 complete; step 2 complete).
