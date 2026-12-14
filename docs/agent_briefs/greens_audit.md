# Brief: read-only audit of the Green's function code and the mathematics we implemented

Read `COMMON.md` first (environment, style, reporting). This task changes NO code and NO tests. The only file you
create is the written audit (path below).

## Why
The project owner wants an independent, thorough written account of the mathematical method in the two Green's
function pieces of this repo, a comparison between them, and an audit of whether the implementation matches the
method it claims. The lead (orchestrator) still owes a line-by-line read of `greens_py` and `greens_fft`; your audit
is an independent check, not a replacement for tests. Be skeptical: the earlier reviews were run by agents that also
read the writers' own claims.

## What to read (in this order)
1. `GreensV4_GPU/` - the upstream C++/CUDA code (Secomb group, "Green's function method"). Do NOT edit it.
   Start with `README.md`, `main.cpp`, `greens.cpp`, `initgreens.cpp`, `setuparrays*.cpp`, `tissrate.cpp`,
   `blood.cpp`, `convect.cpp`, `bicgstab*.cpp`, `tissueGPU*.cu`, `postgreens.cpp`, `outboun.cpp`, and the `*.dat`
   parameter files. This is the ORIGINAL method; our code must be judged against it.
2. `greens_py/` - our Python bindings of that code: `src/cpp/` (runtime, bindings, shims, GPU stubs, compat),
   `src/cuda/`, `src/greens/` (`model.py`, `simulate.py`, `files.py`). Establish exactly what is upstream code
   reused unchanged, what was patched (list every difference from upstream, line by line, including limits that
   were lifted), and what is new.
3. `greens_fft/` - our FFT based reimplementation: `problem.py`, `convolution.py`, `solver.py`, `whole_tree.py`,
   with `docs/fft_greens_spec.md` and its status section. Tests: `tests/test_greens_fft*.py`, `tests/test_greens*.py`.
4. Context only (do not audit in depth, but note where the two Green's pieces differ from it): `oxygen_field/`
   (the grid solver that is the working solver now), `docs/whole_field_oxygen_spec.md`,
   `docs/oxygen_modeling_notes.md`, `docs/oxygen_literature_notes.md`.

Literature you may consult (WebSearch / PubMed tools allowed, cite what you actually read, never invent
references): Secomb et al. 2004 (Green's function method for simulation of time-dependent solute transport and
reaction in realistic microvascular geometries / Ann Biomed Eng); Hsu and Secomb 1989; Secomb, Hsu, Beamer,
Dewhirst; Goldman and Popel 2000 for the singularity-correction ideas; Ventimiglia and Linninger for the
embedded-vessel kernel.

## What the written audit must contain
1. The mathematical model, derived from zero, as each piece implements it (not as its docs claim):
   governing equations (tissue diffusion with Michaelis-Menten consumption, vessel-tissue exchange, blood oxygen
   content and Hill saturation, hematocrit effects, intravascular resistance, boundary conditions), the Green's
   function (free-space kernel, any boundary or image terms), the source-strength unknowns, how the linear system
   is formed, how nonlinearity is handled (iteration, damping, Newton-Krylov in `greens_fft`), what is solved on
   the tissue grid versus on the vessel segments, units and every constant with its source.
2. Upstream versus `greens_py`: a table of every deviation (code diffs, patched limits, stubs, precision,
   threading, input validation, error handling) and a verdict on each (harmless, behaviour change, defect).
3. Upstream versus `greens_fft`: which equations are identical, which approximations are new (domain
   truncation, periodic or zero padding, kernel regularisation near sources, treatment of the self term, grid
   spacing versus vessel radius, tissue restricted to near-vessel bands, warm start), and what the FFT
   convolution does to the accuracy near vessels. Check the kernel and the discrete convolution by deriving them
   yourself and by small numerical experiments (CPU only, small boxes, `OMP_NUM_THREADS=2`, scratch folder only).
4. Defects and risks, each with: severity (wrong results / misleading / cosmetic), evidence (file:line and, where
   possible, a reproduced number), and a concrete fix proposal. Look especially at: sign and unit errors,
   off-by-one in indexing, the self-term and singular integrals, mass conservation, the Hill curve and its
   parameters, boundary and padding artefacts in FFT, convergence criteria that could pass a wrong answer,
   float32 versus float64, silently clipped values, untested branches.
5. A comparison of results: use existing tests and, where cheap, runs on the same small problem with both codes;
   report the agreement (per segment blood tension, tissue PO2) with numbers. Do not start cluster jobs.
6. A short "what we can and cannot claim" section for the owner, and a list of unverified items.

## Rules
- Facts only. For every claim, name the file and line or the experiment that supports it. Say plainly what you could
  not verify. Never invent numbers or references.
- No sub-agents. No code edits. No commits. No GUI windows.
- Run only what is needed: the fast test files for the two packages, with `uv run --no-sync --group viewer pytest -q
  -p no:cacheprovider <file>`; the full suite takes about 12 minutes and is not needed.
- Output: write the audit to `docs/greens_audit.md` in the repo (the only file you may create besides scratch
  work). Plain markdown, equations in plain text or LaTeX inside backticks, no em dashes. Then send the lead a
  summary in messages of under 500 words each (part 1/N ...): the top findings and the path.

## Handover notes
(none yet)
