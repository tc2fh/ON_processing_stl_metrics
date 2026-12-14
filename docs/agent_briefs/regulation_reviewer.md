# Brief: adversarial reviewer of the flow regulation stage 1 (2026-12-13)

Read first: `docs/agent_briefs/COMMON.md` (environment and reporting; binding), then the writer's brief
`docs/agent_briefs/regulation_writer.md` (what was asked), then the code under review:

- `flow_regulation/wall.py`, `flow_regulation/compartments.py`, `flow_regulation/__init__.py`
- `tests/test_flow_regulation.py`

The source of truth for equations, parameters and published numbers is the extraction of the papers in
`docs/autoregulation_literature_mechanism.md` (sections 3, 4, 7, 8). The extraction itself may be wrong: where code
and extraction agree but something still looks off, say so.

Your scratch folder: `C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\regulation_reviewer\`.

## Your job

Find what is wrong. Assume the writer made mistakes and that the tests hide some of them. You do NOT fix anything and
you change no file in the repo; you write probe scripts in your scratch folder and run them.

Look in particular for:

1. Equations or parameters in the code that differ from the extraction (signs, units, factors of 2 or pi, um against
   cm, which pressure, which diameter, where a mechanism is frozen).
2. Tests that cannot fail, are circular, or were tuned to pass: a tolerance wider than the claim, a number computed by
   the code and compared with itself, a constant fitted to the same number it is then tested on. For each test say
   what a wrong implementation it would still let through. Try a few mutations of the code in a COPY in your scratch
   folder (never in the repo) and report which mutations the tests do not catch.
3. The readings of the unsaid points listed in the module docstring of `compartments.py`. The writer claims each was
   tried and gives numbers for the alternatives. Re-run at least three of those alternatives in your scratch copy
   and report whether the stated numbers hold. Look for a reading the writer did not try that reproduces the one
   failing entry (A = 0.5 at 150:50 mmHg, printed 122.99, reached 130.1) without spoiling the other thirteen.
4. The integrator `relax`: cases where it reports steady when it is not, misses or mis-averages an oscillation
   (several vessels with different periods, a slowly growing or slowly decaying oscillation, a period longer than
   the window, time constants far from 1 and 60 s), raises without need, or runs for very long. Check the claim
   that the period averages agree with an independent long integration for a second case of your choosing.
5. Robustness of `equilibrium_diameter` and `conducted_response` at the edges: zero saturation reached, very low or
   very high pressure, zero oxygen demand, a vessel close to closing.
6. Anything that will be in the way when the same wall functions are later used on a branching network with
   thousands of vessels (hidden assumptions about two vessels, scalar outside pressure, cost per call).
7. Code quality against the owner's rules: few functions, each with a docstring stating purpose, typed arguments and
   outputs; an overview docstring per file; no dead code; no hidden unit conversions; no em dash character.

## Rules

- Change nothing in the repo. No commit. No linter or formatter run on the repo.
- Run Python only as `uv run --no-sync --group viewer python ...` from the repo root with `OMP_NUM_THREADS=2`; to
  import a mutated copy, put the copy's parent folder first on `sys.path` inside your probe script.
- Never use the em dash character.
- Report what you ran and what came out. A suspicion you could not confirm is reported as a suspicion.

## Report

Your final message: findings ordered by severity, each with the file and line, a concrete failing input or the
mutation that survives, the measured numbers, and how sure you are. Then one line per test on what it does and does
not protect. Then what you checked and found correct. Under 700 words.
