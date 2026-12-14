# Brief: writer for the flow regulation wall model and its published reference cases (2026-12-13)

Read first, in this order:
1. `docs/agent_briefs/COMMON.md` (environment, code style, reporting; binding).
2. `docs/autoregulation_spec.md` (what is being built and why; sections 2 and 4).
3. `docs/autoregulation_literature_mechanism.md` (the extraction from the papers: equations, tables, test numbers,
   and what the papers leave unsaid). Sections 3, 4, 7 and 8 are your working material.

Your scratch folder: `C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\regulation_writer\`.

## What you build

A new package `flow_regulation/` at the repo root (importable like `oxygen_field/`: the repo root is on the test
path) and one test file `tests/test_flow_regulation.py`. Nothing else in the repo changes.

This is the first of two stages. It covers the vessel wall model and two published reference cases that have no branch
points. The branching network version comes later and is NOT part of this brief; do not build toward it beyond keeping
the wall functions free of any assumption about the network.

1. `flow_regulation/wall.py`: the wall model of one vessel.
   - Passive and maximal active tension, the activation target, and the stimulus with its three terms (myogenic, shear,
     conducted metabolic), each of which can be frozen at its control value (this is how the papers switch a mechanism
     off: literature report 3.7). One overall capacity factor Reg multiplies the stimulus (spec section 2, item 4).
   - Tension from the law of Laplace with an outside pressure, T = (P - P_out) D / 2. The 2008 reference cases use
     P_out = 0.
   - The relaxation in time of diameter and activation (the two ODEs), integrated until the state is steady or
     oscillates, with a clear result for both cases: steady values, or a flag and time averages over whole periods
     (the papers do exactly this: report section 7). The caller supplies a function that returns pressure, shear
     stress and metabolic signal for the current diameters, so the same integrator serves one vessel and several
     coupled compartments.
2. `flow_regulation/compartments.py`: the seven compartment model of Arciero, Carlson, Secomb 2008 with the wall
   parameters of Carlson, Arciero, Secomb 2008: control state built from the specified values (report 3.2), flow
   through the series of resistances, oxygen saturation, plasma ATP and the conducted response S_CR (report 3.6), and
   the solve for a given arterial pressure, oxygen demand and set of active mechanisms.

Units inside the package: CGS as in the papers (dyn, cm, s), with diameters in um only where a published formula takes
them in um; say so in each docstring. No unit conversions hidden in call sites.

## Tests (the point of this stage)

`tests/test_flow_regulation.py` checks the build against numbers PRINTED in the papers. Each test names its source
(paper, table or sentence) in its docstring. Required:

1. Wall identities: C_pass equals the Laplace tension at 100 mmHg and D0 for both arterioles (report 3.4); the control
   diameters 65.2 and 14.8 um follow from the tension balance at A = 0.5 and the midpoint pressures 82.5 and 55 mmHg.
2. Control state of the seven compartments (report 3.2): venule diameters 23.5 and 119.1 um, venous pressure drops
   4.60, 1.49, 1.00 mmHg, numbers of segments 143 and 5515, lengths, the positions 0.90, 1.38 and 2.57 cm, perfusion
   70.9, the viscosities.
3. Metabolic signal in the control state: the constants C''_tone 10.11 and 10.66 printed in the paper follow from
   S_tone = 0 (so C_meta S_CR is 12.31 and 11.19). State the agreement you reach; the extraction reached 1 and 2.5%.
4. Carlson 2008 Table 3 (report 3.8): the flow factors for 130:80 and 150:50 mmHg in all seven columns.
5. Single vessel, Arciero and Secomb 2012 (report section 7): at P = 90 mmHg the stable equilibrium D* = 90.2 um,
   A* = 0.36 at a shear stress of 30 dyn/cm2; a limit cycle at 60 with a period of about 60 s around D* = 102.1 um,
   A* = 0.35; Hopf points at 57.13 and 126.3 dyn/cm2; stable again at 150. The printed constant C'_tone = -2.22 does
   not reproduce these (report 3.4 and 8.4, which suggest about -5.26). Determine the constant yourself from the first
   equilibrium only, then test the other numbers with it, and say in the test what you did.
6. Reg = 0 keeps the activation at 0.5 for every pressure, and with every mechanism frozen the result equals it.
7. The integrator: a case that is steady and a case that oscillates are both reported correctly, and the steady state
   does not depend on the two time constants (stated in Arciero 2008).

The papers leave some things unsaid (report 3.9: whether viscosity follows the diameter, whether the outlet pressure
stays fixed in the pressure sweep, the pressure used in T away from the control state, what happens at zero
saturation, which time constants). Do not guess silently and do not add options for them. Try the readings in your
scratch folder, adopt the one reading that reproduces Table 3 best, write in the module docstring which reading you
adopted and why, and report the agreement you reach for every entry of Table 3. If an entry cannot be reproduced to
within 5%, do not loosen the test until it passes: leave that entry as an expected failure with the measured value in
its reason, and tell me.

## Rules specific to this brief

- Few functions, each with a docstring stating purpose, typed arguments and outputs; every file starts with an
  overview docstring. No dead code, no speculative features, no plotting code in the package.
- NumPy and SciPy only. No GPU, no netflow, no oxygen solver in this stage.
- Lint only the files you created: `uvx ruff check flow_regulation tests/test_flow_regulation.py` and
  `uvx ruff format` on those same paths. Never run a linter or formatter on a directory that holds other files, and
  never with `--fix` on anything you did not create.
- Do not touch any existing file, in particular not `scripts/skeletonize_stl_metrics.py`, not the untracked scripts
  and tests of the owner, not `docs/`. Do not commit.
- Tests must be fast (the whole file under about 30 s) and must not need the GPU.
- Never use the em dash character.

## Report

Your final message: what you built (files, functions), the reading of each unsaid point you adopted, a table of every
published number against the value you reach, anything you could not reproduce, and the exact test command with its
result. Be plain about failures. Under 500 words; put longer tables in
`C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\regulation_writer\report.md`.
