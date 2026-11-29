# Brief: build the advected capillary field (orchestrator brief)

You are the orchestrator (Opus). You may spawn your own sub-agents if your tool set has an Agent tool; if it does not,
do the work yourself in the same phases and say so in your report. Read `COMMON.md` first, then
`docs/capillary_advected_field_spec.md` (the model), `docs/capillary_territories_spec.md` (the per-cell model it
extends), `docs/oxygen_literature_notes.md` section 11, and the code in `oxygen_field/` (`capillary.py`, `coupling.py`,
`solver.py`, `multigrid.py`, `blood.py`) with `tests/test_oxygen_capillary.py`.

## Owner decisions (2026-11-29, Lavish page `.lavish/capillary-advected-field-spec.html`)
- Build it.
- Sink rule: a, the UNIFORM sink (s_c = Q_i / V_i in the tip's own territory). The outer-shell rule b is not wanted
  now; keep the code so a second rule can be added later, but do not build it.
- Flow solve domain: TEST FIRST how much blood would cross territory borders (one global solve with all tips versus
  one solve per territory with no flow across borders), report the number, and choose per-territory if the crossing
  is small (say under 5% of tip flow), else global. Record the choice and the measurement in the spec.
- Execution: you orchestrate; writers and reviewers should be Opus (owner decision 2026-11-29, upgraded usage plan; this overrides the sonnet-writer rule), reviewers fresh and not shown the writer's assessment.

## Constraints
- The owner's PC is DISCONNECTED from the cluster on purpose: do NOT run `cluster/remote.sh`, `sync.sh`, `fetch.sh`
  or any ssh. Work locally only (small boxes, 50 um whole tree on the local GPU is fine). The 25 um whole-tree run
  needs the cluster: prepare the exact command lines and leave them in the final report, do not run them.
- No commits. Do not edit `GreensV4_GPU/`, `NetFlowV2/`, `CHANGELOG.md`. At most three agents at a time
  (shared machine, usage window). Each agent sets `OMP_NUM_THREADS=2`. No visible GUI windows.
- Code style per `COMMON.md` (minimal functions, docstrings, no em dashes, ruff clean on touched files).

## Phases
1. Border-crossing test (small, first): compute the global Darcy potential on the real tree's territories at 50 um,
   measure the fraction of each tip's flow that leaves its own territory. Report a table (median, 95th percentile,
   total). Decide global versus per territory.
2. Writer: flow potential solve (symmetric positive definite, existing multigrid, no-flow on lumens and chosen
   borders), upwind oxygen-content sweep with the exact exponential step per cell (cells ordered by decreasing phi,
   level-wise so it is GPU friendly like the resolved blood pass), coupling to the tissue equation as the spec says,
   parameters in the existing capillary parameter dataclass with an on/off switch (off must reproduce the committed
   per-cell results exactly), result fields (capillary blood PO2 field, venous outflow), and the runner option in
   `scripts/oxygen_whole_tree.py`. Tests from the spec: a 1-D channel against the exact plug-flow solution;
   oxygen conservation (tip inflow = venous outflow + tissue uptake, to rounding); the per-cell model recovered when
   the sink is uniform and transport between cells is switched off; flow potential against an analytic radial case.
3. Adversarial review by a fresh agent (planted-bug style mutation checks on the new tests, units, sign, upwind
   direction, conservation, the off switch), then one fix round, then a re-review of the fixes.
4. Your own line-by-line read and an end-to-end run on the real tree at 50 um, with and without the advected field:
   report extraction, mean and distribution of tissue PO2, the share of capillary uptake that shifted, and how far
   blood PO2 falls along flow paths. State honestly the numerical diffusion at 50 um (about half a cell per cell
   crossed).
5. Update `docs/capillary_advected_field_spec.md` (status, choices, measurements, known limits) and add an owner
   decision table row in `docs/oxygen_modeling_notes.md`. Do not touch auto-generated files.

## Report
Several messages under 500 words each (part 1/N): measurements, test list and results, review findings and what was
fixed, the 50 um comparison numbers, the prepared 25 um commands, what you could not verify. Be factual.

## Handover notes
(none yet)
