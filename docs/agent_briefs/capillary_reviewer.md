# Brief: adversarial review of the lumped capillary territories

Read `COMMON.md` in this folder first. You are a REVIEWER: you must not modify anything in the repo. Work only in
your own scratch subfolder (`<scratchpad root>\cap_reviewer\`); planted bugs (mutants) go into a scratch COPY of
`oxygen_field/`, never into the repo. Do not spawn sub-agents. Do not commit. One GPU job at a time.

Under review (uncommitted working tree against HEAD): `oxygen_field/capillary.py` (new), the changes in
`oxygen_field/solver.py`, `oxygen_field/__init__.py`, `scripts/oxygen_defaults.py`, and `tests/test_oxygen_capillary.py`.
Specification: `docs/capillary_territories_spec.md` (binding, with the owner's decisions in its last section). The
writer's two stated deviations: G_i = k_L * rho_L * V_i (not k_L * N_i * L_C), and the capillary uptake is linearized
around the last iterate inside the linear solve instead of an explicit update of the effective capillary tension.

Your job is to find what is wrong, not to confirm that it works. Check at least:
1. Faithfulness to the spec, item by item, including the two deviations: is the fixed point of the linearized scheme
   really the spec's model? Is the operator still symmetric positive definite for CG in every case (slope clipped to
   [0, G], tips without cells, overlapping balls)?
2. The physics and the units, independently re-derived: territory volume from perfusion and from anatomy, capillary
   count, the Krogh sleeve factor f and k_L (derive it yourself; check limits and a numerical solution), G_i, the
   one-piece blood balance, the tip inlet tension and hematocrit at tips with several incoming segments.
3. Oxygen conservation: vessel uptake + capillary uptake = consumption; inflow - outflow = vessel uptake;
   venous outflow; with relax < 1; with clipped territories; with a tip of zero cells.
4. The "grown" territories against your own brute-force implementation of the spec rule on random cases (ties, lumen
   cells, grid edges, crowded tips, a tip whose territory cannot fit); the claim that the bounded search equals the
   unbounded one; "balls" likewise.
5. `capillary=None` reproduces HEAD bit for bit (compare against `git show HEAD:...` copies in scratch).
6. Test quality: plant at least 15 distinct bugs in a scratch copy (weights not normalised, G on the diagonal only,
   wrong hematocrit, wrong unit factors, overlap double counting, slope sign, venous outflow, convergence test
   ignoring the capillary change, lumen cells in territories, tie order, ...) and report which the fast tests kill.
7. Robustness: tips at the grid edge, a network with a single tip, zero or tiny flows, very high length density,
   25 um and 100 um grids on a small network (does the answer depend on the grid as expected?).
8. Project rules: every function (nested ones too) has a docstring with typed Args and Returns; file overview
   comments; no dead code; no lines over 120 characters; no em dash; as few functions as possible; use of the private
   `BloodPass._relax` from another module.
9. The writer's whole-tree log `<scratchpad root>\cap_writer\tree_all.log`: do the numbers hang together (volumes,
   balances, extraction, venous tensions against inlet tensions)? Anything physically implausible?

Report as several short messages (each under 400 words): verdict first; then findings ranked by severity, each with
a reproduction (script path in your scratch folder and the numbers); the mutant table; what you could not verify.
