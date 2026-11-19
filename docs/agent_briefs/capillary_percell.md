# Brief: capillary territories, replace the per-territory balance by a per-cell blood balance

Read `COMMON.md` again, then `docs/capillary_territories_spec.md` completely: Model items 4 and 5 were rewritten
(owner decision of 2026-11-19) and are binding. Background: `docs/oxygen_literature_notes.md` section 11. Scope:
`oxygen_field/capillary.py`, the capillary part of `oxygen_field/solver.py`, `tests/test_oxygen_capillary.py`, the
Status line of the spec. `blood.py` only if a public method must change (its existing results stay bit for bit). Do
not commit. HEAD is bfef84a (the per-territory version, committed).

## What changes
- One blood balance per (tip, cell) pair instead of one per tip: share of flow q_c = Q_i w_c, share of conductance
  g_c = G_i w_c, inlet tension and hematocrit of the tip, exchange with the cell's own tissue tension, 16 exact
  pieces (`BloodPass.relax_pieces`), vectorized over all pairs (about 900,000 on the real tree: measure the time per
  outer iteration and keep it small against the linear solve; say what it costs).
- The cell source U_c is linearized per pair (slope A_c in [0, g_c]); it is DIAGONAL: remove the low-rank territory
  operator, the effective capillary tension and everything that only served them (no dead code). The convergence
  test uses the change of the per-tip venous tension in place of the effective tension.
- Venous blood of a tip = content mix of its cells' outflows; `tip_po2_venous` is the tension of that mix;
  `tip_uptake` = sum of its cells' uptakes. A cell above the incoming blood tension has a NEGATIVE uptake (it loads
  its blood); that is allowed and must be conserved (it raises the venous content).
- New result field: the capillary source per cell as a grid array (cm3 O2/s per cell, summed over territories where
  balls overlap, 0 outside), so that maps and checks do not have to recompute it.
- Everything else stays: territories, sizing, shapes, k_L, G_i, consuming tissue, warnings, `capillary=None` bit for
  bit equal to HEAD, tips outside the grid, clipped territories (a clipped territory keeps its full flow and
  conductance on the cells it holds, as now: say so in the docstring).

## Tests
Adapt the existing tests to the new model and keep their strength (the mutant list of the last round, adapted, must
still be killed: rerun your `mutants.py` and report the table). New or changed:
- Per-cell conservation with independent sums: sum over cells of the returned source = `capillary_uptake`; sum Q_i
  C(tip_po2_in, H_i) = outflow; sum Q_i C(tip_po2_venous, H_i) = venous_outflow.
- Flow limit: with the tissue of ONE cell of a territory held far above the inlet tension (construct it with a
  resolved vessel next to that cell, or test `exchange` directly with a prescribed tissue array), the other cells'
  sources do not change (no sideways transport); the hot cell's negative uptake is bounded by q_c times the content
  difference between the cell tension and the inlet.
- One pair against scipy `solve_ivp` (as before for the compartment), including a cell hotter than the inlet.
- Closed box: uniform tissue gives the same answer as the per-territory model did (state the numbers of both).
- Venous tension lies between the lowest cell outflow tension and the inlet tension when no cell is hotter than the
  inlet.

## Then: whole real tree (as in `capillary_writer.md`, all cases a to g) and, in addition, report for the default and
for length density 160 and 500: share of territory cells with negative source, the oxygen they take in cm3 O2/s and as
a share of the net capillary uptake (before: 6.3% of cells, 7.4% at 300; all of it redistributed, now it goes to the
vein), the within-territory tissue spread (95th minus 5th percentile, median over tips; before 7.0 mmHg), tissue
statistics for territory cells by distance from the nearest vessel wall (0 to 50, 50 to 150, 150 to 250, beyond 250
um; use `oxygen_field.tissue_mask` with distances up to 250 only, larger ones are very slow), and the table against
the per-territory results (your `tree_all2.log`).

## Report
Several short messages (under 400 words each), SENT before you go idle; wait for long runs and send the table when
they finish. All fast tests of `tests/test_oxygen_field.py` pass; `uvx ruff check` clean; no line over 120.
