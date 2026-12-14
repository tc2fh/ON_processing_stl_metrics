# Brief: tests the review found missing in the network stage (2026-12-14)

You wrote `flow_regulation/network.py` and `tests/test_regulation_network.py`. The adversarial reviewer found no
defect in the code (flow, wall steady states, conduction and Feedback all matched independent implementations), but
14 of 31 mutants survive the 19 tests. Close those gaps with tests; change `network.py` only where a point below says
so. The reviewer's scripts are in
`C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\regulation_network_reviewer\` (`mutate.py` lists
the mutants, `check_*.py` hold independent references you may borrow from).

## Mutants that survive (each needs a test that kills it)

1. segment pressure = larger node pressure instead of the mean
2. shear with 16 instead of 32; shear with D^2 instead of D^3
3. 0 < reg < 1 treated as 1
4. the fit range of regulating segments ignored (every segment regulates)
5. the stability check of the control state ignored
6. `walk` restarting from the control state after its first step; `walk` done in one step
7. a state that does not settle returned without averaging
8. the check for a turned flow removed
9. Hill defaults 40 / 1.5 in place of the real ones
10. wrong pressure and shear columns in `regulation.segments.csv`
11. NaN entering tension with a finite venous one accepted
12. tau_d and tau_a swapped (no effect on steady states: needs a test of the transient, or of a state that
    oscillates)

Cause named by the reviewer: test 3 uses `network._flow` as its own reference, every segment of the test forest
regulates, and nothing in the tests oscillates. So: an independent flow reference written in the test (dense solve),
a forest with a rigid trunk and a segment outside the fit range, intermediate reg checked against the spec formula,
and one small case that does not settle (for 7 and 12). For the last: on the real network, all three mechanisms at
Reg 0.75 and 1.0 lose settling on the way from 50 to 40 mmHg with tau_d 1 s and tau_a 20 s (amplitude 0.06 to 0.15
in D / D_cs), while Reg 0.5 settles; find a small tree that shows the same, or construct one.

## Small code points (minor findings)

- `solve` docstring says steady "after an accepted step"; it also returns at t = 0. Say so.
- `metabolic_signal` with a negative tip tension returns NaN without an error: raise the ValueError there.
- `oxygen_feedback` accepts a state of another network of the same size: refuse it as `solve` refuses a foreign
  Feedback.
- `scripts/regulate_network.py`: `write_network` sits outside the try (a failure there is a traceback).

## Rules

- Python only through `uv run --no-sync --group viewer python ...` / `... pytest -q -p no:cacheprovider ...` from the
  repo root `D:\LivingEye\processing_stl\ON_processing_stl_metrics`, with `OMP_NUM_THREADS=2`. Never `uv sync`.
- Lint only the files you created or changed: `uvx ruff check <files>` and `uvx ruff format <files>`.
- Never touch `scripts/skeletonize_stl_metrics.py` or the owner's untracked files (`scripts/decimate_stl.py`,
  `export_largest_components_html.py`, `export_top_trees_by_nodes.py`, `preview_component_skeletons.py`,
  `process_stl.py`, `visualize_top_bodies_skeleton_hover.py`, `visualize_tree_node_overlays.py`,
  `mesh_skeletonization_pyvista_clean.py`). Do not touch `scripts/regulated_oxygen.py`, `oxygen_field/`,
  `scripts/oxygen_whole_tree.py`, `scripts/oxygen_compare.py` or their tests (other people work there).
- The `Feedback` fields and the behaviour of `solve`, `walk`, `control_state`, `oxygen_feedback` and `write_network`
  on valid input must not change: full-size results of 2026-12-14 were computed with them.
- No git commands that change the tree. No em dash anywhere; use "-". Few functions, typed docstrings.
- Keep the test file fast (it runs in about 50 s now; stay under 2 minutes). Report: which mutant each new test
  kills (run the reviewer's `mutate.py` or your own check), what you left and why, test counts, files changed.
