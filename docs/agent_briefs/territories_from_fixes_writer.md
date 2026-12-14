# Brief: fixes to `--territories-from` after the adversarial review (2026-12-14)

You wrote the fixed-territories change (`oxygen_field/capillary.py`, `oxygen_field/solver.py`,
`scripts/oxygen_whole_tree.py`, spec `docs/capillary_territories_spec.md`). The reviewer found no critical defect and
confirmed physics, conservation and the unchanged default path. Fix the findings below. The reviewer's scripts are in
`C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\territories_from_reviewer\` (e1 to e8); use them as
reproductions, and turn each fix into a test that fails before and passes after.

## Major

1. Chained reference. A run made with `--territories-from` must not serve as a reference: once a tip closed, its idle
   cells are not in the stored territories, and a third run built from it silently loses them (reviewer: consumption
   -21%, no warning). Refuse a reference whose JSON has `territories_from` set, with the one-line error, naming the
   original reference to use instead.
2. Territory statistic. With a reference, `tissue.territory` in the JSON is taken over the run's own territory cells,
   so cells of closed tips and dropped cells leave the statistic (reviewer: reported 18.22 against 17.91 in the
   control while the control's cells had fallen to 15.97). With a reference, take the statistic over the reference's
   territory cells that are tissue in this run, and state in the JSON how many cells that is and how many of the
   reference's cells are not counted (lumen or blocked now).
3. Tip matching. Tips are matched by node index only. Store the tip positions in the saved run and, when given a
   reference that has them, compare them with the run's tip positions (tolerance: a fraction of the grid spacing);
   mismatch is the one-line error. A reference without stored positions (the existing runs) is accepted with a
   warning that the node order could not be checked.
4. Ignored options. `--perfusion`, `--sizing`, `--length-density` and `--shape` have no effect with
   `--territories-from`, yet the JSON records them as if used. Giving any of them together with `--territories-from`
   is an error; the JSON records the reference's capillary parameters and shape. Change the test that currently
   cements the silent ignoring.

## Minor (do all that are small; say which you left)

5. A reference tip that is an inlet in this run is reported as "carry no blood": report it as what it is.
6. Spec says the recomputed conductance is identical; it is equal to 1 ulp. Correct the spec.
7. Reference JSON without `capillary_params`, or with an unknown key: one-line error, not a traceback.
8. OUT equal to the reference file: refuse.
9. `--spacing` different from the reference: fail before the flow solve and the coupling setup.
10. `load_reference` reads every array of the file and the whole file again for the SHA: read only the arrays it
    needs. Say what the memory need of `given_territories` is for the 25 um run (102 M pairs) and reduce it if that
    is simple.
11. `Territories.wanted` equals `held` with given territories, so the clipped warning cannot fire: make that explicit
    or remove the dead path. `solve()` must refuse a reference built from a "balls" result, as the runner does.
12. Three lines over 120 characters: `capillary.py:329`, `oxygen_whole_tree.py:296`, `test_oxygen_capillary.py:805`.

## Tests the reviewer's mutants showed missing

- a case where the run's tip order differs from the reference's AND conductance and volume are checked by value;
- the recompute for old reference files with a non-default density, other m0 / km and a non-default diffusion, and
  with an empty tip;
- the reference's box taken when `--box-like` is absent, on a tree whose default box differs from the reference's.

## Rules

- Python only through `uv run --no-sync --group viewer python ...` / `... pytest -q -p no:cacheprovider ...` from the
  repo root `D:\LivingEye\processing_stl\ON_processing_stl_metrics`, with `OMP_NUM_THREADS=2`. Never `uv sync`.
- Lint only the files you created or changed: `uvx ruff check <files>` and `uvx ruff format <files>`.
- Never touch `scripts/skeletonize_stl_metrics.py` or the owner's untracked files (`scripts/decimate_stl.py`,
  `export_largest_components_html.py`, `export_top_trees_by_nodes.py`, `preview_component_skeletons.py`,
  `process_stl.py`, `visualize_top_bodies_skeleton_hover.py`, `visualize_tree_node_overlays.py`,
  `mesh_skeletonization_pyvista_clean.py`). Do not touch `flow_regulation/`, `scripts/regulated_oxygen.py`,
  `scripts/oxygen_compare.py`, `scripts/oxygen_reduce.py` or their tests (other people work there).
- No git commands that change the tree (no commit, no stash, no checkout). No em dash anywhere; use "-".
- Few functions, docstrings with typed arguments, as in the files you extend.
- The default path (no `--territories-from`) must stay bit-identical; the saved runs of 2026-12-13 and 2026-12-14
  (reference `tb50.npz`, no stored tip positions) must stay usable as references.
- Run the three test files you touched plus `tests/test_oxygen_regions.py`, `tests/test_oxygen_compare.py` and
  `tests/test_oxygen_reduce.py` before you report. Report: what changed per finding, what you left and why, test
  counts, files changed.
