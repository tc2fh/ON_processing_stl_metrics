# Brief: fix round for the chosen-inlet builder change (2026-12-13)

Read first: `docs/agent_briefs/COMMON.md` (binding) and your first brief `docs/agent_briefs/two_body_writer.md`.
An independent reviewer went through your change to `scripts/swc_to_netflow.py`, `scripts/recompute_tree_radii.py`
and their tests. It found no defect in `swc_tree_to_network` itself (600 random forests equal to the old function
without inlet points; about 1700 random networks with inlet points equal to an independent per-tree reference). The
points below remain. Fix all of them; where you disagree, say why in your report instead of silently skipping.

Your scratch folder: `C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\two_body_writer\`.
The reviewer's probe scripts are in `...\scratchpad\two_body_reviewer\` (read only; `mutate.py` and `mutate.log` list
the surviving mutants).

## Defects

1. `scripts/recompute_tree_radii.py` (about line 813, check at 663): a kept tree with no measured inner node ends in
   an uncaught ValueError traceback AFTER the surface measurement, which takes 45 minutes on the real surface. Input:
   the test tree plus a two-node tree (500,500,500)-(540,500,500), inlet points (0,0,0) and (500,500,500). The guard
   at about line 811 counts over all trees together. Wanted: what can be known before the measurement is refused
   before it (a tree that has no node that can be measured at all), with a one-line error naming the tree; what can
   only be known after it ends in the same kind of one-line error, not a traceback.
2. `scripts/recompute_tree_radii.py` (about line 763): errors of the new arguments come as raw tracebacks (a point
   3 um from its leaf with `--snap-distance-um 1`). Wanted: the one-line error `swc_to_netflow.main` gives.
3. `scripts/recompute_tree_radii.py` (about line 1001, older than your change): a crash (zero-size max) after the
   folder is written when no outlet has a flow row: `--outlet-rule pressure` (also with one tree, default path), or a
   tree of two leaves. Fix it; the summary must be right for that case.
4. `scripts/swc_to_netflow.py` (about lines 482 to 487): with ONE inlet point the command line prints neither the
   point nor its distance to the leaf, so a point that snapped 64 um away onto another tree goes unseen. Print both
   whenever inlet points are given.
5. `scripts/swc_to_netflow.py` (about line 459): the tree.swc header writes the inlet points with `%g` (20180.25
   becomes 20180.2, 1234567 becomes 1.23457e+06). It is the only record of the points and recompute reads it back.
   Write them so that reading back gives the same floats.
6. Two kept trees with a node at the same position make recompute exit with "the rebuilt tree differs ... (a bug:
   please report)". Find out why the rebuild check fails there and either make the case work or refuse it with a
   message that says what is wrong.
7. Wording: "the largest tree has fewer than two nodes" is also raised with inlet points; the "no leaf" error is
   missing from the Raises section of `swc_tree_to_network`.

## Tests that cannot fail

14 of 22 mutants of `swc_to_netflow.py` and 3 of 9 of `recompute_tree_radii.py` survive both test files. Add tests
(or sharpen existing ones) so that each of these is caught, and say in your report which test catches which:

- per-tree report values of trees after the first (nodes, segments, leaves, outlets, inlet_diameter, inlet_point,
  inlet_point_distance) set to the totals or to the first tree's values;
- merged zero-length edges, radii raised to the minimum and the raw percentiles counting dropped trees;
- the tie rule (highest leaf instead of lowest); `gap >= snap` instead of `gap > snap`;
- the same-tree check made against the previous point only (points A, B, A must be refused);
- `--snap-distance-um` not passed on, in both scripts;
- recompute: the old values of the trees swapped in the summary (the fixture has equal old tips), and the new qtol
  taken from the first tree instead of the smallest (in the fixture the first is the smallest).

Use fixtures in which the trees differ (sizes, tip widths, inflows), so that mixing them up shows.

## Rules

- Touch only `scripts/swc_to_netflow.py`, `scripts/recompute_tree_radii.py`, `tests/test_swc_to_netflow.py` and
  `tests/test_recompute_tree_radii.py`. Do NOT touch `scripts/set_end_boundaries.py` or its test: another reviewer is
  reading them right now, and they import `read_swc` from `swc_to_netflow.py`, so keep that function's name and
  behaviour.
- Behaviour without inlet points stays exactly as it is.
- Never touch `scripts/skeletonize_stl_metrics.py` or the owner's untracked files (`scripts/decimate_stl.py`,
  `export_largest_components_html.py`, `export_top_trees_by_nodes.py`, `preview_component_skeletons.py`,
  `process_stl.py`, `visualize_top_bodies_skeleton_hover.py`, `visualize_tree_node_overlays.py`,
  `mesh_skeletonization_pyvista_clean.py`).
- Lint only the four files, by name: `uvx ruff check <files>` and `uvx ruff format <files>`. Never a directory.
- The data folders are read only. Do not run recompute on the real surface.
- `OMP_NUM_THREADS=2`; run only the two test files. No commit. Never the em dash character.

## Report

Your final message, SENT TO ME AS A MESSAGE: per point what you changed, which test catches which mutant, the test
counts and run times, what you could not do. Under 500 words.
