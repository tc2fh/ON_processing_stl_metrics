# Brief: fix round for the end boundary tool (2026-12-13)

Read first: `docs/agent_briefs/COMMON.md` (binding) and your first brief `docs/agent_briefs/end_boundaries_writer.md`.
The lead's end-to-end run on the real network and an independent reviewer went through `scripts/set_end_boundaries.py`
and `tests/test_set_end_boundaries.py`. One critical bug, one rule change, and the points below. Fix all of them; where
you disagree, say why in your report instead of silently skipping.

Your scratch folder: `C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\end_boundaries_writer\`.
The reviewer's probes are in `...\scratchpad\end_boundaries_reviewer\` (read only): `probe1.py` (random cases against
a dense solver), `probe2.py`, `probe5.py` (root find), `probe6.py` (written files), `mutate.py` (the mutants).

## Critical

1. About line 223: the inlet leaf is mapped twice (`select` returns an input index, then `nodes[leaf]` is applied
   again). Any removed node with a lower index than an inlet leaf moves that inlet.
   - On the real folder with the owner's labels: `error: boundary node 4370 is connected to more than one segment`.
   - Silent on real data: inlets at leaves 4370 and 1579, one closed row at leaf 3473: finishes, reports "inlet node
     4370, distance 0.0", but the inlet sits on another node; inflow 6,027 instead of 305,671 nl/min.
   - Of 400 random forests against a dense solver only 32 agree.
   All 25 tests pass with and without the fix, because in the fixture the removed nodes lie above the inlet. After the
   fix add a test of the kind that would have caught it: random forests (random node names and order, several inlets,
   closed ends anywhere) against an independent dense solve written in the test file, checking which nodes are inlets,
   `c`, pressures and flows. Keep it to a few dozen small cases so the file stays fast.

## Rule change (lead's decision, the owner is told)

2. End diameter: the median of the diameters of the LAST THREE segments of the terminal branch, counted from the leaf
   (all of them if the branch has fewer). Not the whole branch. Reason: vessels narrow towards their ends (real leaf
   1652: 52, 108, 164, 212, 266, 295, 332 ... um from the end; whole branch 304, last three 108), and the resistance
   stands for what hangs on the end. It holds for inlets too (dark blue inlet: 344 instead of 437 um). Update the
   module docstring and the tests.

## Medium

3. A tree whose ends are all inlets is accepted (inflow 0, `qtol` 0.0, netflow then does not converge). Refuse it: every
   tree needs at least one open outlet.
4. The root find. With a tiny target the bracket loop never returns (real tree at 1e-13 cm/s), and for small targets
   `c` is wrong without an error (target 1e-12 of the limit: `c` 9 percent off), because the inflow is computed from
   `p_inlet - p_neighbour`, which cancels. Solve for the pressure DROP below the inlet pressure instead of the
   pressure, so that the inflow is a sum of positive terms; bound the bracket search and raise a ValueError naming
   target and limit when no root is found. When the self-check fails near the limit the message must say so.
5. Tree numbers disagree inside one output folder: `end_boundaries.csv` and `.json` count trees by first inlet row,
   `tree.nodes.csv` by first node. Use the `tree_id` of `tree.nodes.csv` everywhere a tree number is written; the
   order of the json's tree list may stay, each entry then carries its tree id.
6. The self-check does not run on what is written: the file format keeps 6 decimals of a flow. Round the boundary
   flows to what the file will hold BEFORE the self-check, so that the checked network is the written one, and say in
   the docstring that the exact conductances and pressures are in `end_boundaries.csv`.
7. `end_boundaries.csv` writes floats with 6 decimals: a conductance of 0.05 keeps five digits and a small one reads
   0.000000. Write conductances, pressures, flows and diameters with full precision (the shortest text that reads
   back as the same float); coordinates may stay as they are.
8. Read and check every input file before anything is written (a missing `ContourParams.dat` now leaves a half
   written folder and a traceback).

## Low

9. Docstring: the report keys are `target_inflow_nl_min` and `limit_inflow_nl_min`. Every command line option needs a
   help text. The nested functions (`select`, `solve`, `inflow`) need docstrings with typed arguments and outputs
   like every other function (owner's rule), or become module functions if that reads better.
10. `tree.swc` keeps the stale header line "inlet points ..." of the builder. Replace it by the inlets of this run
    (positions of the inlet nodes) so the file does not name inlets that no longer exist.
11. Say in the docstring: a tie between two leaves equally near a point takes the lower node index; a node that
    becomes a leaf through the removal cannot be closed in the same run.

## Tests that cannot fail

24 of 39 mutants survive. Add or sharpen tests so that each of these is caught, and say in your report which test
catches which: mean instead of median; the cap taken from all trees' inlets or from the tree's first inlet; the target
area from the last inlet; trees in index order; boundary rows reordered; self-check tolerance 0.5 mmHg; first segment
velocity; negative inlet flow in the csv; closed row diameter 0; tree.swc rooted at the last inlet; tree.swc radii of
the wrong nodes; closed rows numbered by the new index; snap distance halved; distance written as 0; closed notes
dropped; a non-empty output folder accepted; ContourParams.dat not copied; `maxl`; the tree.swc header dropped; the
velocity in the json; an empty inlet pressure.

## Rules

- Touch only `scripts/set_end_boundaries.py` and `tests/test_set_end_boundaries.py`.
- Never touch `scripts/skeletonize_stl_metrics.py` or the owner's untracked files (`scripts/decimate_stl.py`,
  `export_largest_components_html.py`, `export_top_trees_by_nodes.py`, `preview_component_skeletons.py`,
  `process_stl.py`, `visualize_top_bodies_skeleton_hover.py`, `visualize_tree_node_overlays.py`,
  `mesh_skeletonization_pyvista_clean.py`).
- Lint only the two files, by name. `OMP_NUM_THREADS=2`; run only your own test file; keep it under a minute.
- The data folders are read only. For a trial on the real network write to your scratch folder only, with the
  owner's labels file `Harvard_Manual_Optic_decimated_1mfaces/two_bodies_end_labels.csv` (read only) on
  `Harvard_Manual_Optic_decimated_1mfaces/netflow_two_bodies_radii2`, and report: `c`, both inflows, both inlet end
  diameters, the range of outlet pressures, and the three outlets with the largest flow.
- No commit. Never the em dash character.

## Report

Your final message, SENT TO ME AS A MESSAGE: per point what you changed, which test catches which mutant, test count
and run time, the numbers of the trial, what you could not do. Under 500 words (two messages if needed).
