# Brief: writer for flow networks of several bodies with chosen inlets (2026-12-13)

Read first: `docs/agent_briefs/COMMON.md` (environment, code style, reporting; binding), then
`docs/netflow_modeling_rules.md` (the rules the network builder implements), then the section "Decision taken on
2026-12-13 (project owner): which vessels and which inlets for the full size run" of `docs/oxygen_modeling_notes.md`.

Your scratch folder: `C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\two_body_writer\`.

## Background

`scripts/swc_to_netflow.py` turns the LARGEST tree of an SWC skeleton into a NetFlow network with ONE inlet, the leaf
with the largest x. `scripts/recompute_tree_radii.py` measures new radii on the vessel surface and rebuilds the
network through the same function. The project owner has now decided that the full size runs use the trees of two
bodies, each with its own inlet at the cut end of its wide trunk (the posterior ciliary arteries). The two trees are
not connected to each other.

## What you change

1. `scripts/swc_to_netflow.py`, function `swc_tree_to_network` and the command line: a new optional argument that
   gives one or more inlet points (x, y, z in um), command line `--inlet-xyz-um X Y Z`, repeatable.
   - Without it everything behaves exactly as today (largest tree, inlet at the leaf with the largest x). The existing
     tests must pass unchanged and the files written for the existing case must stay byte for byte the same.
   - With it: after the cleaning steps, each point selects the leaf nearest to it. The distance must be at most a
     snap distance (new argument, default 300 um; a clear error naming the point, the nearest leaf and the distance
     otherwise). The trees kept are exactly the trees that contain a selected leaf; every other tree is dropped. Two
     points that select leaves of the same tree are an error (one inlet per tree; say so in the message).
   - Every rule that today speaks of "the inlet" then holds per tree: the inflow of a tree is the inlet velocity
     times the tip area of its own inlet; its outlets are its own other leaves; the Murray shares are computed within
     the tree and capped at its own inlet tip diameter; its pressure reference is its own leaf with the smallest x
     (rule "murray"), so that every tree has exactly one pressure node; with rule "pressure" every outlet of every
     tree is held at the outlet pressure.
   - One network holds all kept trees (node and segment names keep running from 1). The report dict gains what a
     reader needs per tree (inlet node, coordinates, tip and segment diameter, inflow, reference node, counts); keep
     the existing keys meaningful for the single-tree case so that current callers and tests keep working, and state
     in the docstring what they mean when there are several trees.
   - `qtol` in RheolParams.dat is 1e-6 of the inflow today. With several inlets use the smallest inflow, and say so.
2. `scripts/recompute_tree_radii.py`: accept the same two arguments and pass them through, so that a tree folder
   built with chosen inlets is rebuilt with the same inlets. Everything it reports about "the inlet" must stay
   correct for several inlets. Its measuring code is not to be touched.
3. Every consumer that assumes one inlet or one tree. Search for it (`inlet`, `argmax`, `bctyp`, `bcnodname`,
   "largest tree") in `scripts/skeleton_to_csv.py`, `scripts/netflow_to_greens.py`, `scripts/oxygen_whole_tree.py`,
   `scripts/view_netflow_napari.py`, `scripts/oxygen_napari.py`, `scripts/solver_worker.py`,
   `greens_fft/whole_tree.py`, `oxygen_field/`. For each, either show (by reading and by a test) that it already
   handles two trees with two inlets, or make the smallest change that makes it do so. Do not restructure them.
4. Tests, in the existing test files of the touched scripts (`tests/test_swc_to_netflow.py`,
   `tests/test_recompute_tree_radii.py`, and the consumer's test file where you change a consumer):
   - a synthetic SWC with three trees, inlets chosen in two of them: the right trees are kept, each has one inflow
     node and one pressure node, the boundary flows of each tree sum to zero with the flow its reference outlet must
     carry, `netflow.simulate(..., solver="direct")` converges and conserves flow in each tree separately;
   - the errors (point too far from any leaf, two points in one tree, non-finite point);
   - the default path unchanged: a test that the network built without the new argument equals the one built before
     your change (compare against the current code path, for example the fields of the network of an existing
     fixture, not against numbers you typed in);
   - choosing as inlet point the leaf that the default rule picks, on a single-tree SWC, gives the same network as
     the default rule.

## Then build the real network and report numbers (do not judge them)

Inputs: raw skeleton `Harvard_Manual_Optic_decimated_1mfaces/Harvard_Manual_Optic_decimated_1mfaces.top3_bodies_skeleton_pruned3.swc`
(three trees; see how `Harvard_Manual_Optic_decimated_1mfaces/netflow_largest_tree` and `..._radii2` were made:
`radii_report.json` in the latter names its inputs and parameters; the full surface is
`Harvard_Manual_Optic_full_33mfaces/Harvard_Manual_Optic.stl`, 1.6 GB).

Inlet points (um): dark blue body, trunk end: `19200 4560 950`. Orange body, flat cut end of its trunk: near
`20180 7270 6690`. The second point is uncertain: two short leaves sit at that cut face (near x 20180, y 7270, z 6690
and near x 20060, y 7790, z 7260) and a thin side branch ends near x 19640, y 7610, z 8180; the raw radii there are
useless. Build with the first of them, and report the measured diameters of all three leaves and of the trunk segments
within 1 mm of the end, so the lead can decide.

Write NEW folders beside the old ones and never write into an existing folder:
`Harvard_Manual_Optic_decimated_1mfaces/netflow_two_bodies` (from `swc_to_netflow.py`, then `skeleton_to_csv.py` as
for the old tree) and `Harvard_Manual_Optic_decimated_1mfaces/netflow_two_bodies_radii2` (from
`recompute_tree_radii.py` with the same parameters as the old radii2 folder). The radius measurement on the full
surface may take long; run it in the background and say how long it took.

Report for the radii2 network, per tree: nodes, segments, leaves; inlet node, coordinates, tip diameter, inflow;
with the direct solver: converged or not, inlet pressure above the tree's reference outlet, lowest and highest nodal
pressure, the five outlets with the largest flow (node, coordinates, diameter, share), the pressure lost from the inlet
to each leaf (quartiles). And one check: the nodes of the dark blue tree in the new network against
`netflow_largest_tree_radii2` (same nodes, same segment diameters; only the boundary conditions differ). State any
difference.

## Rules specific to this brief

- The data folders `netflow_largest_tree*`, `nerve_regions_runs*` and every existing result are read only.
- Do not touch `scripts/skeletonize_stl_metrics.py`, the owner's untracked scripts (`scripts/decimate_stl.py`,
  `export_largest_components_html.py`, `export_top_trees_by_nodes.py`, `preview_component_skeletons.py`,
  `process_stl.py`, `visualize_top_bodies_skeleton_hover.py`, `visualize_tree_node_overlays.py`), `flow_regulation/`,
  `tests/test_flow_regulation.py` or anything under `docs/`. Another agent may be editing `flow_regulation/` at the
  same time; leave it alone.
- Lint and format only the files you changed (`uvx ruff check <files>`, `uvx ruff format <files>`); never a
  directory, never `--fix` on a file you did not change.
- No commit. No cluster. GPU tests are not needed for this work; run the test files of the scripts you touched and
  say which you ran. If a test you did not touch fails, report it and do not edit it.
- Few functions, each with a docstring stating purpose, typed arguments and outputs. No dead code, no speculative
  options. Never use the em dash character.

## Report

Your final message: what you changed (file, function), which consumers needed a change and which did not (with the
evidence), the test command and result, the numbers asked for above, and anything that surprised you. Be plain about
failures. Under 600 words; longer tables go to
`C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\two_body_writer\report.md`.
