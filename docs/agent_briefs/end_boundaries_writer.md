# Brief: writer of the end boundary tool (2026-12-13)

Read first: `docs/agent_briefs/COMMON.md` (environment, code style and reporting; binding). Then
`docs/netflow_modeling_rules.md` (rules 5 to 11 are what this tool replaces for the full size run) and the three
scripts that make a tree folder today: `scripts/swc_to_netflow.py`, `scripts/recompute_tree_radii.py`,
`scripts/skeleton_to_csv.py`.

Your scratch folder: `C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\end_boundaries_writer\`.

## Why

The owner decided on 2026-12-13, for the network of two bodies
(`Harvard_Manual_Optic_decimated_1mfaces/netflow_two_bodies_radii2`, read only):

1. Skeleton ends that are not real vessel openings are removed. Example: at the cut face of the orange trunk the
   skeleton forks into two spurs; both are removed and the fork node becomes the inlet, with the trunk's width.
2. The boundary rule is no longer "a fixed flow at every end". Inlets are held at a pressure (62 mmHg). After every
   other open end sits a fixed resistance to the venous pressure (6 mmHg), with conductance
   `g = c * d_end^3` (nl/min/mmHg, d in um). The one constant `c` is set so that the inflow at the first inlet is the
   inlet velocity (3.4 cm/s) times the lumen area of that inlet's end diameter.
3. Which ends are openings is decided by people looking at pictures; the tool takes their labels from a file.

## What to build

One new script `scripts/set_end_boundaries.py` and one new test file `tests/test_set_end_boundaries.py`. It reads a
finished tree folder and writes a NEW folder; it never writes into the input folder (error if both are the same
folder).

Command line:

```
set_end_boundaries.py TREE --output-dir OUT --end-labels LABELS.csv
    [--inlet-pressure-mmhg 62] [--venous-pressure-mmhg 6]
    [--inlet-velocity-cm-s 3.4 | --end-constant C] [--snap-distance-um 50]
```

`LABELS.csv` has the header `x_um,y_um,z_um,label,note`. `label` is `inlet` or `closed`; `note` is free text (who
decided and why) and is copied to the report. Every leaf of the tree that no row selects is an open outlet.

Steps, in this order:

1. Read `Network.dat`, `RheolParams.dat` and `tree.swc` of TREE. The segment diameters of `Network.dat` are final and
   are never changed. Error if `phaseseparation` is on (the conductances then depend on the flows; not supported).
2. Closed ends. Each `closed` row selects the leaf of the INPUT tree nearest to its point (error beyond the snap
   distance, error if two rows select one leaf). The terminal branch of each selected leaf (the leaf up to, not
   including, the branch point at its other end) is found in the input tree for ALL selected leaves first, then all
   are removed together. (Removing them one after another would be wrong: after the first spur of a fork is gone the
   fork is an ordinary node and the second spur's branch would run on along the trunk.) Error if a closed leaf's
   branch ends in another leaf (the whole tree would go).
3. Inlets. Each `inlet` row selects the nearest leaf of the tree AFTER the removal (same snap rule, same errors). A
   tree may hold several inlets. Error if a tree of the folder holds no inlet. The first `inlet` row is the
   calibration inlet.
4. End diameter of every remaining leaf: the median of the `Network.dat` diameters of the segments of its terminal
   branch (in the tree after the removal). For the end conductance the diameter is capped at the largest inlet end
   diameter of its tree (Murray: no daughter is wider than its parent; rule 10 of the rules file).
5. Segment conductances: build the output network with provisional boundaries that netflow accepts, run
   `netflow.simulate(network, rheology, solver="direct")` once and take `.cond` (with phase separation off the
   conductances do not depend on the flows; say so in the docstring).
6. Solve the linear system yourself with scipy.sparse: at every node the sum over its segments of
   `cond * (p_node - p_neighbour)`, plus `g_end * (p_node - p_venous)` at an open outlet, is zero; inlets are held at
   the inlet pressure. With `--end-constant` use that `c`. Otherwise find `c` with a bracketed root find
   (`scipy.optimize.brentq` on log c) so that the calibration inlet's inflow equals velocity times
   `pi d_end^2 / 4` of that inlet. The inflow rises with `c` and cannot exceed the inflow with every outlet held at
   the venous pressure: if the target is above that limit, raise a ValueError that names both numbers.
7. Write OUT:
   - `Network.dat`: nodes and segments after the removal, named 1..N in the old order; segment node pairs and their
     order within a pair unchanged; boundary nodes tree by tree, a tree's inlets first, then its outlets in node
     order; inlets `bctyp 0` at the inlet pressure; outlets `bctyp 2` with the flow `-g_end * (p_end - p_venous)`
     (outflow negative, as today).
   - `RheolParams.dat`: as the input with `qtol` = 1e-6 of the smallest inlet inflow.
   - `ContourParams.dat`: copied.
   - `tree.swc`: ids = the new node names, each tree rooted at its first inlet (parent -1), the input's header lines
     kept, plus one line naming this script, the input folder and the labels file.
   - `tree.nodes.csv` and `tree.segments.csv`: made the way `scripts/skeleton_to_csv.py` makes them (call its
     function; do not copy its code).
   - `end_boundaries.csv`: one row per leaf of the INPUT tree, with the columns `node` (new name, empty when
     removed), `tree`, `x_um`, `y_um`, `z_um`, `kind` (`inlet`, `outlet`, `closed`), `end_diameter_um`,
     `capped_diameter_um`, `conductance_nl_min_mmhg`, `pressure_mmhg`, `flow_nl_min` (inflow positive), `note`.
     A node that becomes a leaf through the removal (the fork above) is a row too.
   - `end_boundaries.json`: the two pressures, the velocity, `c` and whether it was given or found, per tree the
     inflow of every inlet, the total outflow, the count of outlets and of capped outlets and the velocity in each
     inlet's first segment; the label rows with the node selected and its distance; the input folder.
8. Self-check before returning: run `netflow.simulate` on the network just written and compare every end pressure
   with the linear solve. Raise a RuntimeError naming the worst end if any differs by more than 1e-6 of the pressure
   difference between inlet and venous. (netflow removes dead ends by itself; after step 2 there must be none.)

Put the work in one function that takes arrays and returns arrays and a report (as `swc_tree_to_network` does), and a
`main` that reads and writes files. Few functions. Validate the inputs (pressures finite, inlet above venous, velocity
or constant positive and finite, snap distance positive, labels well formed, unknown label) with a ValueError that
says what was wrong.

## Tests

Small synthetic trees built in the test file; every test has a short docstring. At least:

- a Y-shaped tree checked against an independent dense solve written in the test (conductances from netflow's
  `.cond`), pressures and flows to 1e-9 relative;
- the calibration: the inflow equals velocity times area to 1e-9 relative; the same `c` given through
  `--end-constant` reproduces the same network;
- a lower inlet pressure with the same `c` gives proportionally lower flows (the system is linear in the pressure
  difference);
- both spurs of a fork closed: the fork becomes a leaf, an inlet row selects it, its end diameter is the trunk's;
  closing the two spurs in either row order gives the same output;
- two trees, several inlets in one tree, the cap;
- the written network solved by `netflow.simulate` gives back `flow = g * (p - p_venous)` at every outlet and the
  mass balance per tree;
- names 1..N after a removal; `tree.swc`, `tree.nodes.csv`, `tree.segments.csv` and `Network.dat` agree; the input
  folder is byte for byte unchanged;
- every error named above.

Keep the test file under about a minute of run time on two threads.

## Rules

- Create only the two files named above. Do NOT change `scripts/swc_to_netflow.py`,
  `scripts/recompute_tree_radii.py`, `scripts/skeleton_to_csv.py` or their tests: an independent reviewer is reading
  them right now. If you need a helper that lives in one of them, import it. If you believe one of them must change,
  say so in your report and do not do it.
- Never touch `scripts/skeletonize_stl_metrics.py` or the owner's untracked files (`scripts/decimate_stl.py`,
  `export_largest_components_html.py`, `export_top_trees_by_nodes.py`, `preview_component_skeletons.py`,
  `process_stl.py`, `visualize_top_bodies_skeleton_hover.py`, `visualize_tree_node_overlays.py`,
  `mesh_skeletonization_pyvista_clean.py`).
- Lint only your two files, by name: `uvx ruff check <file> <file>` and `uvx ruff format <file> <file>`. Never a
  directory.
- The existing data folders are read only. Do not run the tool on the real network into the repo; a trial run on the
  real folder may write to your scratch folder only (use the real inlet leaves, no closed ends, and report `c`, the
  inflows and the range of end pressures).
- Keep it light on this machine: `OMP_NUM_THREADS=2`, run only your own test file.
- No commit. Never the em dash character.

## Report

Your final message: what you built, the decisions you took where this brief was silent, the test count and run time,
the numbers of the trial run, what you could not do or verify. Under 500 words.
