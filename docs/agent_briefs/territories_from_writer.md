# Brief: writer for fixed capillary territories in the oxygen runner (2026-12-14)

Read first:
1. `docs/agent_briefs/COMMON.md` (environment, code style, reporting; binding).
2. `docs/capillary_territories_spec.md`, section "Model" (what a territory is).
3. `docs/autoregulation_spec.md`, section 7.6 (why this is needed).
4. `oxygen_field/capillary.py` (`Territories`, `territories`, `exchange`), the place in `oxygen_field/solver.py`
   where `territories(...)` is called, `oxygen_field/advection.py` where it uses the territories, and
   `scripts/oxygen_whole_tree.py` (module docstring, `run`, `main`).

Your scratch folder: `C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\territories_from_writer\`.

Hard limits: lint only files you created or changed. Never touch `scripts/skeletonize_stl_metrics.py` or the owner's
untracked files (`scripts/decimate_stl.py`, `export_largest_components_html.py`, `export_top_trees_by_nodes.py`,
`preview_component_skeletons.py`, `process_stl.py`, `visualize_top_bodies_skeleton_hover.py`,
`visualize_tree_node_overlays.py`, `mesh_skeletonization_pyvista_clean.py`). Do not touch `flow_regulation/` or
`scripts/regulate_network.py` (another writer works there). Existing data folders and results are read only. Keep
local runs short and small (coarse grids, `OMP_NUM_THREADS=2`); if a test needs the GPU and `CUDA_PATH` is missing,
see COMMON.md.

## The problem

Territories are sized by the tip flow (V_i = Q_i / perfusion). Two runs of the same tree with different flows (another
inlet pressure, regulated diameters) therefore supply different tissue volumes at about the same PO2, and their
tensions cannot be compared. The comparison runs must all use the territories of one reference run (the control
state): the same cells per tip and the same exchange conductance per tip, with only the blood flow into each territory
(and its hematocrit and entering tension) being the run's own.

## What you build

1. A way to pass ready territories into `oxygen_field.solve` (for example an argument holding, per tip node, the cell
   set and the conductance G_i, or a `Territories` built from a reference; choose the smallest clean change). The tips
   are matched by node: the run's network has the same nodes and segments as the reference network, only diameters
   and flows differ. Rules:
   - A tip of the run that the reference does not have (or the reverse) is an error naming the nodes, unless its
     flow is zero in the run (a closed vessel: then its territory gets no capillary blood and still consumes; say so
     in a warning, as the advected solver already does for unfed cells).
   - Cells of the reference territories that are lumen in the run (a vessel that dilated) drop out of their
     territory; the weights of the remaining cells are renormalised and the conductance stays. Count them in a
     warning.
   - The grid (origin, shape, spacing) must equal the reference's, else ValueError.
   - Everything downstream (the per-cell blood balance, the advected capillary flow, `tissue`, the tip arrays of the
     result) must work unchanged with the given territories. `tip_volume`, `tip_cells` then describe the territories
     actually used; `tip_flow`, `tip_capillaries` the run's flow.
   - Building the territories is the slow part of the setup (7 minutes at 50 um, 2 hours at 25 um on the two-body
     network): with given territories that step must be skipped, not repeated.
2. `scripts/oxygen_whole_tree.py`: option `--territories-from REFERENCE.npz` (a saved run with `--capillary`; needs
   `--capillary`; takes the grid of the reference like `--box-like REFERENCE.npz`, which may be given too only if it
   names the same file or an equal grid). The reference run stores `territory` (index of the owning tip per cell,
   shape "grown" has no overlaps; refuse a reference made with shape "balls"), `tip_node`, `tip_volume`, `tip_cells`:
   check whether the conductance G_i can be recomputed exactly from what is stored (it is k_L rho_L V_i with the
   parameters in the reference's .json); if something needed is not stored, store it from now on AND fall back to
   recomputing it for the existing reference files, which cannot be rerun cheaply
   (`cluster_results/results/run1213tb/*.json` are local copies of their summaries; the .npz files are on the cluster
   only). The run's .json records the reference file and its SHA-256.
3. Tests in `tests/test_oxygen_capillary.py` and `tests/test_oxygen_whole_tree.py` (follow their style and speed):
   - A run that takes the territories of a reference run of the same network and flow reproduces the reference field
     (to solver tolerance), with the setup step skipped.
   - With all flows scaled by a factor: the territory cell sets and `tip_volume` equal the reference's, `tip_flow`
     scales, the oxygen balance closes (`mass_balance_error`), and the mean tissue tension in the territories moves
     in the expected direction; without the option the territory volume scales instead (the present behaviour stays
     the default and unchanged).
   - Lumen cells dropping out, the closed tip, the mismatching tips, the mismatching grid, the "balls" reference.
   - The advected variant with given territories on a small case.
4. Update the module docstrings and, in `docs/capillary_territories_spec.md`, add a short section "Territories from a
   reference run (2026-12-14)" stating the rule. Do not edit other docs.

## Report

What you changed (files, functions), test results (the capillary, advected and whole tree test files in full, and
that the other oxygen test files still pass), what is stored additionally in the .npz, whether old reference files
work, and anything in this brief that turned out wrong.
