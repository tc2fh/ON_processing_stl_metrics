# Brief: a command-line runner for the grid solver on the whole tree (used on the cluster and by the viewer)

Read `COMMON.md` first. You write code. Do not spawn sub-agents. Do not commit. Do NOT touch `oxygen_field/` (another
agent is rewriting `capillary.py` and part of `solver.py` right now; use only the public API: `oxygen_field.solve`,
`FieldResult`, `CapillaryParams`), nor `scripts/oxygen_napari.py` or `scripts/view_netflow_napari.py`. Do not use the
GPU for more than small checks (the other agent is running whole-tree jobs on it) and do not use the cluster (the lead
submits jobs). Files you own: `scripts/oxygen_whole_tree.py` (new), `tests/test_oxygen_whole_tree.py` (new),
`cluster/sync.sh` (add the files the runner needs), `docs/cluster.md` (one usage example).

## Purpose
One script that runs `oxygen_field.solve` on a NetFlow tree folder and saves everything a later comparison or the
napari viewer needs, so that no more ad hoc scripts are written (the last 25 um run used an untracked `tree3.py`).

## `python -m scripts.oxygen_whole_tree OUT.npz [options]`
- `--tree DIR` (folder with `Network.dat` and `RheolParams.dat`; default the repo's
  `Harvard_Manual_Optic_decimated_1mfaces/netflow_largest_tree`), `--spacing 50`, `--margin 100`,
  `--tissue-distance 150` (`none` for the whole box), `--device gpu|cpu`, `--float32` (multigrid dtype float32, as
  the earlier 25 um run: `multigrid={"dtype": np.float32}`), `--inlet-po2` (default `INLET_PO2`), `--m0`, `--km`
  (defaults from `NERVE_PARAMS`), `--capillary` (off by default; on = `CAPILLARY_PARAMS`), and `--perfusion`,
  `--length-density`, `--shape`, `--sizing` overriding single capillary parameters when `--capillary` is given.
- Saves `OUT.npz` (compressed; arrays of the `FieldResult` needed downstream: `po2` as float32, `lumen`, `tissue`,
  `territory` when present, origin, spacing, every piece, segment and tip array, and any further ndarray field the
  result has, so a field added later is saved without changing this script) and `OUT.json` next to it (every option
  and parameter used, converged, iterations, linear iterations, timings, GPU memory, uptake, capillary uptake,
  consumption, balance, inflow, outflow, venous outflow, extraction, warnings, and tissue statistics over the
  consuming cells: count, volume in mm3, mean, median, 5th percentile, fraction below 1 and below 10 mmHg; the same
  split into territory cells and band cells outside territories when capillaries are on). Units in the docstring.
- A function `load(path) -> dict` returning the arrays and the JSON summary, for the viewer and for comparisons.
- A second entry in the same file, `python -m scripts.oxygen_whole_tree --compare A.npz B.npz`: per-segment blood
  tension difference (flow-weighted mean absolute, worst, with segment diameter), totals side by side, and tissue
  statistics side by side; when the two grids have the same shape also the cell-by-cell difference on the common
  consuming cells; when B is exactly twice as fine as A (25 against 50 um, same box), compare A with the mean of
  the 8 fine cells of B per coarse cell (only coarse cells whose 8 children all consume). Prints a short text table
  and returns the numbers as a dict.
- As few functions as possible, all with typed docstrings.

## Tests (fast, CPU, a small synthetic network as in `tests/test_oxygen_field.py`)
Round trip save and load; JSON statistics equal a recomputation from the arrays; `--capillary` saves the tip arrays;
compare of a result with itself gives zeros; compare of 2h against h runs and reports the block means.

## Report
Short messages (under 400 words each) sent to the lead before you go idle: what you built, test results, the exact
command line for a 25 um whole-tree run with float32 and for the Km 1.6 sensitivity run (m0 2.5e-4, km 1.6), and
what the lead must sync. `uvx ruff check` clean.
