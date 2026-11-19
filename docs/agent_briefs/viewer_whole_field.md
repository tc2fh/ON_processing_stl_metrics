# Brief: whole-field oxygen results in the napari viewer

Read `COMMON.md` first, then `scripts/oxygen_napari.py`, `scripts/view_netflow_napari.py`, `scripts/viewer_common.py`,
`scripts/solver_worker.py` and `scripts/oxygen_whole_tree.py` completely, and the tests of the viewer
(`tests/test_oxygen_napari.py` or whatever covers the panel: find them). You write code. Do not spawn sub-agents. Do
not commit. Touch only `scripts/oxygen_napari.py`, `scripts/view_netflow_napari.py` (only if the dock setup must
change), `scripts/solver_worker.py` (only if you reuse it), and the viewer tests. Do NOT touch `oxygen_field/` or
`scripts/oxygen_whole_tree.py` (if you need something from the runner that it lacks, report it; do not work around
it). napari only with `show=False`; never open a visible window (the lead does the on-screen check). GPU: short
whole-tree runs at 50 um are allowed (about 50 s, 5 GB), one at a time.

## Why
The Oxygen panel today runs the Green's function solver in a box around the view. With the owner's parameters that
solve does not converge in a 1.5 mm box. The working solver is now the grid solver `oxygen_field` on the whole tree,
with lumped capillary territories; its results exist only as tables. The owner wants to look at them.

## What to build (in the existing Oxygen panel, as a second group below the box solve; keep the box solve as it is)
1. "Whole tree" group: spacing (default 50 um), band distance (default 150 um), a "Capillaries" checkbox (default
   on) and a "Run whole tree" button. The run must not block the GUI and must be cancellable: start
   `python -m scripts.oxygen_whole_tree OUT.npz ...` as a subprocess with the same interpreter and environment
   (follow how the panel already runs the box solve; reuse that mechanism instead of adding a second one where
   possible), output into a `whole_tree_results` folder next to the tree's `Network.dat`, file name from the options
   (so a repeated run with the same options is found and offered instead of recomputed: state how). Show progress
   honestly (running, elapsed seconds; no fake percentage), and the runner's failure message or NOT CONVERGED.
2. "Load result..." button: opens any `OUT.npz` written by the runner (for example a 25 um result fetched from the
   cluster) with `scripts.oxygen_whole_tree.load`. Reject files of another tree with a clear message (compare
   segment count and diameters with the loaded network).
3. Layers from a result (all named with a common prefix, replaced when another result is shown):
   - tissue PO2 as an image volume: consuming cells only, everything else transparent (NaN), on the panel's ONE
     shared PO2 colorbar and limits (`PO2_BAR`, `share_colorbar`); correct origin, spacing and axis order (the
     result's arrays are x, y, z; check against the vessel layers with a test that a known cell lands on its world
     position);
   - the vessels colored by blood PO2 per segment on the same colorbar (reuse the way the box solve colors them);
   - territories as a labels layer (off by default);
   - capillary source per cell (off by default, own colorbar, diverging around zero since it can be negative);
   - tips as points colored by venous PO2 on the shared colorbar, size by tip flow (off by default); hovering or
     the layer's properties must show tip flow, entering and venous tension, uptake and territory volume.
   At 25 um the volume is 1027 x 426 x 328 float32 (0.57 GB): it must display without copying it several times;
   measure memory and say what happens at 25 um.
4. Summary under the buttons (the panel's existing word-wrapped text labels): converged or NOT CONVERGED (same flag
   mechanism as the box solve uses for the colorbar label), spacing, consuming volume, extraction, uptake by vessels
   and by capillaries, tissue mean, median, share below 10 mmHg for all tissue, territory cells and band cells
   outside territories, venous tension (5th percentile, median, 95th), and the solver's warnings. Plus one fixed
   line stating the model limit: "Territory values are fed by fresh tip blood in every cell: hypoxia inside a
   territory cannot appear in this model."
5. The panel must still fit: it is a scroll area in a tabbed dock; new widgets must not force a minimum width beyond
   the current one (measure the panel's minimum size hint before and after and report both).

## Tests (hidden window, fast; use a small synthetic tree and the runner on the CPU, or a saved small result)
Load shows the layers with the right names, shapes, world positions and colorbar sharing; reloading replaces them;
a non-converged result is flagged; a result of another tree is rejected; the summary numbers equal the JSON; the
run button starts and finishes a small run through the real subprocess path and can be cancelled; the panel's
minimum width is unchanged. Existing viewer tests still pass.

## Report
Short messages (under 400 words each) sent before you go idle: what you built per file, the mechanism for the
subprocess, measured memory and load time for the real 50 um result
(`<scratchpad root>\lead_runs\cap50b.npz` exists: use it read-only), test counts, what you could not check without a
visible window, and anything you had to decide. `uvx ruff check` clean; no line over 120; typed docstrings.
