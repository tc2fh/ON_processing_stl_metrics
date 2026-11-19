# Brief: whole-field results in the viewer, fix round after the adversarial review

Read `COMMON.md` again. Scope and rules as in `viewer_whole_field.md` (no commit, no visible window), plus
`scripts/viewer_common.py` for shared helpers. Reviewer evidence: `<scratchpad root>\viewer_reviewer\` (`probe.py`,
`probe_run.py`, `gpu_run.py`, `mem25.py`, `real_check.py`, `mutate.py`, `mutants.log`, logs). Reproduce each finding
before fixing it. Verdict of the review: the display is correct; the run and saved-result path has defects.

## Fix
H1. Cancel or closing the viewer while the runner writes destroys the saved result and the wreck is then offered
    (npz of 132 or 0 bytes with the old JSON; or new arrays with the old summary). The runner must write into the
    job's temporary folder; the panel moves both files into `whole_tree_results` only after success (JSON last, and
    a result counts as saved only if both exist, the npz opens and the JSON's options match, see M1). Test with a
    cancel during the write (make the write slow in the test) and with leftovers of every kind.
H2. The Device default must reflect what the GRID solver can use: offer "gpu" for the whole-tree run only if `cupy`
    imports and sees a device (check once, cheaply, without initialising a context in the GUI process if that can be
    avoided: say how); otherwise run on the CPU and say so in the note, with the measured CPU time for the real tree
    at 50 um (measure it once) instead of "about a minute on the GPU". Do not change `pyproject.toml` or the
    environment (the owner decides that separately).
M1. A saved result is reused only if the JSON's options, solute parameters and capillary parameters equal what the
    panel would run now (current `scripts/oxygen_defaults.py`, device excluded); otherwise the button says
    "Run whole tree" and the note says an older result with other parameters exists. The summary prints inlet PO2,
    maximum consumption, Michaelis constant and, with capillaries, perfusion, length density, shape and sizing.
M2. Other-tree check: also compare positions (`piece_position` against the loaded network's segments, tolerance a
    fraction of the spacing): a shifted copy of the tree must be refused.
M3. One PO2 bar, two scales (box solve inlet 100 next to a tree result at 75): all layers on the shared bar must have
    the same limits, or the bar must not be shared. Choose the simpler that is truthful; test it.
M4. A result with null numbers (diverged run) must be shown, with "n/a" in the summary and NOT CONVERGED; all tip
    flows zero and a capillary file without tip arrays give clear messages, not raw exceptions.
M5. The tree result must be marked OUTDATED exactly like the box result when the NetFlow panel reruns the flow with
    other settings, and the saved result must then not be offered as current; the note must state that the whole-tree
    run uses the folder's own `RheolParams.dat` and the default inlet PO2 and consumption of
    `scripts/oxygen_defaults.py`, not the fields of the box group.
M6. A non-converged saved result is offered with NOT CONVERGED in the note.
Memory: insert layers hidden where they are meant to be hidden (no needless slice of hidden volumes); convert the
    capillary source to float32 without holding float64 and float32 together longer than needed; empty a tree layer
    also when the user removed it by hand.
Low: readable error texts (no doubled backslashes, no program-name prefix); colorbar label
    "capillary source [cm3 O2/s per cell]"; source limits robust when the sample has no finite value; do not call
    `processEvents()` before loading in a way that lets the viewer close in between; tissue limits may stay 0 to
    inlet.
Rules: annotate `update_tree`; correct the `swap_layers` docstring and the module docstring's order; merge
    `tree_fail`/`show_tree_elapsed`/`end_tree_run` with their box twins where that makes less code; move the colorbar
    accessor to `viewer_common` and use it everywhere; no duplicated layer-name strings; typed Args/Returns in every
    helper and test of the new test file; wrap the older overlong lines 493, 533, 538 of `oxygen_napari.py`.

## Tests: kill the 18 surviving mutants of `mutants.log`
05 tissue mask dropped (the capillary fixture has no non-consuming non-lumen cell: use one that has); 33 source
times 2 and the tip uptake feature (`np.allclose` default atol hides values of 1e-13: use relative tolerances with
atol 0 everywhere small numbers are compared); 04b, 04c labels and source layers without scale or translate; 06a
entering tension feature; 27 tips colored by entering; 12 tip size from volume; 17b blood tension per piece in
reversed order; 07b, 07c, 07d summary keys (fixture with spread values); 30 limits from the default inlet (fixture
with another inlet); 08b, 08c freshness; 22, 22b, 22c run options (read the options back from the JSON of a real
run); 23 Recompute (click it); 24 tree accepted for any --params file. Add tests for H1, M1 to M6. Copy `mutate.py`
to your scratch folder, adapt and rerun it, and report the table.

## Report
Short messages (under 400 words each) sent before you go idle: per finding what changed and the test that covers it,
the mutant table, the CPU time measured for H2, test counts, anything you could not do.
