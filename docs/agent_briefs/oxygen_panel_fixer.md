# Brief: fix round for the viewer's Oxygen panel (writer)

Read `COMMON.md` in this folder first, then `oxygen_reviewer.md` (what the panel is and how it was attacked). An
adversarial reviewer will check your result. Do not spawn sub-agents. Usage is limited: be economical and keep the
code recoverable at every step.

Files: `scripts/oxygen_napari.py` (`OxygenPanel`), `scripts/solver_worker.py`, `scripts/viewer_common.py`
(`SolverRun`, `tube_mesh`), `scripts/ims_napari.py` (`view_box`), `scripts/view_netflow_napari.py`,
`tests/test_oxygen_napari.py`, `tests/test_view_netflow_napari.py`. The reviewer's repro scripts are in scratchpad
`review_oxygen2\` (`exp2.py`, `exp4b.py`, `exp6.py`, `exp6b.py`, `exp7.py`, `exp8.py`, `exp9.py`, `exp9b.py`).
Reproduce each finding first (hidden viewers only, never a visible window), fix it, add a regression test that fails
without the fix.

## First: adapt to the changed `greens` API
The `greens` package was reworked: `OxygenResult` has a new `errors` list, `warnings` holds only real warnings (one
message per entry), and `greens.simulate()` now RAISES RuntimeError (with the log attached) when upstream prints a
"*** Error" line. Read `greens_py/src/greens/{__init__.py,simulate.py}` and make the worker, the panel summary and
tooltip, and the tests correct for that. Run the whole suite first to see what broke.

## Findings to fix (from the adversarial review, parts 1 and 2)
H1. Deleting any oxygen layer breaks the panel for good: `oxygen_napari.py` (about lines 336-337) removes every layer
    in `self.layers` without checking it is still in the viewer; the next run raises `ValueError: ... is not in list`
    in the timer slot (traceback dialog), the summary stays at "Running... 0 s" and every later run fails.
H2. Inlet PO2 0 (allowed by the spin box) crashes `show_result` after the old layers were removed:
    `contrast_limits=(0, inlet)` gives "Sequence (0.0, 0.0) must be monotonically increasing"; the panel is left
    half-updated. General weakness behind H1 and H2: an exception anywhere in `show_result` leaves the panel
    half-updated. Make result display atomic (build everything, then swap; on any failure keep the previous state
    and show a one-line error), and decide and document the valid inlet range.
H3 (medium). A re-run moves the z slice and therefore the next box when the box sticks out of the z range of all
    other layers and that range is thin (synthetic network; not seen on the real tree): removing layers makes napari
    re-clamp `dims.point`. The NetFlow panel avoids this by replacing layer data in place; do the same or restore
    the point.
M1. The summary lies about staleness after a cancel or failed run: a result shown as "OUTDATED", then Run + Cancel,
    shows "Cancelled" plus the result text without OUTDATED; a result, Run + Cancel, then a NetFlow re-run is never
    marked OUTDATED; after a failed re-run the old layers stay visible with no description, and a later NetFlow
    re-run marks nothing. The staleness of the SHOWN layers must always be stated.
M2. Non-converged result, then Run + Cancel: the "NOT CONVERGED" text loses its bold orange style (`end_run` clears
    the style sheet).
M3. Nothing on the canvas or in the layer names marks a non-converged result, and negative PO2 (seen: minimum
    -121 mmHg, 410 of 440 shown cells negative) is drawn in the color of 0. A screenshot or a hidden dock shows a
    valid-looking field. Mark non-converged results on the layers themselves (for example in the layer names and the
    canvas colorbar label) and make negative values visibly distinct or masked, with the summary saying how many.
M4. A hard-killed viewer leaves the solver running: `viewer_common.py` relies on `destroyed` and `atexit`. Tie the
    child's lifetime to the viewer process so it dies with it (on Windows a job object with kill-on-close, or a
    parent-watchdog in the worker; pick the simplest robust one and test it by killing a viewer process).
M5. Temp folders are not deleted after a cancel during the solve (the dying child still holds `stderr.txt` when
    `rmtree(ignore_errors=True)` runs), contrary to the `SolverRun` docstring and a test that only checks a tiny job.
    Also each killed solve leaves the `%TEMP%\greens_*` work folder of `greens.simulate`. Clean up reliably (wait for
    the process to be gone, retry briefly, remove the solver's own work folder by giving it a known location).
M6. `MAX_POINTS` does not bound the solve time as its comment claims: the whole real tree at 300 um spacing
    (423,864 grid points) was accepted and took 230 s on the GPU, not converged; cost follows the vessel points of the
    cut. Estimate cost from both tissue points and vessel points of the cut (measure a few cases on the GPU, state the
    numbers in the comment), show the estimate before running, and refuse or warn truthfully.
L1. Cancel blocks the GUI 205 to 326 ms (taskkill) and showing a 421,875 point result blocks 1.34 s (1.05 s in
    `show_result`): reduce where simple (for example kill without waiting on the GUI thread), otherwise document.
L2. With many solver warnings the tooltip carries every line, some several hundred characters long: cap it sensibly
    and say how many were omitted.
N1. NetFlow panel text (`view_netflow_napari.py` about line 341) says "2 / 2 segments flowing" for a network with no
    pressure difference, while the oxygen step correctly reports no flowing segment: make the NetFlow summary count
    segments that actually carry flow.

## Also check, since the first review was cut off before finishing
Mutation strength of `tests/test_oxygen_napari.py` (would it catch a transposed axis, a wrong lumen mask, a stale
result, an orphan process?), duplicated logic between the two panels, and the project rules in COMMON.md.

## Finish
Whole suite green (`uv run --no-sync --group viewer pytest -q -p no:cacheprovider`), `uvx ruff check` clean on files
you touched, then report in parts: per finding the reproduction before and after, what you changed, what you could
not fix and why.

## Second fix round, note added 2026-11-17 10:05 (read this first)
The first fix round addressed H1 to H3, M1 to M6, L1, L2, N1 and a re-review confirmed those fixes by experiment
(including cancel during GPU solves, the hard-kill test and 40 run cycles without a handle leak). The re-review (cut
off before its third part; its scripts are in scratchpad `review_oxygen3\`: `exp_a.py`, `exp_c.py`, `exp_e.py`,
`exp_f.py`, `mutate.py`) found the following in the NEW code. Fix these now:
R1 (medium) `show_result` is not atomic after the insertion step: `scripts/oxygen_napari.py` about lines 449-456
   (remove old, rename, selection) run outside the inner rollback. If the 2nd `LayerList.remove` raises, or any other
   listener on `viewer.layers.events.removed` raises (`exp_a.py` B3/B4), the viewer keeps duplicate layers named with
   "[1]" that later runs never remove, `panel.layers` holds the old ones, and the summary describes the OLD result
   while the new field is on screen. Make the whole swap safe (the panel's own bookkeeping must end consistent with
   what is in the viewer whatever raises), and test failures injected at every step, not only the insert.
R2 (medium, lead's decision) Replace the hard 120 s refusal by a visible warning that still lets the user run. The
   estimate is neither a true worst case nor tight: cpu, two-vessel network, box 200 x 150 x 200 um at 8 um,
   consumption 0.5: estimate 70 s, real 178 s (`TISSUE_FRACTION = 0.45` in solver_worker.py about line 36, real
   fraction 0.72); gpu real tree: estimates 168, 206, 207, 183 s against real 36, 31, 75, 84 s; converging runs are
   10 to 40 times faster than the estimate (gpu 1500 um at 20 um, consumption 0.000125: estimate 93 s, real 3.9 s);
   the whole tree is refused on the gpu at every spacing. Cancel is proven to work at any moment, so: show the figure
   as a rough upper estimate with honest wording (say it can be several times lower when the solve converges), never
   refuse on time alone, keep refusing only what cannot run (memory, vessel point limits of the solver), and remove
   the duplicate refusal in the worker. Improve the model where cheap (use the real tissue fraction of the cut in the
   worker's message).
R3 (low) A failing spawn raises out of the Run slot (traceback dialog), leaves an empty `oxygen_*` folder never queued
   for deletion (viewer_common.py about lines 253-272); in `spawn` (about lines 140-153) the job handle leaks if
   SetInformationJobObject fails and the killed suspended process is not waited for.
R4 (low) If `pickle.load` of the result file raises, `stop()` is never reached and the 100 ms timer raises forever
   (viewer_common.py about lines 286-299).
R5 (low) With only the box layer or only the vessel layer left after the user deleted the others, the summary still
   gives the tissue statistics (refresh uses any()).
R6 (low) Two consecutive runs of the same view on the real tree solved slightly different boxes (90,877 then 90,789
   tissue points): showing the first result changes the dims range and napari re-snaps the slice. Make the box
   reproducible for an unchanged view.
R7 (low) The red refusal text in the status line stays after the user corrected the cause, until the next Run;
   `atexit.register(self.release)` per `SolverRun` keeps every panel alive until interpreter exit; the `SolverRun`
   docstring says the GUI thread never blocks while a large result blocks it up to about 1 s (say what is true).
R8 (tests) Two planted bugs survived: new layers appended at the end instead of at the old layers' positions; the GUI
   estimate always computed for "gpu" whatever the device combo says. Add tests.
Also: the `greens` package is being reinstalled with fixes (latin-1 titles, friendlier type errors); rerun the suite
at the start and at the end.
