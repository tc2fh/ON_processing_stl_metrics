# Brief: adversarial review of the viewer's Oxygen panel

Read `COMMON.md` in this folder first. Find real defects; do not approve by default. Report only: do not edit
repository files, do not reinstall packages. A previous reviewer was interrupted; its scratch work may be in
scratchpad `review_oxygen\` (reuse scripts if useful, trust nothing).

## Target
`scripts/oxygen_napari.py` (`OxygenPanel`), `scripts/solver_worker.py` (serves "netflow" and "oxygen" jobs),
`scripts/viewer_common.py` (`tube_mesh`, `SolverRun` shared subprocess logic), `scripts/ims_napari.py` (`view_box`),
`scripts/view_netflow_napari.py` (NetFlowPanel uses `SolverRun`, `changed` signal, colorbar labels follow layers),
`tests/test_oxygen_napari.py`, `tests/test_view_netflow_napari.py`. Most files are untracked: read them whole.

## What it should do
An "Oxygen" dock panel in the napari viewer. The box is the 2D field of view by a z thickness equal to its larger
side; `scripts/netflow_to_greens.py::cut_box` cuts the solved flow network (keeps connecting vessels outside the box);
`greens.simulate` (package in `greens_py/`, CPU or GPU) runs in a child process; results appear as layers
"tissue PO2 [mmHg]" (3D Image, NaN outside the tissue domain and inside vessel lumens), "vessel PO2 [mmHg]" (tubes)
and "oxygen box" (outline), plus a summary text that must flag non-converged runs prominently. Networks are x, y, z in
um; the viewer is z, y, x in um.
Known on the real data (`Harvard_Manual_Optic_decimated_1mfaces/netflow_largest_tree/{Network.dat,RheolParams.dat}`,
solver "direct"): a 1500 um box at 50 um spacing centered on a thick vessel does not converge at consumption 0.00125
and converges at 0.000125 (mean tissue PO2 40.6 mmHg, 353 of 5771 tissue points inside lumens, every value above the
inlet 80 mmHg is inside a lumen). Scripts: scratchpad `o2_diag.py`, `o2_inside.py`.
Another agent is modifying `greens_py/` and will reinstall it once; failures in `tests/test_greens.py` belong to that
work: verify that attribution, otherwise ignore greens internals.

## Attack by experiment (hidden viewer, real tree and synthetic networks)
1. Registration: tissue volume placement (axis order, cell centers, scale = box/grid, translate). Use an asymmetric
   box and network so a transposed or mirrored axis is caught; compare layer world coordinates with `OxygenResult`
   coordinates (`axt/ayt/azt`, `tisspoints`) and the cut network shifted back by the box corner.
2. Lumen mask recomputed independently (distance to every segment axis vs radius, including clipped and outside
   vessels); statistics exclude masked and out-of-domain points; tubes: diameters, positions, interpolation,
   mapping of `mainseg`/`ax`/`pv`.
3. Process handling (`SolverRun`): GUI thread never blocks (measure run() return time and event loop latency);
   cancel during cut, solve and GPU init leaves no child process (check
   `nvidia-smi --query-compute-apps=pid,used_memory --format=csv`) and no temp folder; closing the viewer during a
   run; worker crash or kill becomes a one-line error; stale result files cannot be picked up by a newer run; NetFlow
   Run during an oxygen run and the "OUTDATED" logic; oxygen Run disabled during a NetFlow run; rapid double clicks;
   NetFlow result failing or with zero flowing segments.
4. UI truthfulness: summary numbers recomputed independently; non-converged runs cannot look valid; negative PO2;
   contrast limits; colorbar and canvas labels after re-runs, user layer deletion and visibility toggles; selection
   preserved; stale layers after a failed re-run; texts and units; no traceback dialogs; widget limits enforced before
   the child starts (spacing 1 um on a big box, consumption 0, inlet 0); 3D mode refusal; no-GPU build (monkeypatch
   `greens.has_gpu`).
5. Rendering: NaN voxels invisible in 2D and 3D (read back rendered pixels offscreen); `projection_mode="none"`;
   hover status; nothing calls napari `Surface.get_value` or `napari.utils.geometry` (they crash with napari's status
   thread).
6. Regressions in the refactored NetFlow panel and imaging ROI; run the whole suite and explain every failure.
7. Tests: would they catch a transposed axis, a wrong mask, a stale result, an orphan process? Mutations on a copy.
8. Project rules (see COMMON.md), duplicated logic between the two panels, accurate comments.

## Report (in parts if long)
Findings ranked by severity, each with a minimal reproduction and file/line; what you verified as correct with the
evidence; what you could not verify.

## Note added 2026-11-17 07:00: this is now a RE-REVIEW after a fix round
A first review found the defects listed in `docs/agent_briefs/oxygen_panel_fixer.md` (H1 to H3, M1 to M6, L1, L2, N1);
a writer then reported all of them fixed (whole suite 593 passed, 6 skipped). Verify each fix by your own experiment
(the first reviewer's scripts are in scratchpad `review_oxygen2\`, the fixer's in `panel_fixer\`: `repro.py`,
`mutate.py`), then attack the NEW code, which nobody has reviewed:
- Two labels now: `status` (what the last Run did) and `summary` (describes the layers SHOWN, bold orange if not
  converged, OUTDATED line computed live). Find any sequence of run, cancel, failure, NetFlow re-run, layer deletion,
  re-run with other parameters where the summary or the layer names misdescribe what is on screen.
- `show_result` is claimed atomic: new layers built unattached, inserted at the old positions, then old removed; any
  exception rolls back. Inject failures at every step.
- Non-converged results: layer names and colorbar labels end in " - NOT CONVERGED"; negative PO2 is masked (NaN) and
  counted in the statistics. Check the statistics, the wording and that a converged re-run removes the marking.
- `viewer_common.spawn`: child created suspended, put in a Windows job object with kill-on-close, resumed;
  `TerminateJobObject` on cancel. Check handle leaks over many runs, behavior if job creation fails, nested job
  objects (the test runner or an IDE may already hold the process in a job), that the viewer's own process is never
  in the job, and the hard-kill test. Cancel during GPU init and GPU solve was NOT exercised by the fixer: do it and
  check `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` before and after.
- Temp folders: child gets TEMP and TMP inside the run folder; deletion retried by a QTimer and at exit. Check after
  cancels at many moments, viewer close during a run, and many runs in a row.
- `solver_worker.estimate_seconds` replaces the grid-point cap: a fitted cost model with a 120 s limit, checked in the
  GUI (approximate vessel count) and again in the worker after the cut (exact). Test it against real solves on the
  real tree on GPU and CPU: how wrong can it be in both directions, can a run still take many minutes, does it refuse
  boxes that would be fast, is the message truthful?
- Inlet range now 1 to 760 mmHg; tooltip capped at 10 warnings of 160 characters; NetFlow summary counts segments
  that carry flow.
- The `greens` package now raises RuntimeError when the upstream solver prints an error; the worker turns it into a
  one-line message plus a tooltip with the log tail. Known open defect in `greens` (do not re-report, but check the
  panel's behavior): a network title with a non-ASCII latin-1 character makes the solve fail after the computation.
Do not spawn sub-agents. Usage is limited: prioritize by risk.
