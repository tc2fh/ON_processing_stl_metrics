# Brief: Oxygen panel, third fix round (on-screen findings) and the owner's parameter set

Read `COMMON.md` in this folder first. You write code. Do not spawn sub-agents. Do not commit (the lead commits).
Touch only: `scripts/oxygen_napari.py`, `scripts/view_netflow_napari.py`, `scripts/solver_worker.py`,
a new `scripts/oxygen_defaults.py`, `greens_fft/whole_tree.py` (item 5 only, smallest possible change: two review
agents are reading `greens_fft/` and `oxygen_field/` right now), and the tests `tests/test_oxygen_napari.py`,
`tests/test_view_netflow_napari.py`. Do not reinstall packages.

Background: the lead ran the viewer on screen on the real tree (script and screenshots, read them first:
`<scratchpad root>\onscreen_oxygen.py`, folder `<scratchpad root>\onscreen_oxygen\`, especially
`04_converged_0.000125.png`, `06_owner_value_0.000375.png`, `05_3d_result.png`, and the `*_panel.png` grabs).

## Findings to fix
1. Clipped text. The region label (three wrapped lines) and the result summary (up to about nine wrapped lines) are
   cut off in the dock: the user cannot read the solve-time estimate or most of the summary. And when a result
   arrives the whole napari window grows taller by itself (829 to 914 px in the lead's run). Required: at any dock
   size every line can be read (scroll inside the Oxygen dock when it does not fit), and the window never changes
   size because of panel text. A vertical scroll area around the panel content (no frame, resizable widget, no
   horizontal scrolling) is the expected fix; check that word-wrapped labels get their full height-for-width.
2. Empty gap between the Run button and the summary when the note and status labels are empty: empty labels must take
   no space.
3. Two identical PO2 colorbars (tissue and vessel layers share their limits), next to the two flow viewer bars: four
   bars cover the top of a narrow canvas. Show one PO2 bar (labelled so that it clearly covers both layers), and keep
   the label list in the canvas corner consistent with the bars that are visible (read `label_colorbars` in
   `view_netflow_napari.py`). If the user gives the two layers different limits by hand, that is their business.
4. The corner label list is clipped on the left on a narrow canvas once " - NOT CONVERGED" is appended ("essel PO2
   [mmHg] - NOT CONVERGED"). The layer names keep their suffix (the layer list must show it), but the canvas label
   must fit: for example a short label plus one separate line "OXYGEN NOT CONVERGED". It must still be impossible to
   look at a non-converged map without seeing that it is not converged.
5. Owner decisions of 2026-11-17 (`docs/oxygen_modeling_notes.md`, second decisions table): one place for the
   project's oxygen parameters, a new module `scripts/oxygen_defaults.py` holding only constants (no functions):
   `NERVE_PARAMS` = `greens.SoluteParams` defaults with human hemoglobin `p50=26.7`, `fn=2.7`, tissue `diff=6e-10`,
   `tissparam=(3.75e-4, 10.5, 0.0)`; `INLET_PO2 = 75.0`; and the consumption range `(2.25e-4, 7.5e-4)`; each with a
   comment giving its meaning, unit and the decision it comes from (actual uptake 2.5e-4, range 1.5e-4 to 5e-4, times
   1.5 because the Michaelis constant stays 10.5 mmHg). Do NOT change the defaults of the `greens` package (they
   mirror upstream and the parity tests depend on them). The panel then uses these as its defaults: inlet 75,
   consumption 3.75e-4, and the solve must run with the human curve and the new diffusivity (today the panel builds
   its parameters from `greens.SoluteParams()` around line 353). The summary must say which hemoglobin curve and
   D*alpha were used, briefly. `greens_fft/whole_tree.py` takes its base parameters from `NERVE_PARAMS` and its inlet
   from `INLET_PO2` where it now uses package defaults and 80 (keep its FACTOR argument meaning "times the base
   maximum consumption").

## Verification you must do
- Hidden window only (`show=False`), on the real tree
  (`Harvard_Manual_Optic_decimated_1mfaces/netflow_largest_tree/`), at window sizes 1700 x 1000 (what `main()` sets)
  and 960 x 830: run a converged case (consumption 0.000125) and a non-converged one (0.00125); save
  `viewer.screenshot(canvas_only=False)` and `panel.grab()` images into your scratch folder, LOOK at them, and assert
  in code that no label is shorter than its `heightForWidth`, that the window size is unchanged by a result, and that
  the visible colorbars and corner labels correspond one to one.
- Tests for each fix that fail on the old code. Full files `tests/test_oxygen_napari.py` and
  `tests/test_view_netflow_napari.py` pass; `uvx ruff check` clean on touched files.

## Report
What you changed (file:line), evidence for each item with the full paths of your screenshots, test counts, anything
you could not fix or verify. The lead will then repeat the on-screen check.
