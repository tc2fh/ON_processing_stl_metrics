# Brief: second-round points on `--territories-from` (writer)

The second adversarial review of the territories-from fixes found no critical and no major defect. It left the
points below. Do exactly these, nothing else.

## Rules

- Repo root: `D:\LivingEye\processing_stl\ON_processing_stl_metrics`. Python only as
  `OMP_NUM_THREADS=2 uv run --no-sync --group viewer python ...` or `... pytest -q -p no:cacheprovider ...` from the
  repo root. Never `uv sync`.
- Lint only the files you change: `uvx ruff check <files>` and `uvx ruff format --check <files>` (do not reformat
  whole files that were not formatted before; keep your own lines within the line length).
- Do not touch `scripts/skeletonize_stl_metrics.py` or the owner's untracked files (`scripts/decimate_stl.py`,
  `export_largest_components_html.py`, `export_top_trees_by_nodes.py`, `preview_component_skeletons.py`,
  `process_stl.py`, `visualize_top_bodies_skeleton_hover.py`, `visualize_tree_node_overlays.py`,
  `mesh_skeletonization_pyvista_clean.py`).
- No git command that changes the tree or the index. No commits.
- Never use the em dash; use a plain "-".
- Few functions, docstrings with typed arguments, tests that state the expected value from the spec or from an
  independent computation.
- Existing data folders and results are read only.

## Tests to add (each must fail on the named mutant and pass on the current code)

1. Runner passes the tip positions. Mutant: `scripts/oxygen_whole_tree.py:294` hands `None` instead of the
   reference's `tip_position`. Test through the runner's command line: a reference run, then a run on a tree whose
   two open tips are swapped in node order; expect the one-line error that names the tips and a non-zero exit code.
2. Position tolerance. Mutant: `oxygen_field/capillary.py:421` uses one cell instead of 0.01 cell. Test: a tip moved
   by 0.5 cell must be refused; a tip moved by 0.005 cell must pass.
3. A run keeps its own `--advected`. Mutant: `scripts/oxygen_whole_tree.py:381` takes `advected` of the reference.
   Test: reference without `--advected`, run with it (and the other way round); the JSON of the run records the
   run's own choice and the field differs from the non-advected one where it should.

## Small code and doc points

4. `scripts/oxygen_whole_tree.py:276`: a reference that has no capillaries must again give the clear one-line error
   "has no capillaries" (now it prints a TypeError text). Add the case to the existing error test.
5. `docs/capillary_territories_spec.md:161`: the memory estimate of `given_territories` is measured now: 89 bytes
   per pair (tracemalloc, 7.9 M pairs, 3.0 s), about 9 GB for the 102 M pairs of the 25 um run, plus the per-cell
   arrays. Replace the 6 GB estimate by this and say it is a measurement on 7.9 M pairs scaled up.
6. Warn when the run's tissue definition differs from the reference's: `--tissue-distance` differs, or one of the
   two runs used `--regions` and the other did not. One warning line on stderr and in the JSON `warnings`, naming
   both values. No error (the fields are still valid; the statistic and the consumption differ). One test.
7. `scripts/oxygen_napari.py:122`: `TREE_UNSET` lacks `territories_from` and `advected`, so the panel could take a
   saved run made with a reference (or advected) as its own result. Add the two keys and extend the existing test
   of that reuse check. If the napari tests cannot run headless on this machine, say so and show the reasoning
   instead.

Not to do: the silent chain at the API level (the spec states that only the runner refuses), and the three
surviving mutants that change no field.

## Report

Files changed, the exact test commands with results (the three changed test files in full, plus the napari test
file if you touched it), ruff state of the changed files, and for tests 1 to 3 the proof that each fails on its
mutant (apply the mutant on a scratch copy, not in the repo).
