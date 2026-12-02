# Brief: writers of the vessel tracing toolkit (roles A, B, C)

Read first, in this order: `docs/agent_briefs/COMMON.md` (rules for every agent; its scratchpad path is out of date,
use the one below), then `docs/vessel_trace_spec.md` (the whole spec; the interfaces in it are fixed).

Your role (A, B or C) is given in the one-line prompt that started you. You write exactly the files the spec's table
"Package layout and owners" assigns to your role, plus one test file:
- A: `vessel_trace/volume.py`, `vessel_trace/views.py`, `tests/test_vessel_trace_views.py`
  (also `vessel_trace/__init__.py` with a one-paragraph package docstring and nothing else).
- B: `vessel_trace/store.py`, `vessel_trace/score.py`, `tests/test_vessel_trace_store.py`.
- C: `vessel_trace/geometry.py`, `tests/test_vessel_trace_geometry.py`.

## Rules specific to this task
- Two other writers work in the same folder at the same time. Never create, edit, format or lint a file that is not
  yours. Run `uvx ruff check` and `uvx ruff format` only on your own files, named one by one, never on a folder.
  Never touch `scripts/skeletonize_stl_metrics.py` or any untracked file you did not create.
- Scratch folder (the only place for temporary files and test pictures):
  `C:\Users\Tien\AppData\Local\Temp\claude\ba3b6f2279d88ffc\0d24e469-f75f-419f-8e0e-a51304298ffe\scratchpad\trace\<your role>\`
- Do not spawn sub-agents. Do not commit. No cluster, no ssh, no network.
- Allowed libraries: what the environment has (numpy, scipy, scikit-image 0.26, Pillow 12, h5py, matplotlib,
  networkx, sqlite3 from the standard library). Do not add dependencies. Drawing of views: Pillow (matplotlib is too
  slow for a tool that is called hundreds of times); views must render in well under 2 s for a 768 px image.
- Run tests with
  `uv run --no-sync --group viewer pytest -q -p no:cacheprovider tests/<your test file>` and `OMP_NUM_THREADS=2`.
- The interfaces of the spec are fixed. If one cannot work as written, stop and report the problem and your proposed
  change to the lead; do not change another module's contract on your own.
- Tests check numbers against known truth on synthetic data (see the spec's section "Tests"). A test that only checks
  that a function runs is not enough. State in your report which behaviours have no test.
- Role A and C: after the synthetic tests pass, try your code once on the real image (path in the spec; nerve core
  centre near (10500, 3890, 3240) um) and LOOK at the result (read the PNG you wrote): say honestly in the report what
  is legible and what is not. Role A: render the same 600 um field as a single slab, a montage of 6 tiles and a
  composite, with marks and an outline. Role C: tube filter, candidates and one path on a 400 um cube in channel 0;
  render simple projections yourself to check that candidates sit on tubes and that the z-stretched blobs come out as
  `along_z`.
- Performance to report (role C): time of `tubeness` and `candidates` on a 200^3 array and of one `path` between two
  points 200 um apart.

## Report (to the lead, at the end)
Several messages under 500 words each: what you built, test count and result, ruff result, what you saw on the real
image (A and C), every deviation from the spec and why, everything untested or unverified, open questions.
