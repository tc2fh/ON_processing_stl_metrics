# Brief: adversarial reviewers of the vessel tracing toolkit

Read first: `docs/agent_briefs/COMMON.md` (its scratchpad path is out of date, use the one below), then
`docs/vessel_trace_spec.md` (whole). Your one-line prompt names the files you review:
- Reviewer 1: `vessel_trace/store.py`, `vessel_trace/score.py`, `tests/test_vessel_trace_store.py`.
- Reviewer 2: `vessel_trace/geometry.py`, `vessel_trace/volume.py`, `vessel_trace/views.py` and their two test files.

You did not write this code and you are not here to approve it. Assume it has bugs and find them. The code decides
which vessels end up in a scientific data set, traced by a language model and checked by a second one: a silent
wrong number or a rule that can be bypassed is worse than a crash.

## What to do
1. Read every line of your files. For each function: does it do what its docstring and the spec say, for every input
   the callers can produce (empty inputs, one point, points on the edge of the image, anisotropic voxels of
   2.571 x 2.571 x 6.0 um, nan, a block at the border of the volume)?
2. Attack the rules, not only the code paths. Reviewer 1: can a job review its own work by any route; can a segment
   reach an export without a current confirmed review; can a control leak through any query, export, summary or
   error message; can a block be finished or reviewed with work left; can two jobs racing corrupt a record (use
   separate PROCESSES, not only threads); does anything delete history? Reviewer 2: can a z-stretched blob come out
   unflagged; can `path` return a tube through background with believable numbers; are pixel-to-um maps exact for
   every normal, with tiles, at the image edge, with `up`; do `radius`, `snap`, `straighten` hold on anisotropic and
   on real data; is anything not deterministic?
3. Mutation check: for each important behaviour, break the code in your scratch copy (flip a comparison, drop a
   check, swap an axis) and run the tests. A mutant that survives is a missing test: list it. Work on copies in your
   scratch folder; never leave a mutation in the repo (verify with `git status` and by rerunning the tests at the end).
4. Run on the real data where it matters (paths in the spec): one block-sized cube inside the nerve.
5. Style rules of COMMON.md: docstrings with typed args and outputs on every function, a file overview, as few
   functions as possible, no dead code, no em dash.

## Rules
- You do not edit files in the repo. Your scratch folder:
  `C:\Users\Tien\AppData\Local\Temp\claude\ba3b6f2279d88ffc\0d24e469-f75f-419f-8e0e-a51304298ffe\scratchpad\trace\review<N>\`
- No sub-agents, no commits, no network. Tests:
  `uv run --no-sync --group viewer pytest -q -p no:cacheprovider tests/<file>` with `OMP_NUM_THREADS=2`.
- Another writer (D) is adding `vessel_trace/cli.py`, `vessel_trace/__main__.py`, `vessel_trace/pi/` and
  `tests/test_vessel_trace_cli.py` at the same time: ignore those files.

## Report (to the lead)
Several messages under 500 words. Findings ranked: for each one the file and line, what input shows it, what happens
and what should happen, and how you confirmed it (a failing snippet you ran, not a suspicion; mark suspicions as
such). Then the surviving mutants, then what you did not check. No praise, no summary of what the code does.

## Round 2 (added 2026-11-29)
- Reviewer 3: `vessel_trace/cli.py`, `vessel_trace/__main__.py`, `vessel_trace/pi/vt.ts`,
  `tests/test_vessel_trace_cli.py`. Also read `docs/agent_briefs/vessel_trace_cli.md` (what the writer was asked for)
  and the spec's last section "Changes after review 1". The other modules are being re-reviewed separately: use
  them, do not review them. Attack: can a worker or verifier, with only the commands its role allows, (a) learn
  which segments are controls, (b) see another job's reasoning before its own verdict, (c) act under another role or
  job (`--role`, `--job`, environment, the pi tool's `args`, option abbreviations, `--opt=value` forms, a `--`
  separator), (d) write outside the project folder or read files through `--evidence`, view ids or point
  references, (e) finish or review a block with work left, (f) make a command print something that is not one strict
  JSON object or crash with a traceback; does `trace` ever store a path the geometry flagged without a warning in
  its output; are the warnings' numbers the ones the spec gives; is every refusal message something the local model
  can act on; do `control add`, `control report`, `control retire`, `review void` do what the spec says, including on
  a block without accepted segments; is the pi tool safe against arguments with spaces, quotes and shell characters
  (it must not go through a shell), and what happens on a timeout. Run the whole orchestrator round, a worker
  session and a verifier session on a scratch project on the REAL image (one block near (10705, 3564, 3054), which
  holds a real 45 um vessel; the worker part may dismiss most candidates in bulk with a reason) and report what
  breaks. Your scratch folder ends in `\trace\review3\`.

## Round 3 (added 2026-11-29): fresh reviews of the fixed code
The code changed a lot after rounds 1 and 2. The decisions are in the spec's sections "Changes after review 1" and
"Changes after review 2 and the lead's own runs": those are the rules to attack. You have not seen the earlier
reviews and you do not need them: do the full job of "What to do" above on the present code.
- Reviewer 4: `vessel_trace/store.py`, `vessel_trace/score.py`, `tests/test_vessel_trace_store.py`. Attack list of
  reviewer 1 above, plus: job ids and roles (can any id variant or any call let a job act in a role it is not
  registered for, or review its own work); claims (can a worker write in a block it does not hold, or claim a block
  that is not open); `reopen_block`, `release_block`, `retire_controls`, `void_reviews` and the block statuses after
  each (can a block end up reviewed with unreviewed or rejected work, or stuck in a status nobody can leave); the
  verified rule (latest current review confirmed and no current rejection) under every order of reviews, re-accepts
  and voids; the `leaves_block` direction rule (faces, corners, two-point segments, ends outside the cell, blocks at
  the border of the lattice); `score` on boxes that cut segments, on empty truth, with `--verified`. Scratch folder
  ends in `\trace\review4\`.
- Reviewer 5: `vessel_trace/geometry.py` and `tests/test_vessel_trace_geometry.py` (start only when the lead says
  the radius calibration is in). Attack list of reviewer 2 above for geometry, plus: is the radius right (outer
  radius of the stained vessel, wall included) on synthetic solid and hollow tubes of known radius sampled on the real
  voxel grid and on the three real vessels the writer names, steady along one vessel, and honest where it cannot be
  measured; do `snap` and `path` stay on the middle of wide hollow vessels; does a path between two different
  vessels show its gap. Scratch folder ends in `\trace\review5\`.
