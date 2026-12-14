# Brief: adversarial reviewer of the end boundary tool (2026-12-13)

Read first: `docs/agent_briefs/COMMON.md` (environment and reporting; binding), then the writer's brief
`docs/agent_briefs/end_boundaries_writer.md` (what was asked), then the code under review:

- `scripts/set_end_boundaries.py`
- `tests/test_set_end_boundaries.py`

Both files are new and uncommitted. The tool reads a finished tree folder and a file of end labels, removes the
terminal branches of ends labelled closed, holds the labelled inlets at a pressure, puts a fixed conductance
`c * d_end^3` to the venous pressure after every other end, and writes a new folder with the equivalent netflow
boundaries. Its result will set the blood flow of the project's full size run, so a wrong number here spoils
everything after it.

Your scratch folder: `C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\end_boundaries_reviewer\`.

## Your job

Find what is wrong. Assume the writer made mistakes and that the tests hide some of them. You do NOT fix anything and
you change no file in the repo; you write probe scripts in your scratch folder and run them.

Look in particular for:

1. The physics and the numbers. Write your own independent solver (dense, a different formulation from the tool's)
   and compare pressures, flows and `c` on random trees and forests of 5 to 300 nodes with random diameters over the
   real range (12 to 500 um), random lengths, several inlets per tree and random closed ends. Units: conductance in
   nl/min/mmHg, diameters in um, velocity in cm/s, flow in nl/min. Check the target inflow by hand for one case.
2. The removal of closed ends: both spurs of a fork, a closed end whose branch point holds three or more branches, a
   closed leaf directly on a branch point, nested cases (a closed end whose removal makes its neighbour's branch
   longer), a closed end in one tree and the inlet in another, closing every end but the inlet, closing so much that
   an inlet's own branch is touched. For each: a concrete input and what came out, and whether the error or the
   result is right.
3. The snapping of label points to leaves: ties, a point equally near two leaves, the snap distance, a point that
   selects a leaf which a closed row removes, an inlet row whose leaf only exists after the removal, label rows in
   another order.
4. The end diameter (median of the terminal branch's segment diameters) and the cap at the largest inlet end diameter
   of the tree: edge cases (a terminal branch of one segment, an inlet whose branch is the whole tree, two inlets of
   different width).
5. The root find for `c`: targets close to zero and close to the limit, a tree where the calibration inlet's inflow
   is not monotonic in `c` because of another inlet in the same tree (can inflow at one inlet fall when `c` rises?
   can it be negative, so that blood leaves through an inlet?), accuracy of the root, what is reported when it fails.
   Say what the tool does when the solution has outflow at an inlet and whether that is reported.
6. What is written: `Network.dat` solved again by `netflow.simulate(..., solver="direct")` must give back the same
   end pressures and `flow = g * (p - p_venous)` at every outlet; boundary order; node names 1..N; `tree.swc` rooted
   at each tree's first inlet and consistent with `Network.dat`, `tree.nodes.csv` and `tree.segments.csv`;
   `RheolParams.dat`; the two reports against the network; the 6-decimal rounding of the written flows against the
   flow tolerance `qtol` (can the rounding break mass balance beyond `qtol` on a large tree with small flows?).
   netflow removes dead ends by itself: can the written network hold one?
7. The real folder (read only): `Harvard_Manual_Optic_decimated_1mfaces/netflow_two_bodies_radii2`. Run the tool into
   your scratch folder with these labels and report what comes out, including anything odd (the run takes seconds):
   inlets at `19195.1 4560.4 952.1` (dark blue, first) and at the orange fork after closing its two spurs; closed:
   `20182.9 7273.0 6692.6` and `20060 7790 7260` (the two spurs of the orange fork, leaves 1579 and 1565), `13024.4
   5720.7 935.2` and `6449.5 6481.5 1902.4` (spurs). Find the fork node's position yourself from the tree. Does the
   orange inlet come out with the trunk's width (about 430 um)?
8. The tests: tests that cannot fail, are circular or were tuned to pass. Try mutations of the tool in a COPY in your
   scratch folder (never in the repo) and report which the tests do not catch.
9. Code quality against the owner's rules: few functions, each with a docstring stating purpose, typed arguments and
   outputs; an overview docstring per file; no dead code; docstrings and CLI help true; no em dash character.

## Rules

- Change nothing in the repo. No commit. No linter or formatter run on the repo.
- Run Python only as `uv run --no-sync --group viewer python ...` from the repo root with `OMP_NUM_THREADS=2`; to
  import a copy, put the copy's parent folder first on `sys.path` inside your probe script.
- Keep it light on this machine: at most two worker processes; run only `tests/test_set_end_boundaries.py`.
- Never use the em dash character.
- Report what you ran and what came out. A suspicion you could not confirm is reported as a suspicion.

## Report

Your final message: findings ordered by severity, each with the file and line, a concrete failing input or the
mutation that survives, the measured numbers, and how sure you are. Then the numbers of the run on the real folder.
Then what you checked and found correct. Under 700 words.
