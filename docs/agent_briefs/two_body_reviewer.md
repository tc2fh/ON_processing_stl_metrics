# Brief: adversarial reviewer of the chosen-inlet builder change (2026-12-13)

Read first: `docs/agent_briefs/COMMON.md` (environment and reporting; binding), then the writer's brief
`docs/agent_briefs/two_body_writer.md` (what was asked), then the change under review. It is uncommitted; see it with
`git diff -- scripts/swc_to_netflow.py scripts/recompute_tree_radii.py tests/test_swc_to_netflow.py
tests/test_recompute_tree_radii.py` (run from the repo root; `git diff` and `git show HEAD:<file>` are the only git
commands you may use).

What the change does: `swc_tree_to_network` takes optional inlet points; each point selects the nearest leaf as the
inlet of its tree, exactly the trees holding a selected leaf are kept in one network, and every boundary rule of
`docs/netflow_modeling_rules.md` (rules 5 to 11) is applied per tree. `recompute_tree_radii.py` passes the options
through. The result on the real data is in `Harvard_Manual_Optic_decimated_1mfaces/netflow_two_bodies` and
`netflow_two_bodies_radii2` (read only; inlet points `19200 4560 950` and `20180 7270 6690` um).

Your scratch folder: `C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\two_body_reviewer\`.

## Your job

Find what is wrong. Assume the writer made mistakes and that the tests hide some of them. You do NOT fix anything and
you change no file in the repo; you write probe scripts in your scratch folder and run them.

Look in particular for:

1. Behaviour without inlet points: it must be exactly what it was before the change (same network, same report keys
   and values, same files). Build small and medium random forests and compare the old function (`git show
   HEAD:scripts/swc_to_netflow.py` saved into your scratch folder) with the new one, value for value.
2. Behaviour with inlet points: per-tree rules really per tree (inflow, Murray shares and cap, reference outlet, node
   and boundary order, renumbering after other trees are dropped, zero-length merges that span the dropped and kept
   trees, ties, a point equally near two leaves, two points in one tree, a point beyond the snap distance, a tree of
   two nodes, a tree whose only other leaf is the reference, non-finite radii). For each: a concrete input and what
   came out.
3. Mass balance and solvability of what is written: for a few random forests run `netflow.simulate(net, rh,
   solver="direct")` on the result and check that every tree's boundary flows sum to zero, that each tree holds
   exactly one pressure node, and that the flow tolerance written to RheolParams.dat is the one stated.
4. `recompute_tree_radii.py`: what happens with several trees where it assumed one (the fill along the tree, the tip
   values, the inflow rewritten from the new tip diameter, the summary). Do not run it on the real surface (45
   minutes); read the code and probe the functions on small synthetic input the way its tests do.
5. The tests added: tests that cannot fail, are circular or were tuned to pass. Try mutations of the changed code in a
   COPY in your scratch folder (never in the repo) and report which the tests do not catch.
6. The real output folders: node counts, that the dark blue tree (network nodes 1849 to 9634) equals
   `netflow_largest_tree_radii2` node for node except the inlet, that tree.swc, tree.nodes.csv, tree.segments.csv and
   Network.dat of each folder agree with one another.
7. Code quality against the owner's rules: few functions, each with a docstring stating purpose, typed arguments and
   outputs; an overview docstring per file; no dead code; docstrings and the CLI help still true after the change; no
   em dash character.

Already known, do not spend time on it: the orange inlet leaf sits on a thin skeleton spur and several wide leaves
are spurs inside their parent vessel. Those are properties of the skeleton; a follow-up tool handles them.

## Rules

- Change nothing in the repo. No commit. No linter or formatter run on the repo.
- Another agent is writing a new script and a new test file at the same time; do not touch or review its files.
- Run Python only as `uv run --no-sync --group viewer python ...` from the repo root with `OMP_NUM_THREADS=2`; to
  import a copy, put the copy's parent folder first on `sys.path` inside your probe script.
- Keep it light on this machine: at most two worker processes, no full test suite (run only
  `tests/test_swc_to_netflow.py` and `tests/test_recompute_tree_radii.py`, once each).
- Never use the em dash character.
- Report what you ran and what came out. A suspicion you could not confirm is reported as a suspicion.

## Report

Your final message: findings ordered by severity, each with the file and line, a concrete failing input or the
mutation that survives, the measured numbers, and how sure you are. Then what you checked and found correct. Under 700
words.
