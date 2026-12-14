# Brief: adversarial reviewer of the fixed capillary territories (2026-12-14)

Read first: `docs/agent_briefs/COMMON.md` (binding), then the writer's brief
`docs/agent_briefs/territories_from_writer.md` (what was asked) and `docs/capillary_territories_spec.md` (the model,
including the new section "Territories from a reference run").

Your scratch folder: `C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\territories_from_reviewer\`.

## What you review

The uncommitted change shown by
`git diff -- oxygen_field scripts/oxygen_whole_tree.py tests/test_oxygen_capillary.py tests/test_oxygen_advected.py tests/test_oxygen_whole_tree.py docs/capillary_territories_spec.md`:
`ReferenceTerritories` and `given_territories` in `oxygen_field/capillary.py`, the argument `reference_territories`
of `oxygen_field.solve`, the option `--territories-from` and `load_reference` in `scripts/oxygen_whole_tree.py`, and
their tests.

You change NO file of the repo. You may copy files into your scratch folder and edit the copies (for example to
mutate the code and see whether the tests notice). Do not run `git stash`, `git checkout` or anything else that
changes the working tree: other agents are editing it. Never touch `flow_regulation/`, `scripts/regulate_network.py`,
`scripts/skeletonize_stl_metrics.py` or the owner's untracked scripts. Keep runs small (coarse grids,
`OMP_NUM_THREADS=2`).

## Your job: try to prove it wrong

Do not take the writer's report or the tests on trust. In particular:

1. The physics of the rule. With territories given, is the per-cell blood balance still exactly the model of the
   spec (cell share of the tip's flow q_c = Q_i / held, share of the conductance g_c = G_i / held)? Check that oxygen
   is conserved (blood loss = tissue gain = consumption) in runs with scaled flows, with cells dropped as lumen, with
   a closed tip, and in the advected variant. Build your own small cases; compare against an independent calculation
   where you can (for example a one-tip case solved by hand or with a few lines of NumPy).
2. Index spaces. `tip_node` in a saved run, the nodes of the blood pass and the node order of the network: can a
   reference be matched to the wrong tips (for example a network with unused nodes, nodes in another order, a tip
   outside the grid, a reference tip with zero cells)? Is the conductance recomputed for old reference files really
   the value the reference run used (all parameters that enter k_L, including non-default ones in the .json)?
3. The runner: every combination of `--territories-from` with `--box-like`, `--regions`, `--territory-block`,
   `--advected`, `--float32`, `--spacing`, `--perfusion`, `--sizing`, `--shape`; what is silently ignored that should
   be an error; what the .json records; behaviour with a reference that itself used `--territories-from`.
4. The default path: prove that a run without the new option gives bit-identical results to the code before the
   change (compare against `git show HEAD:<file>` copies in your scratch folder on a small case).
5. Test quality: mutate the new code in a scratch copy (wrong renormalisation, conductance not kept, idle cells not
   consuming, wrong tip matching, the warning counts, the recompute formula) and report which mutants survive.
6. Docstrings and the spec section against what the code does.

## Report

Findings ordered by severity (critical: wrong numbers without an error; major; minor), each with the evidence
(the case, the numbers, the mutant), plus what you checked and found correct, and what you could not check. Parts of
under 500 words each.
