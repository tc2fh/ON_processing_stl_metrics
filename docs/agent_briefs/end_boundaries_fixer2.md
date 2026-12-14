# Brief: second fix round for the end boundary tool (2026-12-13)

Read first: `docs/agent_briefs/COMMON.md` (binding) and `docs/agent_briefs/end_boundaries_fixer.md` (the rules there
hold unchanged: touch only `scripts/set_end_boundaries.py` and `tests/test_set_end_boundaries.py`, lint only those two
by name, data folders read only, no commit, never the em dash character).

The reviewer's second pass confirmed the first round (394 of 400 random forests agree with its dense solver, 6 are
refused by both; the real folder verifies to 4.5e-14 in c). One medium finding is new, plus small ones. The reviewer's
probes of this pass are in `...\scratchpad\end_boundaries_reviewer\pass2\` (read only; `mutate2.py` holds the mutants).

## Medium

1. The self-check can no longer see wrong flows (about lines 398 to 411). It compares netflow on the written network
   with `written`, a direct solve of the same rounded flows: both solve one linear system, so that the written flows
   are g (p - p_venous) is never checked at run time.
   - Mutant `outflow = 0.5 * g * (drop - u)`: the tool finishes on the real network without error (written outflows
     sum to 116,040 nl/min against inflows of 232,080).
   - Without a mutant, `g * (drop - u)` cancels once u reaches drop. Real network with the owner's labels:
     `--end-constant 1e9` gives netflow pressures 0.277 mmHg off the table and 43 outlet flows with the inflow sign;
     `--end-constant 1e12` gives netflow pressures from -472 to 153.5 mmHg, no error; a velocity at 1 - 1e-12 of the
     limit 1.28 mmHg off. Before the first fix round these cases raised the RuntimeError.

   Wanted:
   - The outflows come from a solve for the pressure ABOVE the venous pressure, v = p - p_venous (v = drop at the
     inlets, (L + G) v = 0 elsewhere, right side positive), outflow = g v, so that they are sums of positive terms as
     the inflows are. Keep the solve for the drop u for the inflows and the root find. The end pressure written to
     the table may come from either; say in the docstring which.
   - The self-check compares netflow on the written network with the pressures of the conductance solve (not with a
     solve of the written flows) at every end, tolerance 1e-6 of the pressure difference as before, AND checks that
     for every tree the written outflows sum to the inflow within the rounding of the file (state the bound in the
     code). A network the file format cannot hold to that tolerance is an error that says so. Keep
     `rounding_pressure_change_mmhg` in the report if it still means something; otherwise drop it and its docstring
     line.
   - The "near the limit" sentence of the error must be reachable: test it.
   - Tests: the two mutants above must fail a test THROUGH THE TOOL'S OWN CHECK (monkeypatch is fine), and the cases
     `--end-constant` huge and velocity at 1 - 1e-12 of the limit must either give a right network or raise.

## Low

2. About line 512: an output path that is an existing file ends in a NotADirectoryError traceback. One-line error.
3. `--end-constant 1e305`: netflow's own "boundary node 5 has a non-finite pressure or flow" and an overflow warning.
   Refuse non-finite conductances with a message naming c.
4. The label check rejects whole numbers given as int (`isinstance(v, float)`); accept any real number.

## Tests that cannot fail (7 of 62 mutants survive)

Add tests for: the self-check tolerance (1e-4 of the drop instead of 1e-6); the tree.swc header listing only each
tree's first inlet; the tie rule (the higher index taken); the total outflow of the report copied from the inflow.
The two remaining survivors (the "no end constant" error, reachable only near 1e-310 cm/s; the bracket unbounded
below, which is equivalent) may stay; say so in the report.

## Trial and report

Rerun the real trial into your scratch folder (owner's labels file on `netflow_two_bodies_radii2`) and report c, both
inflows, and whether `Network.dat` and `end_boundaries.csv` are byte for byte those of
`Harvard_Manual_Optic_decimated_1mfaces/netflow_two_bodies_radii2_ends` (read only); if not, the largest difference
in a written flow and in an end pressure.

Your final message, SENT TO ME AS A MESSAGE: per point what you changed, which test catches what, test count and run
time, the trial result, what you could not do. Under 400 words.
