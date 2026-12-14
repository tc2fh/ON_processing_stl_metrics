# Brief: adversarial reviewer of the network stage of the regulation model (2026-12-14)

Read first: `docs/agent_briefs/COMMON.md` (binding), then `docs/autoregulation_spec.md` (sections 2, 3 and 7), the
writer's briefs `docs/agent_briefs/regulation_network_writer.md` and `docs/agent_briefs/regulation_feedback_writer.md`.

Your scratch folder: `C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\regulation_network_reviewer\`.

## What you review

Uncommitted, new today: `flow_regulation/network.py` (control state of a tree folder, sparse flow solve, wall
equations integrated in time, walk in pressure, conducted metabolic signal as a factorised operator,
`oxygen_feedback` / `Feedback`, `write_network`), `scripts/regulate_network.py`, `tests/test_regulation_network.py`,
and the lead's loop driver `scripts/regulated_oxygen.py`. Stage 1 (`flow_regulation/wall.py`, `compartments.py`) was
reviewed before and is not your subject, except where the network stage uses it wrongly.

You change NO file of the repo. Copy files into your scratch folder to mutate them. No git command that changes the
working tree (no stash, checkout, reset, restore). Runs small: synthetic networks, `OMP_NUM_THREADS=2`, at most two
processes at a time; on the real folder `Harvard_Manual_Optic_decimated_1mfaces/netflow_two_bodies_radii2_ends`
(read only) only short calls (control_state, one or two 2 mmHg steps of the passive wall).

## Your job: try to prove it wrong

1. Flow solve: conductance law against netflow on networks you build yourself (units, hematocrit, the end
   conductances c d^3, pressure inlets); mass conservation at every node; `write_network` round trip through netflow.
2. Wall equations on the network against stage 1: for a single vessel and for a short series chain the steady states
   must equal `wall.relax` / the compartment model with the same parameters; signs of the three mechanisms; `reg`;
   the control state must be a steady state for every mechanism set and reg.
3. Steady state search: can `solve` return "steady" at a point that is not a steady state (tolerances, the residual
   definition, scaling by tau), or at an unstable one; does the walk depend on the step size where it should not.
4. Metabolic signal: derive the conduction yourself (spec 7.5: signal x diameter conserved at nodes, decay length
   L0, length average per segment, capillary path at the outlets) and compare with `_conduct` on a small tree by an
   independent calculation; units (cm, um); the Hill curve and its inverse; the graded quadrature.
5. `Feedback`: the rule "uptake of each territory fixed" (venous saturation S_in - (S_in - S_ven) Q_ref / Q, its
   limits); equality with `metabolic_signal` at the reference state; behaviour at zero flow, at tips without
   territory, at NaN tensions; whether a Feedback built on one network object can silently be used with another.
6. The driver `scripts/regulated_oxygen.py`: does the oxygen run kept on disk always belong to the network written;
   is the convergence test sound (can it stop on a pass that is not converged); what happens when the oxygen run does
   not converge, when a state does not settle, when a vessel closes on the second pressure; the files left behind.
7. Tests: mutate the new code in a scratch copy (wrong sign of a mechanism, reg ignored, signal not recomputed in the
   loop, wrong node rule, wrong limit of the saturation, end conductances scaled with diameter) and report surviving
   mutants.
8. Docstrings and spec section 7 against the code.

## Report

To the lead: findings by severity (critical: wrong numbers without an error; major; minor) with evidence, what you
verified as correct, what you could not check. Parts under 500 words; most important first.
