# Brief: metabolic signal inside the wall integration (2026-12-14, follow-up of regulation_network_writer.md)

Read first: `docs/agent_briefs/COMMON.md` (binding) and your own earlier brief. Files you may change:
`flow_regulation/network.py`, `flow_regulation/__init__.py`, `scripts/regulate_network.py` (only if an interface
you change forces it), `tests/test_regulation_network.py`. Do NOT touch `scripts/regulated_oxygen.py` (the lead's
loop driver, the lead adapts it), `oxygen_field/`, `scripts/oxygen_*.py`, `flow_regulation/wall.py`,
`flow_regulation/compartments.py`, `scripts/skeletonize_stl_metrics.py` or the owner's untracked scripts. No git
command that changes the working tree. Lint only the files you changed.

## Why

The lead's first loop "oxygen solve, new signal held fixed, wall equations to steady state, 50% relaxation" swings
instead of settling (stimulus changes of 70 to 870, diameter changes of 40 to 56% per pass at 60 mmHg). Two causes:
the signal depends on the diameters themselves through the node rule (signal x diameter), with C_meta = 1000 per cm
a 1% change of a diameter ratio moves S_tone by several units; and the tip signal depends on the tip flow. Both must
act INSIDE the time integration, where the wall dynamics damp them. The full oxygen solver then only corrects a
cheap estimate (defect correction): at convergence of the outer loop the signal is exactly the oxygen solver's.

## What to build

1. A fast signal operator. On a tree every node has one segment ending at it, so with u_s = (signal at the upstream
   end of s) x d_s the conduction of `metabolic_signal` is linear with a matrix that does not depend on d:
   u_s = decay_s * (sum of u_c over the segments c that start where s ends) + b_s,
   b_s = s_loc_s L0 gain_s d_s (+ T_v decay_s d_s if s ends at outlet v, T_v the capillary path signal),
   down_s = (sum of u_c) / d_s (T_v for a segment ending at an outlet),
   signal_s = down_s average_s + s_loc_s L0 (1 - average_s).
   Factorise (I - diag(decay) C) once per network (scipy sparse, splu or a triangular solve in `order`); one
   evaluation is then one sparse solve, well under a millisecond, with no Python loop over segments. Check your own
   derivation against the present loop: keep the present loop version in the tests as the reference and require
   agreement to 1e-12 (relative) on the synthetic forest with random diameters, tensions and tips. `metabolic_signal`
   keeps its interface and its checks and uses the operator.

2. `oxygen_feedback(net, state, segment_po2, tip_node, tip_po2_in, tip_po2_venous, capillary_length_um=500.0,
   p50=None, hill=None)` returning a small frozen dataclass `Feedback` with a method
   `signal(d_um, segment_flow) -> (nseg,) signal in cm`. It is built from an oxygen run that was solved on the
   network at `state` (a NetworkState: its diameters, its flows). Rule of the estimate:
   - segment tensions and the entering tension of every tip stay those of the run;
   - the venous saturation of tip i at outlet flow Q_i is S_in,i - (S_in,i - S_ven,i) Q_ref,i / Q_i, limited to
     0 .. S_in,i, where Q_ref,i is the outlet flow of `state` and S the Hill saturation of the run's tensions (the
     territory's oxygen uptake is held fixed); tension from the inverse Hill curve; the outlet flow is the absolute
     flow of the segment ending at the outlet; tips without a territory or with NaN tensions stay constant exactly
     as in `metabolic_signal`;
   - the signal follows with the operator at the diameters d_um given.
   At d_um = state.d_um and the flows of `state` it must equal `metabolic_signal` of the run to rounding (test,
   1e-12 relative).

3. `solve` and `walk`: `s_meta` may be an array (as now, held fixed), None, or a `Feedback`; with a Feedback every
   evaluation of the right-hand side computes the signal from its own diameters and flow solve. `NetworkState` gets
   a field `s_meta`: the signal per segment at the state (the fixed array, or the Feedback's value there; for a
   state that did not settle, the value at the mean diameters and flows). Keep `--save-state` / `--start` of the CLI
   working with the new field. The flow-direction check: with a Feedback, a segment that turns during the
   integration is a RuntimeError naming it (single-inlet trees cannot turn; keep the check cheap).

4. Tests (synthetic forest, short): operator against the loop reference; Feedback at its reference state equals
   `metabolic_signal`; the saturation rule against a hand calculation for doubled and halved flows including the
   limit at 0; `solve` with a Feedback built at the control state returns the control state at the control pressure
   at once; at another pressure the state settles and is self-consistent (state.s_meta equals the Feedback evaluated
   at the state's diameters and flows); with the metabolic mechanism off a Feedback changes nothing; the array path
   is unchanged (existing tests still pass).

5. Real folder, with the 200 um control run
   `C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\ends\e2e\smoke200.npz` (read only): control
   signal from it at control diameters, `control_state(folder, 4.0, s_control)`, Feedback at the control state, then
   walk 62 -> 60 -> 56 -> 50 and 62 -> 66 -> 70 with all three mechanisms, reg 1 (and reg 0.5 if time allows). Report
   per step: settles or not (amplitude if not), model time, flow solves, seconds, inflow / control per inlet, range
   of D / D_cs and of A, the 5th / 50th / 95th percentile of the stimulus term reg C_meta (S - S_cs). Run the walks
   as background jobs with OMP_NUM_THREADS=2, at most two at a time. If a step needs more than about 15 minutes or
   does not settle, do not tune silently: report what you see (oscillation period, which segments, at which gain).

## Report

To the lead, parts under 400 words: what you built, test results, the real folder table, what does not hold, what
you could not check. Time matters tonight: send a first short message as soon as items 1 to 4 pass (so the lead can
adapt the driver), then the real folder results.

## Follow-up (2026-12-14, 01:56): the estimate must also move the blood tension along the vessels

Finding of the lead's loop on the real network (50 um oxygen runs): after the walk 62 -> 50 mmHg with the Feedback of
the control run, the true signal of the oxygen run at that state differs from the estimate by up to 99 units of
stimulus (reg C_meta dS), and the next pass moves diameters by 13%. At 60 mmHg on the 200 um grid the passes two-cycle
at 1.5% diameter change. Cause, measured: the estimate holds `segment_po2` and the entering tension of every tip
fixed, but in branches of low flow the blood loses much of its oxygen through the vessel walls on the way (segment
tensions 25 to 75 mmHg in the control run), so their tension answers a flow change strongly. Replacing the control
run's segment tensions by the new run's removes most of the error (99th percentile 1.75 -> 0.56 at 60 mmHg).

Change the estimate (Feedback) so that the blood saturation along the tree follows the flows, with the oxygen given
up through each segment's wall held fixed (the same idea as for the territories):
- S_s = Hill saturation of the run's `segment_po2`. For a segment s with parent p (the segment ending where s
  starts, against the control flow): loss_s = S_p - S_s (any sign). Segments starting at an inlet keep their S.
- At flows Q: S_s(Q) = S_root - sum over the segments a on the path from the root to s (s included, the root
  excluded) of loss_a Q_ref,a / Q_a, with Q the absolute segment flows and Q_ref those of the Feedback's state. This
  is one more sparse triangular solve with the transpose of the children matrix; no Python loop.
- Entering saturation of tip i (terminal segment t): S_in,i(Q) = S_t(Q) - (S_t,ref - S_in,i,ref) Q_ref,t / Q_t.
- Venous saturation as now, from the new entering saturation: S_ven = S_in(Q) - (S_in,ref - S_ven,ref) Q_ref / Q, with
  the present limits.
- All saturations limited to 0 .. 0.999999 before the inverse Hill curve; local signal P0 / (P0 + PO2) from them.
- At the reference state (Q = Q_ref, d = d_ref) the signal must still equal `metabolic_signal` of the run to
  rounding (test, 1e-12). Zero or non-finite flow ratio: keep the reference loss (no division error).
Keep the dataclass frozen and its fields plain arrays: the lead's driver blends two Feedbacks of the same network
field by field (`blend` in scripts/regulated_oxygen.py: s_loc, sat_in, sat_venous, q_ref). Tell the lead exactly which
fields exist after your change and which of them are "blood data of the run" (to blend) and which are flows of the
reference state.
Tests: the reference equality; a hand calculation on the synthetic forest for doubled and halved flows (a chain of
three segments is enough); the limits; `solve` with the new Feedback still returns the control state at the control
pressure at once. Real folder: Feedback of smoke200 at the control state evaluated at the diameters and flows of the
lead's run `C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\reg\loop2\all_60.npz` (its
`segment_diameter`, `segment_flow`) against `metabolic_signal` of that run at those diameters: report the largest and
the 99th percentile of C_meta |dS| over the regulating segments before (4.40 and 1.72 with the present estimate) and
after. Send a short message as soon as the tests pass.
