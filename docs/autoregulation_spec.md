# Blood flow autoregulation (Arciero group): spec

Written 2026-12-13. Status: the six decisions of section 5 were taken by the owner on 2026-12-13 (review page
`.lavish/autoregulation-spec.html`); nothing built yet.
Companion files: `docs/netflow_modeling_rules.md` (flow), `docs/capillary_territories_spec.md` and
`docs/capillary_advected_field_spec.md` (capillaries), `docs/oxygen_literature_notes.md` section 10 (the group's
capillary compartments).

Tags: [V] read in the full text retrieved from PubMed Central on 2026-12-13; [A] abstract only; [E] my own
calculation or reading, not a statement of the papers; [M] measured in this project on 2026-12-13; [O] open.

## 1. Which paper

The mechanism is one vessel wall model that the group has carried through five papers. It always acts on the
arterioles; what changed is the network around them.

| Paper | Network | What it adds |
|---|---|---|
| Carlson, Arciero, Secomb 2008, AJP Heart 295:H1572, doi:10.1152/ajpheart.00262.2008 [A]; Arciero, Carlson, Secomb 2008, AJP Heart 295:H1562, doi:10.1152/ajpheart.00261.2008 [A] | 7 compartments in series (muscle) | Origin: wall tension model, myogenic, shear and conducted metabolic response |
| Arciero et al. 2013, IOVS 54:5584, doi:10.1167/iovs.12-11543 [A] | compartments (retina) | Parameters refitted to porcine retinal arterioles; plateau judged between 28 and 40 mmHg |
| Fry, Harris, Siesky, Arciero 2020, Math Biosci 329:108476, doi:10.1016/j.mbs.2020.108476 [V] | mouse retina, ARTERIOLES ONLY | First use on a real branching network. This is "the one on the arterioles". Signal at the cut ends prescribed (zero, constant or flow-weighted) |
| Albright et al. 2023, Math Biosci 357:108969, doi:10.1016/j.mbs.2023.108969 [V] | human arterioles + capillary and venule compartments after every terminal arteriole | Regulation on the hybrid network; the metabolic signal now comes from the capillaries and venules (computed as in Arciero et al. 2021, Photonics 8:409, doi:10.3390/photonics8100409 [V]) |
| Fry, Arciero et al. 2025, IOVS 66(1):42, doi:10.1167/iovs.66.1.42 [V] | same hybrid | Stimulus written as deviation from the control state, autoregulation capacity factor Reg (0 to 100%), autoregulation curve over inlet pressure |
| Brennan et al. 2026, J Theor Biol 624:112412, doi:10.1016/j.jtbi.2026.112412 [A] | same hybrid | Venules as Starling resistors (collapse under outside pressure). Most recent; no open full text |

So the arterioles-only paper (2020) is not the most recent. Proposed basis [E]: the equations in the form of Fry 2025
on the network structure of Albright 2023, because our model already has that structure (resolved vessels, then a
capillary territory after every tip). Brennan 2026 is noted as a later extension, not part of this spec.

## 2. The mechanism [V unless tagged]

For every regulating segment i, with diameter D, activation A (0 to 1), transmural pressure P - P_out:

1. Laplace: T = (P - P_out) D / 2 (P_out is the intraocular pressure in the retina papers).
2. Wall: T_total = T_pass + A T_act_max, with
   T_pass = C_pass exp[C'_pass (D/D0 - 1)] and T_act_max = C_act exp[-((D/D0 - C'_act)/C''_act)^2].
3. Activation target: A_total = 1 / (1 + exp(-S_tone)).
4. Stimulus (Fry 2025 form): S_tone = Reg [ C_myo (T - T_cs) - C_shear (tau - tau_cs) - C_meta (S_meta - S_meta_cs) ],
   tau = 32 mu Q / (pi D^3). "cs" is the control state. Reg = 1 healthy, 0 no regulation (A stays 0.5).
   Fry 2020 and Albright 2023 write the same thing with a constant C''_tone per vessel chosen so that S_tone = 0 in the
   control state [E: identical at Reg = 1].
5. Relaxation to the steady state: dD/dt = (1/tau_d)(D_cs/T_cs)(T - T_total(D, A)), dA/dt = (1/tau_a)(A_total - A).
   Every time a diameter changes, flow, pressure and oxygen are recomputed (Fry 2020).
6. Metabolic signal of a vessel of length L (Fry 2020 eq. 16, Photonics 2021 eq. 11), L0 = 1 cm:
   S_meta = (1/L) int_0^L S_out exp(-x/L0) dx + (1/L) int_0^L [ int_0^x S_loc exp(-(x-y)/L0) dy ] dx,
   S_loc = P0 / (P0 + PO2) with P0 = 10 mmHg (the Michaelis constant of consumption) and PO2 the local vessel value.
   S_out is the signal arriving at the downstream end. At the venous end of the last compartment S_out = 0; the signal
   builds up through venules and capillaries and is passed upstream into the arterioles.

Parameters (Fry 2025 table; D0 in um):

| Parameter | Value | Note |
|---|---|---|
| C_myo | 1.37 / D0 cm/dyn | |
| C_shear | 0.0258 cm2/dyn | |
| C_meta | 1000 per (uM cm) | units left over from the 2008 ATP signal; S_meta_cs printed as 0.05 to 0.20 |
| C_pass | 1.67 D0 dyn/cm | [E] equals (P_ref - P_out) D0 / 2 with P_ref 40 and P_out 15 mmHg; the 2020 and 2023 value 5.67 D0 is the same rule at 100 mmHg |
| C'_pass | -0.027 D0 + 12.52 | the 2023 table prints it without "+ 12.5" [O: check the PDF] |
| C_act | 1.30 D0^1.48 dyn/cm | |
| C'_act | -0.00146 D0 + 1.13 | |
| C''_act | -0.00146 D0 + 0.308 | [E] zero at D0 = 211 um: the fits cannot be used for wide vessels |
| D0 | 29 to 151 um (human), 13.2 to 41.4 (mouse) | computed per vessel from its control state |
| tau_d, tau_a | 1 s, 20 s (60 s in 2020) | no effect on the steady state |
| Control state | A = 0.5 at the imaged diameters | D_cs 22 to 117 um, T_cs 13 to 188 dyn/cm |

Check of my reading [E, M]: solving T_cs = T_pass + 0.5 T_act_max for D0 with the formulas above gives D0 = 31.8 um
for the paper's smallest vessel (22 um, 13 dyn/cm) and 149.0 um for its largest (117 um, 188 dyn/cm); the paper prints
29 to 151. The 2020 paper prints the passive exponent as exp[C'_pass (D/D0) - 1]; the 2023 and 2025 form is used.

Published behaviour to reproduce: autoregulation plateau for inlet pressures of 28 to 44 mmHg at Reg = 100%, none at
Reg = 0% (Fry 2025 [V]); 39 to 50 mmHg with collapsible venules and raised outside pressure (Brennan 2026 [A]); the
metabolic response alone dilates more than all three together (Albright 2023 [V]).

Not found in the retrieved texts [O]:
- How the signals of two daughter vessels combine at a branch point (sum, mean or flow-weighted).
- Which PO2 enters S_loc in the arterioles (blood or wall value).
- Whether the 2025 model still fixes the pressure at the terminal arterioles (2023 fixes three levels: 40, 24, 15 mmHg).

### Added 2026-12-13: what the older papers settle (full extraction in `docs/autoregulation_literature_mechanism.md`)

- Branch points: Roy, Pries, Secomb 2012 (doi:10.1152/ajpheart.01176.2011) and Fry, Roy, Secomb 2013
  (doi:10.1002/phy2.50) state the rule in words: the signal is conducted upstream only and weighted by circumference,
  so that signal x diameter of the parent equals the sum of signal x diameter of the daughters. Fry 2020 states no
  rule; that it uses this one is an inference. Adopted for the network version.
- Which PO2: blood (intravascular) PO2 in Roy 2012, with P0 = 1 Torr. Fry 2013 and Fry 2020 do not say blood or wall;
  Fry 2020 uses P0 = 10 mmHg. Blood PO2 is adopted. Still open: nothing in the texts settles whether the 2025 model
  fixes the pressure at the terminal arterioles.
- The steady state can be unstable. Arciero and Secomb 2012 (doi:10.1093/imammb/dqr005) show limit cycles and, in
  a narrow range, a stable state coexisting with one. The group always integrates in time from a known state and
  reports time averages when the result oscillates. The build does the same; a plain root solve is not used.
- The diameter-dependent parameter "fits" are thin: C'_act and C''_act of Fry 2020 are straight lines through two
  values of Arciero 2013 (cat pial arterioles, D0 73.9 and 135.6 um), C'_pass is a line through the two values of
  Carlson 2008 (rat muscle, D0 39 and 156 um), and C_act is a power law from six data sets of small vessels. Fry 2020
  uses them at 13 to 41 um, outside all of these. Our vessels (D0 roughly 45 to 150 um) lie mostly inside the span of
  the two-point lines, which is no proof that the lines are right there.
- The 2008 reference case is defined by two papers together (geometry, ATP signal and time stepping in Arciero 2008;
  wall equations, wall parameters and the table of flow factors in Carlson 2008). It uses T = P D / 2 without an
  outside pressure. The retina model of Arciero 2013 has five compartments; its supplement, which holds its signal
  and control state, could not be retrieved.
- Test numbers now available: Carlson 2008 Table 3 (flow factors for 130:80 and 150:50 mmHg under seven combinations
  of mechanisms), the control state of Arciero 2008, the single-vessel equilibria and Hopf points of Arciero and
  Secomb 2012, and the nine autoregulation factors of Arciero 2013 Table 3.

Build stage 1 (brief `docs/agent_briefs/regulation_writer.md`): the wall model, the single vessel and the seven
compartments, tested against those numbers. The branching network version is stage 2.

### Added 2026-12-13: first run of build stage 1 (seven compartments, my own check)

- Published numbers reproduced: 13 of the 14 flow factors of Carlson 2008 Table 3 within 2.3%; the control state of
  Arciero 2008; the equilibria and Hopf points of Arciero and Secomb 2012 with the stimulus constant fitted to one
  equilibrium (-5.25; the printed -2.22 does not reproduce them). Not reproduced: the A = 0.5 factor at 150:50 mmHg
  (130.1 against 122.99), which sits next to the closing of the small arteriole.
- The answer depends on the starting state. Jumping from the control state (100 mmHg, A = 0.5) straight to the new
  pressure gives the same result as stepping the pressure in small steps only between 35 and 185 mmHg. Above that the
  jump lands on a second stable state with the vessels forced open (190 mmHg: flow 2.94 times control against 1.74
  when stepped); below 35 mmHg the jump closes the small arteriole before the activation can fall, while stepping
  gives a smooth curve down to 16 mmHg. Consequence for the design: every sweep (pressure, demand, capacity) is run
  by continuation from the previous state in small steps, and a result always names its starting state.
- A vessel that closes during a step is reported, never returned as numbers (the first build let non-finite values
  through in that case; being fixed).

## Added 2026-12-13: build stage 1 after review [M]

`flow_regulation/` (wall model and the seven compartments of Carlson 2008) went through an adversarial review and
three fix rounds on 2026-12-13. State at the end: 42 tests pass (about 70 s), the reviewer calls it fit to build the
network stage on.

- A curve walked with `solve(start=...)` in steps of 10, 5, 2 or 1 mmHg gives the same states to 2e-11 from 20 to
  220 mmHg for all seven mechanism combinations of Table 3. A jump from the control state can land on another branch
  (200 mmHg: 5.56 times the control flow against 2.03 stepped) or close a vessel; that is the model, not an error.
- Whether a state is steady is decided from the eigenvalues of the Jacobian at the polished root (margin
  1e-6/min(tau_d, tau_a)); an unstable root is left along its unstable eigenvectors, keeping the side the state came
  from. A closing vessel, an undecidable root and a bad input end in a clear error.
- Oscillating states are returned as Hann-weighted means over a window of at least 20 periods. Peak memory at 1,600
  oscillating vessels is about 0.4 GB.
- Known limits, accepted: within about 1e-3 dyn/cm2 of a Hopf point the solver ends in an error instead of an answer;
  a steady state of n vessels costs of the order of 20 n calls of the flow environment, which the network stage has
  to replace by a cheaper scheme.

## 3. What stands in the way on our tree [M]

Tree: `Harvard_Manual_Optic_decimated_1mfaces/netflow_largest_tree_radii2`, direct solver, the present boundary
conditions (one inflow of 9,806 nl/min, 350 outlets with fixed Murray shares).

| Quantity | Value |
|---|---|
| Pressure lost from the inlet to a tip | median 100 mmHg, 5th to 95th percentile 49 to 144, largest 145.5 |
| Where it is lost | along the trunk: the 425 segments that carry more than 20% of the inflow (46 mm, diameter 35 to 78 um median) lose 125 mmHg; no single segment more than 3.2 |
| Path length inlet to tip | median 41 mm, up to 65 mm (four to six decay lengths L0) |
| Diameters | 12 to 548 um, median 63, 5th to 95th percentile 38 to 111 |
| Wall shear stress | median 0.75 dyn/cm2, 95th percentile 28, largest 322 (the paper's control range: 1 to 260) |
| With equal pressure at all tips instead | 97% of the flow leaves through one tip near the inlet; 334 of 350 tips get less than 1% of their Murray share |

Consequences:
1. With flows fixed at the boundaries, a diameter change alters pressures only. Regulation has nothing to regulate.
   The flow model needs pressure boundary conditions and a resistance after every tip.
2. The wall model needs a positive transmural pressure in every regulating vessel. An inlet pressure of 40 mmHg (the
   papers) or about 60 mmHg leaves 84 to 97% of the nodes below any plausible outside pressure. The present control
   state cannot carry the mechanism.
3. The Arciero boundary condition as printed (one pressure at all terminal arterioles) empties the tree through one
   tip. Per-tip resistances are needed.
4. The control state decides everything else, because regulation is defined as a deviation from it.

Candidate reasons, none established [E]: the inflow is too high for this tree (rule 7 takes the velocity of the central
retinal artery); the tree is fed at more than one place or part of it is venous; the stored radii are still off (a
pressure drop scales with D^-4).

## 4. Proposed design [E]

New module `flow_regulation/` (pure Python on NumPy and SciPy, the flow solve through `netflow.simulate`), independent of the
oxygen solver, which it sees only through a function "diameters and flows in, PO2 along vessels and capillary PO2 out".

1. Flow with pressure boundaries: inlet pressure P_a, venous pressure P_v, and after every tip a fixed resistance
   R_i (capillaries and venules lumped). R_i is set once in the control state, R_i = (P_tip_cs - P_v) / Q_i_cs, so the
   control state reproduces the chosen control flows exactly.
2. Control state per vessel: D_cs = the imaged diameter, A = 0.5, D0 solved from the tension balance (as checked
   above), T_cs, tau_cs, S_meta_cs stored.
3. Regulating vessels: those whose D0 lies inside the published fit range (13 to 151 um). Wider ones keep their
   diameter. On the present tree that is about 95% of the segments.
4. Metabolic signal: S_loc along resolved vessels from the solved vessel PO2; at each tip the signal of its capillary
   territory (from the capillary blood PO2 the solver already has), with a capillary path length that has to be chosen;
   conducted upstream with L0 = 1 cm.
5. Coupling: an outer loop "oxygen solve, signals, wall relaxation with the flow recomputed at every step, repeat"
   until diameters and total flow stop changing. The flow solve is cheap, the oxygen solve is not, so the oxygen
   field is held fixed inside the wall relaxation. The papers recompute oxygen at every time step; both end in the
   same steady state if one exists and is unique, which the tests have to show.
6. Outputs: diameters, activations, flows, the three stimulus terms per vessel, and the autoregulation curve (total
   flow against P_a).

Verification ladder, in this order:
1. One vessel: D0 and the pressure-diameter curve against the formulas (active and passive).
2. Seven compartments in series (Carlson 2008): flow at 130 against 80 mmHg rises by a factor of about 5 with A fixed
   at 0.5, 1.66 with the myogenic response, 2.43 with myogenic and shear, 1.18 with all three [A]. Needs the 2008
   parameter set from the full text.
3. A small symmetric tree with compartments: plateau between about 28 and 44 mmHg at Reg = 100%, none at 0%.
4. Switch test: Reg = 0 reproduces the unregulated flow solution to rounding.
5. Our tree, once its control state is decided.

Changes to existing code: none to the oxygen solvers. A new tool, `scripts/set_end_boundaries.py`, writes pressure
boundaries with end resistances for a finished tree folder (changed on 2026-12-13 from the first plan, one extra
segment per tip in `scripts/swc_to_netflow.py`: an extra segment would be read as a vessel by the oxygen solvers, and
the segment diameters of a `_radii2` folder are measured after that script has run). The tool solves the network with
the resistances and writes the equivalent netflow boundaries; the resistances are kept in `end_boundaries.csv`. The
owner chose this end rule for the full size run on 2026-12-13 (see `docs/oxygen_modeling_notes.md`); the fixed flow
boundaries of `swc_to_netflow.py` stay as they are.

## 5. Decisions taken by the owner on 2026-12-13 (review page, all six answered)

| # | Topic | Decision |
|---|---|---|
| 1 | Control state of our tree (the blocker of section 3) | Build and verify the mechanism on reference networks first (ladder steps 1 to 4). The tree's control state is settled afterwards. Not chosen: scaling the inflow down; re-examining the tree first. |
| 2 | Metabolic signal at a tip | From our capillary territories (as in Albright 2023). Needs a capillary path length. |
| 3 | Which vessels regulate | All inside the published fit range; wider ones keep their diameter. |
| 4 | Pressures (inlet, venous, outside the wall) | Literature search for the optic nerve behind the globe, including the circle of Zinn-Haller as the owner asked. Decided by the owner on 2026-12-13 after the literature search (`docs/autoregulation_literature_pressures.md`, page `.lavish/autoregulation-pressures.html`): nominal set for a seated person, inlet 62, venous 6, outside the wall 4 mmHg; supine set of about 80 / 6 / 4 mmHg as a second case; inlet 50 mmHg as a sensitivity run (the value lamina models give the circle of Zinn-Haller; our inlet tip is 84 um wide); one outside pressure for the whole tree, not one per region. None of the three is measured in the vessels of the nerve; nearest direct values: ophthalmic artery 93/71 and ophthalmic vein 3.9 mmHg in lying monkeys (Hayreh and Edwards 1971), human orbital tissue 4.0 to 4.4 mmHg, 7 mmHg assumed behind the lamina by Guidoboni 2014. |
| 5 | Coupling to the oxygen solver | Quasi-steady outer loop (steady states only). |
| 6 | First experiments on the tree | All four: autoregulation curve over inlet pressure, response to oxygen demand, regulation capacity 0 to 100%, raised pressure outside the vessels. |

Still open after these decisions: the control state of the tree itself (after the reference networks), the three
points of section 2 not found in the retrieved texts, and the pressure values (decision 4).

## 6. Risks

- More than one steady state, or oscillation between parallel paths (the shear response feeds itself). The relaxation
  in time is kept for that reason; the tests start from several initial states.
- The metabolic term is steep: C_meta S_meta_cs is 50 to 200, so a change of a few percent in the signal saturates the
  activation [E]. Small errors in the conducted signal matter; the open point on branch points has to be settled first.
- Paths on our tree are four to six decay lengths long: tip signals barely reach the inlet region.
- Parameters come from several species and tissues (stated by the authors).
- Cost: one oxygen solve per outer iteration; the advected capillary field at 25 um takes about 2 h per solve, so
  iterations run at 50 um with the per-cell capillaries and the fine grid is a final check.

## 7. Stage 2: regulation on the two-body network (design of 2026-12-14) [M, E]

The owner asked on 2026-12-14 for oxygen fields without regulation, with it and with intermediate amounts, in two
senses: the capacity factor Reg from 0 to 100%, and the mechanisms switched on one after the other. This section is the
design the build follows. Points marked CHOSEN were decided by the lead to get the first results and are open to the
owner's correction.

### 7.1 Control state (CHOSEN; settles decision 1)

The control state is the built network `netflow_two_bodies_radii2_ends` as it stands: inlets 62 mmHg, venous 6 mmHg,
outside the wall 4 mmHg (the owner's seated set), imaged diameters, activation 0.5, end conductances c d^3 as written
by `scripts/set_end_boundaries.py`. Checked on 2026-12-14 with the fits of section 2:

- Pressures 6.4 to 62 mmHg, so the transmural pressure is positive in every segment (blocker 2 of section 3 is gone).
- The tension balance T_cs = T_pass + 0.5 T_act_max has exactly one root D0 for 9,124 of the 9,610 segments; 8,965
  (93%) lie in the fit range 13 to 151 um. D/D0 is 0.64 to 0.88 (5th to 95th percentile), median 0.75; the paper's
  own vessels have 0.76. D0: 50 to 130 um, median 84.
- No root: 468 segments, 466 of them wider than 211 um (the trunks). Several roots: 18 segments of 100 to 211 um.
- Regulating segments (decision 3): one root, D0 in 13 to 151 um, and the control state stable at fixed activation.
  All others keep their diameter. The trunks, which carry the pressure to the branches, are therefore rigid.

### 7.2 Flow

Nodes, segments, pressure inlets, and at every outlet the fixed end conductance to the venous pressure (the lumped
capillaries and venules; it does not regulate). Segment conductance as a function of its diameter with netflow's own
viscosity law at the network's hematocrit (phase separation is off in these folders, so the network is linear for
given diameters). One sparse solve gives pressures, flows and wall shear stress tau = 32 mu Q / (pi D^3). Segment
pressure: the mean of its two node pressures.

### 7.3 Wall, per segment

Stage 1 unchanged (`flow_regulation/wall.py`), with the parameter fits of section 2 evaluated at each segment's D0,
tau_d = 1 s, tau_a = 20 s, P_out = 4 mmHg. Each segment is its own vessel (the papers regulate whole vessels; our
segments are about 90 um long and their imaged diameters vary along a branch).

### 7.4 Steady states

Integration in time from a known state, as in stage 1, never a root solve. The dense Jacobian of stage 1 cannot be
used for 18,000 unknowns, so the network stage integrates with an explicit adaptive scheme and calls a state steady
when the scaled residuals are below a tolerance; stability is then implied by having been reached in time, not
proven from eigenvalues. Every curve is walked from the control state in pressure steps of at most 2 mmHg. A state
that does not settle is returned as time averages with a flag; a closing vessel ends the run with its segment named.

### 7.5 Metabolic signal (decision 2; CHOSEN details)

- Along resolved vessels: S_loc = P0 / (P0 + PO2) with P0 = 10 mmHg and the blood PO2 of the oxygen solve.
- At an outlet: the signal of its capillary territory, the integral of S_loc exp(-y / L0) over a capillary path of
  length L_C from the arteriolar end, with the saturation falling linearly from the value entering the territory to
  its mixed venous value (both from the oxygen solve) and no signal entering at the venous end, because the model
  has no venules. CHOSEN: L_C = 500 um (the placeholder of `CapillaryParams.length`); a parameter.
- Conducted upstream with L0 = 1 cm; at a branch point signal x diameter of the parent equals the sum over the
  daughters (section 2, added 2026-12-13).
- Loop with the oxygen solver (decision 5; changed on 2026-12-14 after measurements, CHOSEN). Holding the signal
  fixed during a wall relaxation did not converge (the passes swung). The signal therefore acts inside the wall
  integration through an estimate built from the last oxygen run (`flow_regulation.network.Feedback`): blood tension
  along the vessels and entering each territory fixed, venous saturation of each territory from its fixed oxygen
  uptake and its present flow, conduction exact for the present diameters. Between passes the blood data of the
  estimate move only half way towards the new oxygen run (`scripts/regulated_oxygen.py`, `--relaxation 0.5`); the loop
  ends when the largest diameter change of a pass is below 0.05%. At the end the estimate is built from the oxygen
  run of the very network that is written, so the signal is the oxygen solver's own. A rule that lets the segment
  saturations follow the flow was tried and removed (worse; see `docs/oxygen_modeling_notes.md`).
- Open: with all three mechanisms at Reg 75% and 100% the wall equations do not settle below about 44 mmHg
  (oscillation; tau_d 1 s with tau_a 20 s and 60 s, `--tau-a-s`; 200 s ran out of time). The driver ends such a case
  at the first unsettled step of the walk and reports it as not converged, without an oxygen run. The steady states
  at 50 mmHg do not depend on tau_a (checked for 20, 60 and 200 s). Limit cycles of this model family are published
  (Arciero and Secomb 2012, doi:10.1093/imammb/dqr005, found through PubMed). Decision for the owner: leave these
  runs out, report cycle averages, or solve the steady equations directly (Newton) to follow the steady branch.
- The control value of the signal comes from the oxygen solve of the control state.
- Expected weakness: the papers' signal is dominated by the venules, which this model lacks.

### 7.6 Oxygen runs (CHOSEN)

Capillary territories are sized by the tip flow, so a run with more flow would supply more tissue at about the same
PO2 and a comparison between regulation cases would show volumes, not tensions. All runs of the comparison therefore
take their territories (cell sets and exchange conductances) from the oxygen run of the control state; only the blood
flow into each territory is the case's own. This is a new option of the oxygen runner.

### 7.7 The cases

| Case | Meaning |
|---|---|
| rigid | diameters fixed at the control state (the runs of 2026-12-13) |
| Reg 0% | activation fixed at 0.5, diameters follow the pressure passively (the papers' "no regulation") |
| myogenic | myogenic response only, Reg 100% |
| myogenic + shear | both, Reg 100% |
| all three | myogenic, shear and metabolic, Reg 100% (needs the loop with the oxygen solver) |
| Reg 25, 50, 75% | all three mechanisms at reduced capacity |

Each at inlet pressures between 40 and 80 mmHg around the control value 62. "Rigid" and "Reg 0%" are two different
meanings of "without regulation"; both are shown.
