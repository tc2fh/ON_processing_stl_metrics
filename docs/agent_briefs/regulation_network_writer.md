# Brief: writer for flow regulation on a branching network (stage 2, 2026-12-14)

Read first, in this order:
1. `docs/agent_briefs/COMMON.md` (environment, code style, reporting; binding).
2. `docs/autoregulation_spec.md`, section 2 (the mechanism and its parameter table) and section 7 (the design you
   build; binding where it is specific).
3. `flow_regulation/wall.py` and `flow_regulation/compartments.py` (stage 1, reviewed; you reuse the wall functions
   and do not change them).
4. `scripts/set_end_boundaries.py` (module docstring and `potentials`): how the input folder was written, what
   `end_boundaries.csv` and `end_boundaries.json` hold, and how a solved network is written back as equivalent netflow
   boundaries with a self-check.

Your scratch folder: `C:\Users\Tien\AppData\Local\Temp\claude\s\632240384376\scratchpad\regulation_network_writer\`.

Hard limits: lint only files you created or changed. Never touch `scripts/skeletonize_stl_metrics.py` or the owner's
untracked files (`scripts/decimate_stl.py`, `export_largest_components_html.py`, `export_top_trees_by_nodes.py`,
`preview_component_skeletons.py`, `process_stl.py`, `visualize_top_bodies_skeleton_hover.py`,
`visualize_tree_node_overlays.py`, `mesh_skeletonization_pyvista_clean.py`). Do not change `flow_regulation/wall.py`,
`flow_regulation/compartments.py`, `scripts/set_end_boundaries.py`, `oxygen_field/` or `scripts/oxygen_whole_tree.py`
(another writer is changing the last two). Existing data folders are read only; write new networks only into your
scratch folder. Keep local runs short (a few minutes each, `OMP_NUM_THREADS=2`): the long runs happen on the cluster
later and are not your task.

## What you build

1. `flow_regulation/network.py` and its exports in `flow_regulation/__init__.py`.
2. `scripts/regulate_network.py`, a command-line tool.
3. `tests/test_regulation_network.py`.

### Input

A folder written by `scripts/set_end_boundaries.py`, for example
`Harvard_Manual_Optic_decimated_1mfaces/netflow_two_bodies_radii2_ends` (9,610 segments, 2 inlets at 62 mmHg, 405
outlets, each with an end conductance to the venous pressure 6 mmHg; a forest of two trees). The folder as written is
the control state.

### `flow_regulation/network.py`

Keep the number of functions small. A workable shape (you may regroup if it gets simpler):

- `control_state(folder, p_out_mmhg=4.0)`: reads the folder and returns one frozen dataclass with everything the
  other functions need: segment end nodes, lengths, control diameters, the conductance law, inlet nodes and their
  control pressure, outlet nodes with end conductances, venous pressure, the control solution (node pressures, segment
  pressures, flows, shear stress), D0 per segment, the mask of regulating segments, and the `Wall` and `Control` of the
  regulating segments.
  - Segment conductance for any diameter must reproduce netflow's own (`netflow.simulate(...).cond`) for that diameter:
    find out how netflow computes the apparent viscosity for these folders (hematocrit from the files, phase separation
    off; `set_end_boundaries.py` refuses folders with phase separation on, do the same) and either call it or
    reimplement the law. Test: random diameters between 5 and 700 um, relative difference to netflow's `cond` below
    1e-9.
  - Segment pressure = mean of its two node pressures. Shear stress tau = 32 mu Q / (pi D^3) with the same viscosity.
  - D0: the root of T_cs = T_pass(D_cs; D0) + 0.5 T_act_max(D_cs; D0) with T_cs = (P_cs - P_out) D_cs / 2 and the
    fits of spec section 2 (D0 in um: C_pass = 1.67 D0 dyn/cm, C'_pass = -0.027 D0 + 12.52, C_act = 1.30 D0^1.48
    dyn/cm, C'_act = -0.00146 D0 + 1.13, C''_act = -0.00146 D0 + 0.308, C_myo = 1.37 / D0 cm/dyn, C_shear = 0.0258
    cm2/dyn, C_meta = 1000 per cm). Search D0 from 5 to 205 um. A segment regulates if and only if it has exactly one
    root there, the root lies in 13 to 151 um, and the control state is stable at fixed activation (Laplace tension
    minus wall tension falls with rising diameter). All other segments keep their control diameter for ever.
    `c_tone` is set so that S_tone = 0 in the control state.
    Reference numbers from the lead's own probe of the real folder (P_out 4 mmHg): one root 9,124 segments, none 468,
    several 18; 8,965 roots inside 13 to 151 um; 11 control states unstable at fixed activation among the segments
    with a root; D/D0 5th, 50th, 95th percentile 0.64, 0.75, 0.88. Your numbers should come out close; report them.
- `solve(control, inlet_pressure_mmhg, *, active=MECHANISMS, reg=1.0, s_meta=None, start=None, ...)`: the steady state
  at one inlet pressure (the same pressure at every inlet), reached by integrating the wall equations in time
  (tau_d = 1 s, tau_a = 20 s, as arguments) from `start` (a state returned by an earlier call; default: the control
  state). `s_meta`: metabolic signal per regulating segment, held fixed during the call (default: the control values,
  which makes the metabolic term zero). Returns a frozen dataclass with diameters and activations of all segments
  (control diameter and 0.5 where a segment does not regulate), node pressures, segment pressures, flows, shear
  stress, the inflow per inlet, the largest scaled residuals, a `steady` flag and the model time integrated.
  - Use `wall.rates`, `wall.activation_target` and `wall.wall_tension`; do not copy their formulas.
  - Stage 1's `relax` builds a dense Jacobian of all unknowns and cannot be used for 18,000 of them. Integrate
    y = (ln(D / D_cs), A) of the regulating segments with an explicit adaptive scheme (no Jacobian), every right-hand
    side evaluation being one sparse flow solve. Factor in the cost: the real network must reach a steady state for a
    pressure step of 2 mmHg in a few minutes on one core. Measure and report evaluations and seconds per step.
  - Steady: both scaled residuals (|T - T_total| / T_cs and |A_total - A|, largest over the segments) below a
    tolerance (argument, default 1e-7) at the end of a window. State in the docstring that stability is implied by the
    time integration and is not proven from eigenvalues.
  - Not settling within the allowed model time: return `steady=False` with the time averages over the last window
    (Hann weighted as in stage 1) and the largest peak-to-peak amplitude of D / D_cs, never silently.
  - A segment whose diameter falls below 1e-3 of its control value: RuntimeError naming the segment and the time.
    Non-finite values anywhere: RuntimeError.
- `walk(control, pressures, **solve arguments)` or an argument of `solve`: go from the control pressure to a target
  pressure in steps of at most 2 mmHg (argument), each started from the previous state, and return the states at the
  requested pressures. A curve over pressure is always walked; say so in the docstring.
- `metabolic_signal(control, diameters, segment_po2, tip_po2_in, tip_po2_venous, capillary_length_um=500.0, ...)`:
  the conducted signal per segment of spec 7.5.
  - S_loc = P0 / (P0 + PO2), P0 = 10 mmHg, constant along a segment at its blood PO2 (`segment_po2`, mmHg).
  - Upstream means against the control flow direction (the networks are forests fed at the inlets; assert that no
    flow direction differs from the control state where it matters, and say what happens if one does).
  - Signal at the upstream end of a piece of length L whose downstream end receives S_down:
    S_up = S_down exp(-L / L0) + integral over the piece of S_loc exp(-y / L0) dy, y measured from the upstream end,
    L0 = 1 cm. The value of a segment is its length average as in spec section 2, item 6.
  - Branch point: S_parent D_parent = sum over the daughters of S_daughter D_daughter (current diameters).
  - Outlet: the signal of the capillary path, the same integral over a path of length L_C on which the oxygen
    saturation falls linearly from S(tip_po2_in) to S(tip_po2_venous) (Hill curve, P50 and exponent as arguments with
    the defaults of `scripts/oxygen_defaults.py`: read them there, do not retype them), and nothing enters at the
    venous end. An outlet without values (NaN: no territory) uses its entering tension for the whole path.
  - Lengths in cm inside the signal, so that the signal has the unit cm and C_meta = 1000 per cm.
  - Must be fast enough to be called a few times per oxygen solve (not inside the wall relaxation).
- `write_network(control, state, folder, ...)`: write a tree folder that the existing tools read: `Network.dat` with
  the state's diameters and the equivalent netflow boundaries (inlets as pressure boundaries at the state's inlet
  pressure, outlets as flow boundaries equal to the flows through the end conductances), `RheolParams.dat` and
  `ContourParams.dat` copied, `regulation.json` (inlet pressure, mechanisms, reg, steady flag, residuals, inflow per
  inlet, counts of regulating segments, source folder) and `regulation.segments.csv` (segment id, control diameter,
  diameter, activation, pressure, flow, shear stress, regulating 0/1, D0; repr floats). Same self-check as
  `set_end_boundaries.py`: netflow on the written folder must give the state's node pressures (largest difference
  below 1e-6 of the pressure difference inlet minus venous), else RuntimeError and no folder left behind. Refuse to
  write into an existing folder.

### `scripts/regulate_network.py`

`python -m scripts.regulate_network TREE --output-dir OUT --inlet-pressure-mmhg P [--mechanisms myogenic,shear]
[--reg 1.0] [--pressure-step-mmhg 2] [--outside-pressure-mmhg 4] [--start STATE.npz] [--save-state STATE.npz]
[--oxygen RUN.npz --control-oxygen CONTROL.npz [--capillary-length-um 500]]`

- Without `--oxygen` the metabolic term is at its control value (so `metabolic` in `--mechanisms` is an error then,
  one line).
- With `--oxygen` and `--control-oxygen` (files written by `scripts/oxygen_whole_tree.py`; they hold `segment_po2`,
  `tip_node`, `tip_po2_in`, `tip_po2_venous`; read its module docstring): the control signal comes from the control
  run with the control diameters, the signal of this call from RUN with the diameters of `--start`.
- No special word for the passive wall: `--reg 0` is it.
- `--start` / `--save-state`: the state arrays, so that a later call continues a walk (the outer loop with the oxygen
  solver will call this tool or the functions repeatedly; that loop is NOT your task).
- One-line errors for bad input (exit code 2), a printed summary line with inflow per inlet relative to control.

### Tests (`tests/test_regulation_network.py`, fast: the whole file under about two minutes)

Use small synthetic forests written with the existing tools into `tmp_path` (look at
`tests/test_set_end_boundaries.py` for how such folders are made). At least:

1. Conductance law against netflow for random diameters (above).
2. Control state: at the control pressure, for every combination of mechanisms and reg in (0, 0.5, 1), `solve`
   returns the control state (diameters to 1e-9 relative) and flows equal to the folder's.
3. Agreement with stage 1: on small networks (3 to 15 segments, chains and branching trees) the same steady state as
   `wall.relax` driven by your flow environment, to 1e-6 relative in diameters, for each mechanism combination, at
   pressures above and below control.
4. Walk independence: steps of 2, 1 and 0.5 mmHg give the same states.
5. Reg = 0: activations stay 0.5 and the diameters satisfy the passive tension balance at the new pressures.
6. Direction of the responses on a small tree, each term alone: derive the expected sign from the equations, state
   it in the test's docstring and test it (for example: with the myogenic response alone the flow at a raised
   inlet pressure is closer to control than with reg = 0; a raised metabolic signal dilates).
7. `metabolic_signal`: an unbranched chain with uniform PO2 against the closed form; a branch point conserves
   signal x diameter; the outlet integral against direct quadrature; NaN tip values handled as specified.
8. `write_network`: netflow on the written folder reproduces the state; the folder is readable by
   `scripts.oxygen_whole_tree` conventions (Network.dat and RheolParams.dat present, same node and segment names and
   order as the input); refusal of an existing folder; no folder left after a failed self-check.
9. Errors: phase separation on, missing end_boundaries.csv, a closing vessel (construct one), bad CLI options.

### Run on the real folder (report the numbers; outputs only in your scratch folder)

1. `control_state` counts as listed above, and seconds needed.
2. Mechanisms myogenic + shear, reg 1, at 50 and 80 mmHg (walked): inflow per inlet relative to control, range of
   D / D_cs and of the activations, steady or not, evaluations and seconds. The same with reg 0 and with myogenic
   only.
3. Whether any segment closes or any state fails to settle between 40 and 80 mmHg, and where.

If something in this brief turns out to be wrong or impossible, say so plainly in the report with the evidence
instead of working around it silently.
