# Spec: whole-field oxygen solver on a uniform grid (GPU)

Status: decisions A to H taken by the project owner on 2026-11-16 (see `docs/oxygen_modeling_notes.md`).
This is the current main effort of the project. Written 2026-11-16.

## Goal

Compute steady-state oxygen tension in the tissue around the whole solved vessel tree (largest tree: 7,785 segments,
24.7 x 9.6 x 7.2 mm, diameters 12 to 805 um) and in the blood along it, with the same physics as Secomb's Green's
function code (`GreensV4_GPU/`), so that the two can be compared where the Green's method can run.
The Green's method costs time proportional to the square of the number of tissue points (37 to 58 s per iteration at
0.93 million points on the RTX 5090); a grid method costs time proportional to the number of points.

## Physics (identical to GreensV4_GPU unless stated)

All symbols, default values and units are those of `GreensV4_GPU/SoluteParams.dat` and `IntravascRes.dat`, read through
`greens.SoluteParams` and `greens.Resistance` so there is one source of parameters.

- Tissue: `D alpha * laplacian(P) = M0 * P / (P + Km)` in every tissue cell (`tissrate.cpp.dat`: Michaelis-Menten with
  `P` clipped at zero), `D alpha = diff`, `M0 = tissparam[0]`, `Km = tissparam[1]`.
- Blood: convective oxygen flux along a segment `f = q * C(P, Hd)`, with `C = cs * Hd * S(P) + alphab * P` and the Hill
  curve `S(P) = P^n / (P^n + P50^n)`, including upstream's linear extensions below `plow` and above `phigh`
  (`blood.cpp`, `input.cpp` lines 104 to 106, function `bloodconc`). At a junction the outgoing oxygen tension is the
  flow-weighted mix of the incoming fluxes (`convect.cpp`).
- Wall exchange: oxygen leaving a vessel per unit length is `(P_blood - P_wall) / K(d)`, `K` from the intravascular
  resistance table by linear interpolation in diameter, held at the first and last table values outside the table
  (`greens.cpp` lines 242 to 250, where it is `gamma1`). The writer must derive the exact unit conversions from
  `greens.cpp` (`fac`, `flowfac`, `gamma1 / ds`) and state them in the code.
- Flow `q` and hematocrit `Hd` per segment come from `netflow.simulate` (`FlowResult`); segments that do not flow carry
  no oxygen and exchange none.
- Inlet: every inflow boundary node of the whole tree carries the inlet oxygen tension (one value, default 80 mmHg,
  a placeholder). No per-box inlet assumption exists any more.

Deliberate differences from the Green's method (each must be listed in the module docstring):

1. Domain: the whole bounding box of the network plus a margin is tissue (owner decision D); no flux crosses the box
   faces. The Green's method uses an infinite domain with tissue inside a hull around the vessels.
2. Wide vessels are resolved: cells inside a lumen are blood, not tissue (owner decision B).
3. No capillary supply term yet (owner decision E); the tissue equation must be written so that a term
   `k_cap * (P_cap - P)` per cell can be switched on later without restructuring.

## Discretization

- Uniform Cartesian grid, cell size `h` (50 um first, then 25 and 20 um), cell-centered finite volumes, 7-point
  stencil, homogeneous Neumann condition on the box faces. Axis order and origin documented; results are returned in
  the network's x, y, z coordinates.
- Vessel coupling, hybrid by diameter (switch at `d = switch_factor * h`, default 2, a parameter):
  - Resolved vessel (wide): cells whose center lies inside the lumen are lumen cells. Each tissue cell face that
    touches a lumen cell is a wall face carrying a Robin flux `(P_blood - P_cell_side) / R`. Because a voxelized
    cylinder has more face area than the true wall, the wall faces of a segment are weighted so that their total area
    equals the true wall area `pi * d * length` of that segment. The blood value of a wall face is that of the 1D
    blood solution at the nearest axial position of its segment.
  - Line source (thin): the vessel exchanges with the cells it passes through, distributed along its length, with a
    correction that relates the cell value to the wall value (the cell average is not the wall value when the vessel is
    thinner than a cell). Use a published scheme, cite it in the code, and verify it against the analytic solution
    (candidates: the distributed-kernel method of Koch, Schneider, Helmig and Jenny, J. Comput. Phys. 2020, or a
    Peaceman-type well correction).
  - The two treatments must agree at the switch: a vessel just above and just below the switch diameter gives nearly
    the same uptake (test).
- Blood: one pass over the nodes in flow order (topological order of the directed flow graph, not only trees),
  integrating the oxygen flux along each segment with the current wall fluxes, as `convect.cpp` does. Segment
  sub-division for the blood profile is independent of the grid (`max_length`, default equal to `h`).

## Solver

- Outer iteration couples blood and tissue (and the nonlinear consumption): Newton or Picard linearization of the
  Michaelis-Menten term, blood pass, tissue solve, under-relaxation if needed. Convergence: relative change of tissue
  and blood oxygen tension below a tolerance AND oxygen mass balance (oxygen leaving the blood equals oxygen consumed)
  within a stated tolerance. A run that does not converge is reported as not converged, never as a result.
- Linear solver: matrix-free conjugate gradients preconditioned by geometric multigrid V-cycles, on the GPU with CuPy;
  the same code must run on NumPy (CPU) for tests on machines without a GPU. The writer decides float32 or float64 per
  level from measured accuracy and memory, and reports it.
- Robust in hypoxia: oxygen tension must stay non-negative (the consumption law goes to zero at zero), and the solver
  must converge on the real tree at the brain default consumption even though large regions are hypoxic there.
- Memory and time are measured, not estimated: report peak GPU memory and wall time at each resolution.

## Code layout and API

A small pure-Python package in the repo (suggested `oxygen_field/`, importable from the repo root like `scripts`),
with as few functions as possible, each with a brief docstring (purpose, typed arguments, outputs) and each file
starting with a brief overview. Suggested split: physics (blood curve, resistance, consumption; validated against
`greens` on single calls), vessel-to-grid coupling, blood pass, solver with the public entry point:

`solve(network, flow_result, params=greens.SoluteParams(), resistance=greens.Resistance(), spacing=50.0,
inlet_po2=80.0, margin=..., device="gpu" | "cpu", ...) -> FieldResult`

`FieldResult`: tissue oxygen tension as a 3D array (NaN in lumen cells), grid origin and spacing, lumen mask, blood
oxygen tension along every segment (per vessel point with positions, and per-segment means), wall flux per segment,
total uptake and consumption, mass balance error, converged flag, iteration counts, residual history, timings.

Dependencies: CuPy for the installed CUDA 13.5 (the writer looks up the right wheel and adds it to an optional
dependency group so that a machine without a GPU can still install and run the CPU path).

## Validation ladder (owner decision H) and milestones

1. Analytic: single straight vessel in a cylinder of tissue (Krogh cylinder; with zero-order consumption there is a
   closed-form radial profile, with constant blood value and without axial variation first, then with blood depletion
   along the vessel). Check both coupling treatments at several ratios of vessel diameter to cell size, convergence
   under grid refinement, the switch-over, and mass balance.
2. Green's sample network (`GreensV4_GPU/network.dat`, capillary scale, converges with the default parameters):
   compare tissue field, vessel oxygen tension and total uptake with `greens.simulate`, with a grid refinement study.
   The domains differ (hull in an infinite domain against a closed box), so state what is compared and why.
3. Boxes from our tree (`scripts/netflow_to_greens.py::cut_box`) at a consumption where the Green's method converges
   (0.1 times the default). Differences are expected near thick vessels and box faces; compare interiors and say how
   large the differences are and where.
4. Whole field at 50 um on the largest tree: converged, mass balance, timing and memory; then 25 um and 20 um and
   agreement between resolutions; a patch cut from the whole-field result against the same patch solved alone.

Milestone A = steps 1 and 2 (core solver correct). Milestone B = steps 3 and 4 at 50 um. Milestone C = 25 and 20 um.
Viewer integration (whole-field layers in the Oxygen panel) follows milestone B.

## Measured accuracy and known artifacts (as built, 2026-11-17)

- Resolved vessels (2 to 3.5 cells per diameter), first-order consumption against the Bessel solution, 120 random
  orientations and offsets per case (d/h 2.2, 2.5, 3.0; decay length 0.5, 1, 3 cells; 10 um cells; seeds 6 to 125;
  `tests/test_oxygen_field.py::test_resolved_vessel_random_orientation_scan`): central range (5th to 95th percentile)
  0.956 to 1.087, mean 0.997 to 1.026, worst case 0.903 to 1.178. The upper tail (1.125 to 1.178) occurs at d/h 2.2
  and 2.5 with decay 0.5 and 1 cells, mostly for vessels within a few degrees of a coordinate plane. Thin vessels
  (d < 2 h): within 3.3 percent in the sweep through the switch. The model was not tuned to shrink the tail.
- Tissue above blood: the ring coupling of thin vessels next to wide ones puts a few cells above the highest blood
  tension (`FieldResult.overshoot`, a warning above 1 mmHg). Real tree at 50 um: 1.18 mmHg in 1 of 17.9 million
  cells (default parameters, inlet 80) and 6.33 mmHg in 6 cells (human parameters, inlet 75; worst cell 9.4 mmHg
  above the nearest blood piece). The coupling was not changed to remove it.
- Hypoxic tissue (decay length below 0.5 cells): vessels read too much uptake (thin up to 2.5 percent, resolved 1.5
  percent on average and up to 4.5 percent at 50 um; thin 6 to 8 and resolved up to 11 percent at 100 um); the solver
  warns.
- `Blood`: the content is continuous at 0.1 and 5 P50, the slope only at 5 P50 (at 0.1 P50 it jumps by a factor of
  2.3 to 2.4, as upstream).

## Consumption only near vessels (`tissue_distance`, owner decision of 2026-11-17)

`solve(..., tissue_distance=d)` lets only the cells within d of a vessel wall consume oxygen (`oxygen_field.tissue_mask`,
exported so that the FFT Green's solver builds the identical point set); the rest of the box stays active, diffusing
and without consumption (`FieldResult.tissue` marks the consuming cells; `po2` elsewhere must be excluded from
tissue statistics). `None` is the whole box and is reproduced exactly by a very large distance. Whole real tree at 50
um, human parameters, 100, 150, 250 um and none: 0.36, 0.60, 1.13 and 17.9 million consuming cells, uptake 9.57,
10.38, 10.44 and 10.44e-6 cm3 O2/s, blood inflow per mask volume 34.7, 20.9, 11.1 and 0.70 ml/100 ml/min.

## Out of scope for now

- The nerve region as a separate tissue (owner roadmap, see `docs/oxygen_modeling_notes.md`).
- Capillary supply term (designed in, switched off).
- Adaptive grids and other frameworks (a comparison is being prepared separately).
- Solutes other than oxygen, time dependence.

## Open points the writer must report back on, not decide silently

- Which line-source correction was used and how well it matches the analytic solution.
- The margin around the network bounding box and its effect on the result.
- Whether float32 is accurate enough at 20 um.
- Any parameter of the Green's code whose meaning or unit was ambiguous.
