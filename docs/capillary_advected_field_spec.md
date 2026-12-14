# Short spec: capillary blood oxygen as an advected field (for a later decision)

Status: BUILT 2026-11-29 (approved by the owner the same day, page `.lavish/capillary-advected-field-spec.html`),
reviewed twice (adversarial review with planted-bug checks, a fix round, a re-review).
Code: `oxygen_field/advection.py`, `CapillaryParams(advected=True)`, runner option `--advected`; tests
`tests/test_oxygen_advected.py`. Written on 2026-11-19 at the project owner's request, to decide whether to go beyond
the per-cell capillary balance of `docs/capillary_territories_spec.md`. Literature: section 11 of
`docs/oxygen_literature_notes.md`. The sections "Model" to "How to decide" are the original text; what was built and
measured is in "As built" at the end.

## What it would add
The per-cell balance gives every territory cell its own share of arterial-level blood. Two things can then never
appear: (1) oxygen picked up by capillary blood beside a large vessel and released further downstream (measured in
muscle: Ellsworth & Pittman 1990; simulated: Secomb & Hsu 1994); (2) low oxygen at the far end of a territory, where
real capillary blood arrives already depleted. An advected field has both, because blood passes from cell to cell.

## Model
Two more fields on the same grid, inside the territories:
1. Capillary blood flow. A pressure-like potential phi with Darcy flow v = -kappa grad(phi): each tip is a source of
   its flow Q_i (spread over the cells next to the tip), and every territory cell is a venous sink s_c. Two choices
   of sink decide the flow pattern and must be chosen by the owner:
   a. uniform sink s_c = Q_i / V_i in the tip's own territory (blood drains everywhere, as Fritz et al. 2022; flow
      decays away from the tip; mean path about half the territory radius);
   b. sink only in the outer shell of the territory (blood crosses the whole territory first: the longest paths and
      the strongest gradients).
   kappa is uniform, so only the pattern matters, not its value. One symmetric positive definite solve per run with
   the existing multigrid; no-flow condition on lumen cells and at territory borders (or one global solve with all
   tips, to be decided with a test of how much blood crosses borders).
2. Capillary blood oxygen content c_b(x), carried by that flow, first-order upwind:
   div(v C(P_b)) = -k_L rho_L (P_b - P_c) - s C(P_b) + (source at the tip at the tip's blood content).
   The tissue equation gets + k_L rho_L (P_b - P_c) per cell, as now. The upwind system is triangular along the flow
   (cells ordered by decreasing phi), so it is solved by one sweep per outer iteration, like the blood pass of the
   resolved vessels, with the same exact exponential step per cell.
Oxygen conservation: tip inflow = venous outflow (sum of s C) + tissue uptake, to rounding.

## What is assumed and cannot be checked from our data
- The direction of capillary flow. The imaging has no capillaries and no veins; the pattern follows entirely from the
  sink rule above.
- Isotropic, uniform capillary permeability (white matter capillaries run mostly along the fibres).
- Published warnings: a continuum capillary bed beside a resolved vessel overstates how fast the vessel's efflux
  grows with perfusion (Hsu & Secomb 1992), and plug-flow models overstate gradients against full 3-D (Beard &
  Bassingthwaighte 2001). No validation against resolved capillaries for oxygen was found for any homogenized model.

## Cost and risk
- New: a Darcy solve with sources and sinks, an ordering and sweep for the upwind transport on up to a million cells
  (GPU-friendly only if done in levels, like the blood pass), new result fields, tests (a 1-D channel against the
  exact plug-flow solution; conservation; the per-cell model recovered when the sink is uniform and transport between
  cells is switched off), an adversarial review.
- Estimate: two to three build and review rounds. The grid at 50 um has first-order numerical diffusion of about half
  a cell per cell crossed, which smooths exactly the gradients this model is meant to show; a 25 um grid would be
  the working resolution, which needs the cluster for the whole tree.

## How to decide
Run the per-cell model first. If, with it, (a) the oxygen taken up by cells beside vessels and lost to the vein is a
small share of the capillary uptake, and (b) the owner does not need predictions of hypoxia inside territories, this
model adds little. If intra-territory hypoxia is the question of interest, the alternative to compare against is
generated capillary networks (Koeppl, Vidotto, Wohlmuth 2020; Smith et al. 2019), which resolve what this model
assumes.

## As built (2026-11-29)

### Owner decisions (2026-11-29)
- Build it. Sink rule a, the uniform sink (s_c = Q_i / held_i in the tip's own territory). Rule b (outer shell) is not
  built; the sink is set on one marked line of `fixed_flow`, where a second rule would go.
- Flow domain: test first how much blood crosses territory borders, per territory if under about 5% of tip flow,
  else global. Result below: GLOBAL.

### Border-crossing measurement (real tree, 50 um, before building)
One global Darcy solve over all territory cells (sources spread over the 8 nearest cells of each territory, uniform
sink), then a tracer per tip through the upwind flow: the fraction of each tip's blood that drains in a sink OUTSIDE
its own territory.
- Without nerve regions: median 13.0%, 95th percentile 55.5%, largest 85.7%, flow-weighted total 17.9%.
- With the nerve regions (territory block "nerve"): median 14.5%, 95th percentile 61.5%, largest 84.7%, total 20.3%.
- The gross outflow across the border (blood that leaves and may come back) is larger still: median 31%, flow-weighted
  53%.
Far above 5%, so one global solve: blood of different tips mixes, and its hematocrit is carried as well.
Fragmentation: 0.66% of territory cells (1.96% with regions) are not face-connected to their tip's source cells
within their own territory (so a per-territory solve would also have had unfed pieces), but within the union of all
territories only 6 cells (8 with regions) are cut off from every source.

### Model as built (`oxygen_field/advection.py`)
- Sources: tip i injects Q_i in equal shares into its SOURCE_CELLS = 8 nearest territory cells (the first cells of
  the grown order). Sinks: s_c = Q_i / held_i per cell of territory i, scaled per connected component of territory
  cells so that each component balances exactly (factors 1.0000 to 1.0002 on the real tree); a component without a
  source gets no blood (its cells still consume; warning).
- Darcy potential with unit permeability and unit face weights on the open faces (between any two face-adjacent
  territory cells); lumen, non-territory and blocked cells are no-flow. The singular Neumann system is made
  nonsingular without changing its solution by a diagonal of 1 at one cell per component, and solved with the
  existing multigrid-preconditioned CG to a relative residual of 1e-12 (FLOW_MAXIT 5000 iterations). Real tree at
  50 um: 397 iterations (399 with regions), residual 9.5e-13, the same with the float32 preconditioner.
- Faces with a flow become edges from high to low potential (acyclic); cells are swept in levels of the longest
  upwind path (302 levels at 50 um, 425 with regions). Throughput T_c = source + inflow; the effective sink
  T_c - outflow replaces the balanced one, so blood volume and oxygen are conserved to rounding whatever the
  residual (largest relative deviation from the balanced sink 1.7e-6 on the real tree). Edges leaving a cell without
  blood (only possible after an inexact solve) are dropped; a clearly negative effective sink raises.
- Hematocrit: flow-weighted mix of the incoming blood, swept once.
- Oxygen per outer iteration: entering content = mix of the source blood (the tip's arriving content) and the
  upwind cells' leaving blood; the blood then passes the cell as plug flow T_c dC/ds = -g_c (P_b - P_c) with
  g_c = G_i / held_i, 16 exact exponential pieces (`BloodPass.relax_pieces`); U_c = F_in - T_c C_out goes to the tissue.
  Tissue coupling, linearization and relaxation as in the per-cell model; the slope is
  A_c = g_c (1 - exp(-z)) / z with z = g_c / (T_c C'(P_out)) (the secant named in the first design was off by up to
  about 40 times for z >= 3; the slope only affects the convergence rate, not the fixed point). The change of the
  cell blood tension enters the stopping test.
- Results: `FieldResult.capillary_po2` (blood tension leaving each territory cell), `capillary_flow` (residual,
  deviation, unfed cells, levels); `tip_po2_venous` is the tension of the mixed blood that drains in the tip's own
  cells. With `advected=False` (the default) the results are bit-for-bit those of the per-cell model (checked against
  git HEAD on 396 result fields). Shape "balls" (overlapping territories) is rejected.

### Results on the real tree at 50 um (nerve regions, defaults, local GPU): per-cell against advected
- Converged both: 13 against 31 outer iterations; 46 s against 346 s (of which 242 s are the capillary sweeps, about
  7.8 s per sweep on the CPU).
- Extraction 0.544 against 0.511; capillary uptake 2.339e-5 against 2.166e-5 cm3 O2/s (7.4% less); vessel uptake
  8.10e-6 against 7.90e-6; consumption 3.150e-5 against 2.956e-5.
- Tissue PO2 (consuming cells outside the nerve): mean 20.7 against 20.2 mmHg, median 21.3 against 18.8, 5th
  percentile 4.5 against 3.3, below 10 mmHg 13.1% against 25.0%.
- Territory cells: mean 23.3 against 23.1 mmHg, but 5th percentile 16.2 against 6.9 and below 10 mmHg 0.0% against
  13.2%: the advected field produces the hypoxic far ends of territories that the per-cell model cannot have. Cell
  by cell (advected minus per-cell) the territory tension changes by -12.9 mmHg at the 5th and +13.3 at the 95th
  percentile, mean -0.4.
- Share of the capillary uptake that moved between cells (half the sum of |dU_c| over the per-cell capillary uptake):
  18.7%. Cells that load their blood (negative uptake) take back 1.8% of the capillary uptake in the advected field
  against 0.1% per cell: oxygen picked up beside vessels and carried downstream now appears.
- Capillary blood: mean 26.8 mmHg, 5th percentile 7.5, 10.0% of the cells below 10 mmHg. The fall from the tension
  entering the cell's own tip to the tension leaving the cell: median 21.0 mmHg, 95th percentile 44.6, largest 64.9.
- Venous tension (flow-weighted over the tips) 24.2 against 25.6 mmHg.
- Without nerve regions (writer's run, same code before the review fixes, which do not change results): extraction
  0.579 against 0.542, territory 5th percentile 16.1 against 6.7 mmHg, below 10 mmHg 0.004% against 14.3%.

### Known limits (state with every result)
- Numerical diffusion: first-order upwind with full mixing of the incoming blood in every cell smears the blood
  tension by about half a cell per cell crossed. A territory at 50 um is about 8 cells in radius, so the paths are 5
  to 20 cells and the gradients along them, which are the point of this model, are visibly smoothed at 50 um; 25 um
  is the working resolution (cluster), and the 50 against 25 um comparison is the check.
- The flow pattern follows entirely from the assumed sink rule and an isotropic permeability; capillaries and veins
  are not imaged. The 8 source cells are a choice (no source in the literature).
- Plug-flow models overstate gradients against full 3-D (Beard and Bassingthwaighte 2001); a continuum bed beside a
  resolved vessel overstates the growth of its efflux with perfusion (Hsu and Secomb 1992). No validation against
  resolved capillaries exists for any homogenized model.
- Cost: the CPU sweep is about 8 s per outer iteration at 50 um and the run needs about twice the outer iterations
  of the per-cell model; at 25 um (about 7.2 million territory cells) expect roughly 1 to 2 minutes per sweep
  (estimate). A GPU kernel per level could cut this (not built).

### 25 um runs (cluster, prepared 2026-11-29; R = Harvard_Manual_Optic_decimated_1mfaces/nerve_regions.npz)
    python -m scripts.oxygen_whole_tree OUT/rcell50.npz --capillary --regions R
    python -m scripts.oxygen_whole_tree OUT/radv50.npz --capillary --advected --regions R
    python -m scripts.oxygen_whole_tree OUT/rcell25.npz --spacing 25 --float32 --box-like OUT/rcell50.npz --capillary --regions R
    python -m scripts.oxygen_whole_tree OUT/radv25.npz --spacing 25 --float32 --box-like OUT/radv50.npz --capillary --advected --regions R
    python -m scripts.oxygen_whole_tree --compare OUT/rcell25.npz OUT/radv25.npz
and the same four without `--regions`. Submitted by the lead on 2026-11-29 (results/run1129).

### Results at 25 um (cluster, 2026-11-29; `results/run1129`, fetched to `cluster_results/`)
All eight solves converged. Float32 at 25 um; the Darcy residual stays at 9.5e-13 to 9.7e-13 (largest deviation from
the balanced sink 4.1e-5). Unfed territory cells: 44 of 7.18 million with regions, 59 without.

With nerve regions, advected field, 50 against 25 um (grid check of the new model):
- Capillary uptake 2.166e-5 against 2.163e-5 cm3 O2/s (0.1%), vessel uptake 7.90e-6 against 7.92e-6, extraction 0.5109
  against 0.5107, outer iterations 31 against 35.
- Blood tension per segment: flow-weighted mean difference 0.088 mmHg, worst segment +1.70 mmHg.
- Tissue outside the nerve below 10 mmHg 25.0% against 26.8%; territory cells below 10 mmHg 13.2% against 15.4%,
  5th percentile 6.9 against 6.2 mmHg; capillary blood 5th percentile 7.5 against 6.8 mmHg. Cell by cell (block means
  of the fine grid against the coarse cells): mean absolute difference 0.24 mmHg, rms 0.62.
- So the hypoxic far ends are not an artefact of the first-order upwind smoothing at 50 um: halving the grid makes
  them slightly larger, and the totals do not move.

With nerve regions at 25 um, per-cell against advected (the physical difference between the two models):
- Capillary uptake 2.367e-5 against 2.163e-5 cm3 O2/s (8.6% less), extraction 0.550 against 0.511, consumption
  3.180e-5 against 2.955e-5.
- Tissue outside the nerve below 10 mmHg 12.8% against 26.8%; territory cells below 10 mmHg 0.01% against 15.4%,
  5th percentile 16.1 against 6.2 mmHg. Cell by cell: mean absolute difference 1.68 mmHg, rms 3.99, mean -0.32.
- Blood in the resolved vessels: flow-weighted mean difference 0.11 mmHg, worst segment +7.1 mmHg (a 45 um vessel).
- Share of demand met: sheath 20.4% against 17.6%, gap 2.4% against 2.0%.

Per-cell model, 50 against 25 um with regions: capillary uptake 2.339e-5 against 2.367e-5 (1.2%), extraction 0.544
against 0.550, cell-by-cell mean absolute difference 0.11 mmHg. Without nerve regions the picture is the same
(advected, 50 against 25 um: extraction 0.5424 against 0.5416, territory cells below 10 mmHg 14.3% against 16.7%).

Cost at 25 um: advected 1 h 57 min (regions, 80 GB A100, 8 cores, 43.6 GB of GPU memory) and 2 h 35 min (plain, A6000,
4 cores, 31.0 GB) against 7 to 9 minutes for the per-cell model. The capillary sweep on the CPU is about 90% of it:
177 s and 263 s per sweep, above the 1 to 2 minutes estimated. A GPU kernel per level is the obvious next step if
25 um advected runs become routine (not built).

The cluster's 50 um regions runs agree with the local final-code runs to better than 1e-4 on every result number.
One job (o2_radv50, 23633024) failed only because the repository folder on the cluster was replaced by a sync while
it ran; it was rerun (23636141). Never sync while a job runs.
