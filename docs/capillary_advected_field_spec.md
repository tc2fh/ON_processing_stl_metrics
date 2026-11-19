# Short spec: capillary blood oxygen as an advected field (for a later decision)

Status: NOT approved, nothing built. Written on 2026-11-19 at the project owner's request, to decide later whether to
go beyond the per-cell capillary balance of `docs/capillary_territories_spec.md`. Literature: section 11 of
`docs/oxygen_literature_notes.md`.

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
