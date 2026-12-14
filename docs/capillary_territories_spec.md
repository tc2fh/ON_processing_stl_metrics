# Spec: lumped capillary territories per vessel tip (grid solver)

Status: built 2026-11-18 (`oxygen_field/capillary.py`, `solve(..., capillary=...)`, tests
`tests/test_oxygen_capillary.py`), reviewed and fixed, committed bfef84a with ONE capillary balance per territory.
Owner decision of 2026-11-19: replaced by the per-cell blood balance of Model items 4 and 5 below (built 2026-11-19,
awaiting review; the per-cell uptake is solved on a 257-node table per tip and cubic-spline interpolated to the cells,
max error 6.9e-5 of q_c times the content range, almost all of it below the content kink; a diagonal linearization per
cell; `FieldResult.capillary_source`). Standing deviations from the first text: G_i = k_L rho_L V_i (implied capillary
length 452 um with perfusion sizing); 16 pieces per balance; a tip outside the grid gets no territory.
Sources: `docs/oxygen_literature_notes.md` sections 4 and 10 (Arciero group, Fritz 2022),
`docs/oxygen_modeling_notes.md`.

## Why
Grid solver, whole tree, owner parameters, tissue within 150 um of a vessel wall (2026-11-18): blood inflow is
20.9 ml/100 ml/min of that tissue (measured sheep optic nerve: 14), the blood gives up only 18% of its oxygen and leaves
the tips at 44 mmHg (flow-weighted), yet 67% of the tissue is below 10 mmHg. Tripling the consumption raises uptake by
only 44%. Supply is diffusion limited: the imaged vessels (smallest 12 um, median 84 um) carry enough oxygen but have
no capillary bed to hand it over. The blood that leaves the 350 tips still carries 82% of the oxygen.

## What the tree gives us (measured)
- 1 inflow tip (15,704 nl/min) and 350 outflow tips. Outflow per tip: 5th percentile 10, median 39, largest 94 nl/min.
- Tip diameters: 5th percentile 38, median 71, 95th percentile 118, largest 805 um. These are cut stumps of larger
  vessels, not terminal arterioles.
- Distance from a tip to the nearest other tip: 5th percentile 131, median 436, 95th percentile 1,156 um.
- Blood tension in the tip segments today: 5th percentile 29, median 42, 95th percentile 58 mmHg.

## Model
One non-spatial capillary compartment per outflow tip, coupled to a spatial territory of grid cells. No capillary
geometry, no extra flow solve, no return path: blood leaves each compartment into a venous sink that is not modelled.

For tip i with flow Q_i, discharge hematocrit H_i and blood tension P_in,i (from the existing blood pass):
1. Capillary count N_i = Q_i / Q_C, with Q_C the flow of one capillary (Arciero group: 0.211 nl/min from diameter 6 um,
   wall shear stress 15 dyn/cm2, viscosity 9.05 cP). Whole tree: 74,426 capillaries, 29 to 445 per tip.
2. Territory: a set of grid cells with weights w_c that sum to 1, of total volume V_i = Q_i / perfusion (default
   14 ml/100 ml/min; `sizing="anatomy"` gives V_i = N_i * L_C / rho_L instead). Default shape `"grown"`: regions that
   do not overlap. All (tip, non-lumen cell) pairs are taken in order of increasing distance from the tip node to the
   cell center (ties by tip index, then cell index); a cell goes to the first tip in that order that still has room,
   until every tip holds round(V_i / cell volume) cells or the grid has no free cell within reach. Every cell of a
   territory has the same weight. Alternative shape `"balls"`: the ball around the tip whose non-lumen cells have
   volume V_i; balls may overlap and their exchange terms add. Measured on the real tree at 14 ml/100 ml/min with the
   solver (50 um cells): the grown territories hold 112.2 mm3, the balls cover 83.7 mm3, which is why "grown" is the
   default. A tip whose node lies outside the grid gets no
   territory in either shape (no cell, conductance 0, its blood leaves unchanged) and is named in the clipped warning.
3. Exchange conductance of the compartment, G_i = k_L * N_i * L_C (cm3 O2/s/mmHg): L_C is the capillary length and
   k_L the conductance per capillary length between capillary blood and the mean of its tissue sleeve. k_L combines in
   series the intravascular and wall resistance of a 6 um vessel (the solver's existing resistance table) and the
   Krogh sleeve resistance 1/(2 pi D alpha) * f(R_t / r_c) between the wall and the sleeve mean, with sleeve radius
   R_t = 1/sqrt(pi * rho_L) from the capillary length density rho_L. The writer derives f and verifies it against a
   finely resolved Krogh cylinder.
4. Capillary blood, PER CELL (owner decision of 2026-11-19, replacing one balance per territory): cell c of territory
   i receives the share q_c = Q_i * w_c of the tip's blood at the tip's tension P_in,i and hematocrit H_i, with the
   share g_c = G_i * w_c of the conductance, and exchanges only with its own tissue tension P_c:
   q_c * dC(P_b, H_i)/ds = -g_c * (P_b - P_c),  s from 0 to 1,  P_b(0) = P_in,i, integrated with
   `BloodPass.relax_pieces` (16 exact pieces). The cell's blood leaves at P_out,c and has given
   U_c = q_c * (C(P_in,i) - C(P_out,c)), which may be negative (a cell above the incoming blood loads its own blood;
   that oxygen leaves to the vein). The exchange of a cell is thereby capped by the blood reaching it. The venous
   blood of tip i is the mix of its cells' outflows: content sum w_c C(P_out,c), tension from that content; the
   compartment uptake is U_i = sum U_c. With shape "balls" a cell in several territories has one such term per
   territory. This is the perfusion-zone coupling of Fritz et al. 2022 (each point fed at the terminal value and
   drained at its own value) with the Crone-Renkin plug-flow form inside the cell (literature notes section 11).
5. Tissue source: cell c receives U_c. In the linear system U_c is linearized at the last iterate,
   U_c = U0_c - A_c (P_c - P0_c) with A_c = -dU_c/dP_c in [0, g_c]: A_c on the diagonal and U0_c + A_c P0_c on the
   right-hand side. The term is diagonal (no coupling between cells), so the matrix stays symmetric positive definite;
   the fixed point is the model above and oxygen is conserved to rounding (sum of the cell sources = sum U_c).
   No effective capillary tension per territory exists any more; the earlier shared-tension coupling moved oxygen
   sideways through the compartment without a flow limit (3.5 to 12% of the net capillary uptake, 99.8% of it given
   by cells within 50 um of a vessel wall) and was removed.
6. Consuming tissue = (cells within `tissue_distance` of a vessel wall) or (cells of any territory), lumens excluded.

Only two combinations of the unknown capillary numbers matter: k_L * rho_L (conductance per tissue volume) and the
territory volume. The capillary length L_C enters only through the territory volume.

## Parameters (all in one dataclass `CapillaryParams`, defaults in `scripts/oxygen_defaults.py`)
| Parameter | Proposed default | Range to sweep | Source |
|---|---|---|---|
| Capillary flow Q_C | 0.211 nl/min | 0.1 to 0.4 | Arciero group (retina) |
| Capillary diameter | 6 um | fixed | Arciero group |
| Length density rho_L | 300 mm/mm3 | 160 to 500 | human white matter 160 +/- 96 (Kubikova 2018); retina 500 |
| Territory volume | by perfusion, 14 ml/100 ml/min | 10 to 25 | sheep optic nerve (decision 1) |
| Capillary length L_C (anatomy sizing only) | 0.5 mm | one sensitivity run | placeholder, no source |

No optic nerve capillary density or capillary length was found in the literature searches.

## Code
- New file `oxygen_field/capillary.py`: `CapillaryParams`; `territories(...)` (tips, cells, weights, volumes, built
  once per solve); `exchange(...)` (step 4 for all tips, vectorized). As few functions as possible.
- `solve(..., capillary: CapillaryParams | None = None)`: None keeps today's behaviour bit for bit.
- `FieldResult` gains per tip: node, flow, capillary count, territory volume, inlet and venous tension, uptake; and a
  cell array with the territory index (-1 outside, lowest index where balls overlap, for display only). The mass
  balance becomes vessel uptake + capillary uptake = consumption.
- Warnings: a territory clipped by the grid edge (volume lost), a tip whose ball holds fewer than 8 cells, a venous
  tension below 1 mmHg (flow ceiling reached).

## Validation ladder
1. `capillary=None` reproduces the committed results exactly.
2. One compartment in a closed box with uniform tissue: the solution is the analytic Krogh-type result (uniform
   tissue tension, capillary profile from the 1-D equation); uptake equals consumption to rounding.
3. k_L against a finely resolved single Krogh cylinder (resolved 6 um vessel on a fine grid).
4. Oxygen conservation on random networks: vessel uptake + capillary uptake = consumption = inflow - outflow.
5. Mutation check by an adversarial reviewer (weights not normalised, G on the diagonal only, wrong hematocrit,
   overlap double counting).
6. Whole tree, owner parameters, with the sweeps of the table: tissue statistics inside and outside territories,
   extraction, venous tension distribution, uptake share of vessels and capillaries, flow per tissue volume.

## Known limits (to state with every result)
- Territories are balls around cut stumps: where a missing subtree really went is unknown. Results inside a territory
  are a volume average, not a map.
- Tip flows are set by the flow solver's boundary conditions; several tips share the largest value, 93.8 nl/min.
- Whether the tree is arterial is assumed (one inflow, 350 outflows), not established.
- Flow ceiling: the inflow carries 5.8e-5 cm3 O2/s. Territories sized at 14 ml/100 ml/min total 112 mm3; if all of that
  consumed at the maximum rate 3.75e-4 it would take 73% of the supply (48% at the measured uptake 2.5e-4), plus the
  near-vessel band. Typical brain extraction is 35 to 40%. Expect high extraction and low venous tensions at the top
  of the consumption range; that would be a finding about the parameters, not a solver error.

## Decisions (project owner, 2026-11-18, page `.lavish/capillary-decisions.html`)
1. Territory size: from measured perfusion, V_i = Q_i / (14 ml/100 ml/min), total 112 mm3; one sensitivity run sized
   from capillary anatomy (N_i * L_C / rho_L).
2. Territory shape: non-overlapping grown regions by default; one comparison run with overlapping balls.
3. Consuming tissue: the near-vessel band united with the territories.
4. Blood entering the capillaries: each tip's own blood tension from the blood pass.

## Decision (project owner, 2026-11-19, page `.lavish/capillary-coupling-decisions.html`)
Capillary coupling: per-cell blood balance now (Model items 4 and 5), and a short spec for an advected capillary field
(capillary blood oxygen carried cell to cell by a Darcy flow from the tips) to decide on later:
`docs/capillary_advected_field_spec.md`.

## Territories from a reference run (2026-12-14)
Territories are sized by the tip flow, so two runs of one tree with different flows (another inlet pressure, regulated
diameters) supply different tissue volumes and their tensions cannot be compared (docs/autoregulation_spec.md, 7.6).
For such comparisons every run takes the territories of one reference run (the control state):
- `solve(..., reference_territories=ReferenceTerritories(...))` and the runner option `--territories-from REF.npz`
  (needs `--capillary`; the grid is the reference's grid, as with `--box-like`). The building step (7 minutes at 50 um,
  2 hours at 25 um on the two-body network) is skipped.
- Tips are matched by node. Every tip keeps the cells and the conductance G_i = k_L rho_L V_i of the reference; the
  flow, the hematocrit and the entering tension are the run's own. `tip_volume` and `tip_conductance` are the
  reference's, `tip_flow` and `tip_capillaries` the run's. The runner takes the capillary parameters and the shape from
  the reference's .json (`--perfusion`, `--length-density`, `--shape` and `--sizing` are refused with
  `--territories-from`, since they would have no effect).
- The reference saves `tip_position`. A run checks that its tips lie where the reference's tips of the same nodes lie
  (within a hundredth of a cell), else the node order differs and the run stops; a reference without positions (runs
  before 2026-12-14) is accepted with a warning that the order could not be checked.
- Reference cells that are lumen (or blocked) in the run drop out of their territory; the weights of the remaining cells
  are renormalised (1 / held), G_i stays, and the warning counts the cells.
- A tip of the run that the reference does not have is an error naming the nodes; so is a reference tip through which
  blood flows in the run (it is no tip there). A reference tip with no flow in the run (closed vessel), or one that is
  an inlet there, has no compartment: its non-lumen cells still consume oxygen, get no capillary blood, and a warning
  names the tip and which of the two it is.
- Another grid (origin, shape, spacing) than the reference's is an error. The reference must have the shape "grown":
  the runner refuses a "balls" run, and `solve` refuses territories whose cell counts show an overlap.
- A run made with `--territories-from` cannot be a reference (its closed tips are not in its territories): the runner
  refuses it and names its own reference. The output file may not be the reference file.
- Statistics: with a reference, `tissue.territory` in the run's .json is taken over the reference's territory cells that
  are tissue in the run (so the cells of closed tips count and the dropped lumen cells do not), `tissue.band` over the
  other tissue cells; `territories_from.cells` is the number counted and `territories_from.not_tissue` the number of
  reference cells that are not tissue in the run.
- The reference file stores `territory`, `tip_node`, `tip_volume`, `tip_cells` and, from 2026-12-14 on,
  `tip_conductance` and `tip_position`. Older files get G_i recomputed from their .json as k_L rho_L V_i (the same
  formula, equal to about one unit in the last place; 0 for a tip without cells); the run's .json records the
  reference file, its SHA-256 and which way was used. Only the needed arrays of the reference are read.
- Memory of `given_territories`: 89 bytes per pair, measured with tracemalloc on 7.9 million pairs (3.0 s) and scaled
  up: about 9 GB for the 102 million pairs of the 25 um run, plus the per-cell arrays.
- A warning (stderr and the run's .json `warnings`) names both values when `--tissue-distance` differs from the
  reference's or only one of the two runs used `--regions`: the fields stay valid, but the consuming cells differ.
