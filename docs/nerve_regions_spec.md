# Spec: nerve regions in the whole-tree oxygen solve (direction A)

Status: approved by the owner on 2026-11-22 with the decisions listed at the end. Being built.

## Goal

Extend the consuming tissue of the grid solver (`oxygen_field.solve`) into the optic nerve and its sheath, and answer:
how much oxygen reaches the nerve by diffusion from the vessels of the solved tree, which lie on and around the sheath
(fourth finding in `oxygen_modeling_notes.md`), and how far into the nerve it gets.

## Current state (verified in the code on 2026-11-20)

- `solve` has one consumption law for all tissue: `M0 * P / (P + Km)` with scalar `M0`, `Km` (`solver.py` line 370).
- Which cells consume is a per-cell array: `tissue = cell volume fraction * consuming` (`solver.py` lines 330 to 338);
  `consuming` is the band within `tissue_distance` of a flowing vessel, united with the capillary territories. Cells
  that do not consume still diffuse. The nerve interior is therefore today a diffusing region without consumption
  wherever it is farther than the band from a vessel.
- `D alpha` is one scalar for the whole grid.
- The nerve outline exists only outside the repository (`E:\LivingEye\nerve_outline_trial\`): boolean masks on the
  imaging grid of 717 x 466 x 638 voxels, axes (x, z, y), voxel 41.2 x 24.0 x 20.6 um, in the same coordinate frame as
  the tree.

## Regions

Four labels per grid cell, from three masks that do not overlap:

| Label | Region | Definition (owner decisions of 2026-11-19 and 2026-11-20) | Consumption |
|---|---|---|---|
| 3 | core | dark nerve core (`core_mask.npy`, round four, doubtful arcs accepted) | nerve rate |
| 2 | gap | between the core and the inner edge of the bright ring | nerve rate (owner's assumption; anatomically an upper bound, see below) |
| 1 | sheath | the bright ring itself (above half its peak brightness), including the bright layer lying directly on the core | 0.1 times the nerve rate |
| 0 | surroundings | everything else | unchanged: band and territories at the nerve rate |

The masks cover x = 3.17 to 29.5 mm. Outside that range every cell is label 0.

## Proposed approach

1. **Region file in the repository's data folder.** One script `scripts/nerve_regions.py` reads the three masks and
   their voxel sizes and writes one compressed label volume (uint8, imaging grid) with its voxel size, axis order and
   origin, plus the SHA-256 of each input mask. The solver never reads the trial folder.
2. **Resampling to the solver grid.** A function `region_labels(path, origin, shape, spacing) -> np.ndarray` gives the
   label of each solver cell as the label holding the largest share of the cell's volume (not nearest neighbour: at
   50 um a cell spans about 1 x 2 x 2.4 imaging voxels). Cells outside the label volume get 0.
3. **Per-cell consumption in the solver.** New optional argument of `solve`:
   `consumption_scale: np.ndarray | None` (shape of the grid, values >= 0 or NaN, multiples of `M0`). Where it is a
   number the cell consumes with `M0 * scale` regardless of band and territories (0: no consumption, as the sensitivity
   runs need); where it is NaN the present rule holds. In the code
   this multiplies the existing `tissue` array, so the tissue system, the reported consumption and the oxygen balance
   all use the same array, as now. `None` gives exactly today's result (test).
4. **Capillary territories stop at the nerve.** Territories of the tree's tips may not claim cells of label 2 or 3
   (owner decision 3; label 1 may be claimed): the question is what diffusion from the sheath vessels delivers, and no vessels are segmented
   inside the nerve.
5. **Runner.** `scripts/oxygen_whole_tree.py` gets `--regions FILE`, `--sheath-scale` and `--gap-scale` (default 1,
   the owner's assumption), writes the label array into OUT.npz and per-region statistics into OUT.json.
6. **Reported quantities, per region** (core, gap, sheath, surroundings): volume, mean, median, 5th percentile,
   fractions below 1 and 10 mmHg, oxygen consumed (cm3 O2/s) and that as a fraction of the demand at full rate
   (`M0` times volume, i.e. what the region would use if oxygen were plentiful). For the core in addition: PO2 against
   depth below the core surface (distance transform, bins of one cell) and the depth at which PO2 falls below 1 mmHg.
   At steady state with no vessels inside, the oxygen entering the nerve equals the consumption inside it.
7. **Viewer.** The Oxygen panel shows the three region outlines as one labels layer when a result carries them, and
   the per-region table in the summary. Same shared PO2 colour bar.

## What to expect (assistant's estimate, not a result)

Diffusion alone reaches a depth of about `sqrt(2 * D alpha * P0 / M)` into uniformly consuming tissue. With
`D alpha` 6e-10, uptake 2.5e-4 cm3 O2/cm3/s and a surface PO2 of 20 to 60 mmHg this is about 100 to 170 um. The core
is about 1.5 mm in radius, so the run will most likely show an oxygenated rim holding roughly 15 to 25% of the core
and an anoxic interior. That would be a quantitative statement that the nerve needs its own vessels (direction B),
not a failure of the run. The solver must converge in this regime; the Km 1.6 run of 2026-11-19/20 shows it does with
31% of the tissue below 1 mmHg.

## Parameters

| Region | Actual uptake (cm3 O2/cm3/s) | Scale | Basis |
|---|---|---|---|
| core | 2.5e-4 (1.5e-4 to 5e-4), unchanged | 1 | human white matter 2.68e-4 (Niesporek 2018), proxy |
| gap | 2.5e-4 | 1 | owner's assumption; one sensitivity run at 0 |
| sheath | 2.5e-5; sensitivity 0 and 5e-5 | 0.1 (0, 0.2) | proxy only: corneal stroma estimate about 4.6e-5 as upper figure |

Runs: the main run (sheath 0.1, gap 1) and three sensitivity runs, each changing one value: sheath 0, sheath 0.2, gap 0.

`Km` 10.5 mmHg and `D alpha` 6e-10 everywhere in the first version. See `oxygen_literature_notes.md` section 12.

## Tests

- `consumption_scale=None` and a scale of NaN everywhere reproduce the present result bit for bit; a scale of one on
  exactly the present consuming cells reproduces it to solver tolerance.
- Analytic check: a slab (or cylinder) consuming at a fixed rate next to a resolved vessel at fixed blood PO2, zero
  order limit (Km small): penetration depth and total uptake against the closed form.
- Two regions with different scales: oxygen balance holds and the consumption per region sums to the total.
- Resampling: a synthetic label volume (a tilted cylinder with a shell) keeps its volumes within a stated tolerance at
  50 and 25 um; axis order and origin are tested with an asymmetric shape; cells outside the volume are 0.
- Territories never contain a cell of label 2 or 3.
- On the real tree: the labelled volumes match the mask volumes (core 190.7 mm3) within the resampling tolerance, and
  no flowing vessel point lies inside the core (0.00% of the mesh did in check B).

## Risks

- **The outline is a single-specimen product** of about 60 tuned constants plus hand-directed patches; 22% of the core
  boundary is marked doubtful, the sheath outline is new. A 100 um boundary error is comparable to the expected
  penetration depth, so rim statistics near doubtful arcs are weak. Report the rim separately for reliable and
  doubtful arcs (the reliability map exists per frame and degree).
- **The gap is probably not nerve.** Anatomy says pia plus subarachnoid space (cerebrospinal fluid and trabeculae).
  Consuming at the nerve rate, it shields the core; as fluid it would instead conduct oxygen to the core. The two
  cases push the answer in opposite directions.
- **Uniform D alpha.** Dense collagen conducts oxygen about half as well as neural tissue, fluid about 1.5 times
  better. Per-region `D alpha` needs a variable-coefficient stencil and multigrid; left out of the first version.
- **Surroundings use the nerve rate** (orbital fat, muscle, connective tissue); unchanged here but now more visibly
  wrong next to a nerve that has its own rate.
- **Missing supply.** The real nerve is fed by pial vessels and septal capillaries that are not in the tree. The run
  gives a lower bound on nerve oxygenation.
- Backwards compatibility: none broken; every new argument defaults to today's behaviour. Saved runs without labels
  load as before.

## Owner decisions (2026-11-22)

1. Sheath consumption: 0.1 times the nerve rate; sensitivity runs at 0 and 0.2.
2. Gap: nerve rate in the main run; one sensitivity run with zero consumption in the gap.
3. Capillary territories stop at the nerve boundary: they may claim label 1 (sheath), never label 2 or 3.
4. One `D alpha` everywhere in the first version; per-region values after the first results.
5. Sheath outline: bright material only (above half the ring's peak brightness); dimmer layers inside the ring and dark
   clefts are gap.
