# Oxygen modeling: findings to remember, decisions and roadmap

Companion to `docs/netflow_modeling_rules.md` (flow) and `docs/whole_field_oxygen_spec.md` (the grid solver).
Written 2026-11-16. Every number here was measured in this project unless marked as an estimate.

## IMPORTANT finding: the imaged vessels alone cannot meet brain-level oxygen demand

Flagged by the project owner on 2026-11-16 as important to be reminded of later.

- Setup: Green's function solver (GreensV4_GPU) on a 1.5 mm box cut from the largest tree
  (`Harvard_Manual_Optic_decimated_1mfaces/netflow_largest_tree`, flow from `solver="direct"`), centered on a thick
  vessel, 50 um tissue spacing, inlet oxygen tension 80 mmHg, 61 vessel segments of 66 to 153 um diameter,
  5,771 tissue points.
- At the brain default maximum consumption shipped with the code (0.00125 cm3 O2 / cm3 / s) the solver does not
  converge in 50 iterations and tissue oxygen tension goes negative. At 0.3 times that value it still does not converge.
- At 0.1 times that value it converges in 6 iterations: mean tissue oxygen tension 40.6 mmHg, minimum 11.8 mmHg.
  At 0.03 times: mean 66.1. At 0.01 times: mean 75.2. CPU and GPU agree on all converged cases.
- The unmodified upstream program gives byte-identical output in the non-converged and the converged case, so this is
  not caused by the Python bindings.
- Cause: the skeleton has no capillaries (smallest vessel 12 um, median 84 um). Tissue far from a vessel cannot be
  supplied by diffusion at brain-level consumption. This is the missing capillary bed showing up in the numbers.
- Consequence: any oxygen map from this tree alone shows hypoxia that reflects imaging resolution, not biology,
  unless the consumption rate is lower than the brain default or a capillary supply term is added.
- Script that reproduces the table: session scratchpad `o2_diag.py` (arguments: box size um, spacing um, device);
  it should be moved into `tests/` or `scripts/` if the result is cited.

## Second finding: grid points inside wide vessels read above blood level in the Green's method

- The Green's method treats vessels as thin line sources. Our vessels are wider than the tissue spacing, so some grid
  points lie inside a lumen: 353 of 5,771 in the box above.
- All 83 points above the inlet value (up to 107.7 mmHg) were inside lumens; outside lumens the maximum was 75.8 mmHg,
  below the largest wall value (76.0 mmHg).
- The viewer masks these points and excludes them from statistics. The grid solver removes the artefact by treating
  wide vessels as lumen cells.

## Third finding: cutting a box out of the tree needs the vessels that lead back into it

- Blood that leaves a box and re-enters it must not be reset to the inlet value: on 1 mm boxes of the real tree this
  affected 21 of 30 boxes, up to 63% of the summed inflow, before the fix.
- `scripts/netflow_to_greens.py::cut_box` therefore keeps connecting vessels outside the box. Cost on 100 random 1 mm
  boxes: vessel points 1.2 times the in-box count at the median, 3.8 times at the 90th percentile, 11 times at most;
  kept vessels reach up to 7.8 mm from the box.
- Those outside vessels exchange oxygen in a medium with no consumption outside the box, so box edges read somewhat
  high. This is inherent to running the Green's method on a sub-region.

## Decisions taken on 2026-11-16 (project owner, through the Lavish decision page)

| Topic | Decision |
|---|---|
| Tissue grid | Uniform grid first. The owner also wants a fuller comparison of uniform against adaptive grids. |
| Vessel coupling | Hybrid: wide vessels resolved as lumen cells, thin vessels as line sources. |
| Framework | Own solver in Python on the GPU (CuPy). DuMux listed as future exploration (see below). |
| Outer boundary | The whole bounding box is tissue. The nerve is not modeled for now: get the solver working and faithful first. |
| Capillary bed | Build without a capillary term first; design in a switchable one for later. |
| Consumption rate | Search the literature for an optic nerve value and propose one with sources for the owner to judge. |
| Resolution | 50 um first, then refine to 25 and 20 um. |
| Validation | The four-step ladder (analytic, Green's sample, boxes from our tree, whole field) is sufficient. |
| Priority | The whole-field solver is the initial effort of the project now. |

Earlier decisions still in force: Green's method on boxes first (done, with the GPU path on CUDA 13.5), arterioles
included in the exchange (every vessel segment exchanges oxygen), the 16,000 vessel point limit of the upstream GPU code
to be lifted.

## Decisions taken on 2026-11-17 (project owner, from the page `.lavish/oxygen-open-decisions.html`)

| Topic | Decision |
|---|---|
| Tissue region | Interim: tissue is every grid point within a set distance of a vessel (150 um, with 100 and 250 um as sensitivity runs), one shared mask for both solvers; everything else is reported as not modelled. This replaces "whole box" for now. It validates the solvers against each other; it is not a biological statement. The mapped nerve region stays on the roadmap. |
| Capillary supply | First check solved flow per volume of masked tissue against measured optic nerve perfusion (14 ml/100 g/min, sheep). Then lumped capillary territories per vessel tip. The owner also asked for a literature search of Julia Arciero's work on representing capillary networks, and how it could enter our solver. |
| Consumption | Actual uptake 2.5e-4 cm3 O2/cm3/s for myelinated nerve, every result reported with runs at 1.5e-4 and 5e-4. |
| Michaelis constant | Keep 10.5 mmHg and multiply the maximum rate by 1.5 (so M0 = 3.75e-4, range 2.25e-4 to 7.5e-4); one sensitivity run at 1.6 mmHg with M0 = 2.5e-4 on the 25 um grid. |
| Species | Human. Hemoglobin curve P50 26.7 mmHg, Hill exponent 2.7 (values from the literature notes; check a primary source). |
| Tissue D*alpha | 6e-10 cm3 O2/cm/s/mmHg. |
| Inlet oxygen | 75 mmHg (as in the Sigal group's lamina cribrosa models). |
| Cluster | No CUDA 12 environment for the V100s; jobs of 24 to 40 GB go to a 40 GB class card on `gpu`. |
| Git | Several logical commits on a new branch, nothing pushed; ignore `cluster_results/`, `p.out` and the two data folders; `.lavish/` not committed. |
| Viewer panel | A long estimated run time stays a warning, not a refusal. On-screen check allowed on 2026-11-17. |
| Order of work | 1 commit, then the owed reviews and the lead's code read; 2 new parameters in both solvers and the viewer defaults; 3 shared tissue mask and the first whole-tree comparison of the two solvers; 4 flow per tissue volume, reported to the owner; then check in before capillary territories, nerve mapping or whole-field results in the viewer. |

## Decisions taken on 2026-11-18 (project owner, in the session)

| Topic | Decision |
|---|---|
| FFT Green's solver | Stop investing. It stays as a cross-check at low consumption (0.1 times the nerve value: tissue within 1.65 mmHg mean of the grid solver on the shared mask, uptake within 1.2%); at the full value it does not converge and disagrees on wide vessels. The grid solver `oxygen_field` is the working solver. The hypoxic regime therefore has no second solver confirming it. |
| Capillary supply | Go: lumped capillary territories per vessel tip. Spec first, for the owner's review: `docs/capillary_territories_spec.md`. |
| Capillary territories (four decisions, page `.lavish/capillary-decisions.html`) | Size from measured perfusion (14 ml/100 ml/min; anatomy sizing once as sensitivity). Non-overlapping grown regions (overlapping balls once for comparison). Consuming tissue = 150 um band united with the territories. Capillary inlet = each tip's own solved blood tension. |

## Decisions taken on 2026-11-19 (project owner, page `.lavish/capillary-coupling-decisions.html`, answered in chat)

| Topic | Decision |
|---|---|
| Capillary coupling | Per-cell capillary blood balance now (each territory cell gets its share of the tip's blood and exchanges only with that; spec Model items 4 and 5), and a short spec for an advected capillary field to decide on later. Reason: one capillary value per territory moved oxygen sideways with no flow limit (literature notes section 11). |
| Next work, in this order | Whole-field results in the viewer and the 25 um whole-tree run on the cluster (with the Km 1.6 sensitivity run) in parallel; then the lead's line-by-line read of the older Green's bindings and panel code; then scoping of the nerve region mapping with options. |

## Fourth finding (2026-11-19): the modeled tree lies outside the nerve

Nerve scoping on the lightsheet volume (`F29_74_1_5X_all_6um__singleViewStitch_Sbg_Dcv_imaris_p_0.ims`, channel 1,
resolution level 4, same coordinate frame as the tree): the nerve is a dark core about 3 to 4 mm across inside a bright
ring. The project owner confirmed on 2026-11-19 that the bright ring is the nerve sheath and that the modeled tree
(the largest of the mesh's 14,623 components) lies outside the nerve, on and around the sheath and in the surrounding
tissue. A crude automatic outline of the core (it undershoots, and closes over only about half the nerve length) puts
0% of the tree's points inside and about 1% or fewer within 500 um.

What this means for the results so far: every oxygen number of the whole-tree runs describes sheath and surrounding
tissue supplied by this tree, computed with nerve consumption parameters. None of it describes nerve tissue. Not
verified: whether vessels inside the nerve exist in the data but were not labelled or not segmented.

## Decisions taken on 2026-11-19, second set (project owner, in the session)

| Topic | Decision |
|---|---|
| Bright ring | It is the nerve sheath; the tree is outside the nerve. |
| PO2 colour bars in the viewer | One shared bar for the box solve and the whole tree, range 0 to the highest inlet PO2 among the results in the viewer. |
| Outlining the nerve | Leaning to an automatic proposal corrected by hand in the viewer; still under discussion (which tool makes the proposal). |
| What the outline is for | The owner is interested in both (A) extending the tissue domain into the nerve and asking how much oxygen reaches it from the sheath vessels, and (B) vessels inside the nerve. B was checked first (below). |
| Nerve boundary | For now the dim grey band between the dark core and the bright ring counts as nerve: the nerve is everything inside the inner edge of the bright ring. It starts at the globe near x = 3 mm and runs to the end of the volume. |
| Outlining tool | micro-sam 2 (SAM 2 propagation along the nerve), refined automatically over several rounds without hand editing; trial in `E:\LivingEye\nerve_outline_trial\` (outside the repository). |

Check B (2026-11-19): no skeleton of the full mesh is saved, so the surface of the 1M-face mesh (all 14,623 components)
was screened against the rough core outline. Along the outlined stretch (46% of the mesh area) 0.00% of the mesh lies
inside the core and no component is mostly inside; on six plotted cross-sections the whole area inside the bright ring
is empty of mesh. The raw imaging does show weak signal inside the nerve on the one cross-section looked at
(x = 10.5 mm, contrast stretched to the interior, far dimmer than the sheath): a few line-shaped vessels in channel 0,
a bright pair at the centre (possibly the central retinal vessels) and a dense field of dots and filaments in channels
1 and 2 that may be small vessels or nerve fibre bundles and septa. Vessels inside the nerve would need a new
segmentation of that weak signal.

## Decisions taken on 2026-11-20 (project owner, in the session)

| Topic | Decision |
|---|---|
| Sheath | Segment the nerve sheath (the bright ring) as its own region. The bright layer lying directly against the core is sheath. |
| Space between core and ring | It appears not to be nerve, but assume it consumes oxygen at the rate of the nerve. |
| Doubtful arcs of the core outline (22% of the boundary) | Accepted for now; to be revisited after more progress with the solver. |
| Direction A | Write a spec: `docs/nerve_regions_spec.md`. Literature on what the regions are and consume: literature notes, section 12. |

## Decisions taken on 2026-11-22 (project owner, on the Lavish page of 2026-11-20)

| Topic | Decision |
|---|---|
| D1 sheath consumption | 0.1 times the nerve rate (2.5e-5 cm3 O2/cm3/s actual uptake); sensitivity runs at 0 and 0.2. |
| D2 gap | Main run at the nerve rate; one sensitivity run with zero consumption in the gap. |
| D3 capillary territories | Stop at the nerve boundary: they may enter the sheath, not the gap or the core. |
| D4 diffusion | One value (D alpha 6e-10) everywhere for now; per-region values later, after the first results. |
| D5 dim layers at the ring | Bright material only: sheath is what is above half the ring's peak brightness; dimmer layers inside it and dark clefts are gap. |
| D6 bottom arc (x = 22 to 26 mm) | Keep as now: the dim band on the core is sheath; the brighter band 0.8 to 1 mm lower is outside the nerve. |
| D7 layered crescent (x = 22.5 to 25.5 mm, 285 to 30 degrees) | Outside the nerve: neighbouring tissue, not part of the sheath (only the inner band is sheath). |
| D8 capillary territories in the sheath | Keep D3: territories may enter the sheath (`--territory-block nerve`, the default), although there they act as oxygen sources (the sheath consumes 0.1 of the rate they are sized for). The run with territories stopped at the sheath stays as a sensitivity run (oxygen into gap and core 3.1e-7 against 9.3e-7 cm3 O2/s; the core anoxic in both). |
| Default flow solver of the napari viewer | `direct` (was `sor`, which does not converge on the largest tree: 101 iterations, 70 s). |

Sheath outline used from 2026-11-22: version five (`22_sheath5.py` in the outline folder, frozen; sheath 94.8, gap 106.6,
core 190.7 mm3), with the reviewer's exclusion map for core-rim statistics (16.5% of rays: bottom arc, both ends, five
patches). First direction A results (50 um, five runs): the core is anoxic in every run; the modeled vessels deliver
0.3 to 1.2e-6 cm3 O2/s into gap and core against a core demand of about 7e-5 at the full rate (about 1%). Grid check on the cluster at 25 um (jobs
23341216, 23341217): main run oxygen into gap and core 9.55e-7 against 9.26e-7 at 50 um, gap-0 run 2.63e-7 against
2.58e-7; the conclusion does not depend on the cell size.

Cluster runs of 2026-11-19/20 (`results/run1119`): with capillaries, 25 um against 50 um gives mean tissue PO2 20.07
against 20.31 mmHg and extraction 0.584 against 0.579 (blood within 0.05 mmHg flow-weighted, worst segment 1.8 mmHg).
Without capillaries, Km 1.6 mmHg with M0 2.5e-4 against Km 10.5 with M0 3.75e-4, both at 50 um: uptake 1.056e-5
against 1.038e-5 cm3 O2/s, mean 8.4 against 10.1 mmHg, tissue below 1 mmHg 30.6% against 2.6%.

## Decisions taken on 2026-11-29 (project owner, in the session)

| Topic | Decision |
|---|---|
| Sideways oxygen transport through capillary compartments | Accept the lead's recommendation: accept it and state it in the results. It was 7.4% of net capillary uptake at default in the shared-tension model; the per-cell balance (e8b0f4b) replaced that model, so the statement in reports is: "capillary oxygen moves between cells only through tissue diffusion; the per-cell balance has no sideways blood transport". Remeasure the number with the per-cell model before quoting one. |
| Cluster jobs of 2026-11-19/20 | All finished (o2_km25, o2_cmpc, o2_cmpk, and the direction A runs 23341216/17). Km 1.6 at 25 um against 50 um: uptake 1.0596e-5 against 1.0562e-5 cm3 O2/s, extraction 0.183, tissue below 1 mmHg 30.8% against 30.6%, blood within 0.05 mmHg flow-weighted (worst segment 1.7 mmHg). |
| Advected capillary field | Not approved; owner reviewing the spec on a Lavish page before deciding whether to hand it to an Opus orchestrator. |
| Advected capillary field, decided later the same day (page `.lavish/capillary-advected-field-spec.html`) | Build it, sink rule a (uniform sink in the tip's own territory; rule b not built), flow domain by a border-crossing test. Measured: 18% of tip blood (flow-weighted; median 13%, 95th percentile 55%) drains outside its own territory, so ONE GLOBAL Darcy solve. Built and reviewed (`CapillaryParams(advected=True)`, `--advected`; off = per-cell model bit for bit). 50 um with regions, per-cell against advected: extraction 0.544 against 0.511, territory tissue below 10 mmHg 0.0% against 13.2%, 18.7% of the capillary uptake moves between cells. 25 um runs on the cluster (results/run1129). Details: `docs/capillary_advected_field_spec.md`, "As built". |
| Advected capillary field at 25 um (cluster run1129, finished 2026-11-29) | Converged; the 50 against 25 um check passes (capillary uptake 2.166e-5 against 2.163e-5 cm3 O2/s, extraction 0.511 both) and the hypoxic far ends of the territories remain (territory cells below 10 mmHg 13.2% at 50 um, 15.4% at 25 um, against 0.0% in the per-cell model). Against the per-cell model at 25 um: capillary uptake 8.6% lower, tissue outside the nerve below 10 mmHg 26.8% against 12.8%. Cost: about 2 h per run, 90% in the CPU sweep. Details: `docs/capillary_advected_field_spec.md`, section "Results at 25 um". |
| Image channels (told to the owner by the biological collaborator, recorded 2026-11-29) | Green is SMA-488 (smooth muscle actin), red is endomucin-568, white is LYVE1-647 (lymphatic vessels). The Imaris files carry no channel names; by display colour channel 0 = green, channel 1 = red, channel 2 = white (F24_76 file) or light blue (F29_74 file). Voxel size from the headers: 2.57 um in x and y, 6.0 um in z. |
| Which image the tree belongs to (measured 2026-11-29) | The hand-traced tree and the nerve outline are in the frame of `E:\LivingEye\F29_74_1_5X_all_6um__singleViewStitch_Sbg_Dcv_imaris_p_0.ims` (background subtracted and deconvolved by the collaborator): at 500 random tree nodes that file is bright (median 1798 counts in channel 0, 1920 in channel 1, 430 in channel 2, against 18, 66 and 5 a few voxels away). In the F24_76 file the same points show no signal: it is a different sample. The label volume `stl_8bit` has the extent of the F24_76 file. Vessel tracing inside the nerve works from the F29_74 file (spec: `docs/vessel_trace_spec.md`). |

## Decisions taken on 2026-12-13 (project owner, page `.lavish/autoregulation-spec.html`)

Next addition to the flow and oxygen model: blood flow autoregulation after the Arciero group (wall tension model with
pressure, shear and conducted metabolic responses). Spec, sources and the measurements behind the first decision:
`docs/autoregulation_spec.md`.

| Topic | Decision |
|---|---|
| Basis | Equations in the form of Fry, Arciero et al. 2025 on the hybrid network of Albright et al. 2023 (the arterioles-only paper is Fry 2020 and is not the most recent). |
| Control state of the tree | Build and verify on reference networks first; the tree is settled afterwards. Measured reason: with the present fixed flows the tree loses 100 mmHg (median) from the inlet to a tip, so no plausible inlet pressure gives the wall model a valid state. |
| Tip signal | From the capillary territories. |
| Regulating vessels | All inside the published fit range, wider ones fixed. |
| Pressures | Decided by the owner on 2026-12-13 after the literature search (`docs/autoregulation_literature_pressures.md`, page `.lavish/autoregulation-pressures.html`): nominal set for a seated person, inlet 62, venous 6, outside the wall 4 mmHg; supine set of about 80 / 6 / 4 mmHg as a second case; inlet 50 mmHg as a sensitivity run (the value lamina models give the circle of Zinn-Haller; our inlet tip is 84 um wide); one outside pressure for the whole tree, not one per region. None of the three is measured in the vessels of the nerve; nearest direct values: ophthalmic artery 93/71 and ophthalmic vein 3.9 mmHg in lying monkeys (Hayreh and Edwards 1971), human orbital tissue 4.0 to 4.4 mmHg, 7 mmHg assumed behind the lamina by Guidoboni 2014. |
| Coupling | Quasi-steady outer loop. |
| First experiments | Autoregulation curve, response to demand, capacity 0 to 100%, raised outside pressure. |

## Decision taken on 2026-12-13 (project owner): which vessels and which inlets for the full size run

- **Vessels:** the networks of two bodies of the hand surface, the dark blue and the orange one on the page
  `Harvard_Manual_Optic_decimated_1mfaces/Harvard_Manual_Optic_decimated_1mfaces.top20_bodies_by_area.html`. All runs
  so far used the dark blue body alone. Checked against that page's colour map (tab20 over the surface-area rank):
  dark blue is rank 1 (208 mm2 of surface; skeleton tree 3 of the top-3 skeleton, 7,787 nodes) and orange is rank 3
  (93 mm2; tree 2, 1,848 nodes). The body of rank 2 (light blue, 119 mm2; tree 1) is NOT one of the two. The owner
  called them "the top 2 bodies by surface area"; the colours name ranks 1 and 3, and the colours are taken as meant
  because they are the two bodies with a wide trunk. Confirmed by the owner on 2026-12-13, together with the two inlet ends below.
- **Inlets:** the two largest vessels near the large-x end. They are the posterior ciliary arteries, as identified
  by the project's clinical collaborator. This replaces the earlier inlet (the tip with the largest x, an 84 um
  vessel of the dark blue body; rule 6 of `docs/netflow_modeling_rules.md`, confirmed 2026-12-03 and now superseded).
  Dark blue: the cut end of its trunk at x = 19.20, y = 4.56, z = 0.95 mm (344 um wide with the recomputed radii).
  Orange: the cut end of its trunk near x = 20.2, y = 7.3, z = 6.7 mm (width to be measured; the raw skeleton radii
  there are not usable).
- Inlet velocity: the 3.4 cm/s of rule 7 was derived for the central retinal artery. Colour Doppler values in 189
  healthy adults are the same in the short posterior ciliary arteries as in the central retinal artery (peak systolic
  11.2 against 11.0 cm/s, end diastolic 3.7 and 3.6 against 3.3 cm/s; Kaiser, Schotzau, Flammer 1996, Am J Ophthalmol
  122:364, doi:10.1016/s0002-9394(14)72063-x, PubMed abstract), so the value is kept. With inlets of this width the
  inflow is far larger than before (about 190,000 nl/min through a 344 um end against 9,806 nl/min).

## Decisions taken on 2026-12-13 (project owner, page `.lavish/two-body-network.html`): ends of the two-body network

The first build of the two-body network (`netflow_two_bodies_radii2`) showed three problems; the owner chose the
recommended answer to each.

- **Orange inlet:** the skeleton forks into two spurs at the cut face of the orange trunk and the inlet leaf sat on
  one of them (58 um end on a 430 um trunk). Decision: remove the end fork; the fork node becomes the inlet and takes
  the trunk's measured width.
- **Rule at the vessel ends for the full size run:** pressure boundaries instead of a fixed flow at every end. Inlets
  at 62 mmHg; after every other open end a fixed resistance to the venous 6 mmHg, with conductance = c x end width
  cubed; the one constant c set by 3.4 cm/s at the dark blue inlet. Reason: with fixed Murray flows the lowest
  pressure lay 417 mmHg below the inlet and half of the ends lay below the venous pressure; the regulation model
  needs this rule in any case.
- **Which wide ends are real openings:** Claude sorts every end near a wide vessel by rule (skeleton spur inside its
  parent vessel, hidden cut face, real cut end) and brings close-up pictures of the doubtful ones, showing the hand
  surface, for the owner or the clinical collaborator to label. No full size run before the ends are settled.

Implementation: `scripts/set_end_boundaries.py` (brief `docs/agent_briefs/end_boundaries_writer.md`) reads a finished
tree folder and a file of end labels and writes a new folder. The end resistances are not extra segments in the
network: the tool solves the network with the resistances and writes the equivalent netflow boundaries (inlets as
pressure nodes, every outlet with the flow the resistance gives), so the geometry the oxygen solvers read stays the
measured one. The conductances are kept in `end_boundaries.csv` for the regulation model.

## Labels of the wide ends (project owner, page `.lavish/end-labels.html`, 2026-12-13) and the network built from them

Of the 415 ends of the two-body network 404 were sorted by rule (2 inlets, 402 thin ends that stay open). The owner
labelled the other eleven from pictures of the full hand surface, taking Claude's reading in ten cases:

- stay open as outflow: end 2 (node 1652, orange), end 3 (node 2759, dark blue), end 6 (node 2582, dark blue). They
  are real ends of the traced surface; whether blood enters or leaves there is not known.
- no opening, removed with their end branch: end 1 (node 840), end 4 (2141), end 5 (2397, a ring of vessels the tree
  skeleton broke), end 7 (2119), end 8 (2369), end 10 (3287), end 11 (3028).
- end 9 (node 663, a 287 um vessel that seems to stop; Claude's reading was "cannot tell"): no opening added.

The labels are in `Harvard_Manual_Optic_decimated_1mfaces/two_bodies_end_labels.csv` (node numbers above are those of
`netflow_two_bodies_radii2`). Rules T1 to T8 of `docs/netflow_modeling_rules.md` record the method. One rule was
changed by Claude while building and told to the owner: the width of an end is the median of its last three
segments, not of its whole end branch (vessels narrow towards their ends).

Network built with them: `Harvard_Manual_Optic_decimated_1mfaces/netflow_two_bodies_radii2_ends` (9,612 nodes, 9,610
segments, 2 inlets, 405 outlets; node numbers differ from the input folder, `end_boundaries.csv` lists every end).

| | dark blue | orange |
|---|---|---|
| inlet end width (um) | 344 | 507 |
| inflow at 62 mmHg (nl/min) | 189,875 (3.4 cm/s, set) | 42,204 (0.35 cm/s over the 507 um width) |
| outlets | 344 | 61 |
| outlet pressures p5 / p50 / p95 (mmHg) | 6.6 / 16.1 / 58.4 | 30.7 / 56.9 / 61.4 |

c = 6.60536e-05 nl/min/mmHg/um^3. All nodal pressures lie between 6.4 and 62 mmHg; largest segment velocity 10.5
cm/s, median 1.4 mm/s. Three features of this network to keep in mind when reading results:

1. **One end takes 42% of the dark blue flow:** end 3 (282 um wide at its end, 60.5 mmHg), 80,350 nl/min. All other
   ends are 132 um or thinner.
2. **Most dark blue ends are poorly supplied:** 211 of the 344 dark blue outlets each take less than 0.1% of the
   flow, together 5.8% (median outlet pressure 9.4 mmHg against 47 mmHg for the other 133). They are the two side
   trees that hang on single links of 56 and 72 um. With the old fixed-flow rule this showed as pressures far below
   zero; now it shows as low flow.
3. **The orange artery carries a fifth of the dark blue flow** although its trunk is wider: its 61 ends are all
   thin (108 um or less) and their resistances limit the flow (median outlet pressure 56.9 mmHg). The same c holds
   for both bodies by the owner's rule.

Decision on feature 3 (project owner, in the session, 2026-12-13, on Claude's recommendation): the orange body keeps
the same end constant as the dark blue one. Reasons given to the owner: c stands for the vessel bed behind an end of a
given width, and nothing says that bed differs between the two arteries; a constant of its own, set to reach 3.4 cm/s
at the orange inlet (412,200 nl/min), would have to be about 20 times larger (1.31e-03) and would push ten times
the flow through the same 61 thin ends, to make up for branches of the orange body that were not traced. The orange
inflow is
therefore read as a lower bound: it is what the traced ends can carry. A run with a separate orange constant stays
possible as a sensitivity case (the tool takes one constant per run; it would need the two bodies built separately).

## First oxygen runs on the two-body network (2026-12-13, Rivanna, `results/run1213tb`, 50 and 25 um grids)

Same options as the single-tree runs `r2_main` and `r2_adv` (capillary model, nerve regions, sheath scale 0.1, human
parameters, inlet 75 mmHg), on `netflow_two_bodies_radii2_ends`; the box is the network's own (574 x 245 x 226 cells
at 50 um, 1148 x 490 x 452 at 25 um, same box through `--box-like`).
All runs converged. Local copies of the summaries: `cluster_results/results/run1213tb/*.json`.

| run | network | oxygen in (cm3 O2/s) | supplied volume (mm3) | extraction | sheath: mean PO2, demand met | gap | core |
|---|---|---|---|---|---|---|---|
| `r2_main` (earlier) | single tree, fixed flows | 3.61e-5 | 63 | 0.60 | 4.1 mmHg, 15% | 0.21, 1.3% | 0.0007, 0.01% |
| `tb50` | two bodies, 62 mmHg | 8.55e-4 | 1,600 | 0.50 | 23.1 mmHg, 50% | 2.0, 10% | 0.02, 0.15% |
| `tb50adv` | same, flowing capillary blood | 8.55e-4 | 1,600 | 0.45 | 27.2 mmHg, 49% | 2.9, 12% | 0.04, 0.21% |
| `tb50_p50` | inlet 50 mmHg, vessels passive | 6.72e-4 | 1,250 | 0.50 | 21.3 mmHg, 47% | 1.8, 9% | 0.02, 0.14% |
| `tb50_p80` | inlet 80 mmHg, vessels passive | 1.13e-3 | 2,127 | 0.50 | 25.4 mmHg, 54% | 2.2, 11% | 0.02, 0.16% |
| `tb25` | as `tb50`, 25 um grid, float32 | 8.55e-4 | 1,600 | 0.50 | 22.9 mmHg, 50% | 2.1, 10% | 0.02, 0.15% |

- The supplied volume follows from the rule that sizes capillary territories by perfusion (14 ml/100 ml/min): with 24
  times the blood the territories fill 1,600 mm3, 40% of the box. Most of that tissue lies outside the nerve.
- The core stays without oxygen in every run (99.5% or more of it below 1 mmHg). The finding of 2026-11-19 holds: the
  traced vessels do not supply the inside of the nerve.
- With flowing capillary blood (`tb50adv`) 8% of the supplied tissue lies below 1 mmHg and 17% below 10 mmHg (0% and
  0.2% in `tb50`): blood that has passed through much tissue of a large territory arrives empty.
- The pressure cases are passive: no regulation, same end constant, so the flows scale with the pressure difference
  (0.79 and 1.32 times). They are the baseline the regulation model will be compared with.
- Grid: the 25 um run agrees with the 50 um run in every number of the table (sheath mean 22.86 against 23.09 mmHg,
  demand met 49.72% in both; gap 10.38% against 10.15%; core 0.147% against 0.150%; extraction 0.5015 in both). The
  50 um grid is fine enough for the model without flowing capillary blood on this network.
  Cell by cell (`--compare`, job 24463564, block means of the 25 um field against the 50 um cells): mean difference
  0.05 mmHg, rms 0.26, largest 17 mmHg in single cells next to vessels; blood tension along the 9,610 segments
  differs by 0.024 mmHg in the flow-weighted mean, at worst 3.4 mmHg in a segment carrying 0.85 nl/min.
- Cost: setup (growing the territories) took 7 to 12 minutes and up to 58 GB of host memory at 50 um; the single
  tree needed 6 seconds. At 25 um: 2 h 13 min in all on an A100 80 GB, of which setup 7,275 s (17.6 times the 50 um
  setup for 8 times the cells), tissue solve 211 s; 286 GB of host memory, 57.5 GB on the GPU. The setup runs on
  the CPU and is now the cost of a run; it is the step to speed up before finer or repeated runs.

## Regulation comparison (2026-12-14, Rivanna `results/run1214reg`, page `.lavish/regulation-comparison.html`)

Asked by the owner on 2026-12-14: compare the oxygen tension with, without and with intermediate amounts of
autoregulation (capacity Reg 0 to 100%, and the mechanisms switched on one by one), with saved figures, an
interactive page, and a plot of the summed oxygen per YZ slice against x with a line at the circle of Zinn-Haller.

Where things are:
- Page and figures: `Harvard_Manual_Optic_decimated_1mfaces/regulation_comparison/` (`index.html`, `figures/*.png`,
  `data/`, `make_manifest.py`). Built by `scripts/oxygen_compare.py` from runs reduced by `scripts/oxygen_reduce.py`.
- Regulated runs: `scripts/regulated_oxygen.py` (loop between `flow_regulation/network.py` and the oxygen runner).
- Design: `docs/autoregulation_spec.md` section 7 (the points marked CHOSEN there are the assistant's, taken while the
  owner was away, and wait for the owner's word).

Fixed capillary territories. Every run of the comparison uses the capillary territories of the control run
(`--territories-from tb50.npz`), so a change of flow changes the tension and not the supplied volume. Check on the
real control run: `rigid_62` with the territories of `tb50` reproduces `tb50` to rounding (18 iterations both, uptake
equal to 3e-14 relative); the set-up step drops from about 2 minutes to 8 s.

Rigid vessels, territories of the control state, 50 um grid:

| Inlet (mmHg) | O2 carried in (cm3/s) | Extraction | Supplied tissue mean (mmHg) | Sheath mean / demand met | Gap | Core |
|---|---|---|---|---|---|---|
| 40 | 5.19e-4 | 0.730 | 17.5 | 18.8 / 46.7% | 1.50 / 8.4% | 0.013 / 0.10% |
| 50 | 6.72e-4 | 0.607 | 21.5 | 21.1 / 48.4% | 1.75 / 9.3% | 0.017 / 0.12% |
| 62 | 8.55e-4 | 0.501 | 25.0 | 23.1 / 49.7% | 2.00 / 10.1% | 0.021 / 0.15% |
| 70 | 9.77e-4 | 0.448 | 26.9 | 24.2 / 50.4% | 2.14 / 10.6% | 0.023 / 0.16% |
| 80 | 1.13e-3 | 0.395 | 29.0 | 25.4 / 51.1% | 2.30 / 11.1% | 0.025 / 0.17% |

Circle of Zinn-Haller. Estimate x = 3.0 mm (range 2.5 to 3.3 mm), not a measurement: the nerve outline of the label
file begins at x = 3.19 mm on the globe side, the circle lies in the sclera where the nerve leaves the globe, and the
traced vessels have their only local peak of circumferential course at x = 2.75 to 3.0 mm (106 segments,
circumferential share 0.65). The traced network holds no closed ring there.

Where the pressure drop lies (control state, 62 to 6 mmHg). Weighted by outlet flow, 83.3% of the drop lies in the
fixed end resistances, 14.6% in the regulating segments and 2.1% in the rigid trunks; at the median outlet the split
is 42% / 56% / 1.4%. Most of the flow leaves through a few wide ends at high pressure (flow-weighted mean end pressure
52.6 mmHg, median 29.5). Consequence: the traced vessels alone have little authority over the total inflow; the
vessels that would regulate most of it (below the tracing limit) sit inside the fixed end resistances.

Regulated runs (2026-12-14, `results/run1214reg` without and `results/run1214regb` with the metabolic response;
driver `scripts/regulated_oxygen.py`, wall equations `flow_regulation/network.py`, spec section 7). Every run uses the
capillary territories of the control run; at 62 mmHg every regulated case is the control state by construction.
Columns are inlet pressures in mmHg.

Blood inflow in % of control:

| Case | 40 | 50 | 70 | 80 |
|---|---|---|---|---|
| Rigid | 60.7 | 78.6 | 114.3 | 132.1 |
| Passive wall (Reg 0%) | 58.4 | 77.0 | 115.7 | 135.6 |
| Myogenic + shear, Reg 25% | 58.5 | 77.1 | 115.5 | 135.1 |
| Myogenic + shear, Reg 50% | 58.7 | 77.3 | 115.4 | 134.8 |
| Myogenic + shear, Reg 75% | 58.8 | 77.4 | 115.3 | 134.6 |
| Myogenic + shear | 59.0 | 77.5 | 115.2 | 134.4 |
| Myogenic | 61.5 | 79.2 | 113.9 | 131.4 |
| All three, Reg 25% | 62.3 | 79.4 | 113.8 | 131.3 |
| All three, Reg 50% | 63.3 | 80.0 | 113.4 | 130.3 |
| All three, Reg 75% | no steady state | 80.5 | 113.1 | 129.8 |
| All three (Reg 100%) | no steady state | 80.8 | 112.9 | 129.4 |

Mean tension in the sheath (mmHg):

| Case | 40 | 50 | 70 | 80 |
|---|---|---|---|---|
| Rigid | 18.84 | 21.05 | 24.21 | 25.41 |
| Passive wall (Reg 0%) | 18.00 | 20.64 | 24.44 | 25.91 |
| Myogenic + shear, Reg 25% | 18.03 | 20.66 | 24.42 | 25.85 |
| Myogenic + shear, Reg 50% | 18.08 | 20.69 | 24.40 | 25.81 |
| Myogenic + shear, Reg 75% | 18.12 | 20.70 | 24.39 | 25.79 |
| Myogenic + shear | 18.16 | 20.72 | 24.38 | 25.77 |
| Myogenic | 19.04 | 21.16 | 24.15 | 25.33 |
| All three, Reg 25% | 19.37 | 21.28 | 24.11 | 25.25 |
| All three, Reg 50% | 19.65 | 21.41 | 24.04 | 25.11 |
| All three, Reg 75% | no steady state | 21.51 | 23.99 | 25.03 |
| All three (Reg 100%) | no steady state | 21.58 | 23.96 | 24.97 |

Median diameter change of the segments (%):

| Case | 40 | 50 | 70 | 80 |
|---|---|---|---|---|
| Rigid | +0.0 | +0.0 | +0.0 | +0.0 |
| Passive wall (Reg 0%) | -4.7 | -2.4 | +1.5 | +3.4 |
| Myogenic + shear, Reg 25% | -4.1 | -2.1 | +1.2 | +2.6 |
| Myogenic + shear, Reg 50% | -3.2 | -1.6 | +0.9 | +2.0 |
| Myogenic + shear, Reg 75% | -2.8 | -1.4 | +0.8 | +1.8 |
| Myogenic + shear | -2.1 | -1.1 | +0.7 | +1.5 |
| Myogenic | -1.0 | -0.4 | +0.3 | +0.6 |
| All three, Reg 25% | +0.9 | +0.3 | -0.0 | +0.0 |
| All three, Reg 50% | +4.5 | +1.9 | -0.7 | -1.1 |
| All three, Reg 75% | no steady state | +3.0 | -1.2 | -2.0 |
| All three (Reg 100%) | no steady state | +3.8 | -1.5 | -2.6 |

What the runs show. (1) Regulation of the traced vessels moves the inflow only a little: at 40 mmHg all cases lie
between 58% and 63% of control (rigid 61%), at 80 mmHg between 129% and 136% (rigid 132%); full autoregulation would
hold 100%. The reason is the pressure split above (83% of the drop in the fixed end resistances). (2) The order of
the cases is the expected one: the passive wall is lowest at low pressure (its vessels narrow), shear works against
the myogenic response, the metabolic response adds the most. (3) For the oxygen the inlet pressure matters far more
than the regulation: sheath mean 23.1 mmHg at 62, 18.0 to 19.7 mmHg at 40 depending on the case. (4) The nerve core
stays unsupplied in every case (at most 0.17% of its demand).

How the loop with the oxygen solver was made to converge (all measured on 2026-12-14):
- Holding the metabolic signal fixed during a wall solve and updating it between passes (with 50% relaxation) swung:
  stimulus changes of 70 to 870 and diameter changes of 40 to 56% per pass at 60 mmHg on a 200 um grid.
- The signal now acts inside the wall integration through an estimate (`flow_regulation.network.Feedback`): it follows
  the diameters exactly (conduction operator) and the tip flows with every territory's oxygen uptake held fixed. With
  it every 2 mmHg step of the wall equations settles.
- The outer loop (oxygen solve, new estimate, wall equations) still two-cycled when undamped, because the estimate
  holds the blood tension along the vessels fixed while low-flow branches lose much oxygen through their walls. A
  rule that lets the segment saturations follow the flow (wall loss fixed) was tried and was worse (largest estimate
  error 18.6 against 4.4 stimulus units; the true losses scale only as about (Q_ref / Q)^0.35), so it was removed.
- Damping the blood data between passes (`blend`, `--relaxation 0.5`) converges: the largest diameter change halves
  per pass; 5 to 9 oxygen solves per pressure at 50 um reach a change below 0.05%.
- Not settled: with all three mechanisms at Reg 75% and 100%, the wall equations at 40 mmHg do not come to rest
  (tau_d 1 s, tau_a 20 s: diameters oscillate by 6% and 15% peak to peak; Reg 25% and 50% settle). Those two runs
  ran out of time (jobs 24472214, 24472217) and are not on the page. The driver now ends a case at the first
  pressure step of the walk whose wall equations do not settle: no oxygen run, `CASE_P.regulation.json` with
  `converged: false`, `unsettled_at_mmhg` and `amplitude`, exit code 1.
- Slower muscle did not help (`--tau-a-s`, reruns of 2026-12-14, jobs 24480349 to 24480352). tau_a 60 s (the value
  of the 2020 paper): Reg 100% does not settle at 44 mmHg (amplitude 0.197 of the control diameter), Reg 75% not at
  40 mmHg (0.073). tau_a 200 s: both finished 50 mmHg and then ran into the 2.5 h limit on the walk towards 40 mmHg
  (outcome unknown). Check that the time constant only decides whether a state is reached, not which: at 50 mmHg the
  converged inflows for tau_a 20, 60 and 200 s agree to 9 digits (Reg 100%: 153,416.1358 and 34,161.8397 nl/min;
  Reg 75%: 152,796.7817 and 33,982.4529), with the same number of passes (9 and 8).
- Reading: the model family is known to have limit cycles. According to PubMed, Arciero and Secomb (Math Med Biol
  2012; 29:163-80, [doi:10.1093/imammb/dqr005](https://doi.org/10.1093/imammb/dqr005)) show that the same wall and
  activation equations predict limit cycle oscillations (vasomotion) for certain ranges of wall shear stress,
  arterial pressure and oxygen consumption rate. The unsettled runs are therefore most likely a property of the
  equations at low pressure with a strong metabolic response (activation near 0 in many segments already at 50
  mmHg), not a solver fault. Not checked here: whether a steady state exists and is unstable, or does not exist.
  Options if these runs are wanted: report cycle averages (a model statement to make openly), or follow the
  steady branch with a Newton solve of the steady equations instead of time integration.

Reviews of 2026-12-14 (adversarial, two reviewers; no critical finding). Capillary territories taken from a
reference run (`--territories-from`): 4 major points fixed (a chained reference is refused; the territory statistic
runs over the reference's cells; tips are matched by position, not only by index; sizing options together with a
reference are an error). Regulation on the network and the driver: mismatched files after a failed pressure
(old files are now cleared first), unsettled states (the driver stops, see above), input errors that escaped the
error handling (caught), and test gaps (tests added). Independent re-implementations by the reviewer agree with the
flow solve, the wall steady states, the conduction and the Feedback estimate to 6e-7 or better. The three checks the
territories reviewer asked for on the page's runs pass (control run has no reference of its own; no "carry no
blood" warning; at most 776 of 13,261,689 cells dropped out of a territory; all runs share the control run's
options, box, grid and capillary parameters). A second review round on the territories fixes confirmed them (default
path bit-identical to the committed code; arrays of 14 runs on references in the old file format bit-identical) and
left three test gaps and four small points, which are done: the runner hands the tip positions to the solver
(tested), a run keeps its own `--advected`, a differing tissue definition (`--tissue-distance`, `--regions`) is
warned about, and the napari panel no longer takes a run made with a reference as its own result. Known gap in the
tests of the regulation stage: no small network that oscillates on its own.

## Roadmap items stated by the project owner

1. Nerve region, step 1: find a way to map out the region of the nerve (likely not trivial) and record and compare
   oxygen values inside and outside it.
2. Nerve region, step 2 (only if step 1 succeeds): treat the nerve as a different tissue with greater oxygen demand,
   a more active sink of oxygen and possibly other solutes.
3. DuMux as a future exploration: an existing C++ framework with embedded vessel-tissue models. It targets Linux; this
   machine has Docker Desktop, so developing in a Linux container is the plausible route. Not tested here.
4. A learned surrogate (neural operator or similar) only after a trusted whole-field solver exists, for parameter
   sweeps; a learned or fitted capillary exchange term would need capillary-resolved imaging as training data.

## Status at 2026-11-17 (written before a usage pause, so work can be resumed)

SUPERSEDED in part: the four "decisions waiting" below were answered on 2026-11-17 (table above), the briefs now live in
`docs/agent_briefs/`, and all the work listed as in progress has finished (bindings and panel reviewed and fixed twice,
grid solver three fix rounds, FFT solver verified on boxes; see `docs/fft_greens_spec.md`, Status).

Documents: `docs/whole_field_oxygen_spec.md` (grid solver), `docs/fft_greens_spec.md` (FFT Green's solver, requested
by the owner on 2026-11-17 to be built in parallel), `docs/oxygen_literature_notes.md` (all literature findings).
Agent brief files (self-contained, a fresh agent can be started with a one-line prompt pointing at them) are in the
session scratchpad folder `briefs\`: `COMMON.md`, `field_writer.md`, `greens_fixer.md`, `oxygen_reviewer.md`,
`fft_writer.md`, and the three finished literature briefs. The scratchpad is temporary: copy the briefs if they must
survive a reboot.

Work in progress when this was written (none of it reviewed or verified by the lead yet):
- Grid solver milestone A: writer running (`oxygen_field/`, `tests/test_oxygen_field.py`).
- `greens` bindings fix round: fixer running. Open items are listed in `briefs\greens_fixer.md` (crashes from ordinary
  arguments, silent wrong results, Ctrl-C, build fallbacks, memory safety, tests). The 16,000 vessel point limit was
  reported lifted by the previous writer (63,000 points in 611 s using 27.7 GiB), not yet reviewed.
- Viewer Oxygen panel: written; adversarial review parts 1 and 2 received, more due. Findings to fix so far: deleting
  an oxygen layer breaks later runs; inlet 0 crashes the display; "NOT CONVERGED" and "OUTDATED" markers get lost
  after cancel or failed runs; nothing on the layers marks a non-converged result; a hard-killed viewer leaves the
  solver running; temp folders left after late cancels; the grid limit does not bound run time (cost follows vessel
  points); NetFlow summary says segments are flowing when none are.
- FFT Green's solver: spec written, not started.
- Box cut-out (`scripts/netflow_to_greens.py`): done, reviewed twice, 53 tests.
- Nothing is committed to git.

Decisions waiting for the owner:
1. Consumption rate: proposal 2.5e-4 cm3 O2/cm3/s for the myelinated nerve (range 1.5e-4 to 5e-4) and 6e-4 for the
   nerve head; see the literature notes, section 6.
2. Michaelis constant: lower to 1 to 2 mmHg, or keep 10.5 and scale the maximum by about 1.5.
3. Species of the nerve (sets the hemoglobin curve).
4. Tissue D*alpha: lower from 9.37e-10 to about 6e-10.

Check still to do: solved blood flow per tissue volume against measured optic nerve perfusion (literature notes,
section 5), before interpreting any oxygen map.

## Placeholders that still need a source

- Maximum oxygen consumption, Michaelis constant, tissue diffusivity times solubility, hemoglobin parameters: currently
  the brain values shipped with GreensV4_GPU (`SoluteParams.dat`).
- Inlet oxygen tension: 80 mmHg, chosen by the assistant as a working value, no source.
- Wall resistance for vessels wider than 50 um: the upstream table ends at 50 um and the code holds the last value
  (0.730) for anything wider, which covers most of our vessels.
