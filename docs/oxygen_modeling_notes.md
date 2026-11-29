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
