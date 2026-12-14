# NetFlow modeling rules and their sources

This file records every rule used to turn a skeleton into a NetFlow simulation, where each rule
comes from, and what its limits are.

- **cited**: the rule rests on a publication.
- **derived**: a number calculated by us from cited publications.
- **expert review**: a rule the project owner defined after manually inspecting the data; no
  literature reference.
- **our choice**: an engineering decision with no literature basis found; revisit before publishing.
- **test assumption**: chosen by the project owner to get a first simulation running.

Citations under "Retrieved from PubMed" were looked up and their abstracts read on 2026-11-16.
Citations under "From the NetFlowV2 README" are the ones the upstream authors give for their own
model and were not independently retrieved.

Implementation: `scripts/swc_to_netflow.py` (network construction) and `netflow_py/` (solver).

## Current test case

The largest skeleton tree of `Harvard_Manual_Optic_decimated_1mfaces` after removal of short
terminal branches (7,786 nodes, 7,785 segments, 351 terminal tips). Which vessel this tree is has
not been established; the inlet and outlet assignments below are test assumptions. Results are not
physiological predictions.

Result with the rules below (direct solver, 2026-11-16):

| | Phase separation off | Phase separation on |
|---|---|---|
| Converged | yes, 2 iterations | yes, 2 iterations |
| Inflow | 15,704 nl/min | 15,704 nl/min |
| Inlet pressure above the reference outlet | 43.2 mmHg | 45.5 mmHg |
| Lowest nodal pressure | -20.3 mmHg | -25.0 mmHg |
| Segment velocity, median / 99th percentile / max | 0.20 / 29.9 / 44.9 mm/s | same |
| Wall shear stress, median / 99th percentile / max | 0.52 / 69 / 113 dyn/cm2 | 0.56 / 73 / 136 dyn/cm2 |
| Hematocrit | 0.45 everywhere | 0 to 0.63 |

Pressures are relative to the reference outlet at 0 mmHg, so negative values only mean "below that
outlet". Every outlet's simulated outflow matches its assigned share to about 1e-6.

Files: `Harvard_Manual_Optic_decimated_1mfaces/netflow_largest_tree/`.

## Rules

| # | Rule | Value | Status | Source |
|---|------|-------|--------|--------|
| 1 | Which vessels are simulated | Largest connected tree by skeleton node count, after removing terminal branches of 3 nodes or fewer | largest tree: test assumption; branch removal: expert review | project owner, see note |
| 2 | Zero-length edges | The two nodes are merged; the merged node takes the larger radius | our choice | none |
| 3 | Radius cleaning | Running median over 5 consecutive nodes along each branch, then a floor of 6 um | our choice | none found (6 um is one voxel of the acquisition) |
| 4 | Segment diameter | Sum of the two end-node cleaned radii (twice their mean) | our choice | none |
| 5 | Tip diameter | For a terminal tip, twice the median raw radius over its whole terminal branch (excluding the branch point), and at least twice the radius floor of rule 3 | our choice | none found |
| 6 | Inlet location | The terminal tip with the largest x (proximal side of the image) | confirmed by the owner on 2026-12-03 | project owner |
| 7 | Inlet magnitude | Mean velocity 3.4 cm/s, converted to flow with the inlet tip diameter | derived | [1], [2] |
| 8 | Outlets | Every other terminal tip is an outlet | test assumption | project owner |
| 9 | Outlet flow division | Inflow divided among outlets in proportion to tip diameter cubed (Murray's law) | cited | [6], [8], [9] |
| 10 | Outlet diameter cap | For the division only, an outlet's diameter is capped at the inlet tip diameter (rule 5; 99.0 um here) | cited (consequence of Murray's law) | [6], [7] |
| 11 | Pressure reference | The outlet tip with the smallest x, held at 0 mmHg; it carries its own share by mass conservation | our choice | none (only pressure differences enter the equations) |
| 12 | Hematocrit | 0.45 at the inlet and, with phase separation off, everywhere | typical value | not verified, see note |
| 13 | Apparent viscosity | In vivo viscosity law as a function of diameter and hematocrit, as implemented in NetFlowV2 | cited | [10], [11], [13] |
| 14 | Phase separation at bifurcations | Optional; the NetFlowV2 bifurcation law | cited | [11], [12], [13] |
| 15 | Flow convergence tolerance | 1e-6 of the inflow instead of NetFlowV2's fixed 0.001 nl/min | our choice (numerical) | none |

## Rules of the two-body network (owner's decisions of 2026-12-13)

For the full size run the network holds two bodies of the hand surface (dark blue and orange on the top-20 page; the
decisions are in `docs/oxygen_modeling_notes.md`). Rules 2 to 4 and 12 to 15 above hold unchanged. Rules 1 and 5 to 11
are replaced by the rules below. The old rules stay in the code (`scripts/swc_to_netflow.py` without inlet points) and
describe every result before 2026-12-13.

Implementation: `scripts/swc_to_netflow.py --inlet-xyz-um` (which trees), `scripts/recompute_tree_radii.py`
(diameters from the full hand surface) and `scripts/set_end_boundaries.py` (rules T3 to T8). The labels of T3 and T4
are in `Harvard_Manual_Optic_decimated_1mfaces/two_bodies_end_labels.csv`, one row per end with who decided and why.

| # | Rule | Value | Status | Source |
|---|------|-------|--------|--------|
| T1 | Which vessels are simulated | The trees holding the chosen inlets: the dark blue and the orange body, after removal of terminal branches of 3 nodes or fewer (old rule 1) | owner's decision | project owner, 2026-12-13 |
| T2 | Segment diameter | Measured on the full hand surface along each segment (`recompute_tree_radii.py`); outer wall as hand-segmented | owner's decision of 2026-11-30 | see that script's docstring |
| T3 | Inlets | The trunk ends near the large-x end of each body: posterior ciliary arteries. Dark blue at x 19.20, y 4.56, z 0.95 mm; orange at x 19.90, y 7.43, z 7.02 mm (the node where its skeleton forked at the cut face, both fork spurs removed) | expert identification | the project's clinical collaborator, through the owner |
| T4 | Ends that are no openings | Removed with their terminal branch. By rule: a terminal branch shorter than the radius of the vessel it joins (a skeleton spur inside that vessel; 2 ends). By label from pictures of the hand surface: 5 more ends (spur, side pocket, a ring of vessels broken by the tree skeleton, thin vessels whose width is read too large) | expert review | owner's labels of 2026-12-13, page `.lavish/end-labels.html` |
| T5 | Boundary at an inlet | Pressure 62 mmHg (seated; second case supine about 80 mmHg, sensitivity run 50 mmHg) | owner's decision, derived | `docs/autoregulation_literature_pressures.md` |
| T6 | Boundary at every other end | A fixed conductance g = c x d_end^3 to the venous pressure, 6 mmHg. d_end capped at the widest inlet end of the tree | owner's decision; cube: cited | Murray [6], Sherman [7]; outflow by the cube of the diameter [8], [9] |
| T7 | End diameter d_end | Median of the diameters of the last three segments of the terminal branch, counted from the end | our choice | none; see note |
| T8 | The constant c | One value for both trees, set so that the inflow at the dark blue inlet is 3.4 cm/s times the lumen area of its end diameter (rule 7) | owner's decision | project owner; velocity: [1], [2] and the note on rule 7 |

Notes.

- **Why T5 and T6 replace fixed flows.** With a fixed Murray share at every end (rules 8 to 11) the two-body network
  gave a lowest pressure 417 mmHg below the inlet and half of the ends below the venous pressure: two side trees with
  209 of the 350 dark blue ends hang on single links of 56 and 72 um, and a prescribed flow is forced through them
  whatever pressure it takes. With T5 and T6 every pressure lies between the venous and the inlet pressure, and an
  end behind a narrow link gets less flow instead. The regulation model (`docs/autoregulation_spec.md`) needs
  pressure boundaries in any case.
- **How T6 is written to the files.** The end conductances are not extra segments (the oxygen solvers would read them
  as vessels). With phase separation off the conductances of the segments do not depend on the flows, so the network
  with end conductances is linear; `set_end_boundaries.py` solves it and writes the equivalent netflow boundaries:
  inlets as pressure nodes, every outlet with the flow g (p_end - 6 mmHg). The conductances are kept in
  `end_boundaries.csv`. If diameters change (regulation), the flows must be solved again with the same conductances.
- **T7.** Vessels narrow towards their ends (one orange end: 332 um down to 52 um over its last 1.7 mm), so the median
  over the whole terminal branch (old rule 5, made for the raw skeleton radii with their spikes) overstates the end.
  The diameters of T2 are measured per segment and have no such spikes. Limit: a terminal branch of one or two
  segments that starts inside a wide vessel still reads too wide; the two such ends that would have drawn more than
  1% of the flow were removed by label (T4).
- **T4, rings.** The hand surface holds rings of vessels; a tree-shaped skeleton breaks each ring at some point and
  leaves an end there. One wide end of this kind was removed by label. The flow solver can handle rings, the files
  around it assume trees; joining broken rings is not done.
- **T4, limit.** Cut faces of wide vessels that the skeleton does not mark with a wide end were looked for in the
  skeleton only (a wide vessel that stops with nothing half as wide beyond it: 7 places, none taken as an opening),
  not on the surface itself.
- **T3, T6: direction of flow.** Three wide ends are real ends of the traced surface (rounded tips of vessels of 108
  to 282 um at their ends). Whether blood enters or leaves there is not known; they are outlets by the owner's label.

## Notes on the rules

### Rule 7: inlet velocity

The vessel of about this calibre that runs inside the optic nerve is the central retinal artery.
Pemp et al. [2] report its diameter within the optic nerve as 166 +/- 10 um in healthy controls.
Garhofer et al. [1] report total retinal blood flow, which that artery carries, as 44.0 +/- 13.3
uL/min in 64 healthy subjects. Dividing 44.0 uL/min by the cross-section of a 166 um lumen gives a
mean velocity of 3.4 cm/s. This figure is our calculation from the two papers; neither reports it.

An earlier version of this test used the ophthalmic artery value of 18 +/- 4 cm/s measured by
transcranial Doppler [3]. That artery is about a millimetre wide and carries about 10 mL/min
[4], [5]; imposing its velocity on a 100 um vessel gave pressure differences of several hundred
mmHg, so it was replaced.

Limit: this assumes the inlet tip behaves like a central retinal artery, which has not been shown.

### Rules 9 and 10: Murray's law outlet division and cap

Murray [6] derived that, in a vascular tree that minimizes the combined cost of pumping blood and
maintaining blood volume, flow through a vessel is proportional to the cube of its radius. Sherman
[7] states the resulting branching relation: the cube of the radius of a parent vessel equals the
sum of the cubes of the radii of its daughters. It follows that no daughter is wider than its
parent, which is the basis for capping outlet diameters at the inlet diameter.

Using the cube relation for outflow boundary conditions is established practice. Chnafa et al. [8]
compared outflow strategies on 70 cerebral aneurysm models and conclude that equal (zero) pressure
at all outlets "should be avoided", having no physiological basis, and that dividing outflow by
outlet diameter cubed gives flow rates closer to reported physiological values. Saalfeld et al. [9]
reach the same conclusion.

What we observed supports this. With equal pressure at all 350 outlets, 96.6 percent of the inflow
left through a single tip 944 um along the vessel from the inlet. With the cube rule but no cap and tip diameters
taken from the last segment, three tips with apparent diameters of 687 to 805 um (on a tree whose
inlet is 100 um wide) took 72 percent of the inflow. With rules 5 and 10, 47 outlets are capped and
no outlet takes more than 0.6 percent.

Limits:
- Both [8] and [9] note that the cube rule is sensitive to where the model is truncated, and both
  propose bifurcation-by-bifurcation splitting as an improvement. That is not implemented here.
- With 47 of 350 outlets capped at the same value, the division is partly set by the cap rather
  than by measured calibres. This reflects unreliable tip radii in the skeleton.
- Exponents other than 3 are used in the literature ([9] also tests 2). Only 3 is implemented.

### Rule 1: removal of short terminal branches

This rule has no literature reference. It comes from the project owner's manual expert review of
the skeletonization: the mesh-to-skeleton algorithm leaves small side branches inside larger
vessels where no real branch exists. Removing terminal branches of 3 nodes or fewer is a general
rule that cleans up most of them.

Limit: the rule is a heuristic. It does not remove every spurious branch and it can remove a real
short branch. Imperfect segmentation and skeleton data are a study limitation that the analysis has
to work around, and should be reported as such.

### Rules 3 and 5: radius clean-up

No literature basis was found for the specific choices (window of 5, floor of one voxel, branch
median for tips). They were chosen because the raw skeleton radii contain outliers: the median is
42 um but single nodes reach 1,661 um, and spikes at the ends of branches survive a running median
because its window is cut short there.

### Rule 12: hematocrit

0.45 lies within the usual adult range. A clinical reference chapter (Billett, in Clinical Methods,
PMID 21250102) is indexed in PubMed, but its text could not be retrieved, so this value is not
verified against a source.

### Rules 13 and 14: viscosity and phase separation

These are NetFlowV2's own models, used unchanged. The viscosity law comes from Pries et al. [10],
who fitted flow resistance in rat mesentery microvessels in vivo. The NetFlowV2 README gives [11],
[12] and [13] as the sources of the exact equations.

Limit: these laws were derived for microvessels. With phase separation on, the simulation does not
always converge on networks with stagnant or dead-end segments.

### Solver choice

The direct solver is used. On this tree with Murray outlets the original relaxation solver reached
the same flows without phase separation but reported that its pressure iteration had not converged,
and produced non-finite values with phase separation.

## References

Retrieved from PubMed:

1. Garhofer G, Werkmeister R, Dragostinoff N, Schmetterer L. Retinal blood flow in healthy young
   subjects. Invest Ophthalmol Vis Sci. 2012;53(2):698-703. https://doi.org/10.1167/iovs.11-8624
2. Pemp B, Cherecheanu AP, Garhofer G, Schmetterer L. Calculation of central retinal artery
   diameters from non-invasive ocular haemodynamic measurements in type 1 diabetes patients. Acta
   Ophthalmol. 2013;91(5):e348-e352. https://doi.org/10.1111/aos.12069
3. Lee LA, Vavilala MS, Lam AM, et al. Ophthalmic artery blood flow velocity increases during
   hypocapnia. Can J Anaesth. 2004;51(4):388-392. https://doi.org/10.1007/BF03018245
4. Ambarki K, Hallberg P, Johannesson G, et al. Blood flow of ophthalmic artery in healthy
   individuals determined by phase-contrast magnetic resonance imaging. Invest Ophthalmol Vis Sci.
   2013;54(4):2738-2745. https://doi.org/10.1167/iovs.13-11737
5. Kristiansen M, Linden C, Qvarlander S, et al. Feasibility of MRI to assess differences in
   ophthalmic artery blood flow rate in normal tension glaucoma and healthy controls. Acta
   Ophthalmol. 2021;99(5):e679-e685. https://doi.org/10.1111/aos.14673
6. Murray CD. The physiological principle of minimum work: I. The vascular system and the cost of
   blood volume. Proc Natl Acad Sci U S A. 1926;12(3):207-214.
   https://doi.org/10.1073/pnas.12.3.207
7. Sherman TF. On connecting large vessels to small. The meaning of Murray's law. J Gen Physiol.
   1981;78(4):431-453. https://doi.org/10.1085/jgp.78.4.431
8. Chnafa C, Brina O, Pereira VM, Steinman DA. Better than nothing: a rational approach for
   minimizing the impact of outflow strategy on cerebrovascular simulations. AJNR Am J Neuroradiol.
   2018;39(2):337-343. https://doi.org/10.3174/ajnr.A5484
9. Saalfeld S, Voss S, Beuing O, Preim B, Berg P. Flow-splitting-based computation of outlet
   boundary conditions for improved cerebrovascular simulation in multiple intracranial aneurysms.
   Int J Comput Assist Radiol Surg. 2019;14(10):1805-1813.
   https://doi.org/10.1007/s11548-019-02036-7
10. Pries AR, Secomb TW, Gessner T, Sperandio MB, Gross JF, Gaehtgens P. Resistance to blood flow
    in microvessels in vivo. Circ Res. 1994;75(5):904-915. https://doi.org/10.1161/01.res.75.5.904

From the NetFlowV2 README (not independently retrieved):

11. Pries AR, Secomb TW. Microvascular blood viscosity in vivo and the endothelial surface layer.
    Am J Physiol Heart Circ Physiol. 2005;289:H2657-H2664.
12. Pries AR, Ley K, Claassen M, Gaehtgens P. Red cell distribution at microvascular bifurcations.
    Microvasc Res. 1989;38:81-101.
13. Pries AR, Secomb TW. Blood flow in microvascular networks. In: Tuma RF, Duran WN, Ley K,
    editors. Handbook of Physiology: Microcirculation. 2nd ed. San Diego: Academic Press; 2008.
    pp. 3-36.
