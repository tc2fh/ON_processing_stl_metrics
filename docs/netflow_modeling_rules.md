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
