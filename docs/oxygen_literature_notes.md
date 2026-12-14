# Oxygen modeling: literature notes (searches of 2026-11-16/17)

Collected by literature-search agents for the whole-field oxygen solver. Read with `docs/oxygen_modeling_notes.md`
and `docs/whole_field_oxygen_spec.md`.

How far to trust this file:
- Most sources were read through a web-fetch tool that summarises pages, often truncated; exact wording and numbers
  must be checked against the original before anything is cited in a paper.
- Tags: [V] opened in the session (abstract or full text), [S] seen only as a search excerpt, [R] recalled from
  memory, [E] an estimate or reasoning by the search agent or the assistant, not literature.
- The consumption-rate search had not reported when this file was written; its section is provisional.

## 1. Who has done comparable simulations

- No published tissue oxygen simulation on an explicit vessel network over a domain as large as ours
  (24.7 x 9.6 x 7.2 mm) was found. No GPU finite-volume oxygen-network paper was found. [E from the searches]
- Ventimiglia, Linninger 2023, Int J Numer Method Biomed Eng 39(8):e3735, doi:10.1002/cnm.3735, PMID 37246333 [V].
  Closest analogue of our plan. Uniform Cartesian finite volumes; vessel graph; blood unknowns eliminated by a Schur
  complement (triangular under topological order); GMRES preconditioned by a direct DST (FFT) Poisson solve; Newton
  for the Hill curve; coarse-grid solutions as initial guesses. 636,350 segments in 3 x 3 x 1.3 mm; 66.6 M voxels
  nonlinear in 8.8 min, 535 M in 58.7 min, 1,002 M in about 7.3 h, MATLAB on one Xeon W-2125 with 256 GB, no GPU.
  First-order consumption as the main case; Michaelis-Menten as an appendix case without noticeable slowdown.
- Hartung et al. 2021, PLoS Comput Biol 17(1):e1008584, doi:10.1371/journal.pcbi.1008584 [V]. Uniform Cartesian
  voxels classified as lumen, endothelial or extravascular; exchange only in endothelial cells, no near-field
  correction; about 1 M segments and 100 M cells in 3 x 3 x 1.2 mm; mesh independence at about 5 um for
  capillary-scale cortex; tetrahedral meshes need about 9.2 times the elements and often fail to mesh.
- Lu, Hu, Ying 2021, PLoS ONE 16(2):e0247641, doi:10.1371/journal.pone.0247641 [V]. Finite differences, Peskin delta
  line sources with a local correction, multigrid and Newton for Michaelis-Menten, no-flux boundary; 3D network of
  7,815 vessels; cost slightly above linear; 512^3 in about 8,200 s serial on a desktop CPU; reports instability when
  the steady tissue problem is fully solved at each outer step (they use a pseudo-time step).
- Celaya-Alcala et al. 2021, J Cereb Blood Flow Metab 41(3):656-669, doi:10.1177/0271678X20927100 [V]. Secomb's
  Green's method, 4,908 segments in about 600 x 600 x 660 um: the "extensive" Green's-method case is far below our
  scale. Uses M0 = 7.5 cm3 O2/100 cm3/min and P0 = 10.5 mmHg for cortex.
- Pastor-Alonso et al. 2024, PLoS Comput Biol 20(5):e1011973, doi:10.1371/journal.pcbi.1011973 [V]. Coarse Cartesian
  finite volumes (cells 20 to 80 um, vessel radius 4.8 um) plus an analytic Green's correction near each vessel,
  Michaelis-Menten by Newton, errors below 1%; 2D only. Code: doi:10.5281/zenodo.8383820.
- Optic nerve: Hua et al. 2022, Exp Eye Res 220:109105, doi:10.1016/j.exer.2022.109105 [V], monkey lamina cribrosa
  with Secomb's Green's method and fully explicit 8 um vessels. Retrolaminar nerve: only a 1D radial multi-compartment
  model, Song, Xu, Eisenberg, Huang 2024, arXiv:2401.08853 [V in part].

## 2. Uniform against adaptive grids

- Every large tissue-oxygen solve found uses a uniform Cartesian grid; no octree or adaptive oxygen solver around a
  vessel network was found. The literature treats near-vessel error with a sub-grid correction, not refinement
  (Gjerde, Kumar, Nordbotten, arXiv:1910.11785 [V]).
- GPU status: AMReX is the only mature GPU elliptic adaptive stack found [V]; p4est and t8code manage the mesh on the
  CPU [V]; Basilisk's GPU mode is not adaptive [V]; NanoVDB has fixed topology and no solvers [V].
- Throughput: a tile-based GPU octree multigrid reports above 200 M cells/s for whole Poisson solves on one RTX 4090
  (Wang, Sun, Zhu 2026, arXiv:2604.18886 [V]); adaptive per-cell throughput about 31% below uniform in foap4
  (arXiv:2605.07612 [V], explicit hydrodynamics).
- [E] Memory for a matrix-free multigrid-Krylov solver: about 40 bytes per cell in single and 80 in double precision,
  so 214 M cells need about 9 GB or 17 GB; the uniform ceiling on 32 GB is about 13 to 16 um.
- [E] Fraction of our box within 100 um of a vessel 6 to 14%, within 200 um 17 to 42% (tube formula with assumed total
  length; measure with a distance transform). Net time gain of adaptivity about 1 to 4 times at best.
- Adaptivity would start to pay if cells of 13 um or smaller are needed, the domain grows four times or more, the
  measured near-vessel fraction is below about 5%, or capillaries become explicit.

## 3. Coupling thin vessels to the grid (line sources)

- Uncorrected line or surface sources converge optimally only when the cell is about the vessel radius or smaller
  (Koch, Schneider, Helmig, Jenny 2020, J Comput Phys, doi:10.1016/j.jcp.2020.109370, arXiv:1905.03346 [V]); on their
  coarse grid the flux error was about 30% against about 10% with a distributed kernel. Helpers disagreed on the
  abstract's improvement factor ("3" or "33"): check.
- Peaceman-type well correction (equivalent radius about 0.2 h) is valid for grid-aligned, centered sources only; for a
  slanted source the error was above 5% and grew under refinement, against under 0.5% for a kernel model (Koch, Helmig,
  Schneider 2020, J Comput Phys 410:109369, arXiv:1907.12653 [V]).
- Kernel method: spread the source over a cylinder of radius rho_k and scale the exchange by a factor containing
  ln(rho_k / R) - 1/2 (constant kernel). Orientation independent. Limits: kernels overlap at bifurcations; derived for
  linear problems (Koch 2022, arXiv:2106.06358 [V]).
- Singularity removal: Gjerde et al., arXiv:1812.03055 and arXiv:1810.12979 [V]; assumes radius much smaller than the
  cell, linear problem.
- [E] For an axis-aligned line source, wall minus cell value = (q' / (2 pi k)) ln(0.2 h / R): zero near h = 5 R,
  matching the error minimum Pastor-Alonso et al. report. With a resolve threshold of two cells per diameter, embedded
  vessels with h/R between 1 and 5 have an order-one correction: this band is the accuracy risk of our hybrid.
- DuMux's unreleased 3.11 changelog fixes a kernel-coupling bug: exchange underestimated by about a factor of two when
  one tissue cell holds several vessel elements in a row [V]. Our tests must cover that case.
- No published 3D test of any correction for oxygen on a uniform Cartesian grid with oblique vessels was found, nor a
  published "resolve wide, embed thin" oxygen method.

## 4. The unresolved capillary bed

Published families, in rising cost:
1. Lumped capillary compartments per terminal arteriole: Albright et al. 2023, Math Biosci 357:108969,
   doi:10.1016/j.mbs.2023.108969 [V] (retina; imaged arterioles by Green's method, capillaries as parallel Krogh
   cylinders).
2. Perfusion zones per vessel tip: Fritz et al. 2022, Int J Numer Method Biomed Eng 38:e3612, arXiv:2201.05392 [V];
   code github.com/CancerModeling/Flows1D0D3D.
3. Darcy capillary continuum coupled to discrete trees (flow only, never validated for oxygen): Peyrounette et al.
   2018, PLoS ONE 13:e0189474 [V]; Shipley et al. 2020, doi:10.1093/imammb/dqz006 [V]; Sweeney et al. 2024,
   doi:10.1002/cnm.3832 [V]; Vidotto et al. 2019, arXiv:1811.10373 [V]. Pressures are reproduced to 4 to 14%;
   per-vessel flows are not (up to 177 +/- 408% error).
4. Fully continuum multi-compartment: Jozsa et al. 2021, doi:10.1098/rsfs.2019.0127 [V]; Bing, Jozsa, Payne 2024,
   doi:10.1016/j.cmpb.2024.108433 [V abstract, preprint].
5. Synthetic capillary networks: Smith et al. 2019, doi:10.3389/fphys.2019.00233 [V abstract].

Parameters found: human capillary length density 255 +/- 119 mm/mm3 in cortex and 160 +/- 96 in white matter
(Kubikova et al. 2018, doi:10.1016/j.jchemneu.2017.11.005 [V abstract]); capillary volume fraction 1.42% and surface
per volume 627 mm2/mm3 (Bing 2024, cortex-derived). Not found: measured optic nerve capillary density or vessel volume
fraction.

[E] Smallest faithful addition to a grid solver: give each arterial tip its nearest-tip territory with an exchange
source proportional to (capillary blood value - tissue value), closed by an oxygen balance on the tip's flow; no
extra flow solve. Caution: our 12 um cutoff also removes pre-capillary arterioles, so tree tips are not true terminal
arterioles.

## 5. Flow per tissue volume: a check to make before interpreting any oxygen map

- Sheep intracranial optic nerve blood flow 14 +/- 1 ml/100 g/min (Weinstein et al. 1982, IOVS 23:640, PMID 7129807
  [V abstract]); white-matter perfusion target 21 ml/100 ml/min in Jozsa et al. 2021 [V].
- [E, assistant's arithmetic] Our largest tree carries 15,704 nl/min at its inlet into a 1.707 cm3 bounding box:
  about 0.9 ml/100 ml/min, roughly fifteen times lower. The comparison is rough (the box is much larger than the nerve,
  one tree of several, assumed boundary conditions), but oxygen delivery is capped by flow times arterial content, so
  no capillary model can close a deficit that comes from too little flow. Pin this number down first.

## 6. Oxygen consumption rate and related parameters (consumption search, complete)

Headline: no direct measurement of optic nerve oxygen consumption per tissue volume was found for any species,
retrobulbar or nerve head. Every published optic nerve head model says so and assumes a value. The proposal below is
the search agent's reasoning from indirect evidence; the owner judges the sources (decision F).

Conversion used: 1 ml O2/100 g/min x 1.04 g/cm3 / 6000 = 1.733e-4 cm3 O2/cm3/s. Our default 0.00125 cm3/cm3/s is
7.2 ml/100 g/min (Secomb's cortex value).

Proposal [E]:
- Retrobulbar myelinated nerve: actual uptake 2.5e-4 cm3 O2/cm3/s, range 1.5e-4 to 5e-4 (0.2 times the default, range
  0.12 to 0.4). Evidence indirect but convergent: human white matter by 17O MRI; white to grey ratio from two methods;
  sheep optic nerve flow as a delivery ceiling.
- Optic nerve head (prelaminar and lamina, unmyelinated): actual uptake 6e-4, range 3e-4 to 1.25e-3 (0.5 times the
  default). Evidence weak to moderate: an inner-retina proxy.
- These are ACTUAL uptake rates. With the Michaelis constant at 10.5 mmHg and tissue near 20 mmHg, actual uptake is
  only 0.66 M0, so either lower the constant to 1 to 2 mmHg and use the values as M0, or keep 10.5 and multiply M0 by
  about 1.5. Do not combine a measured rate with 10.5 mmHg unscaled.
- A two-zone M0 along the nerve (nerve head for the first 1 to 2 mm, myelinated behind) is supported by the cat flow
  gradient. No values were found for sheath, CSF space or orbital fat.
- For rat or mouse expect the upper half of the range (general scaling, [R]).

Evidence:
- Human white matter, 17O MRI at 7 T: Niesporek et al. 2017, Magn Reson Med 79:2923, doi:10.1002/mrm.26952 [V
  abstract]: 2.31 +/- 0.1 umol/g/min grey, 0.69 +/- 0.04 white; converted 9.0e-4 and 2.7e-4 cm3/cm3/s (0.72 and 0.21
  times the default).
- Flow ceiling: sheep intracranial optic nerve 14 +/- 1 ml/100 g/min (Weinstein et al. 1982, IOVS 23:640,
  PMID 7129807 [V abstract]); [E] times 0.20 ml O2/ml blood gives a ceiling of 4.9e-4, and 1.9e-4 at 40% extraction.
  Cat: high flow in the prelaminar, laminar and first post-laminar millimetre, lower 4 to 6 mm behind (Weinstein et al.
  1983, IOVS 24:1559, PMID 6654637 [V abstract]). Conflicting: monkey 1 mm post-laminar by hydrogen clearance
  120 +/- 19 ml/100 g/min (Nitta et al. 1989, PMID 2773702 [V abstract]).
- Inner retina as a proxy for the nerve head: cat, dark, outer 3.9 +/- 2.8 and inner 3.5 +/- 1.7 ml O2/100 g/min
  (Braun, Linsenmeier, Goldstick 1995, IOVS 36:542, PMID 7890485 [V abstract]), converted 6.8e-4 and 6.1e-4; the cat
  prelaminar nerve head shares the inner retina's oxygen environment (Ahmed, Linsenmeier, Dunn 1994,
  doi:10.1006/exer.1994.1131 [V abstract]).
- White-matter range quoted in Bing, Jozsa, Payne 2024: 2.05 to 4.73e-4 mm3 O2/mm3/s [V preprint by a helper; check
  the table].
- Harris and Attwell 2012, J Neurosci 32(1):356-371, doi:10.1523/JNEUROSCI.3430-11.2012 [V in part]: rat optic nerve
  energy budget in ATP; needs a stated ATP per O2 ratio to convert.
- Isolated mouse optic nerve respirometry (Jassim et al. 2019, doi:10.1007/s12035-019-1576-4 [V]): values per ug
  protein only; a crude conversion gives about 5e-5, a diffusion-limited lower bound, not a usable rate.

Values used by published optic nerve models (none measured; they span three orders of magnitude):
- Sigal group, monkey lamina cribrosa, Secomb's Green's method: 5e-4 ml O2/ml/s (Lu et al. 2024, IOVS 65(5):1,
  doi:10.1167/iovs.65.5.1, and two 2025 papers); Hua et al. 2022 prints the same digits with a per-100-cm3-per-minute
  unit, read as a typo [E]. Also D*alpha 6e-10, Michaelis constant 10.5 mmHg, inlet 75 mmHg, hematocrit 0.45,
  8 um capillaries. Lu 2025: parameters "are not yet available from experimental measurements".
- Chuangsuwanich et al. 2020, IOVS 61(4):3, doi:10.1167/iovs.61.4.3 [V]: 0.000225 mol/m3/s, stated as not measured
  and approximated from tumour tissue; converts to 5.0e-6 cm3/cm3/s, probably a factor-100 slip [E]; inlet 80 mmHg.
- Song et al. 2024, arXiv:2401.08853 [V]: 6e-3 ml O2/ml/s, tuned to venous oxygen, not measured; arterial 100 mmHg.

Other parameters:
- D*alpha: ours 9.37e-10 cm3 O2/cm/s/mmHg; Secomb-based lamina models 6e-10; retina 4.7e-10 (Linsenmeier and Zhang
  2017, doi:10.1016/j.preteyeres.2017.01.003 [V]); Song 3e-10. Ours is 1.6 to 3 times above every ocular or neural
  value found; 5e-10 to 6e-10 is the defensible centre [E]. A lower value makes supply harder.
- Michaelis constant: no optic nerve or white matter measurement; 10.5 mmHg (Secomb default) and 1.6 mmHg (Song from
  retina) in use; mitochondrial half-saturation below 1 mmHg [R].
- Hemoglobin: our P50 40.2 mmHg and n 2.59 are rodent-like; human-type 26.7 mmHg and 2.7. Must follow the species,
  which the owner has not yet stated.
- Inlet oxygen: no measurement at nerve entry; models assume 75, 80 or 100 mmHg.

Data for later validation:
- Mouse MYELINATED optic nerve, intravascular, two-photon phosphorescence: mean resting 59.8 +/- 12.8 mmHg, range 46.5
  to 79.4 (Suarez-Baquero et al. 2026, Nat Commun, doi:10.1038/s41467-026-71656-w [V full text]). The only in vivo
  oxygen datum found for the myelinated nerve.
- Pig, electrode in vitreous 0.5 mm over the disc: 24.1 +/- 11.6 mmHg on air (Stefansson et al. 1999, IOVS 40:2756,
  PMID 10509677 [V abstract]); about 20 to 27 mmHg in related studies. Cat prelaminar tissue 0 to 40 mmHg, mean 10 to
  20 (Ahmed et al. 1994). Retrobulbar tissue oxygen: not found in any species.

Capillary density:
- Human nerve head: microvascular volume up to 11.7% of tissue in the prelaminar region (Kang et al. 2018, IOVS
  59:1562, doi:10.1167/iovs.17-23183 [V abstract]).
- Capillary area fractions in prelaminar, laminar and post-laminar nerve of human, pig, horse, rat and rabbit:
  Balaratnasingam et al. 2014, Exp Eye Res 121:11, doi:10.1016/j.exer.2014.02.008 [V abstract]; numbers are in the
  full text, not retrieved. This is the paper to obtain for a capillary term.

Not found or not opened: any respirometry, arteriovenous or electrode-derived consumption of optic nerve; arteriolar
oxygen at nerve entry; full texts of Balaratnasingam 2014, Kang 2018, Geijer and Bill 1979, Ernest 1977, Harris and
Attwell 2012; the Secomb 2000 and 2004 originals.

## 7. Fast methods that keep the Green's mathematics

- [E, cites greens.cpp lines 287-296 and 641; not yet checked by the assistant] The tissue-tissue sum in
  GreensV4_GPU is a discrete convolution with a fixed table on the regular lattice. A zero-padded FFT convolution with
  the same table reproduces it to rounding error; points outside the tissue hull are given zero strength. Estimated
  cost under 1 s per evaluation at 50 um (about 1.5 GB) and 5 to 15 s at 20 um (17 to 22 GB, single precision only),
  against hours to weeks for all pairs. CuPy suffices.
- No paper was found that accelerates Secomb's method with FFT, fast multipole, treecodes or hierarchical matrices.
- [E] At 25 mm the relaxed fixed-point iteration of the Green's code will not converge in reasonable sweeps; a
  Newton-Krylov solve is needed, with the screened (Yukawa) operator as its natural preconditioner.
- Vessel-tissue sums: brute force is fine at 50 um; an Ewald-type split through the same FFT at finer grids.
  Vessel-vessel matrix: matrix-free products instead of storing the dense matrix. Fast multipole, treecodes and
  hierarchical matrices are not needed at our sizes, and most libraries checked state no GPU support [S].
- Free-space FFT Poisson solvers: Vico, Greengard, Ferrando 2016, J Comput Phys 323:191,
  doi:10.1016/j.jcp.2016.07.028 [V]; Zou, Kim, Cerfon, arXiv:2103.08531 [V]; GPU implementation up to 1024^3 on A100
  GPUs, Mayani et al., arXiv:2405.02603 [V].
- CASCADE: Kohnke, Tan, Coates, Sexton, Marsden, DeSimone, Shaqfeh, bioRxiv doi:10.64898/2026.10.08.757708, posted
  2026-10-09 [V first quarter, rest summarised]. Yukawa (screened) Green's function from locally linearised
  consumption, far sources rejected beyond about six decay lengths, FFT screened Poisson solve; quoted 0.08 to 1 s up
  to 400,000 segments and about 23 s for 10 million; code reported at github.com/carlkohnke/CASCADE under an academic
  non-commercial licence. Preprint, not peer reviewed. Its own stated limits: less accurate in hyperoxia; infinite
  domain. [E] It is the same mathematics only if the nonlinear remainder is kept and the exterior treated
  consistently; as a line-source method it does not solve our wide-vessel problem. Worth a manual read.
- Limits of any Green's formulation for our data regardless of summation speed: line sources against lumens of 12 to
  805 um, the infinite domain, one global constant for mass balance.

## 8. DuMux and other frameworks

- DuMux 3.10.0 (April 2025), GPL-3.0-or-later without template exception, Linux and Mac, WSL recommended on Windows
  [V]. Its embedded vessel-tissue example is tracer transport on a (200 um)^3 block with a given flow field; no oxygen,
  haemoglobin or Michaelis-Menten model in the main repository [V]. Coupled 1D-3D problems have no MPI support, only
  multi-threaded assembly; no GPU support stated [V]. No maintained official Docker image (newest 2020); the repository
  ships a script to build one [V]. The project's GitLab was closed to anonymous access at the time [V].
- Role for us: a CPU cross-check on small boxes, not a production route.
- Others: fenics_ii and GraphNICS need legacy FEniCS 2019.1 [V]; deal.II and MFEM have GPU matrix-free support but no
  ready 1D-3D oxygen coupling [V/R]; Flows1D0D3D couples 1D, 0D and 3D flow and transport [V].

## 9. What the searches suggest changing in the plan

1. Settle the consumption rate first: a white-matter value alone may shrink the supply deficit to a factor 2 to 4.
2. Check solved flow per tissue volume against measured optic nerve perfusion before adding any capillary term.
3. Consider the Ventimiglia-Linninger solver structure (Schur complement for blood, FFT Poisson preconditioner, grid
   continuation).
4. Use a kernel-type correction for embedded vessels, test oblique vessels and several short segments per cell, and
   run a 50/25/20 um self-convergence study, because no published accuracy data exists for our regime.
5. When a capillary term is added, start with lumped territories per arterial tip.
6. Cheap independent checks: a fully continuum two-compartment model on a coarse grid as a bound on mean oxygen; an
   FFT version of the Green's method as a Secomb-equivalent whole-field reference at 50 um.
7. Masking the grid to nerve tissue matters: treating the whole box as tissue inflates demand outside the nerve
   (the owner has chosen the whole box for now, knowingly).

## 10. Julia Arciero's group: capillaries as compartments (search of 2026-11-17, requested by the owner)

Tags as above. Full texts opened for Photonics 2021, Albright 2023, Fry 2020, Fry 2024 and the author manuscript of
La Matematica 2025; abstracts only for the rest.

Headline: the group does not generate realistic capillary networks. Their method is a NON-SPATIAL compartment after
each terminal arteriole: identical parallel capillaries, each a Krogh cylinder. It is the Albright 2023 entry of
section 4. They tried an explicit capillary mesh in 2018 and dropped it (Fry 2020 [V]: it "vastly increased computation
time and lacked the realistic heterogeneity").

Papers:
- Fry, Coburn, Whiteman, Harris, Siesky, Arciero 2018, Math Biosci 305:1, doi:10.1016/j.mbs.2018.08.005 [V abstract]:
  mouse retina from confocal images, Secomb's Green's method, explicit homogeneous capillary mesh.
- Fry, Harris, Siesky, Arciero 2020, Math Biosci 329:108476, doi:10.1016/j.mbs.2020.108476 [V]: arterioles only, flow
  regulation.
- Arciero, Fry, Albright et al. 2021, Photonics 8:409, doi:10.3390/photonics8100409 [V]: origin of the hybrid model
  (human arteriolar network = mouse network scaled 3.6 times in diameter and 5.9 in length, plus capillary, small
  venule and large venule compartments after every terminal arteriole).
- Albright, Fry, Verticchio, Siesky, Harris, Arciero 2023, Math Biosci 357:108969, doi:10.1016/j.mbs.2023.108969 [V].
- Fry, Gyurek, Albright et al. 2024, Math Biosci 377:109292, doi:10.1016/j.mbs.2024.109292 [V]: capillary density
  varied 250 to 750 per mm2.
- Fry, Arciero et al. 2025, IOVS 66(1):42, doi:10.1167/iovs.66.1.42 [V abstract]; Arciero, Fry, Gyurek et al. 2025,
  La Matematica 4:623, doi:10.1007/s44007-025-00164-y [V manuscript]; Brennan et al. 2026, J Theor Biol 624:112412,
  doi:10.1016/j.jtbi.2026.112412 [V abstract].
- Older compartment-only models: Arciero et al. 2013, IOVS 54:5584, doi:10.1167/iovs.12-11543; Guidoboni et al. 2014,
  IOVS 55:4105, doi:10.1167/iovs.13-13611 [V abstracts].

The hybrid method [V]:
- Count: flow of one capillary Q_C fixed from diameter 6 um, wall shear stress 15 dyn/cm2, viscosity 9.05 cP
  ([E] Q_C = pi D^3 tau / (32 mu) = 0.211 nl/min, which reproduces their 69,961 capillaries on 14,752 nl/min); the
  number after terminal arteriole i is Q_i / Q_C (mean 412, range 9 to 2627).
- Flow: fixed pressures, 40 mmHg inlet, 24 mmHg at every terminal arteriole, 15 mmHg venous.
- Length: not measured, back-computed from the leftover pressure drop under symmetry assumptions (value not retrieved).
- Arrangement: none ("does not explicitly account for the spatial locations of the downstream capillaries").
- Oxygen: one-dimensional blood balance along each capillary with a Krogh sleeve, constant consumption, wall value
  equal to blood value, zero flux at the outer radius; sleeve width 22 um at 500 capillaries per mm2.
- [E, search agent's reading of the equations] The sleeves are tissue volume added outside the Green's function
  domain and return nothing to the spatial field; published maps show arteriolar tissue only.

Parameters [V]: demand 1 to 4 cm3 O2/100 cm3/min (1.7e-4 to 6.7e-4 cm3/cm3/s; our 2.5e-4 is inside); Michaelis
constant 10 mmHg; human Hill curve P50 26 mmHg, n 2.7 (mouse 41.5 and 3.5); inlet saturation 0.92 (64.2 mmHg), 0.96
in 2021; terminal arteriole 22 um; total flow 44,805 nl/min for the four-branch human network; D*alpha believed 6e-10
(exponent lost in the retrieved text) [R]. Hematocrit, binding capacity, capillary length: not retrieved.

Validation [V]: thin. Total flow consistent with human retinal measurements; a 10% capillary density loss lowers
venous saturation 0.4% in the model against 1.75% by oximetry in early glaucoma; the compartment geometry itself is
not validated. No oxygen or capillary model of the optic nerve or its head by this group was found (reviews and
poroelastic lamina perfusion models only: Prada et al. 2016, doi:10.1016/j.survophthal.2015.10.004; Causin et al. 2014,
doi:10.1016/j.mbs.2014.08.002). No code of their own is published; they cite Secomb's NetFlowV2 and GreensV4_GPU.

Use for our solver [E, search agent and assistant]:
- It is the blood-side half of the planned "lumped territories per tip", without the spatial half. Adopt it as the
  per-tip closure: capillary count from the tip flow, territory volume = count x capillary length / length density
  (so the territory size follows from data instead of being guessed), a one-dimensional capillary blood balance
  starting from the tension our blood pass delivers at the tip, and an exchange source conductance x (capillary blood
  value - cell value) in the territory cells with the conductance from the Krogh geometry. No return path (blood
  leaves through a non-spatial venous sink), no extra flow solve.
- Needs two numbers without optic nerve data: capillary length density (their retina value 500 per mm2; human white
  matter 160 +/- 96 mm/mm3, Kubikova 2018) and capillary length. Sweep them.
- Risks: the flow ceiling (15,704 nl/min feeds about 0.2 cm3 at 2.5e-4 with full extraction, about 0.08 cm3 at 40%);
  our tips are not terminal arterioles (some are stumps up to 99 um standing for missing subtrees, so territories
  must be sized by volume, not nearest-tip distance); artery or vein identity of the tree is not established; their
  sleeves are extra tissue while ours must be the same grid cells that already consume.
- For a synthetic space-filling capillary network the relevant route is Smith et al. 2019 (section 4), not this group.

## 11. Coupling a lumped capillary bed to a spatial field: sideways transport (search of 2026-11-19, requested by the owner)

Tags: [V full text] opened and searched by keyword (not read cover to cover), [V abstract] abstract only, [R] recalled,
[E] our own reading. Question: our compartments (section 10, `docs/capillary_territories_spec.md`) use ONE effective
capillary tension per territory, so cells next to large vessels give oxygen to the compartment, which hands it to the
rest of the territory with no flow limit (3.5 to 12% of the net capillary uptake), and tissue inside a territory is
uniform by construction.

Physiology: the exchange is real, but flow limited and local.
- Secomb & Hsu 1994, Am J Physiol 267:H1214, doi:10.1152/ajpheart.1994.267.3.H1214 [V abstract]: resting hamster
  muscle, Green's method: arterioles lose about 85% of the consumption by diffusion and capillaries ABSORB about 45% of
  the consumption and carry it downstream.
- Ellsworth & Pittman 1990, Am J Physiol 258:H1240, doi:10.1152/ajpheart.1990.258.4.H1240 [V abstract]: measured along
  single capillaries, larger vessels crossing the path act as oxygen source or sink for capillary red cells.
- Kuo & Pittman 1988, doi:10.1152/ajpheart.1988.254.2.H331 [V abstract]: about 84% of the oxygen leaving arterioles
  went to nearby venules and capillaries. Swain & Pittman 1989, doi:10.1152/ajpheart.1989.256.1.H247 [V abstract]:
  two thirds of the saturation fall in arterioles. Ellsworth, Popel, Pittman 1988, doi:10.1016/0026-2862(88)90089-1
  [V abstract]: diffusive exchange among adjacent capillaries evens out end-capillary saturation.
- Weerappuli, Pittman, Popel 1990, J Theor Biol 147:275, doi:10.1016/s0022-5193(05)80057-8 [V abstract]: a capillary
  layer "a few hundred microns" thick is needed to carry the measured arteriolar efflux: uptake is limited by capillary
  convective capacity and is local.
- Sakadzic et al. 2014, Nat Commun 5:5734, doi:10.1038/ncomms6734 [V full text]: mouse cortex, arterioles give 50% of
  the extracted oxygen at baseline; most of the rest leaves in the first 2 to 3 capillary branches; tissue-to-blood
  efflux in high-order capillaries is called "likely" (inferred, not measured).
- Sharan et al. 1989, doi:10.1007/BF02364271; Tsai, Johnson, Intaglietta 2003, Physiol Rev 83:933,
  doi:10.1152/physrev.00034.2002 [V abstracts]: precapillary loss small in brain, large in resting muscle. Caveat:
  Golub & Pittman 2008, doi:10.1152/ajpheart.01347.2007 [V abstract]: early arteriolar flux estimates were inflated by
  a measurement artefact.

How published models couple a homogenized capillary bed to a spatial field.
- Arciero group (section 10): each capillary has its own Krogh tissue, not the spatial tissue; no arteriole-capillary
  exchange at all [V full text]. Our shared-field coupling goes beyond what they published.
- Fritz et al. 2022, doi:10.1002/cnm.3612, arXiv:2201.05392 [V full text, sections 3.2 and 4.4]: nearest-outlet zones;
  blood source uniform over the zone at the concentration of the terminal compartment; capillary solute is a FIELD with
  Darcy advection and a distributed venous sink, so each point is fed at the arterial value and drained at its own
  value: flow limited point by point. Generic solute with linear decay, no hemoglobin; no validation against resolved
  capillaries seen.
- Capillary solute as an advected field: Su & Payne 2009, doi:10.1109/IEMBS.2009.5332469; Shipley & Chapman 2010,
  doi:10.1007/s11538-010-9504-9; Chen, Buerk, Barbee, Jaron 2007, doi:10.1007/s10439-006-9236-z (oxygen, vessel pair in
  capillary-perfused porous tissue: the capillary bed "facilitates the release of O2 from the vessel pair"); Kremheller
  et al. 2019, doi:10.1002/cnm.3253 [V abstracts]; Kojic et al. 2017, doi:10.1016/j.cma.2017.06.019 [V full text].
- Well-mixed capillary blood, as ours: Kojic 2017 section 3.1 [V full text], stated as valid only "when considering a
  small tissue domain" where capillary convection is much faster than tissue transport; Erbertseder et al. 2012,
  doi:10.1371/journal.pone.0031966 [V full text] (one upscaled node per precapillary arteriole, lung); Causin et al.
  2016, doi:10.1007/s10237-015-0708-7 [V abstract] (retina, lumped capillary plexi).
- Accuracy of a continuum capillary bed beside a resolved vessel: Hsu & Secomb 1992, doi:10.1115/1.2891376
  [V abstract]: arteriolar efflux comparable to discrete capillaries, but the continuum overstates its growth with
  perfusion. Beard & Bassingthwaighte 2001, doi:10.1114/1.1359450 [V abstract]: axially distributed (plug-flow) models
  overstate gradients against full 3-D.
- Uniform capillary beds understate hypoxia: Secomb et al. 2000, Microcirculation 7:237, PMID 10963629 [V abstract]:
  rat cortex network minimum tissue tension 7 mmHg against 23 mmHg for a Krogh model of the same vessel density.
  Goirand, Le Borgne, Lorthois 2021, doi:10.1038/s41467-021-27534-8 [V abstract]: transit-time heterogeneity creates
  hypoxic regions earlier than mean-field models.
- Flow-limited extraction formula: Jespersen & Ostergaard 2012, doi:10.1038/jcbfm.2011.153 [V full text] (reduces to
  the Crone-Renkin exponential; "If oxygen is well stirred in the capillary and tissue, then the nonspatial
  description ... is accurate"); Buxton & Frank 1997, doi:10.1097/00004647-199701000-00009 [V abstract].
- Coarse grid cells are well mixed and overstate the high-tension tissue beside a source: Pastor-Alonso et al. 2024,
  doi:10.1371/journal.pcbi.1011973 [V full text].
- Resolved or generated capillaries: Celaya-Alcala et al. 2021, doi:10.1177/0271678X20927100 [V abstract] (mouse
  cortex, 99% of tissue between 20 and 80 mmHg); Hartung et al. 2021, doi:10.1371/journal.pcbi.1008584 [V full text];
  Koeppl, Vidotto, Wohlmuth 2020, doi:10.1002/cnm.3386 [V abstract] (surrogate capillaries grown from tree outlets).

Correction strategies with a published precedent: (S1) one capillary blood balance per CELL fed at the tip value
(Fritz 2022; Su & Payne 2009); (S2) its closed form, Renkin-Crone extraction per cell (Jespersen 2012); (S3) capillary
blood oxygen as a field advected by a Darcy flow from the tips (Chen 2007 and others; needs a flow direction the
imaging does not give); (S4) capillary tissue separate from the spatial field (Arciero); (S5) keep one tension and
state Kojic's validity condition, which our territories fail when G greatly exceeds Q dC/dP; (S6) generated capillary
networks (Koeppl 2020, Smith 2019). No precedent found for one-way exchange, for excluding periarteriolar cells, or
for plug flow through shells ordered by distance from the tip.

Optic nerve numbers [V abstracts]: oxygen tension measured in the VITREOUS 0.5 mm over the pig optic disc: 24.1 +/-
11.6 mmHg (Stefansson et al. 1999, IOVS 40:2756, PMID 10509677), 20 (la Cour et al. 2000, doi:10.1136/bjo.84.9.1045),
22 (Kiilgaard et al. 2004, doi:10.1136/bjo.2003.021857), 27 (Pedersen et al. 2005, doi:10.1007/s00417-003-0817-3).
Inside the cat prelaminar optic nerve head: profiles "between 0 and 40 mmHg, with the mean being between 10 and 20
mmHg" (Ahmed, Linsenmeier, Dunn 1994, doi:10.1006/exer.1994.1131). Measured capillary densities exist but were not
read: Diaz et al. 2010, doi:10.1167/iovs.09-3667 (rat); Balaratnasingam et al. 2014, doi:10.1016/j.exer.2014.02.008
(human and four species). Not found: optic nerve oxygen extraction or venous tension; any validation of a per-territory
lumped compartment against resolved capillaries for oxygen.

## 12. Nerve, gap and sheath: what they are and what they consume (search of 2026-11-20, requested by the owner)

Headline: still no measured oxygen consumption per volume for optic nerve, for its sheath or for any dura. All values
are proxies. Abstracts of Niesporek, Le, Chhabra, Freeman, Hayashi and Kinaci were re-read by the lead in PubMed; the
rest is as reported by the search agent (full texts through a summarising fetch tool).

What the regions are:
- The sheath is dura mater ("the human optic nerve sheath, also known as the optic nerve dura mater"), dense collagen
  with elastin, bilaminar in adults (Le et al. 2020, Curr Eye Res 45:864, doi:10.1080/02713683.2020.1739314 [V
  abstract]); adult thickness 504 +/- 44 um [V full text by the agent, not in the abstract]. Cranial dura: human 564,
  horse 313, cow 311, pig 304 um, always with a fibrovascular layer of collagen, fibroblasts and blood vessels
  (Kinaci et al. 2020, Comp Med 70:170, doi:10.30802/AALAS-CM-19-000022 [V abstract]).
- Between dura and nerve: arachnoid, subarachnoid space with cerebrospinal fluid, trabeculae and septa (Killer et al.
  2003, doi:10.1136/bjo.87.6.777 [V abstract]; Durouchoux et al. 2022, doi:10.1007/s00276-022-02948-1 [V abstract]:
  trabeculae of dense collagen), and the pia on the nerve surface, about 0.09 +/- 0.03 mm (Pache and Meyer 2006,
  doi:10.1159/000095867 [V abstract]; same paper: nerve diameter 3.3 +/- 0.5 mm). The space is widest just behind the
  globe (Hayreh 1984, doi:10.1159/000309386 [V abstract]). The central retinal artery crosses the sheath with a
  collagen sleeve from dura and pia (Cho et al. 2022, doi:10.1002/ar.24925 [V abstract]).
- [E] The bright ring of the specimen is therefore dura; the band between core and ring is most likely pia plus
  subarachnoid space, possibly changed by fixation. No paper showing dura in cleared lightsheet tissue was found.
  Not found: sheath thickness or subarachnoid width of the optic nerve in pig, sheep or cow.

Consumption:
- White matter: human, 17O MRI, 0.69 +/- 0.04 umol/g/min against 2.31 +/- 0.1 in grey matter (Niesporek et al. 2018,
  doi:10.1002/mrm.26952 [V abstract]); converted 2.68e-4 cm3 O2/cm3/s (1 umol/g/min = 3.883e-4). Rat spinal cord,
  microelectrodes: consumption and flow 3 to 1 between grey and white (Hayashi et al. 1983,
  doi:10.3171/jns.1983.58.4.0516 [V abstract]). Rat white matter 35% of grey matter glucose use, optic nerve energy
  budget 45% of grey (Harris and Attwell 2012 [V full text in part]). The project value 2.5e-4 stands.
- Dense collagen proxies: human whole cornea, model fit, maximum 1.05e-4 mL/cm3/s with a Monod constant of 2.2 mmHg
  (Chhabra, Prausnitz, Radke 2009, doi:10.1002/jbm.b.31274 [V abstract]); rabbit cornea: stroma uses 39% of the total,
  epithelium per volume about ten times the stroma (Freeman 1972, doi:10.1113/jphysiol.1972.sp009927 [V abstract]).
  [E] Combined: stroma about 0.43 times the whole-cornea mean, 4.6e-5 cm3 O2/cm3/s, 0.17 times white matter (rabbit
  ratio on a human rate). Ligament and tendon cells respire about 7.5 times less than skeletal muscle (Vailas et al.
  1978, doi:10.1152/jappl.1978.44.4.542 [V abstract]; cell suspensions, not per tissue volume). A tendon figure
  attributed to Peacock 1959 was seen only as a search excerpt [S]; do not cite.
- Cerebrospinal fluid is acellular and consumes nothing [E].

Diffusion (D alpha, cm3 O2/cm/s/mmHg): corneal stroma 2.95e-10, tear film 9.0e-10 (Leung, Bonanno, Radke 2011,
doi:10.1016/j.preteyeres.2011.07.001 [V full text by the agent, table read by the tool]); neural tissue 6e-10 (model
convention). Nothing measured for dura or cerebrospinal fluid.

Proposal [E]: core as now; sheath actual uptake 2.5e-5 (0 to 5e-5), 0.1 times the nerve; gap at the nerve rate is the
owner's assumption and an upper bound, the anatomical alternative is zero consumption with water-like diffusion.
