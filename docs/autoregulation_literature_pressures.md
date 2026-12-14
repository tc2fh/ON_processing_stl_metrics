# Pressures for the optic nerve behind the globe: literature search

> Note by the lead, 2026-12-13: this is the search agent's report, kept as delivered. One premise in it is wrong for
> our tree: it takes the 0.5 mm vessels to be the roots. Measured on `netflow_largest_tree_radii2`, the inlet tip
> (largest x, 26.0 mm) is 84 um wide, and the 300 to 600 um vessels lie at x = 7 to 19 mm, in the middle of the tree
> (the globe is near x = 3 mm). The agent's own rule would then give 50 mmHg at the inlet, not 62. The choice is with
> the owner (page `.lavish/autoregulation-pressures.html`).

Date of search: 2026-12-13. Sources: PubMed (search, metadata, PMC full text), PMC article pages read directly, web search for locating papers. Based on articles retrieved from PubMed; every reference carries its DOI or PMID in the reference list.

> Addendum by the lead, 2026-12-13, from the publisher's PDF of Guidoboni 2014 supplied by the owner
> (`D:\LivingEye\papers\iovs-article-p4105.pdf`, read in full, all 14 pages):
> - The tissue pressure behind the lamina, marked RECALLED below, is now verified: "We assume that, for a healthy
>   individual, IOP = 15 mm Hg, RLTp = 7 mm Hg, SP = 120 mm Hg, and DP = 80 mm Hg." The sources given for the 7 mmHg
>   are Morgan 1998 (IOVS 39:1419) and Ren 2010 (Ophthalmology 117:259). The retrobulbar segments of the central
>   retinal artery and vein, which run inside the nerve, are exposed to this pressure.
> - Table 3 is confirmed as quoted (62.22, 46.85, 43.92, 40.99, 40.85, 40.19, ... 17.92, 14.00 mmHg).
> - The 15 mmHg lost upstream of the central retinal artery is not measured and not a vessel property: the pressure
>   between arterioles and capillaries is set to 32 mmHg, all other pressures follow by Ohm's law from the chosen
>   resistances, and R_in (2.25e4 mmHg s/mL at Q = 6.8178e-4 mL/s) is what remains between 62.2 and 46.85.
> - The outlet: "chosen to be P_out = 14 mm Hg, so that it is less than P_5,out and higher than the jugular venous
>   pressure (normally between 4 and 6 mm Hg)".
> - Autoregulation in this model is a fitted resistance curve, not the wall mechanics of Arciero 2013; its plateau
>   is about 8 to 10 mmHg wide, which the authors name as a limitation.

> Second addendum by the lead, 2026-12-13: Hayreh and Edwards 1971 (Br J Ophthalmol 55:649), marked "not read" below,
> read in full from the scan supplied by the owner (`D:\LivingEye\papers\brjopthal00310-0001-hayreh-edwards.pdf`,
> 15 pages).
> - Method: "27 healthy adult rhesus monkeys", nembutal anaesthesia, lying on an operating table; ophthalmic artery
>   and superior ophthalmic vein cannulated at the supraorbital margin (artery: 0.2 mm tubing "inserted for 0.5 to
>   1 cm. into the intraorbital section"; vein: 0.5 mm tubing "pushed in for about 2 cm."), aorta through the femoral
>   artery, jugular vein, superior sagittal sinus.
> - Table I, "Normal pressures in Rhesus monkeys" (mm Hg, mean and standard deviation): systemic blood systolic
>   132.2 +/- 13.4, diastolic 71.3 +/- 14.1; ophthalmic artery systolic 93.0 +/- 15.0, diastolic 70.8 +/- 10.7;
>   ophthalmic vein 3.94 +/- 1.35; superior sagittal sinus 3.93 +/- 1.53.
> - Regression in normal animals (eight animals with separate systolic and diastolic records): "Systolic OAP = 0.80 x
>   systolic BP - 8.63 mm.Hg", "Diastolic OAP = 0.80 x diastolic BP + 6.95 mm.Hg", standard errors 3.8 and 3.4 mmHg.
>   Text: "the systolic OAP is about 71 per cent. of the systolic BP and the diastolic OAP about 87 per cent. of the
>   diastolic BP".
> - One human case quoted from Borras and Cabot 1963 (cannulation of the supraorbital artery): "the systemic BP was
>   120/75 mm.Hg and the OAP was 83/65 mm.Hg".
> - Where the artery was measured: "distal to the branching of either the ethmoid artery or the medial palpebral
>   artery. Thus, the OAP recorded by this procedure may be somewhat lower than the internal carotid artery pressure".
> - Vein: "Hedges (1963), on cannulation of the superior ophthalmic vein in rhesus monkeys, found the OVP to be
>   approximately 4 mm.Hg. In our series the normal OVP was 3.9 +/- 1.3 mm.Hg." It follows the pressure of the
>   cavernous sinus and does not correlate with the ophthalmic artery pressure. With the CSF pressure raised by
>   50 mmHg it rose by about 7 mmHg on average and never by more than 12. "The blood pressure in the normal retinal
>   veins is more than 20 mm. Hg (i.e. higher than the intraocular pressure)."
>
> MY ARITHMETIC (lead): mean pressures as diastolic plus one third of the pulse: ophthalmic artery 78.2, systemic 91.6
> mmHg, ratio 0.85 (Table I). For a human 120/80 the regression gives 87.4/71.0, mean 76.4 mmHg, 0.82 of the mean arm
> pressure. Both are for a lying animal, so they belong beside the supine ratio 0.90 of Kostic 2021 and put the
> supine inlet at about 76 to 84 mmHg. Taking off the hydrostatic column of the seated posture (the difference
> between 0.90 and 0.73 of mean arm pressure in Kostic, about 16 mmHg) gives about 60 mmHg seated, which supports the
> proposed 62. The venous sink of the orbit is now a direct primate measurement, 3.9 mmHg lying; the 10 mmHg of the
> supine set in the Proposal is too high for veins outside the sheath, and 6 mmHg holds for both postures.

## How to read the status marks

- **VERIFIED-FULLTEXT**: I read the sentence or table entry in the full text this session. Quoted.
- **VERIFIED-ABSTRACT**: I read it in the PubMed abstract this session. Quoted.
- **CITED-IN**: I read it this session only as a statement inside another paper (named). The original was not opened.
- **RECALLED**: from memory, not confirmed this session. Do not build on these without checking.
- **MY ARITHMETIC / MY REASONING**: derived by me from the verified numbers. Not a literature statement.

Quotes are word for word except for typography: the plus-minus sign is written "+/-", the micro sign "u", the degree sign "degrees", long dashes as hyphens, and accents are dropped. In the Guidoboni quotes, symbols lost in text extraction are restored in square brackets.

Limits of this search, stated up front:

- Four papers that matter could not be read in full: Hayreh and Edwards 1971 (scanned PDF, download blocked), Olver 1990 (PDF only), Chuangsuwanich 2016 (publisher page blocked), Morgan 1995 and 1998 (no open text reached). For these only the abstract is verified, or nothing where there is no abstract.
- Geijer and Bill 1979 and Ruskell 1998 have no abstract in PubMed. Nothing from them is verified.
- The values 40 / 15 / 15 mmHg of Fry 2025 and Albright 2023 are taken from the request. I did not reopen those two papers.

---

## 1. Arterial pressure feeding the retrolaminar and orbital optic nerve

### 1.1 Which vessels supply it

| Statement | Species, method | Status |
|---|---|---|
| "The central retinal artery gives, throughout its length, branches, which, in 85% of the cases, supply the anterior segment of the optic nerve. These branches anastomose with collateral branches of the ophthalmic artery, vessels of the pia mater and recurrent branches of the Zinn-Haller circle. The contribute to form the peripheral, periaxial and axial vascular meshwork of the optic nerve." | Human, angiography of specimens (Francois and Fryczkowski 1978) | VERIFIED-ABSTRACT |
| "In all cases, pial arteries branching from the PCA and supplying the optic sheath were observed to form a vascular plexus on the optic sheath." | Human, 19 injected cadaver heads (Erdogmus and Govsa 2008) | VERIFIED-ABSTRACT |
| "The retrolaminar anterior optic nerve is supplied by an elliptical arterial 'circle' of Haller and Zinn formed by anastomoses around the optic nerve between medial and lateral paraoptic short posterior ciliary arteries" | Human, corrosion casts (Olver 1994) | VERIFIED-ABSTRACT |
| "Branches from this circle penetrated the optic nerve to supply the prelaminar and laminar regions and the peripapillary choroid." and "the main arterial vascular supply to the anterior optic nerve is from the short posterior ciliary arteries" | Human, 18 eye bank eyes, corrosion casts (Onda 1995) | VERIFIED-ABSTRACT |
| "The CRA entered the optic nerve 7.5 +/- 2.2 mm (min-max 5.3-12.5 mm) behind the ocular bulb in right eyes" | Human cadavers (Erdogmus and Govsa 2006) | VERIFIED-ABSTRACT |
| Classical scheme of Hayreh: the retrolaminar nerve has a centripetal supply from the pial plexus (fed by recurrent branches from the peripapillary choroid and circle of Zinn-Haller and by pial branches of the central retinal artery and ophthalmic artery) and, in a majority of nerves, a centrifugal axial supply from intraneural branches of the central retinal artery. Farther back in the orbit the supply is the pial plexus alone, fed by collateral branches of the ophthalmic artery. | Human and monkey anatomy | RECALLED (the Hayreh 2016 figure legend read this session only confirms the labels "Pial Col. Br. = Collateralbranches to pia mater" and "CZ = circle of Zinn and Haller") |

Reading for our tree (MY REASONING): a tree lying on and around the sheath, with vessels up to 548 um, is the posterior ciliary artery trunks and their pial branches plus the central retinal vessels outside the nerve. The circle of Zinn-Haller sits at the very front end of this territory (in the sclera) and feeds the first millimetres of the retrolaminar nerve through recurrent pial branches. It is a relevant inlet only if the tree reaches the scleral canal.

### 1.2 Measured or estimated mean pressures

| Vessel | Value | Species, method | Status |
|---|---|---|---|
| Ophthalmic artery, ratio to brachial | "The ophthalmic pressure index (OAP/ICP and OAP/BAP ratio, respectively) ranged from 0.60-0.77 with a mean (+/- SD) of 0.68 (+/- 0.04) in the 50 normal subjects." Systolic pressures. | Human, ophthalmomanometry-Doppler (Strauss and Kedra 1987) | VERIFIED-ABSTRACT |
| Ophthalmic artery, mean, ratio to brachial mean | "The ratio of the pressure mean ophthalmic: pressure mean brachial in the non-hypertensive group was 0.71:1.0, which rose to 0.78:1.0 in the hypertensive group." | Human, ophthalmodynamometry, 100 + 100 cases (Grewal 1990) | VERIFIED-ABSTRACT |
| Mean arterial pressure at eye level, seated | "seated: 67.6 mm Hg, SE 0.9" with brachial MAP "seated: 93.2 mm Hg, SE 0.9"; ratio "seated: 0.73 (SE 0.003)" | Human, n = 136, cuff on raised arm at eye level (Kostic 2021) | VERIFIED-FULLTEXT |
| Same, supine | "supine: 80.6 mm Hg, SE 1.4" with MAP "supine: 88.5 mm Hg, SE 1.5"; ratio "supine; 0.90 (SE 0.005)" | Human, n = 42 (Kostic 2021) | VERIFIED-FULLTEXT |
| Origin of the two thirds rule | "an average adult subject is assumed to have a MAP of 104 mm Hg (140 cm of blood), a heart-to-eye distance of 40 cm and a vascular resistance equivalent to 5 cm of blood (estimated MCRAP =140 - (40 + 5) = 95 cm of blood = 70 mm Hg)[15]. The estimated MCRAP/MAP ratio is 95/140 cm = 0.67 (2/3)" and "In the supine position, the estimated MCRAP/MAP ratio for an average subject is assumed to be 115/130 cm =0.88[15]." | Hydrostatic estimate, quoted by Kostic 2021 from their reference 15 | VERIFIED-FULLTEXT (of the quoting paper) |
| Other dynamometry ratios | "The seated AUMAP/MAP coefficient (0.73) was also in the range of ODM estimates obtained with different instruments: 0.74[22], 0.70[10], 0.80[10]." Supine: "one ODM coefficient (0.84)[10]" | Human, as cited by Kostic 2021 | CITED-IN |
| Model inlet, upstream of the central retinal artery | "The control value of the input pressure is chosen to be two-thirds of the MAP measured at the level of the brachial artery, where the factor two-thirds accounts for the distance from the brachial artery to the eye. 73 Because [SP] = 120 mm Hg and [DP] = 80 mm Hg, it follows that P in = 62.2 mm Hg". Their reference 73 is Strauss and Kedra 1987. | Model (Guidoboni 2014) | VERIFIED-FULLTEXT |
| Central retinal artery, entry to exit | Table 3: "P in 62.22 ... P 1, in 46.85 ... P 1 43.92 ... P 1, pre 40.99 ... P 1, post 40.85 ... P 1,2 40.19". Node 1,in is the upstream end of the central retinal artery, node 1,2 its downstream end. These are computed by Ohm's law from chosen resistances, not measured. | Model (Guidoboni 2014) | VERIFIED-FULLTEXT |
| Arterial pressure by dynamometry against aorta | "Mean ODP was 96.6% (1.6%) (95% confidence interval, n = 49) of aortic pressure. Mean maxillary artery pressure was 95.7% (5.5%) (95% CI, n = 16) of aortic pressure." "All pressure transducers were zeroed at eye level." | Dog, anaesthetised, n = 6 (Morgan 1998, Br J Ophthalmol) | VERIFIED-ABSTRACT |
| Retinal arteries, direct micropuncture | "Pra = 0.72 Pa + 4.3 (r = 0.99, n = 61, P < 0.01)" over "Pa (23-195 mmHg)" | Dog, anaesthetised, servo-null pipettes (Morgan 1997) | VERIFIED-ABSTRACT |
| Ophthalmic artery and vein, direct cannulation | "in 27 rhesus monkeys, by cannulating the ophthalmic artery and vein, superior sagittal sinus at the vertex, the right jugular vein in the neck, and abdominal aorta through the femoral artery; I recorded all the pressures simultaneously" (description of Hayreh and Edwards 1971 in Hayreh 2016). Baseline values in mmHg: **not found**. The original could not be opened and the 2016 review gives no baseline numbers in its text. | Rhesus monkey | VERIFIED-FULLTEXT for the method only |
| Short posterior ciliary arteries | **Not found.** No measured pressure located. | | |
| Pial arterioles of the optic nerve | **Not found.** No measured pressure located. | | |
| Central retinal artery before it enters the globe, measured | **Not found** as a direct measurement in humans. Human values are dynamometry of collapse pressure (rows above) or model values. | | |

MY ARITHMETIC: for a brachial pressure of 120/80 (MAP 93.3 mmHg), 0.67 gives 62.2, 0.73 gives 68.1 (seated), 0.90 gives 84.0 (supine), and the range 0.60-0.77 gives 56-72 mmHg. The dog regression of Morgan 1997 at Pa = 93.3 gives 0.72 x 93.3 + 4.3 = 71.5 mmHg inside the retinal arteries.

Point worth flagging (MY REASONING): the 40 mmHg used at the downstream end of the central retinal artery in the Arciero line of models comes from a model partition (Guidoboni Table 3, node 1,2 = 40.19). The only direct measurement I found, in the dog, puts retinal artery pressure at about 72% of aortic pressure plus 4 mmHg, which is clearly higher. So the 40 mmHg is a convention, and it sits at the low end.

---

## 2. Circle of Zinn-Haller

### 2.1 What and where

| Statement | Source | Status |
|---|---|---|
| "It was found to be an elliptical microvascular anastomosis formed by branches of the medial and lateral para-optic short posterior ciliary arteries. The ellipse was divided into superior and inferior parts by the entry points of these branches into the eye, providing an altitudinal blood supply to the retrolaminar optic nerve." | Human post-mortem orbits, methyl methacrylate casts (Olver 1990) | VERIFIED-ABSTRACT |
| "there was a perineural, circular arterial anastomosis (circle of Zinn-Haller) at the scleral level" | Human (Onda 1995) | VERIFIED-ABSTRACT |
| "The ZHAC is located within the posterior sclera, circling the optic nerve head." | Human (Jonas 2013) | VERIFIED-FULLTEXT |
| "In non-highly myopic eyes, the ZHAC was located close to the dura-sclera point." The dura-sclera point is "the merging point of the dura mater with the posterior sclera". | Human, 101 globes, histomorphometry (Jonas 2013) | VERIFIED-FULLTEXT |
| Distances in normal eyes: from the circle to Bruch's membrane "270 +/- 67 um", to the optic disc border "391 +/- 170 um", to the optic disc centre "978 +/- 205um", to the "retrobulbar cerebrospinal fluid space (173 +/- 58 versus 172 +/- 81 um" (glaucoma versus control). | Human, 29 globes (Jonas and Jonas 2010) | VERIFIED-ABSTRACT |
| "The distance of the CZH from the ONH margin was 403 (352) um (0-1050 um)." | Human, 42 enucleated eyes, flat sections (Ko 1999) | VERIFIED-ABSTRACT |

So the circle lies inside the sclera around the scleral canal, at about the depth of the lamina cribrosa, roughly 0.2 mm in front of the end of the subarachnoid space and 0.3 to 0.4 mm outside the disc border. It is immediately in front of the retrolaminar nerve, not in it.

### 2.2 What feeds it and what it supplies

| Statement | Source | Status |
|---|---|---|
| Fed by paraoptic short posterior ciliary arteries: "In 15/18 (83%) casts, the PONAA were supplied by branches of a medial and lateral PO-SPCA; in 2/18, they were supplied by one (lateral) PO-SPCA; and in 1/18, they were supplied by a superior PO-SPCA and two horizontal PO-SPCAs." | Human, 25 casts from 20 cadavers (Olver 1994) | VERIFIED-ABSTRACT |
| In vivo: "In 22 of the 44 eyes (50.0%) the Zinn-Haller ring was supplied by branches of the lateral and medial short posterior ciliary arteries; in seven eyes, it was supplied only by the lateral short posterior ciliary artery; and in seven eyes, it was supplied only by the medial short posterior ciliary artery." | Human, highly myopic eyes, ICG angiography (Ohno-Matsui 1998) | VERIFIED-ABSTRACT |
| "OCT also showed a continuous pathway from the retrobulbar short posterior ciliary arteries to the circle of Zinn-Haller. Centripetal branches were seen to run toward the optic nerve from the Zinn-Haller ring in 20 eyes by ICG" | Human, pathologic myopia (Ohno-Matsui 2013) | VERIFIED-ABSTRACT |
| Supplies: retrolaminar nerve (Olver 1990, above); "prelaminar and laminar regions and the peripapillary choroid" (Onda 1995); "The CZH gave off branches to the optic nerve and to the peripapillary choroid (PPC)" (Ko 1999); "recurrent branches of the Zinn-Haller circle" joining the pial network (Francois and Fryczkowski 1978); cilioretinal arteries, "40% originated from the Zinn-Haller arterial circle" (Watanabe 2019, pathologic myopia). | Human | VERIFIED-ABSTRACT |
| Occlusion experiment: "experimentally occluding the paraoptic branches of the lateral short posterior ciliary artery, that is, the circle of Haller and Zinn, in 11 eyes" produced "time-dependent anoxic deterioration" of fibres in the lamina cribrosa region. | Macaque (Hiraoka 2012) | VERIFIED-ABSTRACT |
| Rat: branches of the posterior ciliary arteries "analogous to the primate circle of Zinn-Haller"; "All optic nerve head capillaries drain into the central retinal vein and veins of the optic nerve sheath." | Rat, corrosion casts (Morrison 1999) | VERIFIED-ABSTRACT |

### 2.3 How complete it is in humans

| Statement | Source | Status |
|---|---|---|
| "The PONAA had intact superior and inferior anastomoses in 8/18 (44%) casts, anastomoses with narrowed portions in 6/18 (33%), and incomplete in 4/18 (23%)." "Complete PONAA was found in more than 75% of casts, including anastomoses with narrow portions in 33% of casts." | Human casts (Olver 1994) | VERIFIED-ABSTRACT |
| "In 11 of 13 eyes injected with methyl methacrylate through the short posterior ciliary arteries, there was a perineural, circular arterial anastomosis" and "In the two eyes without this arterial circle, direct branches from the short posterior ciliary arteries supplied the anterior optic nerve." | Human (Onda 1995) | VERIFIED-ABSTRACT |
| "The PACZH was present in all eyes." | Human, 29 globes, histology (Jonas and Jonas 2010) | VERIFIED-ABSTRACT |
| "The Zinn-Haller ring observed by ICG angiography was not a complete collateral circle between lateral and medial posterior ciliary arteries." "No anastomotic channels between lateral and medial short posterior ciliary arteries were filled by ICG angiography." | Human in vivo, high myopia (Ohno-Matsui 1998) | VERIFIED-ABSTRACT |

Anatomically present in most or all eyes, a closed ring in about three quarters, often with narrow segments. Functionally (dye filling in vivo) it behaves as two territories, one per feeding artery, not as a free collateral ring.

### 2.4 Vessel diameters

| Value | Source | Status |
|---|---|---|
| "The vessel diameter of the arterial circle was 123 (SD 75) um (range 20-230 um)." and "its average diameter is similar to that of the central retinal vessels though it shows marked variation even in the same circle" | Human, 42 eyes (Ko 1999) | VERIFIED-ABSTRACT |
| "minimal PACZH diameter (39+/- 18 versus 36 +/- 18 um; p = 0.74) and maximal PACZH diameter (78 +/-37 versus 65 +/- 25 um; p = 0.36)" (glaucoma versus control) | Human, 29 globes, histological sections (Jonas and Jonas 2010) | VERIFIED-ABSTRACT |
| Diameters in the Olver casts | Olver 1990 full text | **Not verified** (PDF could not be read) |

The two histology series differ by a factor of two to three (shrinkage and method). A fair summary is 40 to 230 um.

### 2.5 Measured flow velocity, flow or pressure

- Pressure in the circle: **not found**. No measurement located in any species.
- Flow velocity: two registry studies report "blood flow velocity in the Zinn-Haller circle" and "perfusion of the circle of Zinn-Haller" as outcome measures (Belcaro 2025; Gizzi 2017). VERIFIED-ABSTRACT that they report it; the abstracts give no numbers and no method detail. Two Russian Doppler studies describe "blood filling of elements of the Zinn-Haller arterial circle" in healthy volunteers without numbers in the abstract (Kharlap 1999, 2001). One case report detected the circle by scanning laser Doppler flowmetry (Park 1996). An editorial titled "Blood flow in the Zinn-Haller circle" exists (Ruskell 1998) but has no abstract and was not read.
- Absolute flow: **not found**.

### 2.6 How hemodynamic models represent it

| Model | Representation | Status |
|---|---|---|
| Chuangsuwanich 2016 (human, artificial lamina networks) | "We assumed that blood flow originated from the Circle of Zinn-Haller, fed the LC uniformly at its periphery, and was drained into the central retinal vein. Arterial (50 +/- 6 mm Hg) and venous (17.7 +/- 6 mm Hg) pressures were applied as boundary conditions" | VERIFIED-ABSTRACT. Where the 50 comes from: not verified, full text not reached. |
| Hua 2022 (monkey, eye-specific) | "At the periphery: An arteriole pressure of 50 mmHg was set as baseline to represent blood inflow from the circle of Zinn-Haller. (Chuangsuwanich et al., 2016; Chuangsuwanich et al., 2020)". Justification given: "we followed the precedent established by previous studies modeling LC blood flow." Table: arteriole pressure 40 / 50 / 60 mmHg. | VERIFIED-FULLTEXT |
| Lu 2024 (monkey) | "We set arteriole inlet pressure to 50 mm Hg at the periphery to simulate blood inflow from the circle of Zinn-Haller, a venule outlet pressure of 15 mm Hg at the central retinal vein for drainage, a pressure of 20 mm Hg at the anterior ONH, and a pressure of 16 mm Hg at the posterior ONH." | VERIFIED-FULLTEXT |

In every model found, the circle is a uniform pressure inlet on the rim of the lamina, at 50 mmHg, and the number is passed from paper to paper by precedent. I found no measurement behind it.

---

## 3. Venous pressure behind the globe

| Quantity | Value | Species, method | Status |
|---|---|---|---|
| Retinal veins inside the eye, relative to IOP | "The transmural pressure varied along the retinal vein from 1.3 +/- 0.3 mmHg (+/-95% CI, n = 30) at 1 disk diameter from the optic disk rim to 0.3 +/- 0.2 mmHg (n = 66) at the optic disk" | Dog, micropuncture (Morgan 1997) | VERIFIED-ABSTRACT |
| Same | "The mean transmural venous pressure was 0.95 mmHg (SD 1.50 mmHg)." | Pig, micropuncture (Westlake 2001) | VERIFIED-ABSTRACT |
| Central retinal vein, human, by contact lens dynamometry | "The median RVP during spontaneous breathing (AirP = 0) was 19.7 (6.4) (median in mmHg (interquartile range)) and the intraocular pressure (IOP) in mydriasis was 16.3 (3.1) mmHg." | Human, 43 healthy volunteers (Heimann 2020) | VERIFIED-ABSTRACT |
| Same | "RVP: Start: 17.1 (2.4)" mmHg, IOP during the manoeuvre 13.5 | Human, 31 healthy volunteers (Stodtmeister 2018) | VERIFIED-ABSTRACT |
| Dependence of the vein on CSF pressure | "When CSFP rises, the minimum IOP required to induce venous pulsation pressure (VPP) rises with CSFP (r=0.95, slope=0.90)." and "Across the lamina cribrosa, the central retinal vein experiences the greatest pressure gradient (TLPG) of any vein in the body." | Review of dog and human work (Morgan 2013) | VERIFIED-ABSTRACT |
| Same, human | "Mean venous pulsation pressure between the two eyes was significantly associated with ICP (r = 0.89, P = 0.0075)." Mean ICP 4.4 mmHg, IOP 15.1 mmHg. | Human, 9 neurosurgical patients (Morgan 2012) | VERIFIED-ABSTRACT |
| Central retinal vein in models | Table 3: "P 5, post 19.80 ... P 5, pre 19.76 ... P 5 18.84 ... P 5, out 17.92 ... P out 14.00". "The control value of the outlet pressure is chosen to be P out = 14 mm Hg, so that it is less than P 5, out and higher than the jugular venous pressure (normally between 4 and 6 mm Hg 75 )." | Model (Guidoboni 2014) | VERIFIED-FULLTEXT |
| Lamina models, venous outlet | 17.7 +/- 6 mmHg (Chuangsuwanich 2016, abstract); 15 mmHg, range 12 / 15 / 18 (Hua 2022); 15 mmHg (Lu 2024) | Models | VERIFIED-ABSTRACT / FULLTEXT |
| Orbital venous pressure | Supine: "orbital venous pressure (0.78 +/- 0.1 mmHg to 3.2 +/- 0.2, p<0.001)" on head-down tilt in one group, "(2.9 +/- 0.1 to 4.6 +/- 0.2, p<0.001)" in the other. Needle in the orbital venous sinus, transducers zeroed at eye level. | Rabbit, anaesthetised, n = 43 and 35 (Lavery and Kiel 2013) | VERIFIED-FULLTEXT |
| Orbital venous pressure in humans | "It is also unclear in humans, since OVP has not been measured in humans in any position." | Lavery and Kiel 2013 | VERIFIED-FULLTEXT |
| Posture and cephalic veins | "In humans in the upright position, blood flowing from the heart to the eye and back experiences the force of gravity such that the cephalic arterial and venous pressures are 10 - 15 mmHg lower than in the supine position (Bill, 1984)" | Statement in Lavery and Kiel 2013 | CITED-IN |
| Ophthalmic vein, direct | Cannulated in 27 rhesus monkeys (Hayreh and Edwards 1971). Acute intracranial hypertension produced "a rise in blood pressure in the ophthalmic vein (also in the central retinal vein), and the ophthalmic artery" (Hayreh 2016). Baseline value: **not found** (original not readable). | Rhesus monkey | VERIFIED-FULLTEXT for the qualitative statement only |
| Outflow paths | "Prominent communications between the central retinal vein and the other pial veins were seen" (after experimental occlusion of the vein outside the nerve) | Rhesus monkey (Hayreh 2016) | VERIFIED-FULLTEXT |
| Pial veins of the optic nerve | **Not found.** No pressure measurement located. | | |

MY REASONING: a vein keeps flowing only if its lumen pressure is at or above the pressure around it. Inside the eye that floor is the IOP, hence the 15 mmHg of the retinal models. Behind the globe the floor is the CSF pressure in the sheath for the stretch of the central retinal vein that crosses the subarachnoid space, and the orbital tissue pressure for everything outside the dura. Both floors are far below 15 mmHg in the upright posture (section 4).

---

## 4. Pressure outside the vessel wall behind the globe

### 4.1 Retrolaminar tissue pressure

| Statement | Species, method | Status |
|---|---|---|
| "Mean RLTp was 3.7+/-0.2 mm Hg (SEM; n=15) when CSFp was 0 mm Hg. The ONSASp and RLTp were largely dependent on the presence of CSFp higher than break point pressures of -0.5 mm Hg and 1.33 mm Hg, respectively. However, below these break points, RLTp (slope 0.07) and ONSASp (slope 0.18) were little influenced by CSFp." | Dog, anaesthetised, servo-null micropipettes advanced through the disc (Morgan 1998, IOVS) | VERIFIED-ABSTRACT |
| "Separate measurements across the pia mater revealed that 95% of the pressure drop occurred within 100 microm of the pial surface." | Same | VERIFIED-ABSTRACT |
| "Retrolaminar tissue pressure was largely dependent on the surrounding cerebrospinal fluid pressure, which was on average 8.6 +/- 3.5 mm Hg (SD, n = 8) higher, and was independent of intraocular pressure." (The sentence does not say plainly which of the two is the higher one. Not resolved; full text not reached.) "When the intraocular pressure was 21 mm Hg and the cerebrospinal fluid pressure was zero, retrolaminar tissue pressure averaged 7 mm Hg" | Dog (Morgan 1995) | VERIFIED-ABSTRACT |
| "The experiments from Morgan and colleagues suggest that retro-laminar tissue pressure can be approximated by 0.82 x CSFP + 2.9 mmHg. (Morgan et al., 1998)" | Hua 2022 quoting Morgan 1998 | CITED-IN (VERIFIED-FULLTEXT of Hua 2022) |
| "(The tissue pressure in the nerve may be 8 mm Hg - Ernest and Potts 1968; or 5 to 6 mm Hg. - Hedges and Zaren 1973)" | Hayreh 2016 quoting older animal work; species not stated in the sentence | CITED-IN |
| Buffering: the translaminar gradient is "modulated by the buffering effect of orbital tissue and pia mater, which limits the reduction in retrolaminar tissue pressure as intracranial CSFP falls below 0 mm Hg" | Morgan 2013 | VERIFIED-ABSTRACT |

### 4.2 CSF pressure in the optic nerve subarachnoid space

| Statement | Species, method | Status |
|---|---|---|
| "Optic nerve subarachnoid space pressure was equivalent to lateral ventricular pressure." | Dog (Morgan 1995) | VERIFIED-ABSTRACT |
| "The TLPG and RLTp are dependent on CSFp when CSFp is more than -0.5 mm Hg. Below this level, there is no hydrostatic continuity between the intracranial and optic nerve subarachnoid space." | Dog (Morgan 1998) | VERIFIED-ABSTRACT |
| "At baseline, the pressures were different with ICP>LCP>ONSP but correlated with each other (P<0.001)." "when the ICP fell below a critical breakpoint, ICP and ONSP became uncoupled and ONSP remained constant despite further ICP decline" | Dog, n = 8, implanted probes (Hou 2016, Brain Res). The numbers are not in the abstract. | VERIFIED-ABSTRACT |
| The breakpoint in that study: "when ICP was lowered below a critical point of 3 mmHg, TLCPD stabilized due to a constant retrolaminar pressure [28]" | Johannesson 2018 describing Hou 2016 | CITED-IN |
| "Measurements of the subarachnoid pressure of the optic nerve showed interindividual variation and a linear relationship with the intracranial pressure." | Human, 6 fresh cadavers, measured 5 and 25 mm behind the globe (Liu and Kahn 1993). No numbers in the abstract. | VERIFIED-ABSTRACT |
| "we do not really know the retrolaminar pressure in humans" | Johannesson 2018 | VERIFIED-FULLTEXT |
| Model of a healthy subject: "a supine equilibrium ICP of 11.2 mm Hg, which in turn corresponded to ICP_LC = P_ONSAS = 7.4 mm Hg". Upright: "P_ONSAS slowly reached its steady state value of -5.4 mm Hg, and the ICP_LC reached a steady state of -6.5 mm Hg." With a more distensible sheath the plateau was "-1.7 mm Hg", against a dog experiment "plateauing close to -1 mm Hg". | Human MRI plus model (Holmlund 2021) | VERIFIED-FULLTEXT |

### 4.3 Intracranial pressure and posture (human)

| Statement | Method | Status |
|---|---|---|
| "Compared with the supine position, ICP increased during 10 and 20 degrees of head-down tilt (from 9.4 +/- 3.8 to 14.3 +/- 4.7 and 19 +/- 4.7 mmHg; P < 0.001). Conversely, 10 and 20 degrees head-up tilt reduced ICP to 4.8 +/- 3.6 and 1.3 +/- 3.6 mmHg and ICP reached -2.4 +/- 4.2 mmHg in the standing position" | 9 patients, parenchymal or ventricular probe (Petersen 2016) | VERIFIED-ABSTRACT |
| "The TLCPD (in millimeters of mercury) between IOP and ICP was 12.3 +/- 2.2 for supine, 19.8 +/- 4.6 for sitting, and 6.6 +/- 2.5 for HDT." | Simultaneous IOP and ICP (Eklund 2016) | VERIFIED-ABSTRACT |
| Lumbar puncture pressure in controls (lying): 13.0 +/- 4.2, 12.7 +/- 3.9, 11.5 +/- 3.3, 12.9 +/- 1.9, 11.3 +/- 2.2 mmHg in five series | Table 1 of Johannesson 2018 | VERIFIED-FULLTEXT (of the review) |
| Monkey: "mean ICP is significantly higher by an average of 4.8 +/- 0.8 mmHg during sleeping hours" | 4 monkeys, telemetry (Jasien 2020) | VERIFIED-ABSTRACT |

### 4.4 Orbital tissue pressure

| Statement | Method | Status |
|---|---|---|
| "Resting orbital tissue tension was 4.0 +/- 1.5 mmHg (mean +/- standard deviation)." "Data were collected from 18 normal orbits." | Human, direct orbital manometer before a retrobulbar injection (Riemann 1999, Ophthal Plast Reconstr Surg) | VERIFIED-ABSTRACT |
| "Resting orbital tissue tension was 4.4 +/- 2.2 mmHg (mean +/- SD) in normal orbits and 9.7 +/- 4.8 mmHg in orbits of TAO patients" | Human, 35 normal orbits (Riemann 1999, Ophthalmology) | VERIFIED-ABSTRACT |
| Orbital pressure as the floor for the sheath: "when ICP is reduced below the surrounding intraorbital pressure, an occlusion of the optic nerve sheath occurs around the optic nerve as part of normal physiology" | Johannesson 2018, interpreting the dog work | VERIFIED-FULLTEXT |

### 4.5 Summary by compartment

MY ARITHMETIC with the cited relation RLTp = 0.82 x CSFp + 2.9: CSFp 0 gives 2.9 (measured 3.7), CSFp 7.4 gives 9.0, CSFp 10 gives 11.1, CSFp 12 gives 12.7 mmHg.

| Where the vessel lies | Supine | Upright | Basis |
|---|---|---|---|
| Outside the dura, in orbital fat | about 4 | about 4 (no posture data found) | Riemann, human, direct |
| On the pia, inside the subarachnoid space | 7 to 12 | about -1 to +4 (floor set by the collapsed sheath and orbital pressure) | Holmlund model, lumbar puncture series, dog breakpoints |
| Inside the nerve, retrolaminar | 9 to 13 | about 3 to 4 | 0.82 x CSFp + 2.9 (dog); 3.7 at CSFp 0 (dog) |

---

## 5. What published models use

| Model | Inlet | Outlet | External | Where the numbers come from | Status |
|---|---|---|---|---|---|
| Guidoboni 2014, central retinal vessels plus retina, lumped | 62.2 mmHg upstream of the central retinal artery (two thirds of MAP for 120/80); 46.85 at the artery's upstream end; 40.19 at its downstream end | 14 mmHg downstream of the central retinal vein; 17.92 at the vein's downstream end | "The intraocular segments are exposed to the IOP, the retrobulbar segments are exposed to the retrolaminar tissue pressure (RLTp), and the translaminar segments are exposed to an external pressure that depends on the internal state of stress within the lamina cribrosa." IOP 15 mmHg in validation runs. The number used for RLTp does not appear in the text I could extract (it may sit in a table image). RECALLED value: 7 mmHg, citing Morgan 1998. | Inlet: two thirds rule, citing Strauss and Kedra 1987. Outlet: chosen between the vein pressure and jugular pressure "normally between 4 and 6 mm Hg". Arteriole to capillary node fixed at 32 mmHg from Arciero 2013 and Friedland. | VERIFIED-FULLTEXT except the RLTp number |
| Arciero 2013, retinal wall mechanics model | "the blood pressure exiting the central retinal artery is varied between 28 and 40 mm Hg" | not in abstract | not in abstract | | VERIFIED-ABSTRACT |
| Chuangsuwanich 2016, lamina capillaries | 50 +/- 6 mmHg, circle of Zinn-Haller | 17.7 +/- 6 mmHg, central retinal vein | not in abstract | source not verified | VERIFIED-ABSTRACT |
| Hua 2022, lamina, monkey eye | 50 mmHg (40 to 60) at the periphery, circle of Zinn-Haller | 15 mmHg (12 to 18) at the centre, central retinal vein | Vessel pressure on the anterior boundary 20 mmHg (set from IOP), on the posterior boundary 16 mmHg (12.8 to 19.2): "Assuming an estimated CSFP of 16 mmHg, (Feola et al., 2018) we can derive baseline posterior boundary blood vessel pressure of 16 mmHg". These are luminal pressures on cut boundaries, argued from tissue pressure: "the blood pressure in the capillaries should be at least as high as the surrounding tissue pressure". No pressure acts on the vessel wall in the model. | Precedent (Chuangsuwanich; Mozaffarieh 2014 for the vein); Morgan 1998 for the retrolaminar relation | VERIFIED-FULLTEXT |
| Lu 2024, lamina, monkey eyes | 50 mmHg | 15 mmHg | 20 mmHg anterior, 16 mmHg posterior (as Hua 2022) | Hua 2022 | VERIFIED-FULLTEXT |
| Causin 2014, poroelastic lamina | not in abstract | not in abstract | IOP applied to the lamina | | VERIFIED-ABSTRACT (no numbers) |
| Carichino and colleagues | **Not found** in PubMed with the searches run. | | | | |

No published model of blood flow in the orbital (post-laminar) nerve vasculature was found. All models stop at the lamina or treat the retrobulbar central retinal vessels as two lumped resistors.

---

## 6. Measured autoregulation of optic nerve and optic nerve head blood flow

Perfusion pressure in these studies is arterial pressure at the eye minus IOP. All but the last three rows concern the optic nerve head, measured from the front of the eye.

| Finding | Species, method | Status |
|---|---|---|
| "F(onh) remained constant down to a PPm of approximately 22 mm Hg (IOP = 40 mm Hg) and then decreased" | Human, laser Doppler flowmetry, IOP raised by suction cup (Riva 1997) | VERIFIED-ABSTRACT |
| "seven maintained the baseline level of blood flow over the lower part of the range of elevated intraocular pressure (evidence of autoregulation), but showed a decline in flow by the time IOP reached 45 or 55 mm Hg. Two subjects showed a linear decline in blood flow beginning with the smallest increment of elevation of IOP" (IOP steps 25, 35, 45, 55 mmHg) | Human, 10 subjects, laser Doppler flowmetry (Pillunat 1997) | VERIFIED-ABSTRACT |
| "In the range of perfusion pressures from 56+/-4 to 80+/-5 mmHg (30+/-8%), there was no significant variation of mean velocity, volume and flux of red blood cells, but vascular resistance increased by about 50%." | Human, 13 subjects, squatting (Movaffaghy 1998) | VERIFIED-ABSTRACT |
| Flow starts to rise at perfusion pressures about 50% above baseline: "MTONH, MTPRR, RFVART, RFVVEIN started to increase at OPP levels of 51.2 +/- 2.0%, 58.1 +/- 2.4%, 45.6 +/- 1.9% and 45.6 +/- 1.9% above baseline." | Human, 27 subjects, laser speckle flowgraphy, isometric exercise (Witkowska 2017) | VERIFIED-ABSTRACT |
| Closed-loop gain: "G ... was found to be rather independent from the OPP, with an average value 0.7 +/- 0.07." Perfusion pressure up 43%, flow up 19%. | Human, 14 subjects, handgrip (Chiquet 2014) | VERIFIED-ABSTRACT |
| "Optic nerve head blood flow showed no changes during the increase of IOP of 10 and 20 mmHg" | Human, glaucoma and controls (Weigert 2005) | VERIFIED-ABSTRACT |
| "we observed a subgroup of 6 subjects (15%) that showed an abnormal response" | Human, 40 healthy subjects (Boltz 2013, PLoS One) | VERIFIED-ABSTRACT |
| Better regulation against a rise in arterial pressure than against a rise in IOP | Human, 40 subjects (Boltz 2013, JCBFM) | VERIFIED-ABSTRACT |
| "within the ONH of the control eyes, BF was effectively regulated within the OPP range from 41 to 115 mm Hg. Conversely, when the OPP was below 41 mm Hg, the BF declined linearly with OPP." Perfusion pressure here is mean arterial pressure minus IOP minus 5 mmHg for height. Pentobarbital anaesthesia. | Rhesus monkey, 723 tests in control eyes, laser speckle flowgraphy (Wang 2014) | VERIFIED-FULLTEXT |
| "the BF autoregulation fully functions when the OPP was > 40 mmHg and becomes incomplete when the OPP was < 40 mmHg" | Rhesus monkey, n = 6 (Yu 2014) | VERIFIED-ABSTRACT |
| Regulation against IOP fails at low arterial pressure | Rhesus monkey (Liang 2009) | VERIFIED-ABSTRACT |
| "Fonh remained constant until PPm was < 40 mmHg and then decreased thereafter." | Cat, n = 19, laser Doppler flowmetry (Riva 1996) | VERIFIED-ABSTRACT |
| **Behind the lamina:** "in the lamina cribrosa, the blood flow is reduced only with extreme pressure elevation and is not reduced at all in the intraorbital optic nerve" when IOP is raised | Cat, iodoantipyrine (Sossi and Anderson 1983) | VERIFIED-ABSTRACT |
| **Behind the lamina:** flow measured in prelaminar, laminar, 1 mm, 4 mm and 6 mm post-laminar nerve and the intracranial nerve. "With alteration of mean arterial blood pressure (MABP), optic nerve blood flow demonstrated autoregulatory compensation in all areas." Limits not in the abstract. | Cat, n = 11, iodoantipyrine autoradiography (Weinstein 1983) | VERIFIED-ABSTRACT |
| **Intracranial nerve:** "With alteration of arterial blood pressure, intracranial optic nerve blood flow remained constant within the limits of cerebral autoregulation." Basal flow "14 +/- 1 ml/100 gm/min". | Sheep, n = 30, microspheres (Weinstein 1982) | VERIFIED-ABSTRACT |
| Retrolaminar flow under raised IOP in monkeys (Geijer and Bill 1979) | No abstract. | **Not verified.** RECALLED: retrolaminar flow was little affected by IOP. |

For comparison with a simulated curve: lower plateau limit of about 40 mmHg perfusion pressure in anaesthetised monkey and cat, about 22 mmHg in awake humans when IOP is raised slowly; plateau documented up to 80 mmHg in humans and to 115 mmHg in monkeys; upper limit near 1.5 times baseline perfusion pressure in humans. For the nerve behind the globe there is qualitative evidence of autoregulation against arterial pressure (cat, sheep) and of independence from IOP (cat), but **no plateau limits were found** for the post-laminar or orbital nerve in any species.

---

## 7. Vessel sizes for comparison with the tree

Our tree: 12 to 548 um, median 63 um.

| Vessel | Size | Species, method | Status |
|---|---|---|---|
| Medial, superior, lateral posterior ciliary artery | "The average diameters of the medial PCA, the superior PCA, and the lateral PCA were 0.65, 0.48, and 0.68 mm, respectively." | Human, 19 injected cadaver heads (Erdogmus and Govsa 2008). The abstract does not say whether this is the outer or the lumen diameter. | VERIFIED-ABSTRACT |
| Central retinal artery, outer diameter in the orbit | "The outer diameter of the CRA measured 0.6 +/- 0.1 mm (min-max 0.5-0.9 mm) in right eyes and 0.6 +/- 0.2 mm (min-max 0.4-0.9 mm) in left eyes." | Human, 19 preserved cadavers (Erdogmus and Govsa 2006) | VERIFIED-ABSTRACT |
| Central retinal artery, lumen | "we calculated a mean diameter of the central retinal artery of 163 +/- 17 microm" | Human in vivo, from flow and Doppler velocity (Dorner 2002) | VERIFIED-ABSTRACT |
| Central retinal artery and vein in a model | Table 1: "Diameter D, um 175 Dorner et al. 68 238 Takahashi et al. 60"; total length 10 mm each. Note that the 175 is attributed to Dorner, whose abstract says 163. | Model (Guidoboni 2014) | VERIFIED-FULLTEXT |
| Central retinal vein, measured in the nerve | **Not found.** | | |
| Circle of Zinn-Haller | 123 +/- 75 um, range 20-230 (Ko 1999); 36-39 minimal and 65-78 maximal (Jonas and Jonas 2010) | Human histology | VERIFIED-ABSTRACT |
| Short posterior ciliary arteries, individual branches near the nerve | **Not found** as a behind-the-globe measurement. Nearest: a short ciliary artery near the fovea "mean diameter 119.7 +/- 24.9 um" and long posterior ciliary arteries "mean diameter 115 +/- 41 um", both measured inside the eye wall. | Human in vivo, laser Doppler holography and OCT (Barre 2026) | VERIFIED-ABSTRACT |
| Pial arteries and veins of the optic nerve | **Not found.** | | |
| Septal vessels inside the nerve | **Not found** for the orbital nerve. For the lamina region models assume capillaries: "we assumed that all capillaries have the same uniform diameter of 8 um" | Hua 2022, citing An 2021 | VERIFIED-FULLTEXT |

MY REASONING: the largest vessels of the tree (around 0.5 mm) match the posterior ciliary artery trunks and the outer diameter of the central retinal vessels. The median of 63 um is the size of the circle of Zinn-Haller and of small pial arteries. The tree has no vessels of capillary size, so the septal capillary bed of the nerve is not in it, which fits the earlier finding that the vessels alone cannot carry the oxygen exchange.

---

## Proposal

The retina models state their three pressures for a seated person (two thirds rule). I keep that posture as the nominal case, so that the numbers stay comparable with Fry 2025 and Albright 2023, and give the supine values as the main alternative. All three proposals are my estimates built on the verified numbers named beside them. None is a measured value for this tissue.

### Inlet arterial pressure: 62 mmHg (range 50 to 84)

- Nominal 62 mmHg = two thirds of a MAP of 93.3 mmHg. This is the pressure Guidoboni 2014 places upstream of the central retinal artery (VERIFIED-FULLTEXT), and it is the same systemic state that produces the 40 mmHg of the retina models one vessel further downstream. Human support: ophthalmic to brachial ratios of 0.68 +/- 0.04 (Strauss and Kedra), 0.71 (Grewal), 0.73 seated (Kostic), all VERIFIED.
- Why not 40: the 40 mmHg belongs to the far end of the central retinal artery after about 10 mm of a 175 um vessel. The roots of our tree are 0.5 mm vessels, the size of posterior ciliary artery trunks that leave the ophthalmic artery directly (0.48 to 0.68 mm, VERIFIED-ABSTRACT).
- Low end 50 mmHg: the value every lamina model assigns to the circle of Zinn-Haller (VERIFIED). Use it if the inlets of the tree turn out to be vessels of circle size (40 to 230 um) and not trunks.
- High end 84 mmHg: supine, 0.90 x MAP (Kostic, VERIFIED-FULLTEXT).
- Main uncertainty: no pressure has been measured in the posterior ciliary arteries, the pial arteries or the circle of Zinn-Haller in any species (not found). The pressure drop from the ophthalmic artery to the tree roots is unknown. Guidoboni's model puts 15 mmHg of drop upstream of the central retinal artery, but that is a fitted resistance. The one direct measurement in dogs (retinal arteries at 0.72 x aortic + 4.3 mmHg) argues for small drops and the upper half of the range.

### Venous pressure: 6 mmHg (range 3 to 12)

- The 15 mmHg of the retina models is the IOP floor for veins inside the eye (transmural pressure 0.3 to 1.3 mmHg in dog, 0.95 in pig, VERIFIED). That floor does not exist behind the globe.
- Behind the globe the floor is the tissue around the vein: about 4 mmHg in the orbit (human, direct, VERIFIED). The sink is the orbital venous system: 0.8 to 2.9 mmHg supine in rabbit (VERIFIED-FULLTEXT), and jugular pressure "normally between 4 and 6 mm Hg" (as cited by Guidoboni). I therefore place the outlet a little above orbital tissue pressure, at 6 mmHg.
- Low end 3 mmHg: rabbit orbital venous pressure, and the upright human head where cephalic venous pressure is lower by 10 to 15 mmHg (CITED-IN).
- High end 12 mmHg: supine, for veins that cross the subarachnoid space, which must stay above the CSF pressure there (7 to 12 mmHg supine).
- Main uncertainty: orbital venous pressure "has not been measured in humans in any position" (VERIFIED-FULLTEXT). The monkey ophthalmic vein measurements of Hayreh and Edwards 1971 exist but I could not read the values. Whatever is chosen, keep the venous pressure at or above the external pressure, otherwise the wall model sees collapsing veins.

### Pressure outside the wall: 4 mmHg (range 3 to 12)

- Nominal 4 mmHg = resting orbital tissue pressure, human, direct manometry: 4.0 +/- 1.5 (18 orbits) and 4.4 +/- 2.2 mmHg (35 orbits), VERIFIED-ABSTRACT. It applies to vessels on the outside of the sheath, which is where the tree mostly lies.
- It is also close to the value for vessels inside the sheath and inside the nerve in the upright posture, where CSF pressure at the eye falls to zero or below and the measured floors are 3.7 +/- 0.2 mmHg (retrolaminar tissue, dog), about -0.5 to 3 mmHg (sheath CSF, dog) and the orbital pressure itself.
- High end 12 mmHg: supine, for vessels on the pia or inside the nerve. CSF pressure in the sheath 7 to 12 mmHg (model of a healthy subject 7.4 at the eye; lumbar series 11 to 13), retrolaminar tissue 9 to 13 mmHg by 0.82 x CSFp + 2.9.
- If the model can carry one value per vessel class, use three: outside the dura 4; on the pia inside the sheath 7 to 10 supine, 0 to 4 upright; inside the nerve 9 to 11 supine, 4 upright.
- Main uncertainty: "we do not really know the retrolaminar pressure in humans" (VERIFIED-FULLTEXT). All tissue and sheath pressures behind the lamina are from anaesthetised dogs or from models. The human orbital value was taken in patients about to have eye surgery, lying down, and nothing was found on how it changes with posture.

### The two consistent sets

| | Inlet | Venous | Outside the wall | Compare: retina models |
|---|---|---|---|---|
| Seated or upright (nominal) | 62 | 6 | 4 | 40 / 15 / 15 |
| Supine | 84 | 10 | 4 outside the dura, 8 to 11 inside | |

Consequence to expect (MY REASONING): the driving pressure difference is 56 mmHg against 25 mmHg in the retina models, and the transmural pressure at the inlet is 58 mmHg against 25. The myogenic parameters of the Arciero wall model were fitted to arterioles working at the lower transmural pressures, so the first runs should check where each vessel sits on its pressure to diameter curve before any conclusion about autoregulation is drawn.

---

## References

Status of reading in brackets. All were located through PubMed. Checked against the PubMed record for every entry: surnames of the first authors, year, journal, volume, pages and DOI or PMID. Author initials were on screen for only part of the records; where they were not, they are written from memory and should not be relied on.

1. Guidoboni G, Harris A, Cassani S, Arciero J, et al. Intraocular pressure, blood pressure, and retinal blood flow autoregulation: a mathematical model to clarify their relationship and clinical relevance. Invest Ophthalmol Vis Sci 2014;55:4105-18. [doi:10.1167/iovs.13-13611](https://doi.org/10.1167/iovs.13-13611). PMC4083771. [full text; a correction exists, Invest Ophthalmol Vis Sci 2015;56:6247, on the wording of Poiseuille's law]
2. Arciero J, Harris A, Siesky B, Amireskandari A, et al. Theoretical analysis of vascular regulatory mechanisms contributing to retinal blood flow autoregulation. Invest Ophthalmol Vis Sci 2013;54:5584-93. [doi:10.1167/iovs.12-11543](https://doi.org/10.1167/iovs.12-11543). [abstract]
3. Kostic, Gordon, Monsalve, Jang, et al. Non-invasive assessment of central retinal artery pressure: age and posture-dependent changes. Curr Eye Res 2021;46:135-139. [doi:10.1080/02713683.2020.1772833](https://doi.org/10.1080/02713683.2020.1772833). PMC7714703. [full text]
4. Strauss AL, Kedra AW. Experiences with a new procedure for the measurement of the ophthalmic artery pressure: ophthalmomanometry-Doppler. Med Instrum 1987;21:255-61. PMID 2960872. [abstract]
5. Grewal SS, Grewal RK, Shergill SS. A comparative study of ophthalmodynamometry in hypertensive and non-hypertensive cases. Indian J Ophthalmol 1990;38:78-80. PMID 2387606. [abstract]
6. Morgan WH, Yu DY, Alder VA, Cringle SJ, Constable IJ. Relation between pressure determined by ophthalmodynamometry and aortic pressure in the dog. Br J Ophthalmol 1998;82:821-5. [doi:10.1136/bjo.82.7.821](https://doi.org/10.1136/bjo.82.7.821). [abstract]
7. Morgan WH, Yu DY, Cooper RL, Alder VA, et al. Retinal artery and vein pressures in the dog and their relationship to aortic, intraocular, and cerebrospinal fluid pressures. Microvasc Res 1997;53:211-21. [doi:10.1006/mvre.1997.2010](https://doi.org/10.1006/mvre.1997.2010). [abstract]
8. Hayreh SS, Edwards J. Ophthalmic arterial and venous pressures. Effects of acute intracranial hypertension. Br J Ophthalmol 1971;55:649-63. [doi:10.1136/bjo.55.10.649](https://doi.org/10.1136/bjo.55.10.649). PMC1208520. [not read: no abstract, scanned PDF not reachable]
9. Hayreh SS. Pathogenesis of optic disc edema in raised intracranial pressure. Prog Retin Eye Res 2016;50:108-44. [doi:10.1016/j.preteyeres.2015.10.001](https://doi.org/10.1016/j.preteyeres.2015.10.001). PMC4698254. [full text, searched for pressure statements and vessel terms, not read end to end]
10. Erdogmus S, Govsa F. Anatomic characteristics of the ophthalmic and posterior ciliary arteries. J Neuroophthalmol 2008;28:320-4. [doi:10.1097/WNO.0b013e318183c4bb](https://doi.org/10.1097/WNO.0b013e318183c4bb). [abstract]
11. Erdogmus S, Govsa F. Topography of the posterior arteries supplying the eye and relations to the optic nerve. Acta Ophthalmol Scand 2006;84:642-9. [doi:10.1111/j.1600-0420.2006.00673.x](https://doi.org/10.1111/j.1600-0420.2006.00673.x). [abstract]
12. Francois J, Fryczkowski A. The blood supply of the optic nerve. Adv Ophthalmol 1978;36:164-73. PMID 665403. [abstract]
13. Olver JM, Spalton DJ, McCartney AC. Microvascular study of the retrolaminar optic nerve in man: the possible significance in anterior ischaemic optic neuropathy. Eye 1990;4:7-24. [doi:10.1038/eye.1990.3](https://doi.org/10.1038/eye.1990.3). [abstract]
14. Olver JM, Spalton DJ, McCartney AC. Quantitative morphology of human retrolaminar optic nerve vasculature. Invest Ophthalmol Vis Sci 1994;35:3858-66. PMID 7928183. [abstract]
15. Onda E, Cioffi GA, Bacon DR, Van Buskirk EM. Microvasculature of the human optic nerve. Am J Ophthalmol 1995;120:92-102. [doi:10.1016/s0002-9394(14)73763-8](https://doi.org/10.1016/s0002-9394(14)73763-8). [abstract]
16. Ko MK, Kim DS, Ahn YK. Morphological variations of the peripapillary circle of Zinn-Haller by flat section. Br J Ophthalmol 1999;83:862-6. [doi:10.1136/bjo.83.7.862](https://doi.org/10.1136/bjo.83.7.862). [abstract]
17. Jonas JB, Jonas SB. Histomorphometry of the circular peripapillary arterial ring of Zinn-Haller in normal eyes and eyes with secondary angle-closure glaucoma. Acta Ophthalmol 2010;88:e317-22. [doi:10.1111/j.1755-3768.2010.02022.x](https://doi.org/10.1111/j.1755-3768.2010.02022.x). [abstract]
18. Jonas JB, Holbach L, Panda-Jonas S. Peripapillary arterial circle of Zinn-Haller: location and spatial relationships with myopia. PLoS One 2013;8:e78867. [doi:10.1371/journal.pone.0078867](https://doi.org/10.1371/journal.pone.0078867). [full text, searched passages]
19. Ohno-Matsui K, Futagami S, Yamashita S, Tokoro T. Zinn-Haller arterial ring observed by ICG angiography in high myopia. Br J Ophthalmol 1998;82:1357-62. [doi:10.1136/bjo.82.12.1357](https://doi.org/10.1136/bjo.82.12.1357). [abstract]
20. Ohno-Matsui K, Kasahara K, Moriyama M, et al. Detection of Zinn-Haller arterial ring in highly myopic eyes by simultaneous indocyanine green angiography and optical coherence tomography. Am J Ophthalmol 2013;155:920-6. [doi:10.1016/j.ajo.2012.12.010](https://doi.org/10.1016/j.ajo.2012.12.010). [abstract]
21. Watanabe T, Kasahara K, Futagami S, Fang Y, et al. Cilioretinal arteries and cilioretinal veins in eyes with pathologic myopia. Sci Rep 2019;9:2451. [doi:10.1038/s41598-019-38616-5](https://doi.org/10.1038/s41598-019-38616-5). [abstract]
22. Hiraoka M, Inoue K, Ninomiya T, Takada M. Ischaemia in the Zinn-Haller circle and glaucomatous optic neuropathy in macaque monkeys. Br J Ophthalmol 2012;96:597-603. [doi:10.1136/bjophthalmol-2011-300831](https://doi.org/10.1136/bjophthalmol-2011-300831). [abstract]
23. Morrison JC, Johnson EC, Cepurna WO, Funk RH. Microvasculature of the rat optic nerve head. Invest Ophthalmol Vis Sci 1999;40:1702-9. PMID 10393039. [abstract]
24. Park KH, Tomita G, Onda E, Kitazawa Y. In vivo detection of perineural circular arterial anastomosis (circle of Zinn-Haller) in a patient with large peripapillary chorioretinal atrophy. Am J Ophthalmol 1996;122:905-7. [doi:10.1016/s0002-9394(14)70398-8](https://doi.org/10.1016/s0002-9394(14)70398-8). [abstract]
25. Belcaro G, Cesarone MR, Scipione C, Scipione V, et al. Pycnogenol improves retinal microcirculation and symptoms of optic nerve ischemic damage after sudden, reversible unilateral loss of vision: a pilot evaluation. J Neurosurg Sci 2025;69:463-468. [doi:10.23736/S0390-5616.24.06374-4](https://doi.org/10.23736/S0390-5616.24.06374-4). [abstract]
26. Gizzi C, Torino-Rodriguez P, Belcaro G, Hu S, et al. Mirtogenol supplementation in association with dorzolamide-timolol or latanoprost improves the retinal microcirculation in asymptomatic patients with increased ocular pressure. Eur Rev Med Pharmacol Sci 2017;21:4720-4725. PMID 29131240. [abstract]
27. Kharlap SI. Vestn Oftalmol 1999;115(4):30-3, PMID 10523965; Kharlap SI, et al. Vestn Oftalmol 2001;117(1):15-9, PMID 11339030. [abstracts, Russian papers]
28. Ruskell G. Blood flow in the Zinn-Haller circle. Br J Ophthalmol 1998;82:1351. [doi:10.1136/bjo.82.12.1351](https://doi.org/10.1136/bjo.82.12.1351). [not read: no abstract]
29. Chuangsuwanich T, Birgersson KE, Thiery A, Thakku SG, Leo HL, Girard MJ. Factors influencing lamina cribrosa microcapillary hemodynamics and oxygen concentrations. Invest Ophthalmol Vis Sci 2016;57:6167-6179. [doi:10.1167/iovs.16-20167](https://doi.org/10.1167/iovs.16-20167). [abstract]
30. Hua Y, Lu Y, Walker J, Lee PY, et al. Eye-specific 3D modeling of factors influencing oxygen concentration in the lamina cribrosa. Exp Eye Res 2022;220:109105. [doi:10.1016/j.exer.2022.109105](https://doi.org/10.1016/j.exer.2022.109105). PMC11007759. [full text, pressure section]
31. Lu Y, Hua Y, Wang B, Zhong F, et al. The robust lamina cribrosa vasculature: perfusion and oxygenation under elevated intraocular pressure. Invest Ophthalmol Vis Sci 2024;65(5):1. [doi:10.1167/iovs.65.5.1](https://doi.org/10.1167/iovs.65.5.1). PMC11077910. [full text, methods]
32. Causin P, Guidoboni G, Harris A, Prada D, et al. A poroelastic model for the perfusion of the lamina cribrosa in the optic nerve head. Math Biosci 2014;257:33-41. [doi:10.1016/j.mbs.2014.08.002](https://doi.org/10.1016/j.mbs.2014.08.002). [abstract]
33. Morgan WH, Yu DY, Cooper RL, Alder VA, Cringle SJ, Constable IJ. The influence of cerebrospinal fluid pressure on the lamina cribrosa tissue pressure gradient. Invest Ophthalmol Vis Sci 1995;36:1163-72. PMID 7730025. [abstract]
34. Morgan WH, Yu DY, Alder VA, Cringle SJ, Cooper RL, House PH, Constable IJ. The correlation between cerebrospinal fluid pressure and retrolaminar tissue pressure. Invest Ophthalmol Vis Sci 1998;39:1419-28. PMID 9660490. [abstract]
35. Hou R, Zhang Z, Yang D, Wang H, et al. Intracranial pressure (ICP) and optic nerve subarachnoid space pressure (ONSP) correlation in the optic nerve chamber: the Beijing Intracranial and Intraocular Pressure (iCOP) study. Brain Res 2016;1635:201-8. [doi:10.1016/j.brainres.2016.01.011](https://doi.org/10.1016/j.brainres.2016.01.011). [abstract]. Companion paper: Sci China Life Sci 2016;59:495-503, [doi:10.1007/s11427-016-5022-9](https://doi.org/10.1007/s11427-016-5022-9). [abstract]
36. Liu D, Kahn M. Measurement and relationship of subarachnoid pressure of the optic nerve to intracranial pressures in fresh cadavers. Am J Ophthalmol 1993;116:548-56. [doi:10.1016/s0002-9394(14)73195-2](https://doi.org/10.1016/s0002-9394(14)73195-2). [abstract]
37. Riemann CD, Foster JA, Kosmorsky GS. Direct orbital manometry in healthy patients. Ophthalmic Plast Reconstr Surg 1999;15:121-5. [doi:10.1097/00002341-199903000-00010](https://doi.org/10.1097/00002341-199903000-00010). [abstract]
38. Riemann CD, Foster JA, Kosmorsky GS. Direct orbital manometry in patients with thyroid-associated orbitopathy. Ophthalmology 1999;106:1296-302. [doi:10.1016/S0161-6420(99)00712-5](https://doi.org/10.1016/S0161-6420(99)00712-5). [abstract]
39. Petersen LG, Petersen JC, Andresen M, Secher NH, et al. Postural influence on intracranial and cerebral perfusion pressure in ambulatory neurosurgical patients. Am J Physiol Regul Integr Comp Physiol 2016;310:R100-4. [doi:10.1152/ajpregu.00302.2015](https://doi.org/10.1152/ajpregu.00302.2015). [abstract]
40. Eklund A, Johannesson G, Johansson E, Holmlund P, et al. The pressure difference between eye and brain changes with posture. Ann Neurol 2016;80:269-76. [doi:10.1002/ana.24713](https://doi.org/10.1002/ana.24713). [abstract]
41. Johannesson G, Eklund A, Linden C. Intracranial and intraocular pressure at the lamina cribrosa: gradient effects. Curr Neurol Neurosci Rep 2018;18:25. [doi:10.1007/s11910-018-0831-9](https://doi.org/10.1007/s11910-018-0831-9). PMC5897485. [full text, read whole]
42. Holmlund P, Stoverud KH, Wahlin A, Wiklund U, et al. Posture-dependent collapse of the optic nerve subarachnoid space: a combined MRI and modeling study. Invest Ophthalmol Vis Sci 2021;62(4):26. [doi:10.1167/iovs.62.4.26](https://doi.org/10.1167/iovs.62.4.26). PMC8083083. [full text, searched passages]
43. Holmlund P, Stoverud KH, Eklund A. Mathematical modelling of the CSF system: effects of microstructures and posture on optic nerve subarachnoid space dynamics. Fluids Barriers CNS 2022;19:67. [doi:10.1186/s12987-022-00366-4](https://doi.org/10.1186/s12987-022-00366-4). [abstract]
44. Jasien JV, Samuels BC, Johnston JM, Downs JC. Diurnal cycle of translaminar pressure in nonhuman primates quantified with continuous wireless telemetry. Invest Ophthalmol Vis Sci 2020;61(2):37. [doi:10.1167/iovs.61.2.37](https://doi.org/10.1167/iovs.61.2.37). [abstract]
45. Lavery WJ, Kiel JW. Effects of head down tilt on episcleral venous pressure in a rabbit model. Exp Eye Res 2013;111:88-94. [doi:10.1016/j.exer.2013.03.020](https://doi.org/10.1016/j.exer.2013.03.020). PMC4220791. [full text, read whole]
46. Westlake WH, Morgan WH, Yu DY. A pilot study of in vivo venous pressures in the pig retinal circulation. Clin Exp Ophthalmol 2001;29:167-70. [doi:10.1046/j.1442-9071.2001.00399.x](https://doi.org/10.1046/j.1442-9071.2001.00399.x). [abstract]
47. Morgan WH. Central venous pulsations: new findings, clinical importance and relation to cerebrospinal fluid pressure. J Glaucoma 2013;22 Suppl 5:S15-6. [doi:10.1097/IJG.0b013e31829349d7](https://doi.org/10.1097/IJG.0b013e31829349d7). [abstract]
48. Morgan WH, Lind CR, Kain S, Fatehee N, et al. Retinal vein pulsation is in phase with intracranial pressure and not intraocular pressure. Invest Ophthalmol Vis Sci 2012;53:4676-81. [doi:10.1167/iovs.12-9837](https://doi.org/10.1167/iovs.12-9837). [abstract]
49. Heimann S, Stodtmeister R, Pillunat LE, Terai N. The retinal venous pressure at different levels of airway pressure. Graefes Arch Clin Exp Ophthalmol 2020;258:2419-2424. [doi:10.1007/s00417-020-04796-4](https://doi.org/10.1007/s00417-020-04796-4). [abstract]
50. Stodtmeister R, Heyde M, Georgii S, Matthe E, Spoerl E, Pillunat LE. Retinal venous pressure is higher than the airway pressure and the intraocular pressure during the Valsalva manoeuvre. Acta Ophthalmol 2018;96:e68-e73. [doi:10.1111/aos.13485](https://doi.org/10.1111/aos.13485). [abstract]
51. Riva CE, Hero M, Titze P, Petrig B. Autoregulation of human optic nerve head blood flow in response to acute changes in ocular perfusion pressure. Graefes Arch Clin Exp Ophthalmol 1997;235:618-26. [doi:10.1007/BF00946937](https://doi.org/10.1007/BF00946937). [abstract]
52. Pillunat LE, Anderson DR, Knighton RW, Joos KM, et al. Autoregulation of human optic nerve head circulation in response to increased intraocular pressure. Exp Eye Res 1997;64:737-44. [doi:10.1006/exer.1996.0263](https://doi.org/10.1006/exer.1996.0263). [abstract]
53. Movaffaghy A, Chamot SR, Petrig BL, Riva CE. Blood flow in the human optic nerve head during isometric exercise. Exp Eye Res 1998;67:561-8. [doi:10.1006/exer.1998.0556](https://doi.org/10.1006/exer.1998.0556). [abstract]
54. Witkowska KJ, Bata AM, Calzetti G, Luft N, et al. Optic nerve head and retinal blood flow regulation during isometric exercise as assessed with laser speckle flowgraphy. PLoS One 2017;12:e0184772. [doi:10.1371/journal.pone.0184772](https://doi.org/10.1371/journal.pone.0184772). [abstract]
55. Chiquet C, Lacharme T, Riva C, Almanjoumi A, et al. Continuous response of optic nerve head blood flow to increase of arterial blood pressure in humans. Invest Ophthalmol Vis Sci 2014;55:485-91. [doi:10.1167/iovs.13-12975](https://doi.org/10.1167/iovs.13-12975). [abstract]
56. Weigert G, Findl O, Luksch A, Rainer G, et al. Effects of moderate changes in intraocular pressure on ocular hemodynamics in patients with primary open-angle glaucoma and healthy controls. Ophthalmology 2005;112:1337-42. [doi:10.1016/j.ophtha.2005.03.016](https://doi.org/10.1016/j.ophtha.2005.03.016). [abstract]
57. Boltz A, Told R, Napora KJ, Palkovits S, et al. Optic nerve head blood flow autoregulation during changes in arterial blood pressure in healthy young subjects. PLoS One 2013;8:e82351. [doi:10.1371/journal.pone.0082351](https://doi.org/10.1371/journal.pone.0082351). [abstract]
58. Boltz A, Schmidl D, Werkmeister RM, Lasta M, et al. Regulation of optic nerve head blood flow during combined changes in intraocular pressure and arterial blood pressure. J Cereb Blood Flow Metab 2013;33:1850-6. [doi:10.1038/jcbfm.2013.137](https://doi.org/10.1038/jcbfm.2013.137). [abstract]
59. Wang L, Burgoyne CF, Cull G, Thompson S, et al. Static blood flow autoregulation in the optic nerve head in normal and experimental glaucoma. Invest Ophthalmol Vis Sci 2014;55:873-80. [doi:10.1167/iovs.13-13716](https://doi.org/10.1167/iovs.13-13716). PMC3920822. [full text, searched passages]
60. Yu J, Liang Y, Thompson S, Cull G, et al. Parametric transfer function analysis and modeling of blood flow autoregulation in the optic nerve head. Int J Physiol Pathophysiol Pharmacol 2014;6:13-22. PMID 24665355. [abstract]
61. Liang Y, Downs JC, Fortune B, Cull G, et al. Impact of systemic blood pressure on the relationship between intraocular pressure and blood flow in the optic nerve head of nonhuman primates. Invest Ophthalmol Vis Sci 2009;50:2154-60. [doi:10.1167/iovs.08-2882](https://doi.org/10.1167/iovs.08-2882). [abstract]
62. Riva CE, Cranstoun SD, Petrig BL. Effect of decreased ocular perfusion pressure on blood flow and the flicker-induced flow response in the cat optic nerve head. Microvasc Res 1996;52:258-69. [doi:10.1006/mvre.1996.0063](https://doi.org/10.1006/mvre.1996.0063). [abstract]
63. Sossi N, Anderson DR. Effect of elevated intraocular pressure on blood flow. Occurrence in cat optic nerve head studied with iodoantipyrine I 125. Arch Ophthalmol 1983;101:98-101. [doi:10.1001/archopht.1983.01040010100018](https://doi.org/10.1001/archopht.1983.01040010100018). [abstract]
64. Weinstein JM, Duckrow RB, Beard D, Brennan RW. Regional optic nerve blood flow and its autoregulation. Invest Ophthalmol Vis Sci 1983;24:1559-65. PMID 6654637. [abstract]
65. Weinstein JM, Funsch D, Page RB, Brennan RW. Optic nerve blood flow and its regulation. Invest Ophthalmol Vis Sci 1982;23:640-5. PMID 7129807. [abstract]
66. Geijer C, Bill A. Effects of raised intraocular pressure on retinal, prelaminar, laminar, and retrolaminar optic nerve blood flow in monkeys. Invest Ophthalmol Vis Sci 1979;18:1030-42. PMID 90027. [not read: no abstract]
67. Dorner GT, Polska E, Garhofer G, Zawinka C, et al. Calculation of the diameter of the central retinal artery from noninvasive measurements in humans. Curr Eye Res 2002;25:341-5. [doi:10.1076/ceyr.25.6.341.14231](https://doi.org/10.1076/ceyr.25.6.341.14231). [abstract]
68. Barre A, LeGall C, Chaumette C, Farias DC, et al. The organization of choroidal arteries in normal eyes. Ophthalmol Sci 2026;6(9):101294. [doi:10.1016/j.xops.2026.101294](https://doi.org/10.1016/j.xops.2026.101294). [abstract]
69. Ernest JT, Potts AM. Pathophysiology of the distal portion of the optic nerve. I. Tissue pressure relationships. Am J Ophthalmol 1968;66:373-80. [doi:10.1016/0002-9394(68)91520-1](https://doi.org/10.1016/0002-9394(68)91520-1). [not read: no abstract; cited through reference 9]
70. Hedges TR, Zaren HA. The relationship of optic nerve tissue pressure to intracranial and systemic arterial pressure. Am J Ophthalmol 1973;75:90-8. [doi:10.1016/0002-9394(73)90657-0](https://doi.org/10.1016/0002-9394(73)90657-0). [not read: no abstract; cited through reference 9]
71. Fry BC, et al. Invest Ophthalmol Vis Sci 2025. doi:10.1167/iovs.66.1.42; Albright A, et al. Math Biosci 2023. doi:10.1016/j.mbs.2023.108969. [not reopened; values taken from the request]
