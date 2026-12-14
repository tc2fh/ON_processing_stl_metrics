# Arciero-group regulation model: implementation details from the older papers

Literature extraction of 2026-12-13. Source of all article content: PubMed / PubMed Central (attribution required by the PubMed tools; DOI links are in the reference list at the end and next to each first mention).

## 0. How the texts were obtained, and reading conventions

- The PubMed full-text tool returned empty text ("PMC sent no full text") for Carlson 2008, Arciero 2008, Arciero 2013 and Roy 2012. I therefore read the PMC HTML pages of those four articles directly (pmc.ncbi.nlm.nih.gov/articles/PMCxxxx/). Fry, Roy and Secomb 2013 came back in full from the PubMed tool. Arciero and Secomb 2012 and Fry 2020 were read from their PMC HTML pages.
- In Carlson 2008, Arciero 2008, Arciero 2013 and Fry 2013 every displayed equation is an IMAGE on PMC. I downloaded the equation images and read them visually, so these equations are transcribed from the printed form, not from garbled text. In Roy 2012, Arciero and Secomb 2012 and Fry 2020 the equations are MathML and I read the MathML structure (fractions and exponents resolved).
- Tables are HTML and were read cell by cell.
- Labels: VERIFIED-FULLTEXT = read this session in the full text (quoted). VERIFIED-ABSTRACT = abstract only. RECALLED = memory only. Lines starting with "INFERENCE:" are mine, not the papers'. "CHECK:" lines are my own arithmetic on the published numbers (section 8 has the details).
- In quotes, typographic primes and dashes are replaced by ASCII (C'_pass, C''_tone, hyphen). Subscripts are written with an underscore.
- NOT OBTAINED: (a) the Supplementary Material of Arciero 2013 (PMC serves the PDF behind a "Preparing to download" proof-of-work page, which I did not work around; the IOVS site returned a script page; a web-fetch attempt returned nothing usable). (b) The full text of Carlson and Secomb 2005 (Microcirculation, not in PMC, publisher paywall). Everything that depends on these two is marked.
- I wrote temporary files (equation images, small helper scripts) into a subfolder of the session scratchpad to be able to view the equation images, and deleted that subfolder afterwards. No project file was touched and no project code was run.

---

## 1. Branch points, direction and length constant of the conducted signal

### 1.1 Junction rule

**Roy, Pries, Secomb 2012** ([doi:10.1152/ajpheart.01176.2011](https://doi.org/10.1152/ajpheart.01176.2011), PMC4116421), section "Conducted metabolic response". VERIFIED-FULLTEXT:

> "The conducted signal S_CR (Eq. 3) is assumed to act analogously to an electrical current along the vessel expressed per unit circumference and is propagated upstream with exponential decay according to a length constant L_met. In each segment, it is augmented according to the local metabolic signal S_loc. Signals are combined at converging bifurcations and divided at diverging bifurcations, relative to the direction of conduction. In each case, circumference-based weighting is used, such that the product of the signal and the circumference in the parent vessel equals the sum of the corresponding products in the daughter vessels. Virtual segments distal to boundary outflow nodes are used to generate the conducted signals at outflow nodes."

- No equation is printed for the junction rule; the sentence above is the whole definition. (The "(Eq. 3)" in the quote is as printed; Eq. 3 of that paper is T_act^max and S_CR actually appears in Eq. 5, so this looks like a misprint.)

**Fry, Roy, Secomb 2013** ([doi:10.1002/phy2.50](https://doi.org/10.1002/phy2.50), PMC3770315), section "Conducted metabolic signal". VERIFIED-FULLTEXT:

> "The signal is assumed to be conducted upstream to the arterioles, resulting in metabolic control of arteriolar tone (Segal et al. 1989), with exponential decay according to a characteristic length constant. Effects of varying the length constant were tested in the model and shown to have little effect, as long as it was not greatly decreased. At bifurcations diverging in the upstream direction, the conducted signal is partitioned in proportion to the vessel diameters; at upstream converging bifurcations, the signal is summed (Roy et al. 2012). The total metabolic signal in each vessel, S_meta, is the sum of the propagated signal from downstream vessels and the signal generated locally (S_loc). Virtual segments are added distal to draining vessels to generate conducted signals at the network outflows."

INFERENCE (my reading of the two quotes together): the conserved quantity is the "current" J = S x (pi D), with S the signal per unit circumference.
- Arteriolar side (two downstream daughters join one upstream parent, which is a CONVERGING junction in the direction of conduction): J_parent = J_d1 + J_d2, that is S_parent x D_parent = S_d1 x D_d1 + S_d2 x D_d2. This is a diameter-weighted SUM, not a plain sum of S, not a mean, and not flow-weighted.
- Venous side (one downstream collecting vessel, several upstream tributaries, which is a DIVERGING junction in the direction of conduction): the current is split among the upstream vessels in proportion to their diameters, J_i = J_down x D_i / sum_j D_j, so that sum_i S_i D_i = S_down D_down and all upstream branches receive the same S.
- Neither paper says whether S in the sigmoid is the per-circumference signal S or the current J; Roy's wording ("expressed per unit circumference") points to S.

**Fry 2020** (doi:10.1016/j.mbs.2020.108476, PMC7572810). VERIFIED-FULLTEXT (I searched the PMC text for bifurcation, junction, branch, conducted, upstream): no junction rule is stated. The words "flow-weighted" in that paper refer only to the boundary value S_meta,out assigned at the outflow (terminal arteriole) nodes, case (3): "S_meta,out = S* n_bc,out (Q_i/Q_tot)". Its parameter table cites Fry 2013 (its ref. [14]) for the wall parameters, so the Fry 2013 / Roy 2012 rule is the most likely one in the code, but that is an INFERENCE.

**Compartment models** (Arciero 2008, Carlson 2008, Arciero 2013): no branch points exist; S_CR is a single integral along the series pathway (section 3.6).

### 1.2 Direction

- Upstream only (against flow) in every model. Arciero 2008, VERIFIED-FULLTEXT: "Metabolic control of LA and SA diameters is assumed to occur via a conducted response that is generated throughout the vascular pathway and transmitted upstream." The same paper notes in its introduction that real "conducted responses are transmitted both upstream and downstream along vessel walls (3)", but the model does not include downstream conduction.
- Roy 2012, VERIFIED-FULLTEXT: "Metabolic signals generated in all vessels are propagated upstream to the arterioles via conducted responses." Signals are generated in ALL segments (arterioles, capillaries, venules), and only arterioles respond.

### 1.3 Length constant

| Paper | Symbol | Value | Quote / note |
|---|---|---|---|
| Arciero 2008 | L_0 | 1 cm | Table 1 "Length constant for S_CR, L_0, 1, cm". "In the following, it is assumed that L_0 = 1 cm and C_meta = 30 uM^-1 cm^-1." "The available data do not uniquely determine the values of C_meta and L_0." Decreasing L_0 to 0.2 or 0.5 cm reduces perfusion at high demand; increasing above 1 cm has little effect. VERIFIED-FULLTEXT |
| Arciero 2008 (discussion) | - | 1.73 cm | "Pries et al. (44) used a length constant of 1.73 cm in a model that simulates structural diameter changes" (ref. 44 = Pries, Reglin, Secomb 2001, AJP Heart 281:H1015). VERIFIED-FULLTEXT (the quote; Pries 2001 itself not opened) |
| Roy 2012 | L_met | not printed | The text names L_met but gives no number; there is no parameter table in the paper. VERIFIED-FULLTEXT (absence) |
| Fry 2013 | - | not printed | "shown to have little effect, as long as it was not greatly decreased". Not in its Table 1. VERIFIED-FULLTEXT (absence) |
| Fry 2020 | L_0 | 1 cm | Table 3 "Length constant L_0 1 cm [5]" ([5] = Arciero 2013). VERIFIED-FULLTEXT |

### 1.4 Within-segment form in Fry 2020 (for completeness; VERIFIED-FULLTEXT, MathML)

S_meta = (1/L) * integral_0^L [ S_meta,out * exp(-x/L_0) ] dx + (1/L) * integral_0^L [ integral_0^x S_loc * exp(-(x-y)/L_0) dy ] dx   (Eq. 16)

"an averaged value of the signal generated along the length of the vessel is used"; L is the vessel length. INFERENCE: x is measured from the outflow (downstream) node of the vessel.

---

## 2. The local signal S_loc: which PO2, units, prefactor, and C_meta

### 2.1 Original form, Roy 2012 Eq. 8 (VERIFIED-FULLTEXT, MathML)

S_loc = C_rbc^meta * C_ATP + C_wall^meta * C_ATP^0 * P_0 / (P_0 + P_O2^mid)

> "In the erythrocyte-dependent mechanism, the conducted metabolic signal for each segment is determined by the mean local ATP concentration, C_ATP. In the wall-dependent mechanism, the signal is assumed to be a decreasing function of the local oxygen tension, P_O2^mid."
>
> "where C_rbc^meta and C_wall^meta are parameters describing the strength of the responses to the two types of signal, and C_ATP^0 (representing arterial inflow ATP concentration) serves as a scaling factor for C_wall^meta. The parameter P_0 gives the level of oxygen tension at which a half-maximal, wall-derived signal is generated. A value of 1 Torr is assumed, corresponding to the estimated Michaelis constant for tissue oxygen consumption (24). Under this assumption, the wall-derived signal rises rapidly as intravascular oxygen levels approach low levels of ~1 Torr."

- Which PO2: INTRAVASCULAR (blood) PO2 of the segment. The quote says "intravascular oxygen levels", and the oxygen model of Roy 2012 has no tissue or wall PO2 at all (zero-order consumption in a tissue sleeve of width 18.8 um, Hill equation for blood). The superscript "mid" is not defined in the text. INFERENCE: PO2 at the segment midpoint.
- Units and prefactor: the wall term carries the prefactor C_wall^meta x C_ATP^0, so it has the units of an ATP concentration times a strength. The value of C_ATP^0 is not printed in Roy 2012 (Arciero 2008 uses an inflow ATP concentration C(0) = 0.5 uM). The strengths used in the figures are "C_rbc^meta = 10" and "C_wall^meta = 20" (units not printed).
- In Roy 2012 the tone stimulus has NO separate C_meta factor: S_tone = C_myo T_cur - C_shear tau_wall - S_CR + C''_tone (Eq. 5). The strength is inside S_loc.

### 2.2 Fry, Roy, Secomb 2013 Eq. 8 (VERIFIED-FULLTEXT, equation image read visually)

S_loc = C_meta * P_0 / (P_0 + p)

> "Here, it is assumed that the local signal S_loc reflects the local oxygen deficit and is proportional to the difference between oxygen demand (M_0) and oxygen consumption (M, given by eq. 7) ... where C_meta is a parameter describing the strength of the signal and P_0 = 1 mmHg, corresponding to the Michaelis constant for tissue oxygen consumption."

with Eq. 7: M = M_0 p / (P_0 + p), so M_0 - M = M_0 P_0/(P_0 + p).
- Table 1: "VSM activation conducted response sensitivity, C_meta, 5000, (1/uM/cm), Roy et al. (2012)"; "PO2 where metabolic signal is half-maximal, P_0, 1 mmHg, Secomb et al. (2004)".
- Which PO2: the symbol p is the PO2 of the oxygen field ("p is the PO2", Eq. 6, tissue equation). The paper does not say whether the p in Eq. 8 is the blood PO2 in the segment, or the tissue PO2 at the vessel wall. AMBIGUOUS in the text.
- Tone stimulus: S_tone = C_myo T - C_shear tau_wall - S_meta + C''_tone (Eq. 5), again without a separate C_meta factor.

### 2.3 Fry 2020 Eq. 17 (VERIFIED-FULLTEXT, MathML; you have read this paper, repeated here only for the comparison)

S_loc = P_0/(P_0 + P_O2)  "proportional to"  M_0 P_0/(P_0 + P_O2) = M_0 - M_0 P_O2/(P_0 + P_O2)

- P_0 = 10 mmHg here (Table 3: "Michaelis constant for O2 consumption, P_0, 10 mmHg, [22]"), against 1 Torr in Roy 2012 and Fry 2013.
- Which PO2: the text says only "the local PO2" and "the partial pressure of oxygen at the vessel (S_loc)". That paper defines both a blood PO2 (P_b) and a tissue PO2 at the vessel interface (P_v = P_b - K q_v); it does not say which one enters S_loc. AMBIGUOUS in the text.
- Units: S_loc as printed is dimensionless, and is called "the local signal rate" that is integrated along the vessel (Eq. 16), so S_meta has the unit of a length. C_meta is listed as "1000, 1/uM/cm, [14]". INFERENCE: the unit label "1/uM/cm" is inherited from the ATP model (where S_CR is in uM cm); with the wall signal the effective unit of C_meta is 1/cm if x is in cm. The unit of x in Eq. 16 is not stated; L_0 is given in cm.

### 2.4 How C_meta = 1000 was chosen

Fry 2020, VERIFIED-FULLTEXT: "A few parameters are calculated or estimated; for example, C_meta is chosen in order to yield similar results from a wall-derived signal as was obtained previously for an ATP-dependent metabolic signal [5]." ([5] = Arciero 2013.) No procedure, target quantity or tolerance is given. The table cites [14] = Fry 2013 for the value, but Fry 2013 lists 5000, not 1000.

History of the strength parameter (all VERIFIED-FULLTEXT):

| Paper | Value | Signal it multiplies | Stated basis |
|---|---|---|---|
| Arciero 2008 / Carlson 2008 | C_meta = 30 uM^-1 cm^-1 | S_CR = decaying integral of plasma ATP, in uM cm | "C_meta is unknown, and a range of values is considered." Chosen with L_0 = 1 cm to match perfusion against consumption data. |
| Arciero 2013 | C_meta = 200 (Table 1 prints "uM/cm") | S_CR, ATP based | "a range of values for C_meta was considered since there is currently not enough experimental data to quantify this parameter" |
| Roy 2012 | C_rbc^meta = 10, C_wall^meta = 20 (figures) | inside S_loc | varied as the study parameter |
| Fry 2013 | C_meta = 5000 | inside S_loc, wall signal, P_0 = 1 mmHg | cites Roy 2012 |
| Fry 2020 | C_meta = 1000 | multiplies S_meta, wall signal, P_0 = 10 mmHg | "similar results ... as was obtained previously for an ATP-dependent metabolic signal" |

---

## 3. Carlson, Arciero, Secomb 2008: complete definition of the seven-compartment model

[doi:10.1152/ajpheart.00262.2008](https://doi.org/10.1152/ajpheart.00262.2008), PMC2593503. Important: Carlson 2008 does NOT print the compartment geometry, the control state table, the ATP model, the conducted response integral or the ODEs. It defers to the companion paper for all of these ("A detailed description of the model for the metabolic response, including the computation of S_CR, is given in Ref. 1"; "the values of control state flow, number of vessels, resistance to flow, pressure drop, length, and diameter of vessels can be calculated for each region (1)"). The combined specification below is therefore Carlson 2008 + Arciero 2008 ([doi:10.1152/ajpheart.00261.2008](https://doi.org/10.1152/ajpheart.00261.2008), PMC2593502), each item attributed.

### 3.1 Structure

- Seven compartments in series: upstream artery (A), large arteriole (LA), small arteriole (SA), capillary (C), small venule (SV), large venule (LV), downstream vein (V). Each compartment is a set of identical parallel segments. VERIFIED-FULLTEXT (both papers).
- Vasoactive: LA and SA only. Carlson 2008: "The upstream artery, capillary, and venous regions are assumed to have no vasoactive response and, therefore, are represented as fixed resistances to blood flow." VERIFIED-FULLTEXT.
- Arciero 2008, hemodynamics, VERIFIED-FULLTEXT (inline text and Eq. 1 image):
  - Q_tot = n_A Q_A = n_LA Q_LA = n_SA Q_SA = n_C Q_C = n_SV Q_SV = n_LV Q_LV = n_V Q_V   (Eq. 1)
  - "The pathway is assumed symmetrical with respect to the lengths and numbers of corresponding arterial and venous segments, i.e., n_A = n_V, L_A = L_V; n_LA = n_LV, L_LA = L_LV; and n_SA = n_SV, L_SA = L_SV. For convenience, n_LA = 1."
  - "R_i = (128 L_i mu_i)/(pi n_i D_i^4)"; "Q_tot = DeltaP_tot/R_tot, where R_tot = sum R_i, and the flow in an individual segment is Q_i = Q_tot/n_i"; "tau_i = (32 mu_i Q_i)/(pi D_i^3) and DeltaP_i = Q_tot R_i".
  - "Blood viscosity, mu_i, is assigned to each compartment according to an experimental in vivo relationship (48)." Ref. 48 = Pries, Secomb, Gessner, Sperandio, Gross, Gaehtgens 1994, Circ Res 75:904.
  - "The pressure drop across the entire pathway, DeltaP_tot, is held constant."

### 3.2 Control state (Arciero 2008 Table 2, "Control state values for representative segments")

VERIFIED-FULLTEXT, read from the HTML table. Cells marked (b) are printed in bold = "specified"; "the remaining values are calculated". Empty cells are EMPTY IN THE PAPER.

| Quantity | A | LA | SA | C | SV | LV | V |
|---|---|---|---|---|---|---|---|
| Diameter D, um | (empty) | 65.2 | 14.8 | 6 (b) | 23.5 | 119.1 | (empty) |
| Wall shear stress tau, dyn/cm^2 | 55 (b) | 55 (b) | 55 (b) | 55 (b) | 10 (b) | 10 (b) | 10 (b) |
| Pressure drop DeltaP, mmHg | 10 (b) | 15 (b) | 40 (b) | 15 (b) | 4.60 | 1.49 | 1.00 |
| Segment resistance R, "mmHg cm^-3 s (x10^8)" | 1.88 | 2.81 | 7.50 | 2.81 | 0.86 | 0.28 | 0.19 |
| Number of segments n | (empty) | 1.00 (b) | 143 | 5515 | 143 | 1.00 | (empty) |
| Segment length L, cm | 0.61 | 0.59 | 0.36 | 0.05 | 0.36 | 0.59 | 0.61 |
| Velocity V, cm/s | (empty) | 2.13 | 0.29 | 0.05 | 0.11 | 0.64 | (empty) |
| Transit time T_t, s | (empty) | 0.28 | 1.25 | 1.20 | 3.14 | 0.93 | (empty) |
| Viscosity mu, cP | 2.26 | 2.11 | 3.55 | 9.05 | 2.56 | 2.34 | 2.50 |
| Vascular volume, % of tissue | 0.24 | 0.33 | 1.48 | 1.41 | 3.70 | 1.10 | 0.78 |

Text that defines the control state (Arciero 2008, VERIFIED-FULLTEXT; Carlson 2008 repeats it almost word for word):

> "Here, control values of tau_A = tau_LA = tau_SA = tau_C = 55 dyn/cm^2 and tau_V = tau_LV = tau_SV = 10 dyn/cm^2 are assumed, consistent with experimental data (45). In addition, an input arterial pressure of 100 mmHg is assumed. Pressure drops of 10, 15, 40, and 15 mmHg are chosen in A, LA, SA, and C so that the midpoint control pressures of LA and SA, 82.5 and 55 mmHg, lie in the middle of the ranges of pressures observed in those vessel types (45). It is assumed that the level of activation of LA and SA in the control state is 50%, i.e., A_LA = 0.5 and A_SA = 0.5. Then, from Eq. 10, S_tone = 0 in both segments."
>
> "Control diameters of the large and small arterioles, D_LA = 65.2 um and D_SA = 14.8 um, are obtained by solving Eq. 12 for its steady state. Capillary diameter is set to D_C = 6 um ... D_A and D_V are not specified, and these segments are considered to act as fixed resistances. D_LV is computed from D_LA:"

D_LV = [ (mu_LV tau_LA) / (mu_LA tau_LV) ]^(1/3) * D_LA   (Eq. 13; "and similarly for D_SV")

DeltaP_LV = (mu_LA/mu_LV)^(1/3) * (tau_LV/tau_LA)^(4/3) * DeltaP_LA   (Eq. 14; "and similarly for DeltaP_SV and DeltaP_V")

> "Vessel lengths are deduced from the assumed pressure drops with Poiseuille's law." "Since n_LA = 1, the number of vessels in each compartment is n_i = Q_LA/Q_i."

N = n_c L_c / [ sum over all vessels of pi r_t,i^2 n_i L_i ]   (Eq. 15, capillary density)

> "where r_t,i = r_i + d in arterial vessels and capillaries, and r_t,i = r_i in venous vessels. The value N = 500 capillaries/mm^2 is chosen ... This choice for N corresponds to a tissue region of width d = 18.8 um around each arteriole and capillary."

perfusion = Q_tot / [ sum over all vessels of pi r_t,i^2 n_i L_i ] = Q_c N / L_c   (Eq. 16)

> "and is 70.9 cm^3 O2 . 100 cm^-3 . min^-1. The corresponding oxygen consumption rate, M_0 = 8.28 cm^3 O2 . 100 cm^-3 . min^-1, is estimated by linear interpolation of experimental data (25)."

(The "O2" in the unit of the perfusion value is as printed in both papers; it is a blood perfusion.)

- Inlet pressure: 100 mmHg. VERIFIED-FULLTEXT.
- Outlet (venous) pressure: NOT PRINTED in either 2008 paper. CHECK: 100 - (10 + 15 + 40 + 15 + 4.60 + 1.49 + 1.00) = 12.91 mmHg. Confirmed by later papers of the same group, VERIFIED-FULLTEXT: Roy 2012 "Inlet and outlet pressure values are initially set to 100 and 12.91 Torr"; Fry 2013 "The arterial inflow and venous outflow pressures are set to 100 and 12.91 mmHg"; Arciero and Secomb 2012 (Network II) "Input arterial pressure (P_a) is varied, and downstream pressure is fixed: P_v = 13 mmHg".
- Control flow in cm^3/s: NOT PRINTED. CHECK: Q_LA = Q_tot = tau pi D^3/(32 mu) = 7.09e-5 cm^3/s (from tau = 55, D = 65.2 um, mu = 2.11 cP); this reproduces the printed velocity 2.13 cm/s and the printed perfusion 70.9.

INFERENCE / CHECK, values the paper leaves empty but that follow from the printed numbers (section 8.2):

| Back-calculated | A | V | How |
|---|---|---|---|
| Diameter, um | 100.7 | 183.0 | D = 4 tau L / DeltaP (Poiseuille + shear stress definition) |
| Number of segments | 0.29 | 0.29 | n = Q_tot / (tau pi D^3 / (32 mu)) |

These reproduce the printed vascular volume fractions (0.24 and 0.78-0.79 %) and the printed viscosities (in vivo viscosity law at D = 100.7 and 183.0 um gives 2.27 and 2.50). So the artery and vein ARE fully determined, just not printed.

CHECK on units: the R row is labelled "mmHg cm^-3 s (x10^8)" but the numbers are in dyn s cm^-5 x 10^8 (15 mmHg / 7.09e-5 cm^3/s = 2.1e5 mmHg s/cm^3 = 2.82e8 dyn s/cm^5). Use R_i = DeltaP_i / Q_tot from the DeltaP row instead of the R row.

CHECK on viscosity: all seven printed viscosities equal the Pries 1994 in vivo relative apparent viscosity at discharge hematocrit 0.40 times a plasma viscosity of exactly 1 cP, to 3 digits (formula RECALLED, agreement computed: 2.109, 3.560, 9.052, 2.557, 2.336 for LA, SA, C, SV, LV).

### 3.3 Wall mechanics equations, exactly as printed in Carlson 2008 (equation images read visually; VERIFIED-FULLTEXT)

(1) T_total = T_pass + A * T_act^max

(2) T_pass = C_pass * exp[ C'_pass * (D/D_0 - 1) ]

(3) T_act^max = C_act * exp[ - ( (D/D_0 - C'_act) / C''_act )^2 ]

(4) A_total = 1 / (1 + exp(-S_tone))

(5) S_tone = C_myo * T - C'_tone   (myogenic only; note the MINUS sign before C'_tone)

(6) S_tone = C_myo * T - C_shear * tau_wall + C'_tone   (myogenic and shear; note the PLUS sign before C'_tone)

(7) S_tone = C_myo * T - C_shear * tau_wall - C_meta * S_CR + C''_tone

- Position of the "- 1": INSIDE the parenthesis that C'_pass multiplies, exp[C'_pass (D/D_0 - 1)]. The same form is printed in Roy 2012 Eq. 2, Arciero and Secomb 2012 Eq. 2.2 and Fry 2013 Eq. 2 (all VERIFIED-FULLTEXT). The PMC MathML of Fry 2020 Eq. 10 renders as exp[ C'_pass (D/D_0) - 1 ], with the "- 1" OUTSIDE; given the four other papers and the definition "C_pass is the passive tension at D_0" (Arciero and Secomb 2012), I regard the Fry 2020 rendering as a typesetting error (INFERENCE).
- "where D_0 is the passive vessel diameter at an intraluminal pressure of 100 mmHg." VERIFIED-FULLTEXT.
- Laplace law (Arciero 2008): "Circumferential wall tension (T) is related to pressure and diameter by the law of Laplace, T = PD/2, assuming that vessel wall thickness is much less than vessel diameter." P is the INTRAVASCULAR pressure; there is no external pressure term in the 2008 papers. VERIFIED-FULLTEXT.
- Units (Carlson 2008): "In Eqs. 1-6, the components of tension in the vessel wall are expressed in dynes per centimeters, wall shear stress is expressed in dynes per squared centimeters, and A and S_tone are dimensionless." Table 2 lists D in um, S_CR in uM cm, C_meta in 1/(uM cm).
- Dynamics (Arciero 2008 Eq. 12, two equation images; VERIFIED-FULLTEXT):

  dD/dt = (1/tau_d) * (D_c/T_c) * (T - T_total)

  dA/dt = (1/tau_a) * (A_total - A)

  > "Here, D_c and T_c are the values of diameter and tension in the control state (see below), T_total and A_total are the calculated steady-state values of vessel wall tension and smooth muscle activation for given levels of pressure and oxygen demand, and tau_d and tau_a are time constants governing the rates of passive diameter and VSM activation change, respectively."

  Here T = PD/2 is the Laplace tension from the current pressure and diameter, and T_total is Eq. 1 evaluated at the current D and A.

### 3.4 Wall parameters (Carlson 2008 Table 1, "Parameter values defining arteriolar activation and diameter"; VERIFIED-FULLTEXT)

| Parameter (unit as printed) | Large arteriole | Small arteriole |
|---|---|---|
| C_myo, cm/dyn | 0.0101 | 0.0359 |
| C_shear, cm^2/dyn | 0.0258 | 0.0258 |
| C_meta, "1 uM/cm" (Table 2 of the same paper: 1/(uM cm)) | 30 | 30 |
| C'_tone | -2.22 | -0.53 |
| C''_tone | 10.11 | 10.66 |
| C_pass, dyn/cm | 1,042.99 | 259.90 |
| C'_pass | 8.293 | 11.467 |
| C_act, dyn/cm | 1,596.3 | 274.193 |
| C'_act | 0.6804 | 0.750 |
| C''_act | 0.2905 | 0.384 |
| D_0, um | 156.49 | 38.99 |

The identical table is restated in Arciero and Secomb 2012 (Table 1, "values taken directly from Carlson et al., 2008"), with SI equivalents. VERIFIED-FULLTEXT.

How they were obtained (Carlson 2008, "Evaluation of parameters", VERIFIED-FULLTEXT):

> "Four parameters defining the response of the large arterioles to pressure and wall shear stress (C'_act, C''_act, C_shear, and C'_tone) are determined by minimizing the mean square deviation of predicted vessel diameters from the experimental data in Sun et al. (33) for a single vessel. The data for the four flows observed by Sun et al. (33) are fit simultaneously ... The values of C_myo and C_act are estimated from a linear regression of these parameters with vessel reference diameter (3). Values of C_pass and C'_pass are taken directly from Ref. 3. To estimate the parameter values for small arterioles, data of Davis and Sikes (6) are used. However, these data do not include responses to shear stress. ... the value of C_shear for small arterioles is set equal to the value determined for the large arteriole segment. The value of C''_tone for the LA and SA is determined from the condition that S_tone = 0 in the control state. The estimation of the parameter C_meta is previously discussed by us (1)."

CHECK (section 8.1): C_pass = (100 mmHg) x D_0 / 2 for both segments (1043.0 and 259.9 dyn/cm using 1 mmHg = 1333 dyn/cm^2). So C_pass is not an independent parameter: it is the Laplace tension at 100 mmHg and D = D_0.

CHECK (section 8.1): with the Table 1 parameters, T = PD/2 at the midpoint pressures (82.5 and 55 mmHg) and A = 0.5, the tension balance gives D_LA = 65.23 um and D_SA = 14.80 um. The printed control diameters 65.2 and 14.8 are reproduced. This confirms the equation forms, the units and the use of the MIDPOINT INTRAVASCULAR pressure in T.

WARNING, CHECK (sections 8.3, 8.4): the printed C'_tone values (-2.22, -0.53) are, to rounding, the constants that make S_tone = 0 in the control state of the COMPARTMENT model with myogenic and shear terms only (I get -2.203 and -0.529). They do NOT reproduce the single-vessel fit of Carlson 2008 Fig. 1 (Sun et al. data): with C'_tone = -2.22 in Eq. 6 the no-flow diameter is about 55 um at every pressure from 20 to 120 mmHg, whereas Fig. 1 shows about 120 um at 40 mmHg falling to about 75 um at 100 mmHg. A constant of about -5.26 in Eq. 6 reproduces the Fig. 1 no-flow curve, and also reproduces the single-vessel results of Arciero and Secomb 2012 (section 7). The fitted single-vessel value is therefore apparently not the one printed in Table 1. This matters only for single-vessel tests; the compartment model uses Eq. 7 with C''_tone.

Text oddity (as printed, Carlson 2008): after Eq. 5 the text lists "C_myo, and C''_tone" as estimated in Ref. 3, although Eq. 5 contains C'_tone.

### 3.5 Time constants

- Arciero 2008 Table 1: tau_d = 1 s (ref. 31), tau_a = 60 s (ref. 20). "When arteriolar diameters were measured after step changes in arterial pressure in the range of 7.35-125 mmHg, the time to approach a new equilibrium was typically ~1 min (20). Therefore, tau_a = 60 s is used in this model. The initial passive response to changes in intraluminal pressure occurs within seconds (31), and thus tau_d = 1 s is assumed." VERIFIED-FULLTEXT.
- Carlson 2008, single-vessel calculations (Fig. 1): "the time constants governing the rate of change of the diameter and VSM activation, respectively, were both set to 1 s. Other time constants can yield oscillations in diameter and activation in certain pressure ranges. In such conditions, the average of the oscillation is approximately the same as the results shown here." VERIFIED-FULLTEXT.
- Carlson 2008 does not state which time constants were used for the seven-compartment pressure sweeps; it says only "A dynamic representation of the vessel response to diameter and VSM activation changes is used to approach the steady-state conditions of both the large and small arteriole segments (1)."

### 3.6 Metabolic signal: oxygen, ATP, conducted response (all from Arciero 2008; equation images read visually; VERIFIED-FULLTEXT)

Oxygen (Krogh-type sleeve, A, LA, SA, C exchange oxygen; "Oxygen exchange by venules and veins is neglected"):

- "The width of the tissue region, d, is assumed to be the same for each oxygen-delivering vessel, and so the radius of the tissue cylinder (r_t,j) and the radius of the vessel (r_j) satisfy r_t,j - r_j = d, where j = A, LA, SA, and C. The oxygen demand is assumed to be constant, M_0."
- (2) d/dx [ Q c_0 H_D S(x) ] = -q, "where Q is volume flow rate in an individual vessel, c_0 is the carrying capacity of RBCs at 100% saturation, H_D is the discharge hematocrit, and q = pi M_0 (r_t,j^2 - r_j^2) is oxygen consumption per vessel length."
- (3) S(x) = S(0) - [ q / (Q c_0 H_D) ] x
- "Saturation at the start of the vascular pathway, S(0), is assumed to be 0.97, corresponding to an initial blood PO2 of 100 mmHg. The Hill equation S(P_b) = P_b^n_H/(P_50^n_H + P_b^n_H) ..."

ATP:

- (4) R[S(x)] = R_0 [1 - R_1 S(x)]   (release rate per RBC volume, linear fit to 0.985 nmol s^-1 cm^-3 at S = 0.33 and 0.166 at S = 0.97)
- (5) d/dx [ (1 - H_D) Q C(x) ] = (pi/4) D^2 H_T R[S(x)] - k_d pi D C(x)
- (6) C(x) = alpha + beta x + exp[ gamma (x_0 - x) ] (C_0 - alpha - beta x_0)
- (7) alpha = [ H_T R_0 / (4 k_d) ] * { D_i [1 - R_1 S(x_0)] - (1 - H_D) R_1 q / (pi c_0 H_D k_d) }

  beta = D_i H_T R_0 R_1 q / (4 Q_i c_0 H_D k_d),   gamma = k_d pi D_i / [ (1 - H_D) Q_i ]
- "Equation 5 is solved separately for each compartment to account for different diameters and flows. Therefore, in Eq. 6, x_0 denotes the initial position and C_0 refers to the initial ATP concentration in the compartment being considered. At the start of the vascular pathway (x_0 = 0), C_0 = 0.5 uM."

Conducted response:

- (8) S_CR(x_mp,k) = integral from x_mp,k to x_end of exp[ -(y - x_mp,k)/L_0 ] C(y) dy
- "In Eq. 8, x_mp,k is the midpoint of compartment k, for k = LA or SA, and x_end is the end point of the LV." (The vein is NOT included in the integral.)
- "At each point in the network, a signal is generated at the vessel wall in proportion to the local concentration of ATP in the plasma. This signal is summed from the end of the LV to the midpoints of the LA and SA."
- No saturation function is applied to S_CR; it enters S_tone linearly (Eq. 7 above). Saturation exists only through the sigmoid of A_total.

Parameters (Arciero 2008 Table 1, VERIFIED-FULLTEXT):

| Description | Symbol | Value | Unit |
|---|---|---|---|
| Oxygen demand | M_0 | 1-25 (control 8.28) | cm^3 O2 / 100 cm^3 / min |
| Oxygen capacity of RBCs | c_0 | 0.5 | cm^3 O2/cm^3 |
| Tube hematocrit | H_T | 0.3 | - |
| Discharge hematocrit | H_D | 0.4 | - |
| Maximal rate of ATP release | R_0 | 1.4e-9 | mol s^-1 cm^-3 |
| Effect of S(x) on ATP release | R_1 | 0.891 | - |
| Hill exponent | n_H | 2.7 | - |
| Half-maximal Hb saturation | P_50 | 26 | mmHg |
| Initial saturation | S(0) | 0.97 | - |
| Initial ATP concentration | C(0) | 0.5 | uM |
| Rate of ATP degradation | k_d | 2e-4 | cm/s |
| Time constant for diameter | tau_d | 1 | s |
| Time constant for activation | tau_a | 60 | s |
| Length constant for S_CR | L_0 | 1 | cm |
| Upstream LA position for S_CR | x_mp,LA | 0.90 | cm |
| Upstream SA position for S_CR | x_mp,SA | 1.38 | cm |
| Downstream position for S_CR | x_end | 2.57 | cm |

Carlson 2008 uses M_0 = 8.28: "Oxygen demand is 8.28 cm^3 O2 . 100 cm^-3 . min^-1, which is within the 6.3-8.3 ... range of oxygen consumption rates in rat cortex (28)." VERIFIED-FULLTEXT.

CHECK (section 8.2): the positions follow from the lengths (0.61 + 0.59/2 = 0.905; 0.61 + 0.59 + 0.36/2 = 1.38; sum of A to LV = 2.568). From C''_tone and S_tone = 0, the control values implied are C_meta S_CR = 12.31 (LA) and 11.19 (SA), that is S_CR = 0.410 and 0.373 uM cm. My independent integration of Eqs. 2 to 8 with the table values gives 0.407 and 0.364 uM cm (1 % and 2.5 % low), control venous saturation 0.44, and ATP 0.97 uM at the end of the LV. So the metabolic model is reproducible from the printed information.

### 3.7 Simulation procedure and how mechanisms are switched off (Carlson 2008, VERIFIED-FULLTEXT)

> "mean arterial pressure (MAP) is varied from 20 to 200 mmHg, and the corresponding flow through the large arteriole is computed and expressed relative to its value under control conditions, 70.9 cm^3 O2 . 100 cm^-3 . min^-1 (MAP = 100 mmHg). ... The myogenic response is deactivated by holding tension constant at its control state value. The shear-dependent response is deactivated by holding the shear stress constant at its control state value. The metabolic response is deactivated by setting the S_CR constant at its control state value."

Arciero 2008 adds: "Myogenic and shear stress responses are deactivated by holding values of wall tension and shear stress, respectively, constant at control levels for the purpose of calculating S_tone." (So the mechanical tension balance still uses the true tension; only the argument of the sigmoid is frozen.)

"Control, A = 0.5" in the results means the activation is held at 0.5 while the diameters still follow the wall mechanics ("If the degree of vascular smooth muscle activation is held constant at 0.5"); "Passive" means A = 0.

### 3.8 Reported results that a reimplementation can be tested against

Carlson 2008 Table 3, "Factors by which blood flow increases with pressure changes" (VERIFIED-FULLTEXT):

| Pressure ratio (mmHg : mmHg) | Control, A = 0.5 | Myogenic | Myogenic and shear | Myogenic, shear and metabolic | Metabolic | Metabolic and shear | Metabolic and myogenic |
|---|---|---|---|---|---|---|---|
| 130:80 (1.625) | 5.29 | 1.66 | 2.43 | 1.18 | 1.18 | 1.28 | 1.09 |
| 150:50 (3.00) | 122.99 | 3.55 | 12.24 | 1.44 | 1.43 | 1.66 | 1.23 |

(The abstract says "fivefold" for the A = 0.5 case; the table value is 5.29.)

Other exact numbers (VERIFIED-FULLTEXT):
- Control state: MAP 100 mmHg, D_LA = 65.2 um, D_SA = 14.8 um, A_LA = A_SA = 0.5, S_tone = 0, perfusion 70.9, M_0 = 8.28, midpoint pressures 82.5 and 55 mmHg.
- "Figure 2B indicates how autoregulation is achieved by a strong increase in activation for pressures above 40 mmHg."
- Single vessel: "At pressures above 140 mmHg, the model predicts that the vessel dilates to a diameter close to the passive value (not shown), resulting in a triphasic response (3)."
- Arciero 2008: "In the presence of all three mechanisms, extraction varies from ~25% under resting conditions to 90% under heavy exercise." At fixed control perfusion and M_0 = 20, "complete extraction of oxygen from the capillaries" and "ATP levels approach 2 uM at the venous end". Input pressures 70, 100 and 130 mmHg give "An approximately fourfold range of perfusion ... at each pressure level".

Approximate values that I read off the figures of Carlson 2008 (NOT printed numbers; reading accuracy roughly 3 to 5 %):
- Fig. 3A, LA with all mechanisms: diameter about 125 um near MAP 30 mmHg, about 65 um at 100 mmHg, minimum about 62 um near 140-150 mmHg, about 66 um at 200 mmHg; activation near 0 below about 30 mmHg, close to 1 at 190 mmHg.
- Fig. 3B, SA: diameter about 33-34 um near MAP 30 mmHg, about 15 um at 100 mmHg, minimum about 13.5 um near 170 mmHg.
- Fig. 3C/D: C_meta S_CR about 12 (LA) and about 11 (SA) at MAP 100 mmHg, consistent with the values implied by C''_tone (12.31 and 11.19).
- Fig. 2A, all mechanisms: normalized perfusion about 0.78 at MAP 40, about 0.87 at 60, 1.0 at 100, about 2.0 at 200 mmHg.
- Fig. 1, single vessel (Sun et al.): passive diameter about 157 um at 100 mmHg; no-flow active diameter about 120 um at 40 mmHg (peak about 121 um near 35 mmHg), about 75 um at 100 mmHg, about 71 um at 120 mmHg; at 100 mmHg roughly 81, 86 and 92 um for 20, 40 and 60 ul/min.

### 3.9 Is the model fully specified? What is missing or ambiguous

Specified well enough to rebuild (and my control-state checks close): geometry, control state, wall parameters, wall equations, ODEs, oxygen and ATP model, S_CR, C_meta, L_0, switching-off rules, test table.

Missing or ambiguous:
1. Outlet pressure is not printed (implied 12.91 mmHg), and it is not stated explicitly for the seven-compartment sweeps that the outlet pressure stays fixed while MAP varies (it is stated for the one-segment "Network II" of Arciero and Secomb 2012).
2. Artery and vein diameters and numbers are blank in the table (back-calculated above: 100.7 um and 183.0 um, n = 0.29).
3. Whether the viscosity of LA and SA is recomputed from the in vivo law when their diameters change, or kept at the control value. Not stated.
4. The pressure used in T = PD/2 away from the control state. Only the control "midpoint" pressures are mentioned; the natural reading is inlet pressure of the compartment minus half its pressure drop.
5. What happens when S(x) reaches zero (the Krogh model "lead[s] to the possibility of 100% extraction"; results are plotted against "oxygen consumption rate, which may be lower than demand"). No formula for the truncation, and no statement on ATP release at S = 0 beyond Eq. 4.
6. Whether the tissue sleeve (d = 18.8 um) and hence q change when D changes. As printed, r_t = r + d with fixed d, so q = pi M_0 (2 r d + d^2) grows slightly with r.
7. ODE integrator, step size, initial conditions and stopping criterion: not given. Oscillation handling (time averaging) is mentioned only for the single vessel.
8. Which time constants were used in the compartment sweeps of Carlson 2008 (60 s and 1 s per Arciero 2008, or 1 s and 1 s as in its single-vessel runs).
9. The single-vessel fit: the fitted C'_tone that reproduces Fig. 1 is not the printed -2.22 (see 3.4), and the perfusate viscosity needed to turn the flows of Sun et al. (20, 40, 60 ul/min) into shear stress is not given.
10. Unit labels: R row of Table 2 (see 3.2); C_meta printed as "1 uM/cm" in Table 1 and "1/(uM cm)" in Table 2.
11. Opposite signs of C'_tone in Eq. 5 and Eq. 6.
12. No flow value in absolute units is printed (derivable, 7.09e-5 cm^3/s per large arteriole).

---

## 4. Arciero, Carlson, Secomb 2008: what Carlson 2008 relies on but does not print

Everything in sections 3.1, 3.2, 3.5 and 3.6 comes from Arciero 2008. In list form, the items Carlson 2008 uses without printing them:

1. The whole control state table (Table 2) and the rules that generate it: Eq. 13 (venous diameters), Eq. 14 (venous pressure drops), lengths from Poiseuille's law, n_i = Q_LA/Q_i, n_LA = 1, the symmetry conditions, Eq. 15 (N = 500 /mm^2, d = 18.8 um), Eq. 16 (perfusion).
2. Laplace law T = PD/2 with intravascular pressure.
3. The ODE system (Eq. 12) with D_c, T_c, tau_d = 1 s, tau_a = 60 s, and the statement "Steady-state values of D and A are determined by integrating Eq. 12 until equilibrium is reached. The assumed values of tau_a and tau_d do not affect the eventual steady-state condition."
4. Oxygen model: Eqs. 2 and 3, q = pi M_0 (r_t^2 - r^2), S(0) = 0.97, Hill parameters, c_0, H_D; oxygen exchange only in A, LA, SA, C.
5. ATP model: Eqs. 4 to 7 with R_0, R_1, H_T, k_d, C(0) = 0.5 uM; solved compartment by compartment with continuity of C.
6. S_CR: Eq. 8, L_0 = 1 cm, evaluation points x_mp,LA = 0.90 cm and x_mp,SA = 1.38 cm, upper limit x_end = 2.57 cm (end of LV).
7. C_meta = 30 uM^-1 cm^-1 "in the LA and SA", and its status: "C_meta is unknown, and a range of values is considered."
8. C''_tone = 10.11 (LA), 10.66 (SA) "chosen to satisfy the condition that S_tone = 0 in the control state".
9. The values of C_myo and C_shear are also restated there: "C_myo = 0.0101 cm/dyn (LA), 0.0359 cm/dyn (SA) and C_shear = 0.0258 cm^2/dyn (LA and SA) (8)".

Arciero 2008 does not print the passive and active tension formulas or their parameters (it says only "exponential function of diameter" and "Gaussian function of diameter"); those are in Carlson 2008. The two papers must be read together.

Details in Arciero 2008 worth knowing:
- ATP degradation: "ATP degradation is assumed first order in plasma ATP concentration with rate constant k_d. The surface area of endothelial cells ranges from 400 to 900 um^2 (2), giving a rate constant between 1.63e-4 and 3.68e-4 cm/s. Here, k_d is assumed to be 2e-4 cm/s."
- Sensitivity: with C_meta = 30, L_0 = 0.2 or 0.5 cm lowers the perfusion reached at M_0 = 25; with C_meta = 10 perfusion is lower for any L_0.
- Limitation stated: capillary density fixed at 500 /mm^2, no capillary recruitment, so very high human perfusion values are not reached.

---

## 5. Arciero et al. 2013 (retina)

[doi:10.1167/iovs.12-11543](https://doi.org/10.1167/iovs.12-11543), PMC3747715. Main text VERIFIED-FULLTEXT (equations are images, read visually). The Supplementary Material was NOT obtained, and the main text sends the reader there for: the forms of T_passive and T_active^max, the computation of S_CR, the CO2 signal S_CO2, the control state calculations, and the effect of IOP on the calculations.

### 5.1 Geometry and control state

- FIVE compartments, not seven: "large arterioles (LA; the four vessels that branch from the CRA), small arterioles (SA), capillaries (C), small venules (SV), and large venules (LV; the four vessels that drain into the central retinal vein)". LA and SA vasoactive.
- Inlet pressure: "Under normal conditions, P_a = 40 mm Hg, which is the approximate pressure of blood exiting the CRA".
- Outlet pressure: "the venous pressure at the downstream end of the vascular network is assumed to be equal to IOP."
- IOP: "P_a will be increased from 16 to 64 mm Hg while IOP is held constant at a control (15 mm Hg) or elevated (25 mm Hg) level."
- Oxygen consumption: "Oxygen consumption is assumed constant at 1 cm^3 O2/100 cm^3/min."

Table 2, "Control State Values for Representative Segments" (VERIFIED-FULLTEXT):

| Quantity | LA | SA | C | SV | LV |
|---|---|---|---|---|---|
| Diameter D, um | 105.0 | 47.2 | 6.0 | 68.5 | 154.9 |
| Wall shear stress tau, dyn/cm^2 | 30 | 30 | 15 | 10 | 10 |
| Pressure drop DeltaP, mm Hg | 6.25 | 10 | 5.04 | 2.30 | 1.41 |
| No. of segments n | 4 | 40 | 187,890 | 40 | 4 |
| Segment length L, cm | 0.73 | 0.52 | 0.067 | 0.52 | 0.73 |
| Velocity v, cm/s | 1.72 | 0.86 | 0.011 | 0.41 | 0.79 |
| Viscosity mu, cP | 2.28 | 2.06 | 10.01 | 2.09 | 2.44 |

CHECK (section 8.5): the pressure drops sum to 25.0 mmHg = 40 - 15. Lengths obey L = DeltaP D/(4 tau); numbers of segments obey n = Q_tot/Q_i; total flow = 4 x 1.495e-4 cm^3/s = 5.98e-4 cm^3/s = 35.9 ul/min (not printed in the text I read). Viscosities match the in vivo law at H_D = 0.40, except the capillary (10.01 cP corresponds to H_D = 0.45) and a small deviation for SV.

### 5.2 Equations printed in the main text (images, read visually)

(1) R = 128 L mu / (pi n D^4)
(2) Q = DeltaP / R
(3) OPP = (2/3) MAP - IOP
(4) OPP_ret = P_a - IOP
(5) T_total = T_passive + A T_active^max
(6) A = 1 / (1 + exp(-S_tone))
(7) S_tone = C_myo T - C_shear tau - C_meta S_CR - C_CO2 S_CO2 + C''_tone
(8) T = (DeltaP) D / 2 = (P - IOP) D / 2
(9) tau = 32 mu Q / (pi D^3)
(10) dD_i/dt = (1/tau_d) (D_c/T_c) (T_i - T_total);  dA_i/dt = (1/tau_a) (A_total - A_i)
(11) AR_f = Q_40 / Q_28

- Eq. 8 is the first appearance of the transmural pressure (P - IOP) in the wall tension: "where DeltaP is the transmural pressure across the vessel wall".
- "tau_d = 1 second and tau_a = 1 minute ... and D_C and T_C are control state values (see Supplementary Material) of diameter and tension, the values of which do not affect the steady state solutions of the system. Steady-state values of D and A in LA and SA are determined by integrating Equation 10 until equilibrium is reached."

### 5.3 Wall parameters, Table 1 "Parameter Values Defining Arteriolar Activation and Diameter" (VERIFIED-FULLTEXT)

| Parameter (unit as printed) | Large arteriole | Small arteriole |
|---|---|---|
| C_myo, cm/dyn | 0.0092 | 0.025 |
| C_shear, cm^2/dyn | 0.0258 | 0.0258 |
| C_meta, "uM/cm" | 200 | 200 |
| C_CO2, 1/mm Hg | 8e-4 | 1.31e-4 |
| C''_tone | 3.28 | 4.62 |
| C_pass, dyn/cm | 361.48 | 197.01 |
| C'_pass | 53.69 | 17.60 |
| C_act, dyn/cm | 2114.2 | 3089.6 |
| C'_act | 0.93 | 1.02 |
| C''_act | 0.11 | 0.20 |
| D_0, um | 135.59 | 73.9 |

These are PER-COMPARTMENT constants. The 2013 main text contains NO diameter-dependent fit functions.

How they were obtained (VERIFIED-FULLTEXT):

> "Parameters for the passive and maximally active tension functions are fit in a least squares sense to data from autoregulation studies in retina(30) and brain(39) and are listed in Table 1."
>
> "C_myo is fit to data from Jeppesen et al.,(30) C_shear is taken directly from an autoregulation model for skeletal muscle,(38) C_CO2 is fit to data from Wei et al.,(39) and a range of values for C_meta was considered since there is currently not enough experimental data to quantify this parameter. For the simulations presented in this study, a single value of C_meta was chosen from the range of values".
>
> "Figures 2A, 2B show the fit of the model to passive diameter data for small and large arterioles, respectively, in porcine retinal tissue.(30) The fit is obtained in a least squares sense assuming activation is zero (i.e., only passive dilation is permitted) and is used to estimate the parameters in Equation 7. Arteriolar diameter data for varied pressure values in cat brain is given at normal and elevated levels of CO2.(39) These data are used to obtain parameters for the maximally active tension function (in Equation 13 of the Supplementary Material) as well as C_myo and C_CO2 in the T passive function (see Supplementary Material). In a study by Wei et al.,(39) the diameter data is provided only as a percent change in diameter, and thus these percentages are applied to both small and large arterioles in the present model."

- Ref. 30 = Jeppesen, Aalkjaer, Bek 2003, "Myogenic response in isolated porcine retinal arterioles", Curr Eye Res 27:217. Ref. 39 = Wei, Kontos, Patterson 1980, "Dependence of pial arteriolar response to hypercapnia on vessel size", Am J Physiol 238 (cat pial arterioles). Ref. 38 = Carlson 2008.
- So only the PASSIVE parameters (C_pass, C'_pass, D_0) come from porcine retinal arterioles. The ACTIVE parameters (C_act, C'_act, C''_act) and C_CO2 come from CAT PIAL arterioles, with the same percent diameter changes applied to both compartments. The two quotes disagree on the source of C_myo (ref. 30 in one sentence, ref. 39 in the other), and the phrases "the parameters in Equation 7" and "C_myo and C_CO2 in the T passive function" are as printed and look like slips. The abstract's "Model parameters governing wall tension are fit to pressure and diameter data from porcine retinal arterioles" is true only for the passive part.
- CHECK (section 8.1): C_pass = (40 mmHg) x D_0/2 for both compartments (39.99 mmHg implied). INFERENCE: in the 2013 retina model D_0 is the passive diameter at 40 mmHg, not at 100 mmHg. The supplement would confirm.
- CHECK (section 8.5): using the transmural pressure (midpoint pressure minus IOP = 21.9 and 13.75 mmHg) the control tension balance implies A = 0.54 (LA) and 0.53 (SA); using the intravascular pressure it implies 0.90 and 1.10 (impossible). So the transmural pressure is what balances the wall, and the control activation is consistent with 0.5 within the two-digit rounding of C'_act and C''_act (the Gaussian is narrow, so rounding moves the result by about 10 %). INFERENCE: these rounded table values are not accurate enough to reproduce the control diameters exactly.

### 5.4 CO2 response term

Printed in the main text (VERIFIED-FULLTEXT): the term "- C_CO2 S_CO2" in Eq. 7; C_CO2 = 8e-4 (LA) and 1.31e-4 (SA) per mm Hg; and

> "The inclusion of a carbon dioxide response mechanism is a new feature of the model. The precise mechanism by which arterioles dilate in response to lowered tissue PCO2 is unknown, but empirical studies have shown that carbon dioxide concentrations directly alter the local tissue pH, which in turn affects the vasoconstriction of blood vessels. In this study, the carbon dioxide signal, S_CO2, is calculated based on the PCO2 in the tissue (details are provided in the Supplementary Material)."
>
> "carbon dioxide is predicted to increase with distance along the vascular network since the metabolic rate of CO2 is proportional to that of oxygen by a negative factor.(56)" (ref. 56 = Ye, Moore, Buerk, Jaron 1994, Ann Biomed Eng 22:464)

("dilate in response to lowered tissue PCO2" is as printed.) The functional form of S_CO2, how tissue PCO2 is computed, and its control value are NOT FOUND in the main text; they are in the supplement, which I could not retrieve. S_CR is described only in words: "S_CR is a red blood cell-derived conducted response signal that is initiated by the release of ATP at the downstream end of the small venule according to the saturation of the red blood cell; the signal is transmitted upstream" (details in the supplement).

### 5.4a The supplement, read 2026-12-13 by the lead (PDF supplied by the owner: `D:\LivingEye\papers\iovs-12-11543-s01-supplement.pdf`, 7 pages, Eqs. 12 to 29)

- Eq. 12, 13: T_passive = C_pass exp(C'_pass (D/D_0 - 1)) and T_active^max = C_act exp[-((D/D_0 - C'_act)/C''_act)^2].
  This confirms that the "- 1" sits inside the parenthesis.
- Oxygen (Eq. 14): d/dx (Q c_0 H_D S(x)) = -q, with oxygen "delivered to the surrounding tissue by the LA, SA, and C
  compartments according to a Krogh-type cylinder model assuming constant oxygen demand"; parameters "given in a study
  by Arciero et al." (the 2008 paper). ATP as in 2008.
- Conducted response (Eq. 15): S_CR(x_mp,k) = integral from x_mp,k to x_end of exp(-(y - x_mp,k)/L_0) C(y) dy, with
  "x_end is the endpoint of the small venule, and L_0 = 1 cm". Note the end point: the SMALL venule here, the large
  venule in the 2008 model.
- CO2 (Eqs. 16, 17): p = -0.115 Q + 0.23, "where Q is the total blood flow in each compartment and p is the ratio of
  PCO2 in the largest venous compartment to the PCO2 in the tissue compartment" (from Ye et al.); the metabolic rate
  of CO2 is "proportional to that of oxygen by a factor of -0.81"; content is converted to PCO2 with dissociation
  curves from two cited works; then "S_CO2 = f(PCO2, Q)", "a nonlinear function". The function f is NOT printed, nor
  are the units of Q in Eq. 16 or the dissociation curves. The CO2 response can therefore not be rebuilt from the
  paper and its supplement.
- Control state: shear stress "30 dyn/cm2 in the large and small arterioles, 15 dyn/cm2 in the capillaries, and 10
  dyn/cm2 in the small and large venules"; constant viscosity per compartment; "An incoming pressure of 40 mmHg and
  outgoing pressure of 15 mmHg"; "25% and 40% of the total pressure drop is assumed to occur in the LA and SA"; the
  remaining drops from equal lengths L_LA = L_LV, L_SA = L_SV (Eqs. 18 to 21: DeltaP_SV = (tau_SV/tau_SA)^(4/3)
  (mu_SA/mu_SV)^(1/3) DeltaP_SA, D_SV = D_SA (tau_SA mu_SV / (tau_SV mu_SA))^(1/3), same for LV); A = 0.5 and
  S_tone = 0 in LA and SA; capillaries 6 um; Q = pi tau D^3 / (32 mu); n_LA = 4 "Since there are 4 large arteries that
  branch from the CRA"; lengths from Poiseuille's law.
- Raised IOP (Eqs. 23 to 29): numbers and lengths of segments stay; passive vessels deform by D = 2(r + eta), eta =
  (1 - nu^2) r^2 DeltaP / (E h), with E_vein = 6e6 Pa, E_artery = 3e6 Pa, h_LA = 23.9, h_SA = 5.7, h_SV = 3.4,
  h_LV = 7.8 um, nu = 0.5; "the downstream network pressure is set to the same (elevated) value of 25 mmHg".

What this means for a second reference case: the five entries of Table 3 without CO2 (myogenic 2.06, shear 2.29,
metabolic 1.14, myogenic and shear 2.15, myogenic and metabolic 1.13) can be attempted, because a frozen CO2 term
drops out once the constant is set by S_tone = 0. The four entries with CO2 and the raised-IOP result (4.65) cannot.
Still unsaid: the tissue width and oxygen demand of the retina case, and the two-digit rounding of C'_act and C''_act
noted in 5.3.

### 5.5 Reported autoregulation results

"the factor by which flow changes as P_a is varied between 28 and 40 mm Hg ... is denoted AR_f"; AR_f = Q_40/Q_28; IOP = 15 mmHg. Table 3 (VERIFIED-FULLTEXT):

| Active mechanisms | AR_f |
|---|---|
| Myogenic | 2.06 |
| Shear | 2.29 |
| CO2 | 1.23 |
| Metabolic | 1.14 |
| Myogenic and shear | 2.15 |
| Myogenic and CO2 | 1.22 |
| Myogenic and metabolic | 1.13 |
| Myogenic, shear, and CO2 | 1.24 |
| Myogenic, shear, CO2, and metabolic | 1.10 |

- Elevated IOP: "the autoregulation factor of AR_f = 1.10 for normal IOP increases to AR_f = 4.65 for elevated IOP as P_a increases from 28 to 40 mm Hg." (IOP 25 mmHg, all four mechanisms.)
- "the lower limit of the pressure range of autoregulation is increased by approximately 42% when IOP is increased from 15 to 25 mm Hg".
- Model AVR: "The model predicted average value of AVR = 0.72 +/- 0.05".
- The passive (no mechanism) factor is not printed as a number (dashed curve in Fig. 5A only).

---

## 6. Origin and validity range of the diameter-dependent parameter fits

Short answer: they do NOT originate in Arciero 2013, and the two examples in the question have different origins. The formulas first appear as a set in Fry, Roy, Secomb 2013 (skeletal muscle network); Fry 2020 cites that paper (its ref. [14]) for all of them but prints different coefficients for three of them.

### 6.1 What each paper prints (VERIFIED-FULLTEXT)

| Parameter | Fry, Roy, Secomb 2013, Table 1 (source it cites) | Fry 2020, Table 3 (cites [14] = Fry 2013 for all) |
|---|---|---|
| C_myo, cm/dyn | 1.369/D_0 (Carlson and Secomb 2005) | 1.37/D_0 |
| C_shear, cm^2/dyn | 0.0258 (Carlson et al. 2008) | 0.0258 (cites [5] = Arciero 2013) |
| C_meta | 5000 (Roy et al. 2012) | 1000 |
| C_pass, dyn/cm | 6.666 D_0 (Carlson and Secomb 2005) | 5.67 D_0 |
| C'_pass | -0.027 D_0 + 12.52 (Carlson et al. 2008) | -0.0270 D_0 + 12.5 |
| C_act, dyn/cm | 1.30 D_0^1.48 (Carlson and Secomb 2005) | 1.30 D_0^1.48 |
| C'_act | -0.00059 D_0 + 0.773 (Carlson et al. 2008) | -0.00146 D_0 + 1.13 |
| C''_act | -0.00080 D_0 + 0.415 (Carlson et al. 2008) | -0.00146 D_0 + 0.308 |
| D_0 range used | 8 to 20 um | 13.2 to 41.4 um |
| tau_a | 20 s | 60 s |

Units: D_0 enters in MICROMETRES in all formulas (both tables list D_0 in um; outputs in dyn/cm, cm/dyn, or dimensionless). CHECK: 6.666 dyn/cm per um is exactly 100 mmHg x 1e-4 cm / 2.

### 6.2 C_act = 1.30 D_0^1.48

Derived in Fry, Roy, Secomb 2013 itself. VERIFIED-FULLTEXT:

> "For the parameter C_act, the maximally active VSM peak tension, values were needed for smaller diameter vessels (<30 um in the maximally dilated state) than those considered in the previous models. Therefore, C_act was estimated by fitting a power law relationship to six data sets (Carlson and Secomb 2005) with the smallest average value of D_0, including four data sets for hamster microvessels (Fig. 3)."
>
> Fig. 3 caption: "Power law fit of C_act versus D_0 for six experimental data sets (Carlson and Secomb 2005). Solid circles: experimental data. Curve: power law fit: C_act = 1.30 D_0^1.48. In the fitting procedure, the data points were weighted by the number of vessels in each data set."

- Data: six of the 18 data sets analysed by Carlson and Secomb 2005 (the six with the smallest mean D_0), four of them hamster microvessels; species and vessel types of the other two are not stated in the text. The D_0 range of the six sets is shown only in the figure (not read).
- Applied to hamster cremaster arterioles with D_0 = 8 to 20 um in Fry 2013 and to mouse retinal arterioles with D_0 = 13.2 to 41.4 um in Fry 2020.
- CHECK: the formula gives 294 dyn/cm at D_0 = 38.99 um (Carlson 2008 SA value: 274.2) and 2300 at 156.49 um (Carlson 2008 LA value: 1596.3), so it is close to the 2008 small-arteriole value and not meant for large arterioles.

### 6.3 C''_act = -0.00146 D_0 + 0.308 (and C'_act = -0.00146 D_0 + 1.13)

Printed only in Fry 2020. INFERENCE from arithmetic (section 8.6): both are the straight lines through the two compartment values of Arciero 2013 Table 1, (D_0 = 135.59 um: C'_act = 0.93, C''_act = 0.11) and (D_0 = 73.9 um: C'_act = 1.02, C''_act = 0.20). Slopes (0.93 - 1.02)/(135.59 - 73.9) = -0.00146 and (0.11 - 0.20)/(135.59 - 73.9) = -0.00146; intercepts 1.128 and 0.308. So:
- Data behind them: the active response of CAT PIAL arterioles (Wei et al. 1980, percent diameter changes), as fitted in Arciero 2013 on top of porcine retinal passive curves. Two points only.
- "Fitted" range: D_0 = 73.9 to 135.59 um. Fry 2020 uses them at D_0 = 13.2 to 41.4 um, which is an extrapolation below both points. At D_0 = 13.2 to 41.4 um they give C'_act = 1.11 to 1.07 and C''_act = 0.29 to 0.25.
- The identical slope in both lines is a coincidence of the two-digit table values, not a misprint.

### 6.4 The other lines

INFERENCE from arithmetic (section 8.6):
- C'_pass = -0.027 D_0 + 12.52, C'_act = -0.00059 D_0 + 0.773 and C''_act = -0.00080 D_0 + 0.415 (Fry 2013) are the straight lines through the two compartment values of Carlson 2008 Table 1 (D_0 = 156.49 um and 38.99 um): slopes -0.02701, -0.000592, -0.000796; intercepts 12.52, 0.773, 0.415. This agrees with Fry 2013 citing "Carlson et al. (2008)" for exactly these three. Their span is D_0 = 39 to 156 um (rat skeletal muscle arterioles: Sun et al. 1995 for the large one, Davis and Sikes 1990 for the small one); Fry 2013 uses them at 8 to 20 um.
- C_pass = 6.666 D_0 is the Laplace tension at 100 mmHg (definition of D_0), not a regression.
- C_pass = 5.67 D_0 in Fry 2020 is the Laplace tension at a TRANSMURAL pressure of 85 mmHg = 100 mmHg - IOP of 15 mmHg (85 x 1333.2 x 1e-4 / 2 = 5.666). So in Fry 2020, D_0 is the passive diameter at an intraluminal pressure of 100 mmHg with IOP = 15 mmHg. Its text says "D_0 = 2 C_pass / P" with "P = 100 mmHg", which holds only if P is read as P - IOP.
- C_myo = 1.369/D_0: cited to Carlson and Secomb 2005. Carlson 2008 says "The values of C_myo and C_act are estimated from a linear regression of these parameters with vessel reference diameter (3)". CHECK: 1.369/D_0 gives 0.00875 and 0.0351 cm/dyn at the two 2008 diameters, against the printed 0.0101 and 0.0359, so the 2008 values came from a different regression form. I could not open Carlson and Secomb 2005 to see its regressions.
- Fry 2020 therefore mixes three origins in one table: skeletal muscle (C_myo, C'_pass, C_act, C_shear), cat pial arterioles via the 2013 retina fit (C'_act, C''_act), and a redefinition for IOP (C_pass). Note that it keeps the skeletal C'_pass line (values near 12) although the 2013 retina fit to porcine retinal arterioles gave C'_pass = 53.69 and 17.60.

### 6.5 Carlson and Secomb 2005 itself

[doi:10.1080/10739680590934745](https://doi.org/10.1080/10739680590934745), PMID 16020079. Not in PMC; full text not obtained.
- VERIFIED-ABSTRACT: "Model parameters are optimized for each of 18 independent experimental data sets previously obtained using pressure or wire myograph systems." "Significant trends in model parameters as a function of diameter are found."
- VERIFIED-FULLTEXT (statement in Carlson 2008 about it): the parameters "were estimated as functions of vessel diameter in Ref. 3 based on data from several experimental studies giving pressure-diameter curves for vessels with diameters ranging from 40 to 300 um."
- The regression formulas of the 2005 paper, the species and vessel list, and the unit of D_0 in them: NOT FOUND (paper not accessible).

---

## 7. Existence, uniqueness, stability, oscillations, integration to steady state

No paper gives an existence or uniqueness proof for the steady state of the compartment or network model. What is stated:

**Carlson 2008** (VERIFIED-FULLTEXT)
- "A dynamic representation of the vessel response to diameter and VSM activation changes is used to approach the steady-state conditions of both the large and small arteriole segments (1)."
- Single vessel: "the time constants ... were both set to 1 s. Other time constants can yield oscillations in diameter and activation in certain pressure ranges. In such conditions, the average of the oscillation is approximately the same as the results shown here."
- Single vessel: "At pressures above 140 mmHg, the model predicts that the vessel dilates to a diameter close to the passive value (not shown), resulting in a triphasic response (3)."

**Arciero 2008** (VERIFIED-FULLTEXT)
- "Steady-state values of D and A are determined by integrating Eq. 12 until equilibrium is reached. The assumed values of tau_a and tau_d do not affect the eventual steady-state condition."
- No integrator, step or tolerance is given.

**Arciero 2013** (VERIFIED-FULLTEXT): "Steady-state values of D and A in LA and SA are determined by integrating Equation 10 until equilibrium is reached"; D_C and T_C "do not affect the steady state solutions of the system".

**Arciero and Secomb 2012**, "Spontaneous oscillations in a model for active control of microvessel diameters" ([doi:10.1093/imammb/dqr005](https://doi.org/10.1093/imammb/dqr005), PMC4104670), the dedicated stability paper. VERIFIED-FULLTEXT:
- Same equations and the same Table 1 parameters as Carlson 2008. "For certain ranges of parameters, the model equations do not have stable steady-state solutions but instead give rise to oscillations in vessel tone and diameter."
- System: dD/dt = (1/tau_d)(D_c/T_c)(F_1(D) - A F_2(D)), dA/dt = (1/tau_a)(G(D) - A), with F_1 = PD/2 - C_pass exp[C'_pass(D/D_0 - 1)], F_2 = T_act^max, G = 1/(1 + exp(-C_myo PD/2 + C_shear tau - C'_tone)). (Eq. 2.10 is printed with 1/tau_d; from Eq. 2.7 it must be 1/tau_a.)
- Linear stability (Eq. 3.1 to 3.3): "For typical parameter values, the determinant of the Jacobian matrix in (3.1) is positive. The system is stable when the trace is negative", that is when F_1' - A* F_2' < tau_d T_c / (tau_a D_c) (primes = d/dD at the equilibrium; Eq. 3.2 as printed contains an "=" and "tau_s" that are evident misprints; Eq. 3.3 gives the same condition unambiguously). "If tau_d/tau_a << 1, as is typically the case, then the region of instability coincides approximately with the region where the D-nullcline has positive slope at the equilibrium point." "As the ratio tau_d/tau_a is increased, the range of shear stresses leading to instability increases."
- Single vessel with fixed pressure and shear ("Network I"), P = 90 mmHg: tau = 30 dyn/cm^2 gives a stable equilibrium "D* = 90.2 um and A* = 0.36"; tau = 60 dyn/cm^2 gives a limit cycle around "D* = 102.1 um and A* = 0.35" "with large amplitude oscillations and a period of about 60 s". Hopf bifurcations at "tau_1 = 57.13 dyn/cm^2" and "tau_2 = 126.3 dyn/cm^2"; "Stability is re-established for larger shear stress values (e.g. tau = 150 dyn/cm^2 ...)".
- "Under the assumed conditions, no oscillations are predicted to occur if P < 55 mmHg".
- Non-uniqueness of the attractor: the bifurcation becomes subcritical "at P = 96 mmHg"; at P = 100 mmHg, "In a very narrow range of shear stresses between 74.57 and 74.63 dyn/cm^2 ..., a stable equilibrium coexists with a large amplitude limit cycle."
- One segment with fixed up- and downstream resistances ("Network II"): reference segment 100 um, 100 dyn/cm^2, midpoint pressure 100 mmHg, length 0.6 cm, R_u = R_d = 2.4e8 "mmHg s/cm^3", P_a = 187 mmHg, P_v = 13 mmHg: oscillation with "period 51.7 s and amplitude 80.1 um".
- Seven-compartment model ("Network III"): "vasomotion is not predicted under most of the conditions examined, although it is found to occur for high levels of pressure or oxygen demand (Fig. 10)"; example "M_0 = 50 cm^3 O2/100 cm^3/min at P = 80 mmHg ... in the large arteriole". "Under reference conditions, the pressure in the large arteriole is 82.5 mmHg ... and the shear stress is 55 dyn/cm^2 ..., and no vasomotion is predicted. If these values are imposed at fixed levels in an isolated vessel, oscillations are predicted (see Fig. 7A). These results suggest that network effects may stabilize the system and inhibit vasomotion under some conditions."
- Time scaling: "reductions of the assumed values of tau_a and tau_d by a given factor would lead to oscillations having frequencies increased by the same factor but being otherwise identical."
- Metabolic dynamics: "the dynamics of the metabolic response are neglected ... the metabolic signal is assumed to vary instantaneously in response to changes in blood flow and oxygen delivery."
- Integration: "For a given input arterial pressure and arbitrary initial conditions for diameter and activation, the system in (2.7) and (2.8) is integrated with respect to time until the diameter of the vasoactive segment approaches either equilibrium or periodic oscillations." Integrator not named.
- CHECK (section 8.4): the two quoted equilibria and both Hopf thresholds are reproduced with the Table 1 large-arteriole wall parameters if the constant in G is about -5.26, not the printed C'_tone = -2.22. With -2.22 I get D* = 59.2 um, A* = 0.65 at tau = 30.

**Roy 2012** (VERIFIED-FULLTEXT): "In some cases, these solutions approach steady-state behavior, but oscillatory behavior is also possible (2)." "The time-dependent variations in the vascular tone and diameter of the arterioles are predicted by integrating Eqs. 6 and 7 with respect to time using a predictor-corrector method. This system can result in diameter oscillations consistent with vasomotion (2). A period of 200 s is simulated for each case. After 100 s, the system variables typically approach either a steady-state or oscillatory behavior around a stable baseline. Time averages over the period from t = 100 s to t = 200 s are used to represent the eventual state of the system." Flows and hematocrits are recomputed iteratively at each time step.

**Fry, Roy, Secomb 2013** (VERIFIED-FULLTEXT): "Equations (9) and (10) are integrated from t = 0 to 200 sec using an explicit Euler method. After 200 sec, the system is found either to reach a steady state or to show stable oscillations, consistent with occurrence of vasomotion (Arciero and Secomb 2012). For purposes of analysis, the final values of system variables are defined by averaging over the interval from 100 to 200 sec." "Simulation of 200 sec of real time requires 800 computational time steps" (so the step is 0.25 s, with tau_d = 1 s and tau_a = 20 s). The reference state is constructed as an equilibrium: S_tone = ln[ (P D_c - 2 T_pass) / (2 (T_pass + T_act^max) - P D_c) ] (Eq. 11), and S_tone = -1000 is assigned where the control diameter is at or above the dilated one.

**Fry 2020** (VERIFIED-FULLTEXT): "At each time step, as the diameters change, flows, pressures, and oxygen levels are recalculated".

**Multiple steady states of the single vessel.** Not discussed in the journal papers beyond the triphasic response. The JSim "Regulatory_Vessel" model page of the Physiome project (model 0186, an implementation of the Carlson and Secomb 2005 model; web page read this session, not a journal article) states: "there are multiple diameters that are possible for a given pressure in the high pressure range. The physiological response will not follow the curve shown but will jump from the low diameter to the highest diameter with the intermediate possible diameter representing an unstable vessel diameter."

INFERENCE for the implementation: a steady solve (root finding) of the network equations can land on an unstable equilibrium or on one of several equilibria; the authors always time-integrate the (D, A) ODEs from a known state, accept limit cycles and time-average them. The equilibrium itself does not depend on tau_d, tau_a, D_c, T_c, but its stability does (through tau_d T_c/(tau_a D_c)).

---

## 8. My own check calculations (INFERENCE; not from the papers)

Plain arithmetic on the published numbers, done to test whether the printed specification closes. 1 mmHg = 1333.22 dyn/cm^2.

### 8.1 C_pass and the reference pressure of D_0
- Carlson 2008: 100 mmHg x D_0/2 = 1043.2 (LA) and 259.9 (SA) dyn/cm; printed 1042.99 and 259.90 (the LA value matches exactly with 1 mmHg = 1333 dyn/cm^2).
- Arciero 2013: 2 C_pass/D_0 = 39.99 mmHg for both compartments.
- Fry 2020: 5.67 dyn/cm per um corresponds to 85.1 mmHg; Fry 2013: 6.666 corresponds to 100.0 mmHg.

### 8.2 Control state of the skeletal muscle model (Arciero 2008 Table 2 + Carlson 2008 Table 1)
- Tension balance at A = 0.5: LA (P = 82.5 mmHg) root D = 65.23 um, with T = 358.6, T_pass = 8.27, T_act^max = 700.0 dyn/cm. SA (P = 55 mmHg) root D = 14.80 um, with T = 54.26, T_pass = 0.21, T_act^max = 108.1 dyn/cm.
- Stimulus terms at control: LA C_myo T = 3.622, C_shear tau = 1.419, hence C_meta S_CR = 10.11 + 3.622 - 1.419 = 12.31 (S_CR = 0.410 uM cm). SA C_myo T = 1.948, hence C_meta S_CR = 11.19 (S_CR = 0.373 uM cm).
- Constant that would give S_tone = 0 with myogenic and shear terms only: -2.203 (LA), -0.529 (SA). Printed C'_tone: -2.22, -0.53.
- Geometry: L = DeltaP D/(4 tau) gives 0.593, 0.359, 0.0545, 0.360, 0.592 cm for LA, SA, C, SV, LV (printed 0.59, 0.36, 0.05, 0.36, 0.59). Q_LA = 7.093e-5 cm^3/s; n = 143.9 (SA), 5504 (C), 142.5 (SV), 1.00 (LV) (printed 143, 5515, 143, 1.00). Velocities 2.12, 0.287, 0.046, 0.115, 0.636 cm/s (printed 2.13, 0.29, 0.05, 0.11, 0.64). Eq. 13 gives D_LV = 119.13, D_SV = 23.43 um; Eq. 14 gives DeltaP_LV = 1.493, DeltaP_SV = 4.595, DeltaP_V = 0.996 mmHg.
- Back-calculated artery and vein: D_A = 100.7 um, D_V = 183.0 um, n_A = n_V = 0.29. With these, the capillary density from Eq. 15 with d = 18.8 um is 499.8 /mm^2, the vascular volume fractions are 0.24, 0.33, 1.48, 1.41, 3.71, 1.10, 0.79 % (printed 0.24, 0.33, 1.48, 1.41, 3.70, 1.10, 0.78), and the perfusion from Eq. 16 is 70.9 ml/100 ml/min (use the unrounded capillary length 0.0545 cm, not the printed 0.05).
- Oxygen, ATP, S_CR at control by direct integration of Eqs. 2, 5, 8: saturation 0.969 (end of A), 0.966 (LA), 0.866 (SA), 0.439 (C and all venous); ATP 0.506, 0.504, 0.264, 0.163, 0.653, 0.965 uM at the ends of A, LA, SA, C, SV, LV; S_CR(LA) = 0.407, S_CR(SA) = 0.364 uM cm, against 0.410 and 0.373 implied by C''_tone.
- Viscosities: in vivo law (RECALLED formula of Pries et al. 1994, H_D = 0.40, plasma 1 cP) gives 2.109, 3.560, 9.052, 2.557, 2.336 for the five printed diameters and 2.267, 2.502 for the back-calculated artery and vein (printed 2.26, 2.50).

### 8.3 Single vessel, Carlson 2008 Fig. 1 (LA parameters, Eq. 6, no flow)
- Constant -2.22: D = 51, 55, 54, 54, 55, 57 um at 20, 40, 60, 80, 100, 120 mmHg. Does not resemble Fig. 1.
- Constant -5.26: D = 115, 120, 99, 85, 77, 72 um at the same pressures. Matches the no-flow curve of Fig. 1 (about 120 um at 40 mmHg, about 75 um at 100 mmHg, about 71 um at 120 mmHg).
- Passive curve (A = 0): 121, 137, 146, 152, 156.5, 160 um; matches Fig. 1.

### 8.4 Single vessel, Arciero and Secomb 2012 Network I (P = 90 mmHg)
- The quoted equilibria satisfy the tension balance with the LA wall parameters (residual below 1 % of T). The activation values imply a constant of -5.267 (tau = 30) and -5.258 (tau = 60) in S_tone = C_myo T - C_shear tau + const.
- With the constant -5.26: D* = 90.3 um, A* = 0.363 at tau = 30; D* = 102.2 um, A* = 0.350 at tau = 60; the stability condition of Eq. 3.3 (with tau_d/tau_a = 1/60 and D_c, T_c of the LA control state) changes sign at tau = 56.9 and 125.7 dyn/cm^2 (published 57.13 and 126.3).
- With the printed -2.22: D* = 59.2 um, A* = 0.645 at tau = 30.
- These four numbers (two equilibria, two Hopf points) are a sharp test of a wall-mechanics implementation, provided the constant -5.26 is used.

### 8.5 Retina control state (Arciero 2013 Table 2 + Table 1)
- Sum of pressure drops 25.0 mmHg. L = DeltaP D/(4 tau): 0.729, 0.524, 0.067, 0.525, 0.728 cm. Q per LA 1.495e-4 cm^3/s, total 5.98e-4 cm^3/s = 35.9 ul/min. n = 39.8 (SA), 188,236 (C), 39.6 (SV).
- Tension balance: LA midpoint pressure 36.875 mmHg, transmural 21.875 mmHg, T = 153.1, T_pass = 0.002, T_act^max = 285.8 dyn/cm, implied A = 0.536. SA midpoint 28.75 mmHg, transmural 13.75 mmHg, T = 43.3, T_pass = 0.34, T_act^max = 81.5, implied A = 0.526. Without subtracting IOP the implied A would be 0.90 and 1.10.

### 8.6 Where the linear "fits" come from
- Through Carlson 2008 (156.49, 38.99 um): C'_pass slope -0.02701, intercept 12.52; C'_act slope -0.000592, intercept 0.773; C''_act slope -0.000796, intercept 0.415. These are the Fry 2013 formulas.
- Through Arciero 2013 (135.59, 73.9 um): C'_act slope -0.00146, intercept 1.128; C''_act slope -0.00146, intercept 0.308. These are the Fry 2020 formulas.
- C_act = 1.30 D_0^1.48 gives 294 and 2300 dyn/cm at 38.99 and 156.49 um, and 758 and 1860 at 73.9 and 135.59 um (Arciero 2013 prints 3089.6 and 2114.2), so the 2013 retina C_act values are unrelated to this power law.

---

## 9. Points that contradict or refine the reading in the Context paragraph

1. "T = (P - P_out) D / 2": in the 2008 papers (and Roy 2012, Fry 2013, Arciero and Secomb 2012) the Laplace tension is T = P D / 2 with the intravascular pressure, no external pressure. The transmural form (P - IOP) D/2 appears only in the retina papers (Arciero 2013 Eq. 8, Fry 2020 Eq. 8). The verification target (Carlson 2008) must be run with P_out = 0.
2. The pressure in T for a compartment is the MIDPOINT pressure of that compartment.
3. The seven-compartment model is defined in Arciero 2008, not in Carlson 2008; Carlson 2008 adds the wall equations, the wall parameter table and the autoregulation results. The retina model of 2013 has five compartments.
4. "C_meta S_meta": in the 2008 and 2013 compartment models the conducted term is C_meta S_CR, with S_CR the decaying integral of plasma ATP concentration (uM cm) from the compartment midpoint to the end of the large venule. In Roy 2012 and Fry 2013 there is no C_meta factor in S_tone at all (S_tone = ... - S_CR + C''_tone; the strength sits inside S_loc). The form "C_meta S_meta" is Fry 2020.
5. "S_loc = P_0/(P_0 + PO2) (Fry 2020) or its original form (Roy 2012)": the original has a prefactor C_wall^meta C_ATP^0, uses the intravascular PO2 and P_0 = 1 Torr; Fry 2020 uses P_0 = 10 mmHg and does not say which PO2.
6. The constant: three variants exist, "- C'_tone" (Carlson 2008 Eq. 5), "+ C'_tone" (Eq. 6) and "+ C''_tone" (Eq. 7). C''_tone is not a material constant but is back-calculated per vessel (or per compartment) so that S_tone = 0, A = 0.5 in the control state; in Roy 2012 and Fry 2013 the reference activation is NOT 0.5 but heterogeneous (Roy: Eqs. 9 to 11 with a regression on diameter; Fry 2013: from measured control and dilated diameters via its Eq. 11).
7. "The activation follows a sigmoid": the sigmoid gives the TARGET A_total; A relaxes to it with tau_a, and D relaxes to the tension balance with tau_d. The steady state can be unstable (limit cycles), and the group reports time averages in that case.
8. "the wall parameters refitted to porcine retinal arterioles (the diameter-dependent fits ...)": Arciero 2013 contains no diameter-dependent fits. Only its passive parameters come from porcine retinal arterioles; its active parameters come from cat pial arterioles. The diameter-dependent formulas come from Fry 2013 (skeletal muscle, two-point lines through Carlson 2008 plus a power law for C_act), and Fry 2020 replaced two of them with two-point lines through the Arciero 2013 values and changed C_pass to the transmural definition.
9. Reference pressure of D_0: 100 mmHg intravascular (2008 models, Roy 2012, Fry 2013); 40 mmHg implied by the numbers in Arciero 2013; 100 mmHg intraluminal with IOP 15, that is 85 mmHg transmural, implied by the numbers in Fry 2020.
10. The printed C'_tone of Carlson 2008 Table 1 should not be used for single-vessel verification (section 3.4).

---

## 10. References (PubMed; DOI links)

1. Carlson BE, Arciero JC, Secomb TW. Theoretical model of blood flow autoregulation: roles of myogenic, shear-dependent, and metabolic responses. Am J Physiol Heart Circ Physiol 2008;295:H1572-H1579. PMID 18723769, PMC2593503. [https://doi.org/10.1152/ajpheart.00262.2008](https://doi.org/10.1152/ajpheart.00262.2008). Read: PMC HTML full text, equations as images.
2. Arciero JC, Carlson BE, Secomb TW. Theoretical model of metabolic blood flow regulation: roles of ATP release by red blood cells and conducted responses. Am J Physiol Heart Circ Physiol 2008;295:H1562-H1571. PMID 18689501, PMC2593502. [https://doi.org/10.1152/ajpheart.00261.2008](https://doi.org/10.1152/ajpheart.00261.2008). Read: PMC HTML full text, equations as images.
3. Arciero J, Harris A, Siesky B, Amireskandari A, Gershuny V, Pickrell A, Guidoboni G. Theoretical analysis of vascular regulatory mechanisms contributing to retinal blood flow autoregulation. Invest Ophthalmol Vis Sci 2013;54:5584-5593. PMID 23847315, PMC3747715. [https://doi.org/10.1167/iovs.12-11543](https://doi.org/10.1167/iovs.12-11543). Read: PMC HTML main text, equations as images. Supplementary Material NOT obtained.
4. Roy TK, Pries AR, Secomb TW. Theoretical comparison of wall-derived and erythrocyte-derived mechanisms for metabolic flow regulation in heterogeneous microvascular networks. Am J Physiol Heart Circ Physiol 2012;302:H1945-H1952 (volume and pages RECALLED, not shown on the page I read). PMID 22408023, PMC4116421. [https://doi.org/10.1152/ajpheart.01176.2011](https://doi.org/10.1152/ajpheart.01176.2011). Read: PMC HTML full text, MathML equations.
5. Fry BC, Roy TK, Secomb TW. Capillary recruitment in a theoretical model for blood flow regulation in heterogeneous microvessel networks. Physiol Rep 2013;1:e00050 (article number from the PMC file names). PMID 24040516, PMC3770315. [https://doi.org/10.1002/phy2.50](https://doi.org/10.1002/phy2.50). Read: full text from the PubMed tool; equations as images from PMC.
6. Arciero JC, Secomb TW. Spontaneous oscillations in a model for active control of microvessel diameters. Math Med Biol 2012;29:163-180. PMID 21525236, PMC4104670. [https://doi.org/10.1093/imammb/dqr005](https://doi.org/10.1093/imammb/dqr005). Read: PMC HTML full text, MathML equations.
7. Carlson BE, Secomb TW. A theoretical model for the myogenic response based on the length-tension characteristics of vascular smooth muscle. Microcirculation 2005;12:327-338. PMID 16020079. [https://doi.org/10.1080/10739680590934745](https://doi.org/10.1080/10739680590934745). Abstract only.
8. Fry BC et al. 2020, Math Biosci, article 108476 (the paper named in the task; author list and title not re-checked this session). PMC7572810. [https://doi.org/10.1016/j.mbs.2020.108476](https://doi.org/10.1016/j.mbs.2020.108476). Re-read in part this session (sections 2.4 and Table 3, Eqs. 8 to 17, reference list) for the comparison.
9. Physiome project, JSim model 0186 "Regulatory_Vessel" (web page, implementation of ref. 7 with a shear term): https://www.imagwiki.nibib.nih.gov/physiome/jsim/models/webmodel/NSR/regulatoryvessel . Read this session; not a journal article.

Cited by the above and named in this report but not opened: Pries, Secomb, Gessner, Sperandio, Gross, Gaehtgens 1994 (Circ Res 75:904, in vivo viscosity law; formula RECALLED for the check in 8.2); Pries, Reglin, Secomb 2001 (AJP Heart 281:H1015, length constant 1.73 cm as quoted by Arciero 2008); Sun, Huang, Koller, Kaley 1995 (Microcirculation 2:289); Davis and Sikes 1990 (AJP Heart 259:H1890); Jeppesen, Aalkjaer, Bek 2003 (Curr Eye Res 27:217); Wei, Kontos, Patterson 1980 (Am J Physiol 238); Ye, Moore, Buerk, Jaron 1994 (Ann Biomed Eng 22:464).
