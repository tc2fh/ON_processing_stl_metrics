# Brief: literature search on Julia Arciero's capillary and oxygen transport models (requested by the owner 2026-11-17)

Read `lit_common.md` in this folder first (rules, project paragraph, reply format). Do not spawn sub-agents. Keep page
fetches economical (aim for under 25); prefer PubMed abstracts and open full texts.

State of the project that `lit_common.md` predates: the grid solver (`oxygen_field/`) and an FFT Green's solver
(`greens_fft/`) exist and work. Owner decisions of 2026-11-17 (`docs/oxygen_modeling_notes.md`): tissue is the set of
grid points within 150 um of an imaged vessel for now; human nerve; consumption 2.5e-4 cm3 O2/cm3/s; a capillary supply
term is the next modelling step, and the lead's current plan is "lumped capillary territories per vessel tip"
(`docs/oxygen_literature_notes.md` section 4, which lists what earlier searches found, including Albright et al. 2023,
a retina model with imaged arterioles and capillaries as parallel Krogh cylinders, which may itself be from this group).

## The owner's request
"Papers by Julia Arciero develop a method to assume capillary networks realistically in this kind of simulation. Could
we do a literature search to see what her lab has developed and how we might incorporate some of those techniques into
our solver?"

## Questions
1. What has Julia Arciero (IUPUI / Indiana University Indianapolis, mathematics; frequent co-authors include Alon
   Harris, Brendan Fry, Giovanna Guidoboni, Tim Secomb, Brent Siesky, Croix Albright) published on representing
   capillaries, the microcirculation and oxygen transport in the retina, optic nerve head or other tissue? List the
   papers with the method each uses: compartmental (representative segment) models of the retinal circulation with
   flow regulation; hybrid models combining an image-based arteriolar network with compartments for capillaries and
   venules; Krogh-cylinder or Green's function tissue oxygen; any space-filling or synthetic capillary network.
2. For each method: exactly how are capillaries represented (number, length, diameter, density, arrangement), how is
   their flow obtained from the upstream arterioles, how is tissue oxygen computed around them, what parameters and
   values are used (capillary density, diameter, length, hematocrit, consumption, diffusivity, Michaelis constant,
   inlet oxygen), and what was it validated against? Quote numbers with their source.
3. Any work by this group or its collaborators specific to the optic nerve or optic nerve head.
4. Is code available?
5. Your own assessment, clearly marked as yours: which technique fits our solver with the least distortion (a uniform
   grid finite-volume tissue solver with an explicit arteriolar and venular tree of 12 to 805 um vessels, no
   capillaries, tree tips cut at 12 um), what would have to be added (data, parameters, code), what could go wrong,
   and how it compares with "lumped territories per tip". Be concrete about the coupling: where does capillary blood
   come from and return to in our tree (it contains both arterial and venous sides? you may read the repo to find out
   what is known: `docs/netflow_modeling_rules.md`), and what plays the role of the capillary exchange source.
