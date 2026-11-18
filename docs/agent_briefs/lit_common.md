# Common rules for the literature searches

Research only: do not create or edit files in the repository `E:\LivingEye\processing_stl\ON_processing_stl_metrics`
(you may read them), do not run project code.

Project in one paragraph: a vessel network skeletonized from lightsheet microscopy of an optic nerve (one tree of
7,785 straight segments spanning 24.7 x 9.6 x 7.2 mm, diameters 12 to 805 um, median 84 um, NO capillaries resolved),
blood flow solved with Secomb's NetFlow. We want steady tissue oxygen tension over the whole field. Secomb's Green's
function method (code GreensV4_GPU, in the repo folder `GreensV4_GPU/`) is all-pairs in tissue points and reaches
only boxes of 2 to 3 mm on an RTX 5090 (37 to 58 s per iteration at 0.93 million tissue points). The owner decided to
build our own GPU finite-volume solver on a uniform Cartesian grid (50 um first, then 25 and 20 um: 14 to 214 million
cells) with hybrid vessel coupling (vessels wider than about two cells resolved as lumen voxels with a Robin wall
condition; thinner ones as embedded line sources with a sub-cell correction), blood advected along the whole tree,
the whole bounding box treated as tissue, and no capillary term at first. Measured fact: in a 1.5 mm test box the
imaged vessels can only sustain about one tenth of the brain default oxygen consumption (0.00125 cm3 O2/cm3/s).
More detail: `docs/oxygen_modeling_notes.md`, `docs/whole_field_oxygen_spec.md`.

Method requirements:
- Use the web search and PubMed tools available to you; open the sources (abstract or full text).
- For every reference give authors, year, venue and DOI, PMID, arXiv id or URL, and mark it VERIFIED (opened in this
  session; quote the key sentence or number) or RECALLED (memory only, not confirmed).
- Never invent references, numbers, software features or benchmarks. "Not found" is an acceptable answer.
- Separate what the literature shows from your own reasoning and estimates.

Reply format: you cannot write report files and messages over about 600 words are truncated. Send the report as
several messages (part 1/N ...), each under 500 words, plain lists rather than wide tables.
