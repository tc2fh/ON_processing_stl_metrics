# Brief: build the lumped capillary territories in the grid solver

Read `COMMON.md` in this folder first, then the whole of `docs/capillary_territories_spec.md` (the specification; the
owner's four decisions are its last section) and `docs/whole_field_oxygen_spec.md`. You write code. Do not spawn
sub-agents. Do not commit (the lead commits). Touch only `oxygen_field/` (new file `capillary.py`, and the smallest
possible changes to `solver.py` and `__init__.py`), `tests/test_oxygen_capillary.py` (new), `scripts/oxygen_defaults.py`
(add the default `CAPILLARY_PARAMS` only) and the Status line of the spec. Do not touch `greens_fft/` or the viewer.
GPU runs: `uv run --no-sync --group viewer --with "cupy-cuda13x>=14.2.0" python ...`. One GPU job at a time.

## What to build (the spec is binding; this is a summary)
- `CapillaryParams` dataclass: capillary flow (0.211 nl/min), diameter (6 um), length density (300 mm/mm3), perfusion
  (14 ml/100 ml/min), sizing ("perfusion" or "anatomy"), capillary length (0.5 mm, anatomy sizing only), shape ("grown"
  or "balls"). Unknown strings raise.
- Territories per outflow tip (a boundary node of the flowing network where blood leaves): cells, weights, volumes,
  exactly as spec item 2 defines "grown" (deterministic order, lumen cells excluded) and "balls". It must be fast
  enough for 350 tips on the 18 million cell grid (bounded search radius that grows only when a tip still has room;
  say how you bound it and prove with a test that the bound does not change the result).
- The conductance per capillary length k_L (spec item 3). Derive the Krogh sleeve factor f between the capillary wall
  and the MEAN of the sleeve, write the derivation in the docstring, and state its assumption (uniform consumption in
  the sleeve, no flux at the outer radius). Use the solver's existing resistance table for the intravascular and wall
  part at 6 um; say what it gives.
- The capillary blood balance (spec item 4) with the existing exact exponential step of `blood.py` (reuse, do not
  copy), vectorized over tips; and the tissue source (item 5) entering the matrix diagonal and the right-hand side.
  The outer iteration's convergence test must include the change of the effective capillary tension.
- Consuming tissue = band united with all territories (item 6); when `tissue_distance` is None the whole box consumes
  as today.
- `solve(..., capillary: CapillaryParams | None = None)`; None must reproduce today's results bit for bit.
- `FieldResult` additions and warnings as in the spec's Code section; mass balance: vessel uptake + capillary uptake =
  consumption, and inflow - outflow - capillary uptake accounted for (report venous outflow separately).

## Tests (`tests/test_oxygen_capillary.py`; fast ones in seconds, mark long ones slow)
The spec's validation ladder items 1 to 4, plus: grown territories never overlap, each has its cell count, the order
rule is deterministic and matches a brute-force implementation on a small case; balls have their volume and may
overlap; anatomy sizing; a tip at the grid edge raises the clipped warning; venous tension never above the tip
tension and never below the territory mean; oxygen conserved to 1e-6 relative on a random branching network.

## Then: the whole real tree (50 um, GPU, `NERVE_PARAMS`, inlet 75, `tissue_distance=150`)
Loading as in `<scratchpad root>\e2e_mask.py`. Report for (a) no capillaries, (b) the default, (c) shape "balls",
(d) sizing "anatomy", (e) perfusion 10 and 25, (f) length density 160 and 500, (g) consumption 2.25e-4 and 7.5e-4
with the default: converged, outer iterations, time, consuming volume (band only, territories only, union), uptake
by vessels and by capillaries, consumption, balance, extraction (inflow minus venous outflow over inflow), venous
tension (flow-weighted mean, 5th and 95th percentile), tissue mean, median, fraction below 1 and below 10 mmHg, each
for all tissue, for territory cells and for band cells outside territories; number of clipped territories and lost
volume. Reference without capillaries: uptake 1.0376e-5, mean 10.13, median 5.63, extraction 0.179.

## Report
Several short messages (each under 400 words): the derivation of k_L and its value; changes per file; tests; the
whole-tree table; anything you could not do or had to decide (do not decide modelling questions silently: report
them). All of `tests/test_oxygen_field.py` (fast) still passes; `uvx ruff check` clean; no line over 120 characters.
