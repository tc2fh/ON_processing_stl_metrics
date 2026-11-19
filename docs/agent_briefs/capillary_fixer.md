# Brief: capillary territories, fix round after the adversarial review

Read `COMMON.md` again. Same scope as `capillary_writer.md`, plus `oxygen_field/blood.py` for the one change named
in item 3. Do not commit. The reviewer's scripts and outputs are in `<scratchpad root>\cap_reviewer\`
(`solver_check.py` e1 to e5, `onepiece.py`, `terr_check.py`, `mutants.py`, `mut_all.txt`, `tree_check.py`); reuse
them, reproduce each finding before fixing it. Do NOT change the model beyond what is listed here.

## Fix
1. HIGH. A tip without cells never converges (`solve` compares Pstar = P_in with `inlet_po2`; reviewer e2: one vessel,
   tip outside an explicit box, shape "balls", 200 iterations). A compartment without cells exchanges nothing and must
   not enter the convergence test. Test it for both shapes.
2. MEDIUM. Shape "grown" with a tip outside the grid: it claims its full territory inside. Rule (lead's decision): a
   tip whose node lies outside the grid gets no territory in either shape (zero cells, zero conductance, its blood
   leaves unchanged), named in the clipped warning. Update the spec item 2 text accordingly. Test.
3. MEDIUM. The compartment is integrated with ONE exact secant piece; against the ODE of spec item 4 the uptake is
   off by +3 to +13% at the real tree's G/(Q S) of 4 to 14 (reviewer `onepiece.py`). Integrate with enough equal
   pieces that the uptake is within 0.5% of a reference ODE solution over P_in 20 to 75, Pbar 0 to 60, G/(Q S) 0.5 to
   30 (measure; a fixed number of pieces, vectorized over tips, conservation still exact). Give `BloodPass` a public
   method for this instead of calling the private `_relax` from `capillary.py` (smallest change to `blood.py`; its
   existing results must stay bit for bit). Test against scipy `solve_ivp`.
4. LOW. Clipped warning with inconsistent volumes ("0.000875 mm3 of 0.000833 mm3 lost"): use one definition. The
   "fewer than 8 cells" warning must test the cells held. The "venous below 1 mmHg" text must be true also when the
   tip receives no oxygen. `solver.py` module docstring item 7 must describe the linearization, as the code comment
   does. Remove the dead guard at `capillary.py` near line 204. Spec: replace the stale "balls sum to 103 mm3 but
   cover 79 mm3" by the solver's numbers (112.2 and 83.7) and record deviation 1 with the implied capillary length
   (452 um) and deviation 2.
5. Tests. Kill the 13 surviving mutants of `mut_all.txt` (21, 20, 05, 31, 23, 28, 19, 14, 33, 17, 32, 35, 11) with
   fast tests; rerun `mutants.py` (adapt it to your changes, in your scratch folder) and report the table. Required:
   - Replace the identity assertion by independent sums computed in the test: sum Q_i C(tip_po2_in, H_i) = outflow
     and sum Q_i C(tip_po2_venous, H_i) = venous_outflow, with H_i from the network.
   - A network with different hematocrits and a tip fed by two segments.
   - A closed-box case short of equilibrium (G/(Q S) near 1) checked against the ODE, besides the equilibrated one.
   - relax < 1 gives the same field; territory cells outside the band consume; slope stays within [0, G]; tie order.
   - GPU against CPU on one small case (skip without CuPy).
6. Rules: typed Args and Returns in every docstring, nested functions and test helpers included.

## Report to the owner, do not change
Measure and report again after the fixes, on the whole tree (default, and length density 160 and 500): the share of
territory cells that GIVE oxygen to their compartment (cell tension above the effective capillary tension), the
oxygen moved that way in cm3 O2/s and as a share of the net capillary uptake, and the strongest local sink relative
to M0 (reviewer finding A: 6.3% of cells, 7% of the uptake at 300 mm/mm3).

## Then
Rerun the whole-tree table of `capillary_writer.md` (all cases a to g) and report it, with the changes against the
first table. Report as several short messages (under 400 words each) SENT BEFORE you go idle; if a long run is still
going, wait for it and send the table when it finishes.
