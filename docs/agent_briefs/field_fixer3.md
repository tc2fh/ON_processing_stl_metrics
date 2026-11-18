# Brief: third (small) fix round for the whole-field grid oxygen solver (writer)

Read `COMMON.md` in this folder first, then `docs/whole_field_oxygen_spec.md`. Background if needed:
`field_fixer.md` (first review and what was fixed) and the note dated 2026-11-17 10:50 in `field_reviewer.md`.
An adversarial reviewer will check again. Do not spawn sub-agents. Usage is limited: be economical, keep the code
recoverable at every step. Set `OMP_NUM_THREADS=2` before running tests (the fast suite then takes 25 s).

Files: `oxygen_field/` (`physics.py`, `coupling.py`, `blood.py`, `multigrid.py`, `solver.py`),
`tests/test_oxygen_field.py`. `greens_fft/` imports `oxygen_field.physics`: keep `Blood.content`, `Blood.slope`,
`Blood.po2`, `wall_resistance` and the unit constants stable. The re-reviewer's scripts are in scratchpad
`review_field2\` (`com.py`, `fo3d.py`, `mm.py`, `off2d.py`, `tree.py`, `gbox.py`, `gana.py`, `conv.py`, `chain.py`,
`chains2.py`, `blood1.py`, `table.py`, `misc.py`, `mut.py` and logs): reuse them.

## Re-review verdict
Milestone A is met in substance, with two conditions (items 1 and 2 below). Confirmed independently: real tree at
50 um reproduces (uptake 1.9132e-5 cm3/s, 20 s, 3.63 GB); totals converge under grid refinement on real geometry
(50, 25, 12.5 um within 0.7% on a 441-segment sub-network); against `greens.simulate` on a cut_box box at 0.1 times
consumption, segments more than 300 um inside agree to about 1% in flux and 0.2 to 0.35 mmHg in blood; margin
insensitivity and tissue median 0 on the real tree are real physics (decay length 28 um, 98% of tissue below 1 mmHg);
the clamp is harmless (at most 1e-4 mmHg); `converged` is trustworthy; cutting independence holds for oblique
vessels; the ring table is a genuine lattice measurement (re-measured to 0.5%).

## To do, in this order
1. (Condition; medium-high) The blood pass creates oxygen in stiff pieces: blood.py about lines 127 and 188-190 take
   the piece flux as G times a mean with the secant slope from Simpson's rule, which is not the true secant of the
   Hill curve; when a piece relaxes from high tension to hypoxic tissue it removes MORE oxygen than the blood carries
   (reproduction `blood1.py`: one segment, q = 1e4 um3/s, Hd 0.45, P_in 80, tissue 0, G_total 1e3: uptake 1.080 times
   the true total, outflow flux negative, tension handed to the next junction -517 mmHg, for 1, 2, 4 and still at 64
   pieces with G 1e4; P_in 20: +1.8%; reoxygenation 1% low). Use the exact secant
   (C(P_in) - C(P_out)) / (P_in - P_out) when the difference is not small (a series or Simpson only for tiny
   differences), guarantee 0 <= outflow oxygen flux and blood tension between the inlet and tissue values, and test it
   with very stiff pieces (assert outflow >= 0, total against an accurate ODE reference, both directions). Correct
   the docstring that says "conserves oxygen exactly".
2. (Condition) State the accuracy honestly, in code comments, test docstrings and limits:
   - Resolved vessels at 2 to 3.5 cells per diameter are within about +-10 to 12% per vessel position (mean +1 to
     +2%), not 0.976 to 1.046: the re-reviewer's draws gave 0.888 and 0.897 (first-order, decay length 1 cell,
     `fo3d.py`) and a systematic offset scan gave 0.964 to 1.120 at d/h 3.0 (`off2d.py`). The error follows the number
     of cell centers inside the lumen cross-section (d/h 3.0: 4 cells gives +12.0%, 9 cells gives -3.6%; d/h 2.2: 2
     cells +10.3%, 5 cells -1.7%). The tests pass only on their fixed seeds. EITHER improve the model with a derived
     correction for the voxelized lumen being smaller or larger than the true one (for example use the measured
     voxel-lumen equivalent radius of each cross-section, or a sub-cell lumen volume fraction, in the annulus
     resistance and area), and show the worst case over a dense offset scan and random orientations; OR keep the
     model and make tests and comments state the measured worst case. Try the improvement first; give it up if it
     does not clearly reduce the worst case.
   - With the default Michaelis-Menten law the solver is biased when the cell is much larger than the hypoxic decay
     length (28 um): at h = 100 um thin vessels under 0.5 cells read +10 to +13%, resolved vessels under 3 cells
     +5 to +14% (whole tree +2.25% against 50 um; class d 200 to 400 um +8%); at h = 50 with depleted blood (20 and
     8 mmHg) resolved vessels read up to +10%. The re-reviewer's reading (unproven): the conductance uses ONE local
     rate k = M0/(P_seen + Km) at the ring or cell value while the tissue next to the wall is saturated. Check that
     explanation; if a derived fix exists (for example the screening length from the wall-side tension, or a
     two-zone radial profile) implement and measure it; otherwise emit a warning in `solve()` when the hypoxic decay
     length divided by h is below about 0.5 and document the bias.
   - Warn when a run leaves the range of the ring table (first-order decay length 0.1 to 0.2 cells gave thin vessels
     2 to 10% low).
3. (Medium) `box=` with vessels outside the box: pieces outside are clamped onto the edge cells, depositing their
   exchange into face cells (on a cut_box network: ours minus Green's +10.6 mmHg at p95 within 100 um of the faces,
   total uptake -12%). Pieces outside an explicit box must exchange nothing with the grid (their blood still flows
   and keeps its oxygen), with one warning that says how many; test it.
4. (Medium) Per-segment outputs of resolved vessels are unreliable for segments shorter than a cell: a wall face
   belongs to the segment owning the lumen cell (coupling.py about lines 208, 292, 386), so some short segments get
   exactly zero flux and others up to 19 times the median, although chain totals are exact (real tree: 97 wide
   segments shorter than 50 um, 17 with zero flux). Distribute a chain's face exchange to its segments by axial
   position (or by wall length) so `segment_flux`, `piece_flux` and `piece_wall_po2` are meaningful, without changing
   totals or blood beyond rounding; test with a straight oblique vessel cut into 80 pieces.
5. (Medium, documentation and tests of a mechanism) The chain area normalization is far from a small staircase
   correction on real geometry: true wall area / face-rule area is 1.41 area-weighted at 50 um on the real tree
   (median chain 1.16, p90 2.15, max 18.6), 25% of lumen-tissue faces are dropped as cap faces, and at bends tissue
   cells are left inside the physical lumen (isolated at 0 mmHg and counted in tissue statistics). Totals survive
   (grid convergence), but nothing tests bends or junctions. Add reference tests for a bent wide vessel and a Y
   junction of wide vessels (reference: the same geometry on a grid 4 times finer), report the chain factor
   distribution in `FieldResult` or a warning when it is extreme, exclude cells inside the physical lumen from
   tissue statistics, and describe the mechanism accurately in the comments. Look for the cause of the large factors
   and reduce it if a simple geometric fix exists (for example classifying lumen cells against the union of
   cylinders and spheres at joints instead of per-segment cylinders).
6. (Low) Values above the blood value at thin-wide contacts (2 cells of 18 M above the inlet on the tree, one 25 mmHg
   above the blood that feeds it; thin ring weights dropped on lumen cells and renormalized onto few cells,
   coupling.py about lines 402-406): fix or bound it; the header mentions only undershoot. Outer loop idles to
   `max_outer` at very tight tolerances (stop when an iteration changes nothing, message naming `linear_rtol`).
   Stale comments: blood.py line 14; `FieldResult.converged` says "both stopping criteria" (there are four);
   coupling.py lists the |n|_1 face area as one of three facts the model rests on although replacing it by h^2
   changes no result (the chain scaling absorbs it): say what is true or remove what is redundant.
7. Tests: four planted bugs survived (`mut.py`): face area h^2/|n|_1 replaced by h^2; `piece_wall_po2` computed with
   2 K (the field is untested); `segment_po2` built from the wrong tension; clamp removed from the convergence test.
   One is caught only by a slow test (screening of the wall-face annulus removed; `test_wall_face_conductance_limits`
   does not catch it). Add tests; widen the accuracy tests to many random positions with honest limits.
8. If time remains: the per-segment comparison of 50 against 25 um on the whole tree (the reviewer could not run
   it): 25 um needs about 29 GB, so by the owner's rule it runs on a 40 GB class card on the `gpu` partition
   (`-p gpu --gres=gpu:a40:1` or `a6000` or `a100 -C a100_40gb`), NOT on a B200 (see `docs/cluster.md`).

## Finish
Whole suite green without CuPy, ruff clean, then report in parts: per item what you did with before and after
numbers, the honest worst-case table, mutant survivors, what you could not fix and why.
