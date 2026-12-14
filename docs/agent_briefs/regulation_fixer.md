# Brief: fix round 1 for the flow regulation stage 1 (2026-12-13)

For the agent that wrote `flow_regulation/` and `tests/test_flow_regulation.py`. Same rules as your first brief
(`docs/agent_briefs/regulation_writer.md`) and `docs/agent_briefs/COMMON.md`: only those files, no commit, lint only
them, few documented functions, no em dash. Another agent is editing `scripts/` and some tests of `scripts/` at the
same time; do not touch anything outside your four files.

An adversarial reviewer and the lead each ran your code. Your equations and parameters were checked against the
extraction and found correct, `conducted_response` agrees with a direct integration to 2e-10, and your three stated
alternatives hold. What follows is what is wrong. Numbers are measured.

## A. Defects to fix

A1. A closing vessel is not caught (wall.py, `relax`). All mechanisms at 20 and 30 mmHg, demand 0 at 100 mmHg,
    arterial pressures of 5 to 12 mmHg: the state turns negative or NaN inside one integrator step, the event never
    fires, the window reports success, and the caller gets `ValueError: All components of the initial state y0 must be
    finite` plus overflow warnings from `conducted_response`. One case (10 mmHg, both time constants 1 s) did not
    return in 240 s. Required: a closing vessel always ends in the documented RuntimeError that says which vessel
    closed and when; no warning, no non-finite number handed to `environment` or to the caller, no hang (bound the
    work). `solve` rejects an arterial pressure at or below the venous pressure with a clear ValueError.

A2. The answer depends on the starting state, and `solve` always starts from the control state. Several stable states
    exist (A = 0.5 at 150 mmHg: D_LA 76.0 and 151.1 um are both stable). Jumping from the control state agrees with
    stepping the pressure in small steps only between about 35 and 185 mmHg:
      190 mmHg: jump 2.936 times control flow, stepped 1.739;  200 mmHg: jump 5.555 (D 155.3/36.2 um, A = 1), stepped
      2.025 (D 66.1/14.3 um);  30 mmHg: jump closes the small arteriole, stepped 0.493 (D about 126/33.7 um).
    The stepped branch is the published one (Carlson 2008 Figs. 2A and 3A as read in the extraction: about 2.0 and
    about 66 um at 200 mmHg, about 125 and 33 to 34 um at 30 mmHg).
    Required: `solve` takes an optional starting state (diameters and activations of LA and SA; default the control
    state) so a caller can walk a curve by continuation. Say in the docstrings of `relax` and `solve` that the result
    belongs to its starting state and that curves must be walked in small steps. No separate sweep function: the test
    shows the loop. Tests: the stepped curve up to 200 and down to 30 mmHg against the figure reads above (tolerances
    as wide as a figure read deserves, and say so), walking back from 200 to 100 mmHg returns the control state, and
    one case that shows jump and continuation differ (so the dependence stays documented by a test).

A3. `relax` decides badly near a weakly damped equilibrium (single vessel, 90 mmHg). Shear 57.0 (stable, decay
    1.9e-3 per s): RuntimeError after 100 windows. 57.1: reports a limit cycle with period 24.6 s and amplitude 0.000
    um (integrator noise taken for a cycle). 56.5: steady only after 65 windows. The steady tolerance 1e-9 sits at the
    noise floor of the integration. Required: a steady tolerance clearly above the integration noise, with the two
    chosen consistently; a limit cycle is accepted only with an amplitude clearly above that noise; a state that is
    neither after the allowed work ends in an error that says so (slow decay near the onset of oscillation), never in
    a wrong label. Tests at 56.5 and 57.0 (steady), 60 (cycle), and that 57.1 does not return a cycle of zero
    amplitude.

A4. Started exactly on an unstable equilibrium, `relax` returns steady = True (shear 60, start D = 102.047 um,
    A = 0.3504, eigenvalues +0.041 +- 0.251i: steady; from the control state the same case is a limit cycle with mean
    D 103.48 um). This matters later: a network's reference state is an equilibrium by construction. Required: a
    state is reported steady only after it has survived a small kick (displace the state by a small relative amount,
    integrate on; it must return). State the size of the kick and why in the docstring. Test with the case above.

A5. Averages when vessels oscillate with different periods are taken over whole periods of one reference vessel:
    error up to 3.1e-3 in D (four uncoupled vessels at shear 60, 80, 100, 120). Required: an average that is right for
    several periods at once: a smoothly tapered (Hann) weighted mean over the last window, which needs no period.
    `Relaxation` then carries the samples and their weights so a caller averages any derived quantity the same way;
    `period` stays (of the vessel with the largest amplitude) as information. Keep the number of stored samples
    bounded (the reviewer measured 18.4 GB at 1600 oscillating vessels from dense sampling): a fixed, documented
    number of samples per window. Test: the four-vessel case against an independent long integration, 1e-4.

A6. `equilibrium_diameter` silently picks "the largest stable root" when several exist. Required: it raises when the
    stable root is not unique in its range (the caller must then narrow the question), and the docstring says so. The
    control state must still build (its roots are unique; show it in a test with a second case that raises).

A7. The one failing entry of Table 3 (A = 0.5 at 150:50, 130.1 against 122.99) lies inside the rounding of one printed
    parameter: C''_act of the small arteriole is printed as 0.384; with 0.3835 the two A = 0.5 factors are 5.291 and
    122.35, with 0.3836 they are 5.295 and 123.80; the other twelve entries stay within 2.3 %. Keep the printed 0.384
    in `WALL_2008` (no tuning). Replace the expected failure by a test that states exactly this: within the rounding
    interval of the printed C''_act the printed 122.99 is bracketed. Correct the module docstring ("moves by 10 % for
    0.5 mmHg" measures about 8 %; "No Table 3 case reaches zero saturation" is wrong as written: check and correct).

A8. `p_out` in `relax` must accept one value per vessel as well as a scalar (the nerve model will need it).

## B. Tests that let wrong code through (mutations that survived all tests)

Add or tighten tests so that each of these is caught; where a published number exists, use it; where only an identity
exists, use the identity and say that it is one:
- `p_out` ignored, or its sign flipped (no test uses a nonzero outside pressure).
- `reg` squared (only 0 and 1 are tested).
- the small arteriole's diameter residual scaled with the large arteriole's control tension; activation rate
  x 1.15 (test the right-hand sides against values computed by hand in the test, per vessel).
- reported period x 1.15 (the window 50 to 70 s is too wide: the reviewer measures 57.3 s at shear 60; compare with
  an independent value, for example the period of your own long integration, to 1 %).
- collapse check removed (covered by A1 tests); smallest root or any crossing in `equilibrium_diameter` (A6).
- oxygen demand ignored in `solve`; saturation floor removed; oscillating flow not averaged (demand 50 at 80 mmHg
  oscillates in the large arteriole, period 31.6 s: use it).
- `conducted_response` against a direct numerical integration of its ODEs inside the test, including a case that
  reaches zero saturation.
- In `test_wall_identities` the first assertion compares two typed constants and the third compares the bisection
  with itself: say what each really checks or replace them. In the single-vessel test, D* = 90.2 is the number the
  constant was fitted to: mark it as a consistency check, not as a reproduction.
- The constants R1, H_T, S(0) and a 5 % error in oxygen consumption survive because the only published check of the
  signal (C_meta S_CR = 12.31 and 11.19) is reproduced to 1.1 and 2.6 % only. If you can find why (the extraction's
  section 3.6 and 8.2), tighten it; if not, say in the test that these constants are protected only to that level.

## C. Small things
- Nested functions `residuals`, `rhs`, `collapse` need docstrings; the conversion `6000.0` (compartments.py, twice)
  needs a named constant with its meaning.
- Keep the test file under about 60 s in total.

## Not in this round (noted for the network stage, do not build)
The cost of the integrator on large networks (it calls `environment` about 18 n times per steady state through a
finite-difference Jacobian) and the meaning of an absolute tolerance with an iterative flow solver.

## Report
Your final message: for every item A1 to A8, B, C what you did and the evidence (numbers); every test with its result;
the full Table 3 again; anything you could not do. Under 600 words. Be plain about failures.
