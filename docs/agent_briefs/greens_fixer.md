# Brief: finish the fix round of the `greens` bindings (writer)

Read `COMMON.md` in this folder first. You take over from an agent that was stopped mid-task. An adversarial reviewer
will check your result.

## What `greens` is
`greens_py/` (package `greens`, uv workspace member): pybind11 + scikit-build-core bindings of Secomb's Green's
function oxygen solver, compiled from the submodule `GreensV4_GPU/` with a force-included shim, CPU and GPU (CUDA 13.5,
MSVC). It follows the pattern of the older, already reviewed `netflow_py/` (read its `src/cpp/shim.h`, runtime,
`src/netflow/simulate.py` session lock and `_to_int` validation for the standard to match). Files:
`greens_py/CMakeLists.txt`, `pyproject.toml`, `src/cpp/{bindings.cpp,runtime.cpp,runtime.h,runtime_api.h,shim.h,
globals.def,globals.h,globals.cpp,gpu_stubs.cpp,nrutil.cpp,compat/}`, `src/cuda/bicgstabBLASD.cpp`,
`src/greens/{__init__.py,model.py,simulate.py}`, tests `tests/test_greens.py`.
Design to keep: `simulate()` writes its inputs to a private temp folder and runs upstream's own `input()` on them, so
`simulate()` and `run_main()` share one code path (bit parity with the original program is verified: byte-identical
`Current/` files on CPU and GPU). Do not change that design; make it impossible for file content to crash the process.

## State handed over (verify each claim before relying on it)
- Limit lift, reported done in a scratch build: `src/cuda/bicgstabBLASD.cpp` replaces upstream's three
  `bicgstabBLASD*` files (size_t, 64-bit cuBLAS, calls checked), reported bit-identical to upstream's files on the
  shipped sample; `src/cpp/nrutil.cpp` is a size_t copy of upstream's allocator; `check_sizes()` in `bindings.cpp`
  estimates RAM and GPU memory; `free_host_memory()` in `runtime.cpp/.h`; `simulate.py` cap is `_MAX_INDEX`.
  Reported GPU runs (vessel points / time / peak GPU memory): 17k / 33 s / 3.3 GiB, 30k / 106 s / 8.3 GiB,
  46k / 280 s / 17.3 GiB, 63k / 611 s / 27.7 GiB; with the old guard disabled and upstream files: 17k gave non-finite
  PO2, 24k a CUDA illegal memory access.
- Four new tests in `tests/test_greens.py` (17k vessel points, buffer growth, oversized CPU/GPU) were never seen
  passing.
- The installed package was reinstalled at 23:50:30 on 2026-11-16 from that state; the full suite result afterwards is
  unknown. FIRST STEP: run the full suite and record the baseline.
- Scratch tooling of the previous agent in scratchpad `greens_writer\`: `rebuild.ps1` (builds `build_vs`, copies into
  `pkg\greens_dbg`; import it under that other name because importing `greens` hits the editable install hook),
  `build_up.ps1` (baseline with upstream's own files, module `greens_up`), `big2.py`, `same2.py`. Reviewer repro
  scripts in scratchpad `review_greens\`: `crash1.py`, `crash2.py`, `fuzz.py` (case names below), `mutate.py`,
  `threads.py`, `parity.py`, `gpuref.py`, `fields.py`, `gpucpu.py`, `mem.py`, with reference builds `refcpu\`, `refgpu\`.
- Traps reported: write multi-line files with the Edit/Write tools, not shell heredocs; foreground `sleep` is blocked.

## Working mode
Other agents use the installed package. Develop and test against a scratch build; reinstall
(`uv sync --group viewer --reinstall-package greens`) at most twice, at points where the full suite passes on your
scratch build, and tell the lead the time of each reinstall. Reproduce every finding before fixing it and add one
regression test per finding.

## To do

Decisions already made by the lead:
- `simulate()`: when upstream prints a "*** Error" line (convect/putrank errors such as "Error in convect, 4 of 6
  segments processed", zero-flow branch, closed loop) raise RuntimeError carrying those lines and the log.
  `run_main()` stays faithful (returns the result) but exposes the lines in a separate `errors` list; `warnings` holds
  only real warnings, one message per entry, without "*** more memory allocated on GPU ***".

1. CRITICAL crashes in `simulate()` (process dies, 0xC0000005 / 0xC0000374; `crash1.py`/`crash2.py` cases np_float,
   np_linspace, np_f32, np_box, np_box_arr, f32_box, np_grid_from_div, grid_float, bool, float_int, title, title_nl):
   values are written with repr() or bare f-strings and upstream fscanf misreads them. Write floats as
   repr(float(x)), ints through operator.index (reject bool and non-integral floats), for every field including box,
   grid, tissparam; text lines: no CR or LF, at most 98 characters (upstream `char bb[100]; fgets(bb, 100, ...)`,
   input.cpp:59; the old limit of 198 was copied from NetFlow).
2. CRITICAL crashes in `run_main()` on files the Python pre-check accepts (`fuzz.py cpu <name>`: f_net_title_150,
   f_net_title_digits, f_net_header_digits, f_net_cr_only, f_sol_title_150, f_sol_title_digits, f_sol_gpu_text,
   f_con_nsl_1, f_vary_neg, f_vary_runs_zero). Mechanism: an NR allocator called with zero rows, for example
   matrix(1, 0, ...), writes out of bounds; any count upstream reads as 0 corrupts the heap. Fix on both sides:
   (a) in our `nrutil.cpp` every allocator calls nrerror for a row/column/depth count below 1 and for a byte size that
   overflows; (b) the Python readers reject what upstream tokenizes differently: lines over 98 chars where upstream
   uses fgets, CR-only endings, a non-integer 4th token on SoluteParams line 2, integers with leading zeros or 0x
   (upstream %i reads octal), values beyond int32, ContourParams nsl1/nsl2 below 2; (c) VaryParams and PostGreens
   counts checked before `input()` runs; (d) after upstream `input()` has run, compare what it actually read (nsp,
   ntissparams, mxx, myy, mzz, nresis, nseg, nnod, nnodbc, useGPU, nsl1, nsl2, everything later used as an allocation
   size or loop bound) with what Python validated, and raise instead of continuing.
3. HIGH silent wrong results (`fuzz.py`: f_sol_solute_title_150 returns converged=True with pmeant=0;
   f_sol_nmax_huge returns iterations=-1294967296; f_sol_nmax_octal, f_res_octal; r_huge_values on GPU returns
   converged=True where the CPU path raises non-finite): all must raise.
4. Tests: 16 of 35 mutants survived (`mutate.py`, `mutate.log`). Prove `simulate(device="gpu")` really ran on the GPU,
   `run_main` honors device, the resistance table changes the result, g0fac is read from file, "*** Error" lines are
   kept; pin every result field against an independent computation or upstream's output columns on an ASYMMETRIC case
   (grid 9x7x5, node names unrelated to indices, one low-flow and one dead segment; `fields.py` and `parity.py` can
   become tests almost as is): mainseg, ax column order, pev against pv, cv, gamma1, lowflow, lseg, qvseg order, g0,
   pmeanv, NaN on non-flowing segments. Parity tests must include hand-written input files, not only files written by
   the package's own writers; add parity for VaryParams, PostGreens, 2D, linmethod 1 and 2, g0method 2 where fast.
   Rerun `mutate.py` and report survivors.
5. Ctrl-C is ignored for the whole run when echo=False (interrupt delivered after 96 s; `threads.py`): call
   PyErr_CheckSignals() from the output sink regardless of echo; report the worst-case latency. Bound the pre-checks:
   grid size, ContourParams points (400 x 400 already takes 110 s; pick a sane cap), contour level count, VaryParams
   and PostGreens counts.
6. Build: (a) CUDA_PATH must not force the Visual Studio generator when VS 2022 is absent or GREENS_WITH_CUDA=OFF:
   fall back to the Ninja CPU build with a clear message; a failed GPU setup must never fail the whole `uv sync`;
   (b) the hardcoded sm_120 architecture needs toolkit 12.8 or later: detect the version and fall back to CPU-only
   with a message below that; PTX JIT does not work on this driver/toolkit pair, so do one cheap kernel launch and
   check right after tissueGPUinit to fail fast instead of after the whole run; (c) uv cache key `src/**` also matches
   `__pycache__` and `.ruff_cache`: narrow it to the source patterns; delete `greens_py/src/greens/.ruff_cache`;
   (d) `__init__.py`: locate `_cuda_bin.txt` via importlib.util.find_spec("greens._greens").origin; if the CUDA DLLs
   cannot be loaded give a clear ImportError naming CUDA_PATH; avoid loading cuBLAS at import for CPU-only use if that
   is cheap, else say why not.
7. Memory safety: `release()` must free only tracked pointers; `g_gpu_ready` is set before the buffers exist, leading
   to free((int*)0 - 1) after a failed GPU init or reallocation (stale h_a freed twice): fix the ordering; detect a
   CUDA allocation failure at the reallocation inside greens() immediately; restore the caller's CUDA device after the
   run; state what cublasShutdown() does to other CUDA users in the process and avoid it if it can hurt.
8. Parsers: split lines the way upstream does (splitlines() breaks on 0x85 and form feed, causing false rejections);
   document in `run_main`'s docstring that parity holds for the accepted subset and list the deliberate rejections
   (blank lines between parameter lines, several table rows per line, Fortran "1.d-4", multi-solute files, VaryParams
   solute index above nsp); fix the inaccurate comment near bindings.cpp:147-152.
9. Cleanup: remove dead `greens_rt::live_allocations()`; keep ONE lock (not Python `_RUNNING` plus the C++ try-lock),
   with a correct message for a nested call from the echo callback; keep the log on failure (attach it to the
   exception as netflow does); wrong argument types become one-line ValueErrors (segnodname as a list, non latin-1
   title, p50="40.2"); nested helpers get docstrings or are inlined; stale `%TEMP%\greens_*` folders of crashed runs
   are cleaned or the reason not to is stated.
10. `check_sizes()`: a failed memory query (0) means unknown, not "0 GiB free" (skip that check); say "estimate" in
    the message; count the solver's host copy; guard `nnt*sizeof(float)` int overflow in upstream's
    bicgstabBLASStinit (above 536,870,911 grid points).
11. Because `nrutil.cpp` and `bicgstabBLASD*.cpp` are now our own, every docstring and comment that says "upstream
    compiled unmodified" must be corrected: list the replaced files and why, and keep the parity tests against a
    reference executable built from upstream's own files.

## Finish
Full suite green, one final reinstall, then report in parts: per item fixed / not fixed and why; mutation survivors;
limits demonstrated above 16,000 vessel points after the final build; reinstall times; doubts.

## Handover note added 2026-11-17 05:30 (read this first; it overrides the "State handed over" section where they differ)
A second agent worked on this brief for about 25 minutes and was cut off mid-edit by a usage limit at 00:26. State it
left, UNVERIFIED:
- It rewrote the Python layer: new file `greens_py/src/greens/files.py` (00:16), edits to `model.py` (00:17),
  `simulate.py` (00:24), `__init__.py` (00:20); it changed the binding entry point (`run()` signature) in
  `src/cpp/bindings.cpp` (00:20) and `runtime.cpp` (00:21); added `src/cuda/probe.cu` (00:12); it said
  `OxygenResult` gains an `errors` list and `warnings` holds only real warnings; its last words were
  "Now pyproject.toml", so `greens_py/pyproject.toml` and possibly `CMakeLists.txt` may be half edited.
- The INSTALLED package is inconsistent: the install is editable (Python files are live from `greens_py/src/greens`)
  but the compiled module in `.venv/Lib/site-packages/greens/` is from 23:50 on 2026-11-16, so `greens.simulate()`
  fails with "run(): incompatible function arguments". Other work is blocked on this.
- YOUR FIRST PRIORITY, before anything else in this brief: get to a consistent, building, installed state fast.
  Read the half-finished edits, make the tree build, run a smoke test of `simulate()` on CPU and GPU and the fast
  tests of `tests/test_greens.py`, then reinstall (`uv sync --group viewer --reinstall-package greens`) and tell the
  lead the time. From then on never leave the installed Python layer and compiled module mismatched: when the binding
  signature changes, rebuild and reinstall in the same step.
- Usage is limited: work economically, do not rerun the 7-minute sample or long GPU demonstrations more than needed,
  and keep the code in a recoverable state at every step (you may be cut off without warning). Send the lead a short
  progress message after the first reinstall and after each numbered item group.
