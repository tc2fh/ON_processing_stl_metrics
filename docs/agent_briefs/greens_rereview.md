# Brief: second adversarial review of the `greens` bindings (after the fix round)

Read `COMMON.md` in this folder first. Find real defects; do not approve by default. Report only: do not edit
repository files, do not reinstall or rebuild the installed package (others use it); build in your scratch folder if
you need a build. Do not spawn sub-agents. Usage is limited: prioritize by risk, in the order below.

## What changed since the first review
The first review (its scripts are in scratchpad `review_greens\`: `crash1.py`, `crash2.py`, `fuzz.py`, `mutate.py`,
`threads.py`, `parity.py`, `gpuref.py`, `fields.py`, `gpucpu.py`, `mem.py`, reference builds `refcpu\`, `refgpu\`)
found: interpreter crashes from ordinary arguments and malformed files, silent wrong results, ignored Ctrl-C, build
fragility, weak tests (16 of 35 mutants survived), memory-safety hazards on failure paths. Three writer agents then
worked on it, two of them cut off mid-edit by usage limits. The last one reports (unverified claims):
- Items fixed per `docs/agent_briefs/greens_fixer.md` (read its numbered list: that is the checklist).
  `tests/test_greens.py`: 127 passed, 1 skipped. All 37 Python-level mutants killed (scratch `greens_fixer3\mutate3.py`).
- NEW CODE NEVER REVIEWED: `greens_py/src/cuda/bicgstabBLASD.cpp` (our replacement of upstream's three
  `bicgstabBLASD*` files with size_t sizes and 64-bit cuBLAS, lifting the 16,000 vessel point limit),
  `greens_py/src/cpp/nrutil.cpp` (our size_t copy of upstream's allocators, with guards for counts below 1 and
  overflow), `check_sizes()` and `check_read` in `bindings.cpp` (resource estimate against free RAM and GPU memory;
  comparison of what upstream `input()` read against what Python validated), `greens_py/src/greens/files.py` (new
  file readers), `src/cuda/probe.cu` (kernel launch probe), the Ctrl-C handling in the output sink, the single C++
  lock, the `errors` list (`simulate()` now raises RuntimeError when upstream prints "*** Error"; `run_main()` returns
  them), delay-loaded cuBLAS, the CMake fallbacks.
- Its own stated gaps: GPU fuzz not rerun; `r_huge_values` on GPU not rerun; memory-safety fixes verified by reading
  only (no failing GPU init or CUDA allocation was injected); toolkit below 12.8 fallback untested; no GPU byte-parity
  test in the suite; no test of GPU `run_main` with VaryParams; C++ mutants not tried; 46k and 63k vessel point runs
  not repeated on the final build (17,000 and 30,000 were); PostGreens parity compares all but the last two columns
  of summary.out; 14 stale tests were rewritten to match the new code; the reviewer's `odd` network was changed
  because it violated hematocrit conservation; nobody ran the rest of the repo's tests against the new `errors`
  behavior.
- On the Linux cluster (see `docs/cluster.md`; you may use it through sbatch only, at most two jobs, names `o2_*`)
  the package built with gcc 14.2 and CUDA 13.0.2; 24 parity tests skip there.

## Review in this order
1. Faithfulness after the replacements: is `run_main` still byte-identical to a reference executable built from
   UPSTREAM'S OWN files (CPU, and GPU using the earlier `refgpu` build) on small cases and the shipped sample? Are
   results below the old limit bit-identical with our `bicgstabBLASD.cpp` and `nrutil.cpp` against upstream's? Read
   both replacement files line by line against upstream for algorithmic differences (operation order, iteration exit
   tests, precision, error handling, the removed host staging copy).
2. Above the old limit: correctness at about 17k to 30k vessel points (compare GPU against CPU where the CPU can
   run it, and against a physical sanity check), memory accounting of `check_sizes()` against measured host and GPU
   memory, behavior when the estimate is exceeded, int overflow elsewhere in upstream at these sizes (loops and index
   arithmetic in `greens.cpp`, `setuparrays*.cpp`, the tissue GPU buffers).
3. Rerun the crash and fuzz reproductions on CPU AND GPU against the installed build; extend the fuzz to the new
   readers in `files.py` and to `simulate()` argument types; confirm no input can kill or hang the interpreter and
   Ctrl-C works during long silent phases on both devices (measure the worst latency you can provoke).
4. Failure paths: inject failures (for example a tiny fake free-memory value, an invalid device, exhausting GPU
   memory with another process, an exception from the echo callback mid-run on the GPU) and check for crashes,
   leaks, a stuck lock, or a broken next run. 200 mixed runs for memory growth on both devices.
5. The `errors` behavior: which upstream messages count, false positives (a harmless message containing "Error"),
   whether the log is attached, and what the other users of `greens.simulate` in the repo now do
   (`scripts/solver_worker.py`, `scripts/oxygen_napari.py`, `oxygen_field/`, `greens_fft/`, their tests): run the
   whole suite (`uv run --no-sync --group viewer pytest -q -p no:cacheprovider`) and explain every failure.
6. Test quality: were the 14 rewritten tests weakened? Try mutants of the C++ layer in a scratch build if feasible,
   and rerun the first review's `mutate.py`.
7. Build: read the CMake and pyproject fallbacks again; project rules (COMMON.md), accurate comments and docstrings
   about what is and is not upstream code.

## Report (in parts)
Findings ranked by severity with minimal reproductions and file/line; what you verified with evidence; what you could
not verify.
