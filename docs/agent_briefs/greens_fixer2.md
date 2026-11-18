# Brief: second fix round of the `greens` bindings after the second adversarial review (writer)

Read `COMMON.md` in this folder first, then `greens_fixer.md` (what the package is, its design, the first fix round).
An adversarial reviewer will check again. Do not spawn sub-agents. Usage is limited: be economical and keep the tree
recoverable at every step.

## State
The package behaves correctly today by direct experiment of the second review: byte parity with executables built
from upstream's own files on CPU (11 cases) and GPU (10 cases, up to 15,000 vessel points); GPU equals CPU to 0.06%
at 17,004 vessel points; 46,398 points ran; no interpreter death or hang in 357 fuzz cases per device; 192 injected
callback exceptions on the GPU handled; no memory growth over 200 mixed runs; whole suite green (about 578 passed).
`tests/test_greens.py`: 127 passed, 1 skipped. The reviewer's scripts are in scratchpad `review_greens2\`
(`title.py`, `big.py`, `free3.py`, `fuzz2.py`, `misc.py`, `mutate4.py` with `mutate4.log`, `cxxmut.py`, scratch
build in `cxx\`). The earlier tooling is in `greens_writer\`, `greens_fixer\`, `greens_fixer3\`, `review_greens\`.

## Working mode (important)
Three other agents use the installed `greens` package right now. Develop and test against a scratch build. Reinstall
ONCE, at the very end, when the full suite passes on your scratch build: a reinstall while another process has the
compiled module loaded fails with "Access is denied" and leaves the install broken (last time it was repaired by
renaming the locked `.pyd` and reinstalling); do it in one quick step, verify with a smoke test, and tell the lead
the exact time. If the binding signature changes, the Python layer in the repo is live through the editable install
and other agents break immediately: avoid signature changes, or keep the old call working until the reinstall.

## To fix, in this order
1. HIGH: a title with any non-ASCII latin-1 character (for example "retina 50 \xb5m") is accepted, the whole run is
   computed, then it fails with UnicodeDecodeError ("'utf-8' codec can't decode byte 0xb5") and the result and log
   are lost, on CPU and GPU, in `simulate()` and `run_main()` (bindings.cpp about lines 570 and 592 convert captured
   upstream output as UTF-8; files.py about lines 220-226 accept latin-1). Decode the captured output as latin-1 (the
   encoding the files are written in) everywhere it becomes a Python string, and add tests that RUN accepted latin-1
   titles end to end on both entry points.
2. MEDIUM: Ctrl-C latency is unbounded on the CPU path (123 s measured at 242,488 tissue points; the output sink is
   the only check point and the CPU tissue sweep prints once per sweep). Give the long silent loops a bounded check
   interval without editing upstream files (for example a periodic check driven from the shim: the allocator, the
   math or clock calls the upstream loops make, or a watchdog thread that sets a flag consumed at the next shim
   call; measure the overhead and state the worst-case latency you achieve on that grid). Fix the test and docstring
   that say "within a second" while asserting 5 s. Also bound or report runs that can never end
   (`SoluteParams(nmaxtissue=2**31-1)` did not finish in 240 s while the log grew without bound in memory): cap the
   iteration limits to sane maxima and cap the captured log size.
3. MEDIUM: on Windows `cudaMemGetInfo` reports only this process's view, so the GPU free-memory check cannot refuse a
   card that other processes have filled (the run then crawls through shared memory). Say so truthfully in the error
   message and docs, and if a cheap, reliable system-wide figure exists (for example through NVML, already shipped
   with the driver) use it; otherwise document the limit. The CUDA allocation-failure branches have never been
   executed: provoke a real failure on the Linux cluster (`docs/cluster.md`; sbatch only, at most two jobs, names
   `o2_*`), where a 24 GB slice can genuinely run out, and confirm a clean error and a working next run.
4. LOW, all small:
   - "*** Error" or "*** Warning" inside echoed user text (network title, solute title) is taken for a solver message:
     reject those markers in user text, or match only lines upstream itself prints.
   - `_greens.run` with a short `expected` dict or lists crashes (bindings.cpp about lines 239-251 index
     `vary_ints`/`vary_values` unchecked): validate sizes; fix the test that calls `run()` with an empty dict.
   - Wrong types that are not ValueError: `network=None` or a dict (AttributeError), `echo="no"` (multi-line
     TypeError), `boundary_po2=[True, False]`, string coordinates, masked arrays silently accepted.
   - Stale error text: `g_error_text` (runtime.cpp about lines 117-131) is not cleared per run.
   - Validation runs in float64 but files hold float32: values that underflow to 0 or tables that stop being strictly
     increasing after rounding (`Resistance((1e-50, 2e-50), (1, 2))`, `(10.0, 10.0000000001)`) are accepted: validate
     the float32 values that upstream will actually read.
   - Our `bicgstabBLASD.cpp` prints "BICGSTAB not converged" where upstream prints "BICGSTB": match upstream's text
     and list every deviation in the header.
   - Comments: CMakeLists.txt line 2 ("Three upstream files" is four), line 124 ("12 C++ GPU sources" is 9); the
     `GREENS_WITH_CUDA=OFF` environment variable is only mapped on Windows in pyproject.toml; the `if.failed` retry
     prints a GPU warning for any failure; `run_main` docstring lacks the balance RuntimeError under Raises; commit
     charge on the GPU path is 24.6 bytes per n squared (RAM is 16): say so.
   - Degenerate grid (1,1,1) gives different converged flags on CPU and GPU; a box with a single vessel point raises
     on CPU and "converges" on GPU: reject degenerate problems before upstream runs.
5. Tests (the main gap for long-term safety): 51 of 88 Python-level mutants (`mutate4.py`, `mutate4.log`) and 12 of
   20 C++ mutants (`cxxmut.py`) survive. Add tests so that each guard that protects against a crash or a wrong result
   has one test where it is the deciding layer, in particular: title length and line-break checks in `simulate()`;
   header lines over 98 characters in every file; VaryParams and PostGreens counts; NUL and Ctrl-Z bytes; line-feed
   splitting; non-integral ints, bool as float, float32 range; ContourParams caps; `check_read` as the deciding layer
   (a VaryParams value of 1e-46 is one such input) and its C++ call; the zero-count and overflow guards of the
   allocators; the host and device estimates; CUDA error checks (inject through a test hook compiled only in a test
   build, or by a real failure on the cluster); release of device memory and `free_all()` (measure memory over
   repeated runs in a test); the same-thread re-entry check. Replace the loose bounds of
   `test_gpu_handles_more_vessel_points_than_upstream_could` by pinned values (converged at 17,004 vessel points:
   GPU pmeant 20.359, CPU 20.347; choose a faster case if that is too slow and pin it against the CPU). Add GPU
   byte-parity tests against a reference built from upstream's own GPU files (skipped where no such reference can be
   built), and enable the CPU parity tests on Linux if the reference executable can be built there (upstream
   `main.cpp` has a non-Windows branch; the netflow parity tests need `-lstdc++fs` on Linux: fix that one line in
   `tests/test_netflow.py` too). Rerun both mutant tables and report survivors with the reason for each one left.

## Finish
Full suite green, the single reinstall, a smoke test, then report in parts: per item fixed or not and why; Ctrl-C
latency achieved; mutant survivors; cluster results; reinstall time.

## Handover note added 2026-11-17 10:00 (read this first)
A previous agent (greens-fixer-4) worked on this brief for about 90 minutes and was cut off by a usage limit at 07:26
while editing. It never reinstalled. Its reports (unverified claims):
- Items 1 to 4 coded and working on its scratch build (scratchpad `greens_fixer4\`): output decoded as latin-1; Ctrl-C
  polling through a 50 ms watchdog flag checked from sqrt/fabs/abs wrappers (`GREENS_POLL` define in shim.h) and per
  iteration in `bicgstabBLASD`, latency 0.03 to 0.07 s at 242,488 tissue points with about 1.5% overhead; iteration
  limits capped at 10000; captured log capped at 8 MiB; GPU free memory = min(CUDA runtime, NVML system-wide matched
  by device UUID) with a truthful message when NVML is missing; all item 4 sub-items.
- Item 5: new `tests/test_greens_files.py` (213 tests) and about 60 new cases in `tests/test_greens.py` (latin-1 end to
  end, Ctrl-C latency per solver, check_read per key, allocator guards, re-entry, estimate formula, log cap, memory
  growth, GPU byte parity against a reference built from upstream's GPU files, the 17,004 point case pinned to
  20.359, a real CUDA out-of-memory test that needs CuPy and so runs on the cluster only). CPU parity tests enabled
  on Linux; `-lstdc++fs` fixed in `tests/test_netflow.py`.
- Cluster: environment rebuilt (job 23067443 ok); the full greens tests were submitted as job 23067553: fetch and
  read its log (`bash cluster/fetch.sh`, then `cluster_results/logs/`), it is the first execution of the
  out-of-memory path and of the Linux build of the new C++.
- Mutation tables (Python 88+ mutants, about 30 C++ mutants) were running when it was cut off: results lost. Its last
  words were about a regex missing reflowed text and backslashes being eaten by the shell (use the Edit tool).
STATE NOW (checked by the lead at 09:55): the installed compiled module is still the one from 05:53, while the repo
sources and tests are newer, so new tests fail against the installed build (for example
`test_ctrl_c_stops_a_silent_cpu_run_within_a_second`: 8.8 s against a 1 s limit). No other agent is using `greens`
at this moment, so the FIRST thing to do is: confirm the tree builds and the greens tests pass on a scratch build
(check for a half-finished edit from the cut-off), then reinstall right away
(`uv sync --group viewer --reinstall-package greens`), smoke test, run the whole suite, and tell the lead the time.
Other agents will start using `greens` after your message, so finish any binding signature change before that
reinstall. After it: the mutant tables (report survivors), the cluster results, and a final reinstall only if the
compiled code changed again (announce it first and wait for the lead's go).
