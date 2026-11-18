# Brief: set up headless GPU verification on the Rivanna Slurm cluster (writer)

Read `COMMON.md` in this folder first (its rules apply to the local repo; the cluster rules below add to them).

## Goal
The project owner gave access to their university cluster so the oxygen solvers (`oxygen_field/` grid solver and
`greens_fft/` FFT Green's solver, both pure Python on CuPy/NumPy, plus the compiled `netflow` and `greens` packages
they depend on) can be verified and benchmarked headless, in parallel with the local workstation and with more GPU
memory. You build the tooling for that and prove it works with a first job.

## Cluster facts (seen 2026-11-17; verify)
- Connect non-interactively with `ssh -o BatchMode=yes rivanna-raw '<command>'` (the alias `rivanna` has a
  RemoteCommand and refuses a command argument). ssh prints a post-quantum warning on stderr; ignore it.
- Work folder (exists, empty): `/scratch/tc2fh/LivingEyeSSH/oxygen_solvers`. Put everything there: code copy,
  environment, job scripts, logs, results. Check the scratch purge policy and say what it is.
- Login node: Python 3.6.8, git, no uv. Modules (`module avail`): `gcc/11.4.0`, `gcc/14.2.0` (default), `gcc/16.2.0`,
  `cuda/12.8.0` (default), `cuda/13.0.2`, `cmake/4.2.2`, `ninja/1.13.1`, `miniforge/26.9.4`, `apptainer`.
- Slurm: account `bii_dsc_community`. Partition `gpu-mig`: gres `gpu:1g.24gb` (24 GB slices of RTX Pro 6000).
  Partition `gpu`: `gpu:b200`, `gpu:rtx_pro_6000`, others. Time limit 3 days.

## The owner's rules (binding)
- "Please have all work run through submitting slurm scripts, use the bii_dsc_community allocation."
- "Please use the rtx pro 6000 subsections at the gpu-mig partition. If you need more memory to try running the
  full-size volume, use a b200 GPU at the gpu partition."
- So: NOTHING computational on the login node: no builds, no installs that compile, no tests, no Python numerics.
  Allowed on the login node: file transfer, mkdir/ls/cat/tail, `sbatch`, `squeue`, `sacct`, `scancel` of your own
  jobs, `module avail`, downloading a small installer. Environment creation and package builds run inside a job.
- Default every job to `-A bii_dsc_community -p gpu-mig --gres=gpu:1g.24gb:1`, modest CPU, memory and time requests
  sized to the task (a smoke test is minutes, not hours). Use `-p gpu --gres=gpu:b200:1` only for a run that
  demonstrably needs more than 24 GB of GPU memory, and say so in the job script comment.
- Be a good citizen: at most two of your jobs queued or running at once; cancel jobs you no longer need; never
  submit job arrays or loops of jobs without the lead's go.

## What to build
1. In the local repo, a small `cluster/` folder (few files, each with a top-of-file overview comment):
   - a sync script (local to cluster, one way; the local repo is the source of truth) that copies only what the
     headless work needs: `oxygen_field/`, `greens_fft/`, `netflow_py/`, `greens_py/`, `scripts/netflow_to_greens.py`
     and other non-GUI scripts the tests import, the relevant `tests/`, `pyproject.toml`/`uv.lock` as needed, the
     upstream sources `NetFlowV2/` and `GreensV4_GPU/` (source files only, no `.git`), and the one data folder
     `Harvard_Manual_Optic_decimated_1mfaces/netflow_largest_tree/`. Exclude `.venv`, caches, the large STL and image
     data, `.lavish`, napari/Qt-only code. Use tar over ssh or rsync, whichever exists on this Windows machine (Git
     Bash); it must be re-runnable and fast.
   - a job script that creates the Python environment on the cluster inside a job (Python 3.12 via uv installed in
     the work folder, or miniforge if uv is not workable; `module load` gcc, cuda and cmake; build and install
     `netflow` and, if it builds on Linux, `greens`; install `cupy-cuda13x` or the wheel matching the loaded CUDA
     module; pytest; no napari, no Qt). Record exact versions in a log.
   - job script templates: run a pytest selection; run a named Python script with arguments. Logs to
     `logs/%x-%j.out` in the work folder.
   - a fetch script that copies logs and small result files back to a local, untracked folder (`cluster_results/`;
     add it to `.gitignore` only if a `.gitignore` already lists similar folders, otherwise tell the lead).
   - `docs/cluster.md`: how to sync, build the environment, submit, monitor and fetch, in under a page.
2. First proof, through jobs only: environment build job succeeds; a smoke job on one `gpu-mig` slice runs
   `nvidia-smi`, a CuPy FFT and matmul check, and the fast tests of `tests/test_oxygen_field.py` and
   `tests/test_greens_fft.py` (and `tests/test_netflow.py`, `tests/test_greens.py` if those packages built). Report
   GPU model and memory as seen by the job, queue wait time, and test results.

## Known risks: report, do not hide
- `netflow_py` and `greens_py` were developed on Windows (MinGW and MSVC). The Linux build may fail (shim headers,
  `Windows.h`, MSVC-only flags, CUDA architecture list, generator selection in `pyproject.toml`). Do NOT edit
  `greens_py/` (another agent is rewriting it right now) and do not edit `netflow_py/` without asking: collect the
  exact errors and propose the minimal portable fix to the lead. The pure-Python solvers need `greens.SoluteParams`
  and `greens.Resistance` at least; say precisely what works without the compiled parts.
- Other agents are editing `oxygen_field/`, `greens_fft/` and `greens_py/` while you work: sync a snapshot, expect
  some tests to fail for reasons that are not yours, and report them as observed.
- CUDA module version against the CuPy wheel, and MIG slices (a 1g.24gb slice exposes one device with 24 GB; some
  libraries mis-detect MIG devices).
- The VPN can drop: make every remote step safe to repeat.

## Report (in parts)
What you built (files), the commands to use, the proof job results, what failed and the exact errors, what you
propose, and anything about the cluster the lead should know (purge policy, queue behavior, limits).

## Handover note added 2026-11-17 05:30 (read this first)
A previous agent was cut off by a usage limit a few minutes in. It left files in the local `cluster/` folder
(`common.sh`, `sync.sh`, `remote.sh`, `fetch.sh`, `build_env.sbatch`, `run_pytest.sbatch`, `run_script.sbatch`,
`smoke.sbatch`), written but never run or checked, and no `docs/cluster.md`. Nothing was synced or submitted as far as
the lead knows: check the work folder and `squeue -u tc2fh` on the cluster first. Review those files critically, fix
or replace them, then continue with the brief. The installed local `greens` package is temporarily broken (another
agent is repairing it); that does not affect cluster work. Usage is limited: work economically and report briefly.

## Second note, 2026-11-17 05:40
ssh works again (it failed with "Permission denied" at 05:30, so logins can lapse: if it fails, stop and tell the
lead, do not retry in a loop). The work folder on the cluster is still empty and none of our jobs exist. The owner
has OTHER jobs of their own running under the same user (a job array named `circle_s...` on the `standard`
partition): never cancel, hold or modify any job you did not submit yourself (always `scancel <your job id>`, never
`scancel -u`), and name your jobs with the prefix `o2_` so they are recognizable.
