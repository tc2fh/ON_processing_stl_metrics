# Running the solver tests on the Rivanna cluster

Settings of your own account: copy `cluster/config.example.sh` to `cluster/config.sh` (not under version control)
and fill in the ssh host name of the login node, the work folder on the cluster (`<work>` below) and the Slurm
account. Every script in `cluster/` reads that file. The partitions, GPU types and modules named below and in the
job templates are those of Rivanna (University of Virginia); the project's own runs use the account
`bii_dsc_community`.

Everything computational runs as Slurm jobs (partition `gpu-mig`, one RTX Pro 6000
1g.24gb slice). The login node is only used for file transfer, `sbatch`, `squeue`, `sacct`, `scancel`, `tail`, `cat`
and `ls`. The `gpu-mig` QOS allows at most 4 CPUs, 68 GB RAM and 1 GPU slice per job. GPU choice by estimated
GPU memory (owner's rule of 2026-11-17: the B200s are in high demand and are reserved for runs estimated above 80 GB):
up to 24 GB: the default `gpu-mig` slice; above that and below 32 GB: `-p bii-gpu --gres=gpu:v100:1` if available,
or a 40 GB class card on the `gpu` partition (`-p gpu --gres=gpu:a100:1 -C a100_40gb`, or `--gres=gpu:a40:1` /
`--gres=gpu:a6000:1`, 48 GB); up to about 80 GB: `-p gpu --gres=gpu:a100:1 -C a100_80gb`; only above an estimated
80 GB: `-p gpu --gres=gpu:b200:1`, with the reason in the job script. Checked 2026-11-17 (job 23075268): the
`bii-gpu` V100s are "Tesla V100-SXM2-32GB" (31.7 GiB, compute capability 7.0), and the current environment (CUDA 13,
`cupy-cuda13x`, `greens` built for sm_100 and sm_120) does NOT run on them: CuPy `rfftn` fails and `greens` aborts
with "GPU error in cublasCreate: cuBLAS status 8". CPU tests pass there. Until a second environment exists for them
(`module load cuda/12.8.0`, `cupy-cuda12x`, `greens` built with architecture 70), send 24 to 32 GB runs to an a40,
a6000 or 40 GB a100 on the `gpu` partition. Job names start with `o2_`; never cancel a job you did not
submit (use `scancel <jobid>`, never `scancel -u`).
All commands run from the repo root in Git Bash. If ssh says "Permission denied" the login lapsed: log in again
interactively, do not retry in a loop.

1. Sync a snapshot of the local repo (one way, repeatable): `bash cluster/sync.sh`. Every sync unpacks into a new
   folder `<work>/snapshots/<UTC time>-<commit>` and points the link `<work>/repo` at it. A job runs in the
   snapshot it was submitted from, so syncing while jobs run or wait is safe (since 2026-12-13; before that a
   sync replaced the folder under a running job). Snapshots older than 14 days are removed by the next sync.
2. Build the environment (once, and again after changes to `netflow_py/`, `greens_py/` or the upstream sources;
   uv Python 3.12 in `<work>/venv`, CuPy `cupy-cuda13x`, netflow and greens compiled with gcc 14.2, CUDA 13.0.2,
   greens for sm_100 and sm_120): `bash cluster/remote.sh sbatch cluster/build_env.sbatch`.
   The pure-Python packages (`oxygen_field`, `greens_fft`) are imported from the synced repo and need no rebuild.
3. Submit work, always through `cluster/remote.sh`: it gives `sbatch` the account and the log file
   `<work>/logs/<job name>-<job id>.out`, which the job templates do not name (a job submitted another way is
   charged to your default account and writes `slurm-<job id>.out` into the snapshot folder, which a later sync
   removes after 14 days). Extra `sbatch` options such as `--time=02:00:00 --mem=64G` go before the script name:
   - first proof: `bash cluster/remote.sh sbatch cluster/smoke.sbatch` (GPU info, CuPy checks, fast tests of all files)
   - pytest selection: `bash cluster/remote.sh sbatch cluster/run_pytest.sbatch tests/test_oxygen_field.py -m "not slow" -rs`
   - script: `bash cluster/remote.sh sbatch cluster/run_script.sbatch scripts/netflow_to_greens.py --help`
     (write outputs under `<work>/results/`)
   - whole tree with the grid solver (the runner saves `OUT.npz` and `OUT.json`; compare two runs with `--compare A.npz B.npz`,
     see the docstring of `scripts/oxygen_whole_tree.py`; this one is the 25 um run in float32 with the capillary model):
     `bash cluster/remote.sh sbatch --time=02:00:00 --mem=64G cluster/run_script.sbatch -m scripts.oxygen_whole_tree <work>/results/tree25.npz --spacing 25 --float32 --capillary --box-like <work>/results/tree50.npz` (the 50 um run `tree50.npz` comes first; `--box-like` gives the 25 um run exactly twice the cells per axis over the same box)
4. Monitor: `bash cluster/remote.sh squeue --me`, `bash cluster/remote.sh sacct -j <id>`,
   `bash cluster/remote.sh tail -n 40 <work>/logs/<name>-<id>.out`
5. Fetch logs and small results into `cluster_results/` (untracked): `bash cluster/fetch.sh`

Sync after every local code change, then resubmit. Number of jobs at a time: no fixed limit since 2026-12-13
(owner: as many as are available, knowing that other jobs run on the account); look at the queue first and
leave the owner's other jobs alone. Work that needs no GPU goes to the CPU partition with
`sbatch -p standard --gres=none ...` before the template name (the templates then print "no GPU on this node").
