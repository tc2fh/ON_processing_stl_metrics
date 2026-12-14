#!/bin/bash
# First proof job on one gpu-mig slice: GPU model and memory as the job sees them, CuPy FFT and matmul checks
# against NumPy, then the fast tests of the solver and compiled-package test files. Test failures do not stop the
# later steps (each test file is its own pytest run).
# Usage: bash cluster/remote.sh sbatch cluster/smoke.sbatch
# Account and log file: cluster/remote.sh passes them to sbatch from cluster/config.sh. Submitted another way, the
# job is charged to your default account and its log (slurm-<job id>.out) lands in the snapshot folder.
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH -J o2_smoke
set -ux
source "$SLURM_SUBMIT_DIR/cluster/common.sh"
hostname
nvidia-smi
python - <<'PY'
import cupy as cp, numpy as np
props = cp.cuda.runtime.getDeviceProperties(0)
free, total = cp.cuda.runtime.memGetInfo()
print("device", props["name"].decode(), "cc", props["major"], props["minor"], f"free/total {free/2**30:.1f}/{total/2**30:.1f} GiB")
rng = np.random.default_rng(0)
a = rng.standard_normal((128, 128, 128))
print("rfftn max abs error", np.abs(cp.asnumpy(cp.fft.rfftn(cp.asarray(a))) - np.fft.rfftn(a)).max())
m = rng.standard_normal((2048, 2048))
err = np.abs(cp.asnumpy(cp.asarray(m) @ cp.asarray(m)) - m @ m).max()
print("matmul max abs error", err)
assert err < 1e-8
PY
for t in oxygen_field greens_fft netflow greens netflow_to_greens swc_to_netflow; do
  python -m pytest -q -p no:cacheprovider -m "not slow" "tests/test_$t.py"
done
