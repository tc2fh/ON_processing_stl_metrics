#!/bin/bash
# Builds the Python environment on the cluster, inside a job: Python 3.12 virtual environment with uv in the work
# folder, CuPy for the loaded CUDA module, pytest, and the compiled netflow and greens packages built from the
# synced sources. Records every version in the log. Safe to repeat (the environment is recreated).
# Runs on a gpu-mig slice by the owner's rule although the build needs no GPU (that QOS allows at most 4 CPUs and 68 GB per job).
# Usage: bash cluster/remote.sh sbatch cluster/build_env.sbatch
# Account and log file: cluster/remote.sh passes them to sbatch from cluster/config.sh. Submitted another way, the
# job is charged to your default account and its log (slurm-<job id>.out) lands in the snapshot folder.
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -J o2_build_env
set -euxo pipefail
CLUSTER_SKIP_VENV=1 source "$SLURM_SUBMIT_DIR/cluster/common.sh"

# GPU architectures of the two target GPUs (B200 = 100, RTX Pro 6000 Blackwell = 120); greens' own default list
# ends at 120 and has no sm_100 code.
CUDA_ARCHS="${CUDA_ARCHS:-100-real;120}"

hostname; nvidia-smi; gcc --version | head -1; nvcc --version | tail -2; cmake --version | head -1; uv --version
curl -sI --max-time 20 https://pypi.org/simple/ | head -1   # compute nodes need internet for uv

rm -rf "$WORK/venv"
uv venv --python 3.12 "$WORK/venv"
source "$WORK/venv/bin/activate"
uv pip install numpy scipy pytest cupy-cuda13x scikit-build-core pybind11
export CMAKE_BUILD_PARALLEL_LEVEL="$SLURM_CPUS_PER_TASK"
uv pip install --no-build-isolation -v ./netflow_py
# A greens failure is logged and does not abort: netflow and the pure-Python solvers stay usable, the log has the errors.
uv pip install --no-build-isolation -v -C "cmake.define.CMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHS" ./greens_py || echo "GREENS BUILD FAILED"

echo "=== versions ==="
python --version
uv pip list
python - <<'PY'
import importlib.util
import cupy, netflow
print("cupy", cupy.__version__, "devices", cupy.cuda.runtime.getDeviceCount())
print("netflow", netflow.__file__)
print("greens", importlib.util.find_spec("greens"))
PY
