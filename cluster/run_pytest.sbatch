#!/bin/bash
# Job template: runs pytest in the snapshot of the repo it was submitted from; every argument after the script name
# goes to pytest. Tests without a GPU: sbatch -p standard --gres=none ...
# Usage: bash cluster/remote.sh sbatch cluster/run_pytest.sbatch tests/test_oxygen_field.py -m "not slow"
# Override resources on the command line, e.g. sbatch --time=02:00:00 --mem=64G ... (GPU choice by memory: see docs/cluster.md;
# the B200s are reserved for runs estimated above 80 GB of GPU memory).
# Keep the default GPU slice for tests of the compiled greens package: it is built for the architectures in
# cluster/build_env.sbatch (CUDA_ARCHS), and on another GPU type (e.g. -p gpu --gres=gpu:a40:1) its GPU tests
# fail with "no kernel image is available for execution on the device".
# Account and log file: cluster/remote.sh passes them to sbatch from cluster/config.sh. Submitted another way, the
# job is charged to your default account and its log (slurm-<job id>.out) lands in the snapshot folder.
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH -J o2_pytest
set -euxo pipefail
source "$SLURM_SUBMIT_DIR/cluster/common.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv || echo "no GPU on this node"
python -m pytest -q -p no:cacheprovider "$@"
