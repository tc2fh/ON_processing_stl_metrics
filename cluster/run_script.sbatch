#!/bin/bash
# Job template: runs a Python script of the synced repo; every argument after the script name goes to python.
# Write outputs under $WORK/results (fetch.sh copies that folder back).
# Usage: bash cluster/remote.sh sbatch cluster/run_script.sbatch scripts/netflow_to_greens.py --help
# Override resources on the command line, e.g. sbatch --time=02:00:00 --mem=64G ... (GPU choice by memory: see docs/cluster.md;
# the B200s are reserved for runs estimated above 80 GB of GPU memory).
#SBATCH -A bii_dsc_community
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH -J o2_script
#SBATCH --output=/scratch/tc2fh/LivingEyeSSH/oxygen_solvers/logs/%x-%j.out
set -euxo pipefail
source /scratch/tc2fh/LivingEyeSSH/oxygen_solvers/repo/cluster/common.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
python "$@"
