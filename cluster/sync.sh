#!/usr/bin/env bash
# One-way sync, local repo to the cluster work folder: packs only what the headless solver work needs with tar and
# unpacks it over ssh into <work>/repo (replaced atomically, so it is safe to repeat and to interrupt). Runs on the
# local machine only; the remote side does file operations only. Usage: bash cluster/sync.sh
set -euo pipefail
HOST=${CLUSTER_HOST:-rivanna-raw}
WORK=${CLUSTER_WORK:-/scratch/tc2fh/LivingEyeSSH/oxygen_solvers}
cd "$(dirname "$0")/.."

tar --exclude=__pycache__ --exclude='*.pyc' --exclude=.git --exclude=.ruff_cache --exclude=.pytest_cache -cf - \
  cluster oxygen_field greens_fft netflow_py greens_py NetFlowV2 GreensV4_GPU \
  scripts/__init__.py scripts/netflow_to_greens.py scripts/swc_to_netflow.py \
  scripts/oxygen_defaults.py scripts/oxygen_whole_tree.py scripts/nerve_regions.py \
  tests/test_oxygen_whole_tree.py tests/test_oxygen_field.py tests/test_oxygen_capillary.py \
  tests/test_oxygen_advected.py tests/test_oxygen_regions.py tests/test_greens_fft.py tests/test_greens_fft_solver.py \
  tests/test_netflow.py tests/test_greens.py tests/test_greens_files.py \
  tests/test_netflow_to_greens.py tests/test_swc_to_netflow.py \
  pyproject.toml Harvard_Manual_Optic_decimated_1mfaces/netflow_largest_tree \
  Harvard_Manual_Optic_decimated_1mfaces/netflow_largest_tree_radii2 \
  Harvard_Manual_Optic_decimated_1mfaces/nerve_regions.npz |
  ssh -o BatchMode=yes "$HOST" "set -e; cd '$WORK'; rm -rf repo.new repo.old; mkdir -p repo.new logs results;
    tar -xf - -C repo.new; if [ -d repo ]; then mv repo repo.old; fi; mv repo.new repo; rm -rf repo.old;
    echo synced \$(find repo -type f | wc -l) files to $WORK/repo"
