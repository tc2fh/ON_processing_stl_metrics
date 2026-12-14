#!/usr/bin/env bash
# One-way sync, local repo to the cluster work folder: packs only what the headless solver work needs with tar and
# unpacks it over ssh into a NEW snapshot folder <work>/snapshots/<UTC time>-<commit>, then points the link
# <work>/repo at it. Jobs run in the snapshot they were submitted from (remote.sh submits from the folder the link
# points at, the job templates work in $SLURM_SUBMIT_DIR), so a later sync never changes files under a running or
# waiting job. Snapshots older than 14 days are removed. Runs on the local machine only; the remote side does file
# operations only. Usage: bash cluster/sync.sh
set -euo pipefail
source "$(dirname "$0")/settings.sh"
HOST=$CLUSTER_HOST
WORK=$CLUSTER_WORK
cd "$(dirname "$0")/.."
STAMP=$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD 2>/dev/null || echo nogit)
# Network and label data. Only part of it is under version control (see README.md): what this copy of the repo does
# not hold is named and left out.
DATA=()
for name in netflow_largest_tree netflow_largest_tree_radii2 netflow_two_bodies_radii2_ends \
  netflow_two_bodies_radii2_ends_p40 netflow_two_bodies_radii2_ends_p50 netflow_two_bodies_radii2_ends_p70 \
  netflow_two_bodies_radii2_ends_p80 two_bodies_end_labels.csv nerve_regions.npz; do
  if [ -e "Harvard_Manual_Optic_decimated_1mfaces/$name" ]; then
    DATA+=("Harvard_Manual_Optic_decimated_1mfaces/$name")
  else
    echo "not here, not synced: Harvard_Manual_Optic_decimated_1mfaces/$name" >&2
  fi
done

tar --exclude=__pycache__ --exclude='*.pyc' --exclude=.git --exclude=.ruff_cache --exclude=.pytest_cache -cf - \
  cluster oxygen_field greens_fft flow_regulation netflow_py greens_py NetFlowV2 GreensV4_GPU \
  scripts/__init__.py scripts/netflow_to_greens.py scripts/swc_to_netflow.py scripts/skeleton_to_csv.py \
  scripts/set_end_boundaries.py scripts/regulate_network.py scripts/regulated_oxygen.py \
  scripts/oxygen_defaults.py scripts/oxygen_whole_tree.py scripts/nerve_regions.py scripts/oxygen_reduce.py \
  tests/test_oxygen_whole_tree.py tests/test_oxygen_field.py tests/test_oxygen_capillary.py \
  tests/test_oxygen_advected.py tests/test_oxygen_regions.py tests/test_greens_fft.py tests/test_greens_fft_solver.py \
  tests/test_netflow.py tests/test_greens.py tests/test_greens_files.py \
  tests/test_netflow_to_greens.py tests/test_swc_to_netflow.py tests/test_set_end_boundaries.py \
  tests/test_flow_regulation.py tests/test_regulation_network.py tests/test_oxygen_reduce.py \
  tests/test_regulated_oxygen.py \
  pyproject.toml "${DATA[@]}" |
  ssh -o BatchMode=yes "$HOST" "set -e; cd '$WORK'; mkdir -p snapshots logs results;
    rm -rf 'snapshots/$STAMP.part'; mkdir 'snapshots/$STAMP.part'; tar -xf - -C 'snapshots/$STAMP.part';
    mv 'snapshots/$STAMP.part' 'snapshots/$STAMP';
    if [ -d repo ] && [ ! -L repo ]; then mv repo 'snapshots/before-$STAMP'; fi;
    ln -sfn 'snapshots/$STAMP' repo;
    find snapshots -mindepth 1 -maxdepth 1 -type d -mtime +14 ! -name '$STAMP' -exec rm -rf {} +;
    echo synced \$(find 'snapshots/$STAMP' -type f | wc -l) files to $WORK/snapshots/$STAMP"
