#!/usr/bin/env bash
# Copies the cluster logs and result files (each under 50 MB) into the local, untracked folder cluster_results/ at
# the repo root, overwriting older copies. Runs on the local machine; the remote side only lists and packs files.
# Usage: bash cluster/fetch.sh
set -euo pipefail
HOST=${CLUSTER_HOST:-rivanna-raw}
WORK=${CLUSTER_WORK:-/scratch/tc2fh/LivingEyeSSH/oxygen_solvers}
cd "$(dirname "$0")/.."
mkdir -p cluster_results
ssh -o BatchMode=yes "$HOST" "cd '$WORK' && find logs results -type f -size -50M -print0 | tar --null -T - -cf -" |
  tar -xf - -C cluster_results
echo "fetched into $(pwd)/cluster_results"
