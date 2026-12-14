#!/usr/bin/env bash
# Runs one allowed command on the cluster login node inside the newest snapshot (the folder the link <work>/repo
# points at, entered by its real path so that a submitted job stays in it), with the arguments quoted safely. Only
# submission, monitoring and reading commands are allowed (sbatch squeue sacct scancel tail cat ls): nothing
# computational runs on the login node. sbatch gets the account and the log file (<work>/logs/<job name>-<job
# id>.out) of cluster/config.sh in front of the given options, so an option given here still wins.
# Usage: bash cluster/remote.sh sbatch cluster/run_pytest.sbatch tests/x.py
set -euo pipefail
source "$(dirname "$0")/settings.sh"
case "${1:-}" in
  sbatch) shift; set -- sbatch -A "$CLUSTER_ACCOUNT" --output="$CLUSTER_WORK/logs/%x-%j.out" "$@" ;;
  squeue|sacct|scancel|tail|cat|ls) ;;
  *) echo "remote.sh allows only: sbatch squeue sacct scancel tail cat ls" >&2; exit 2 ;;
esac
ssh -o BatchMode=yes "$CLUSTER_HOST" "cd -P '$CLUSTER_WORK/repo' && $(printf '%q ' "$@")"
