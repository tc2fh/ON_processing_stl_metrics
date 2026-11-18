#!/usr/bin/env bash
# Runs one allowed command on the cluster login node inside <work>/repo, with the arguments quoted safely. Only
# submission, monitoring and reading commands are allowed (sbatch squeue sacct scancel tail cat ls): nothing
# computational runs on the login node. Usage: bash cluster/remote.sh sbatch cluster/run_pytest.sbatch tests/x.py
set -euo pipefail
HOST=${CLUSTER_HOST:-rivanna-raw}
WORK=${CLUSTER_WORK:-/scratch/tc2fh/LivingEyeSSH/oxygen_solvers}
case "${1:-}" in
  sbatch|squeue|sacct|scancel|tail|cat|ls) ;;
  *) echo "remote.sh allows only: sbatch squeue sacct scancel tail cat ls" >&2; exit 2 ;;
esac
ssh -o BatchMode=yes "$HOST" "cd '$WORK/repo' && $(printf '%q ' "$@")"
