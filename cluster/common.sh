# Shared environment for every cluster job script (sourced, never run on its own): work folder, modules,
# uv/Python locations and activation of the project virtual environment built by build_env.sbatch.
# Set CLUSTER_SKIP_VENV=1 before sourcing to skip the activation (the environment build itself does this).
# The job works in the snapshot it was submitted from (see sync.sh); a job submitted by hand from elsewhere must
# set SLURM_SUBMIT_DIR to a snapshot.
cd "${SLURM_SUBMIT_DIR:?submit with cluster/remote.sh, from a snapshot of the repo}"
# The work folder is CLUSTER_WORK of cluster/config.sh, which sync.sh copied into the snapshot.
source cluster/settings.sh
WORK=$CLUSTER_WORK
export WORK
module purge
module load uv gcc/14.2.0 cuda/13.0.2 cmake ninja
# Managed Python only: the cluster system Python 3.12 has no development headers, which the netflow build needs.
export UV_PYTHON_PREFERENCE=only-managed UV_PYTHON_INSTALL_DIR="$WORK/uv/python" UV_CACHE_DIR="$WORK/uv/cache" UV_LINK_MODE=copy
export CUPY_CACHE_DIR="$WORK/cupy_cache" PYTHONUNBUFFERED=1
if [ -z "${CLUSTER_SKIP_VENV:-}" ]; then
  # shellcheck disable=SC1091
  source "$WORK/venv/bin/activate"
fi
