# Settings of your own cluster account. Copy this file to cluster/config.sh (not under version control) and put the
# three values after the ":-". Written this way, a value already set in the environment wins.
CLUSTER_HOST=${CLUSTER_HOST:-}        # ssh host name of the login node (an entry of ~/.ssh/config), e.g. my-cluster
CLUSTER_WORK=${CLUSTER_WORK:-}        # work folder on the cluster (snapshots, venv, logs, results), e.g. /scratch/USER/oxygen_solvers
CLUSTER_ACCOUNT=${CLUSTER_ACCOUNT:-}  # Slurm account the jobs are charged to, e.g. my_allocation
