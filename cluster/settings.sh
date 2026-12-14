# Cluster settings for every script in this folder (sourced, never run on its own): reads cluster/config.sh, the
# file each user writes from cluster/config.example.sh, and stops with a message if it or one of its values is
# missing. sync.sh copies config.sh to the cluster with the rest of this folder, so jobs read the same values.
CONFIG="$(dirname "${BASH_SOURCE[0]}")/config.sh"
[ -f "$CONFIG" ] || { echo "missing $CONFIG: copy cluster/config.example.sh to it and fill it in" >&2; exit 2; }
# shellcheck disable=SC1090
source "$CONFIG"
for name in CLUSTER_HOST CLUSTER_WORK CLUSTER_ACCOUNT; do
  [ -n "${!name:-}" ] || { echo "$name has no value: fill it in in $CONFIG" >&2; exit 2; }
done
