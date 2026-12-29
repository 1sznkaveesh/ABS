#!/usr/bin/env bash
# Does the alarm come too late, or does the evasive move fail? The alarm of one safety network with the search of another.
source "$(dirname "$(realpath "$0")")/../common.sh"
mkdir -p "$HERE/recordings"
for s in 3 4 5; do
  memory=$MEMORY/students_seed$s.pt truth=$SAFETY/networks_seed$s.pt
  five=$(limit "$MEMORY" $s "memory, chance" 5)
  export NETWORKS=$truth NETWORK="truth whole Adam" LIMIT=-0.05
  export SEARCH_NETWORKS=$memory SEARCH_NETWORK="memory, chance" SEARCH_LIMIT=$five
  drive recordings/alarm_truth_search_memory "$HERE/swap.py" "$CLEAR"
  export NETWORKS=$memory NETWORK="memory, chance" LIMIT=$five
  export SEARCH_NETWORKS=$truth SEARCH_NETWORK="truth whole Adam" SEARCH_LIMIT=-0.05
  drive recordings/alarm_memory_search_truth "$HERE/swap.py" "$CLEAR"
done
python "$HERE/table.py"
say "swap test done"
