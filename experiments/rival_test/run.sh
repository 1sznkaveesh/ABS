#!/usr/bin/env bash
# run.sh: is the learned estimate of the speeds needed? Compares it ("ours") with a Kalman tracker and with networks
# that have plain memory, with exact ("clear") and with wrong ("noisy") rays. The settings of the tracker come from
# tune.py, limits.json holds the alarm levels, verdict.json the results. What is finished is kept.
source "$(dirname "$(realpath "$0")")/../common.sh"
LEVELS=(5 3.5 2 1)
declare -A ERRORS_IN=([clear]=$CLEAR [noisy]=$NOISY)

written() { echo "$HERE/$1-$(file_name "$2")_seed$s"; }      # WORLD NETWORK: where the network is kept

learn() {      # WORLD NETWORK
  for s in 3 4 5; do
    export IN=$MEMORY/learn_seed$s JUDGE=$MEMORY/judge_seed$s TRUTH=$SAFETY/networks_seed$s.pt OUT=$(written "$1" "$2")
    [ -e "$OUT.pt" ] || { say "$(basename "$OUT")"; python "$HERE/rivals.py" "$1" "$2"; }
  done
}

at() {      # WORLD PROGRAM NETWORK LEVEL...: let a network drive at these alarm levels, or at the threshold of ABS
  local world=$1 program=$2 level
  export NETWORK=$3
  shift 3
  for s in 3 4 5; do
    export NETWORKS=$SAFETY/networks_seed$s.pt
    [ "$program" = "$SAFETY/drive.py" ] || NETWORKS=$(written "$world" "$NETWORK").pt
    for level in "$@"; do
      export LIMIT=$level
      [ "$level" = -0.05 ] || LIMIT=$(limit "$HERE" "$world" $s "$NETWORK" "$level")
      drive "$world-$level-$(file_name "$NETWORK")" "$program" "${ERRORS_IN[$world]}"
    done
  done
}

for network in "now original" "truth whole Adam" "now step Adam"; do at noisy "$SAFETY/drive.py" "$network" -0.05; done

learn noisy ours
python "$HERE/levels.py" noisy
for network in ours tracker; do at noisy "$MEMORY/estimate.py" "$network" "${LEVELS[@]}"; done

for network in "memory, imitates" "memory, whole"; do learn clear "$network"; done
python "$HERE/levels.py" clear
at clear "$MEMORY/estimate.py" tracker "${LEVELS[@]}"
for network in "memory, imitates" "memory, whole"; do at clear "$HERE/recall.py" "$network" "${LEVELS[@]}"; done

better=$(python "$HERE/verdict.py" | sed -n 's/^better memory network: //p')
learn noisy "$better"
python "$HERE/levels.py" noisy
at noisy "$HERE/recall.py" "$better" "${LEVELS[@]}"
for network in "now step Adam" "truth whole Adam"; do at noisy "$SAFETY/drive.py" "$network" "${LEVELS[@]}"; done
python "$HERE/verdict.py"
say "all done"
