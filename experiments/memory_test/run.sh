#!/usr/bin/env bash
# run.sh collect|learn|drive|still LEVEL: record steps to learn from and to judge, train the networks that use the past,
# let them drive at several alarm levels, and at one level where nothing moves. limits.json holds the alarm levels,
# drives.json the results. What is finished is kept.
source "$(dirname "$(realpath "$0")")/../common.sh"

# at SET PROGRAM FILE NETWORK ERRORS LEVEL...: let a network of this file drive at these alarm levels
at() {
  local set=$1 program=$2 errors=$5 level
  export NETWORKS=$3 NETWORK=$4
  shift 5
  for level in "$@"; do
    LIMIT=$(limit "$HERE" $s "$NETWORK" "$level")
    export LIMIT
    drive "$set-$level-$(file_name "$NETWORK")" "$program" "$errors"
  done
}

for s in 3 4 5; do
  students=$HERE/students_seed$s speeds=$HERE/speeds_seed$s networks=$SAFETY/networks_seed$s.pt
  export IN=$HERE/learn_seed$s JUDGE=$HERE/judge_seed$s TRUTH=$networks
  case $1 in
    collect)
      OUT=$JUDGE EVAL_SEED=71 STEPS=4002 NETWORKS=$networks simulate "$JUDGE.done" "$HERE/collect.py" --trainRA
      OUT=$IN EVAL_SEED=81 STEPS=21002 simulate "$IN.done" "$HERE/collect.py" --trainRA
      ;;
    learn)
      [ -e "$students.npz" ] || { say "students, policy $s"; OUT=$students python "$HERE/students.py"; }
      [ -e "$speeds.npz" ] || { say "speeds, policy $s"; OUT=$speeds python "$HERE/speeds.py"; }
      ;;
    drive)
      at drive "$HERE/estimate.py" "$speeds.pt" "estimated speeds" "$CLEAR" 5 3.5 2 1 0.5
      at drive "$HERE/estimate.py" "$speeds.pt" "estimated speeds, adapted" "$CLEAR" 5 2 1 0.5
      for network in "memory, chance" "present, chance" "memory, chance, clear rays"; do
        at drive "$HERE/remember.py" "$students.pt" "$network" "$CLEAR" 5 2 1 0.5
      done
      at drive "$SAFETY/drive.py" "$networks" "now step Adam" "$CLEAR" 5 2 1 0.5
      for network in "now original" "now step SGD"; do at drive "$SAFETY/drive.py" "$networks" "$network" "$CLEAR" 2 1 0.5; done
      for network in "past whole Adam" "truth whole Adam"; do at drive "$SAFETY/drive.py" "$networks" "$network" "$CLEAR" 1; done
      ;;
    still) at still "$HERE/estimate.py" "$speeds.pt" "estimated speeds" "$STILL" "$2" ;;
    *) echo "unknown step $1"; exit 1 ;;
  esac
done
case $1 in
  learn) python "$HERE/limits.py" ;;
  drive | still) python "$HERE/drives.py" ;;
esac
say "$1 done"
