#!/usr/bin/env bash
# Train one part of ABS with the official code and settings, one seed after another. Finished seeds are skipped.
# Usage: train.sh walking|longer|recovery|safety SEED...
#   walking   4,000 iterations, as in the README of the official code
#   longer    the same runs continued to 10,000 iterations, as in the paper
#   recovery  1,000 iterations, then exported in the form the full system loads
#   safety    the reach-avoid network of the walking policy at 10,000 iterations
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ABS_GYM"
PYTHON=${PYTHON:-python}
REC=$ABS_ROOT/official/training/legged_gym/logs/go1_rec_rough

run_of() {      # FOLDER NAME ITERATION: the folder of the one finished run with this name
  local found
  found=$(ls "$1"/*_"$2"/model_"$3".pt 2> /dev/null) && [ "$(wc -l <<< "$found")" = 1 ] && basename "$(dirname "$found")"
}

train() { $PYTHON scripts/train.py --task="$1" --headless --seed="$s" --run_name="$2" "${@:3}"; }

walking() { train go1_pos_rough "agile_seed$s" --num_envs=1280 --max_iterations=4000; }

longer() {
  local run
  run=$(run_of "$WALKING" "agile_seed$s" 4000) &&
    train go1_pos_rough "agile10k_seed$s" --num_envs=1280 --resume --load_run="$run" --checkpoint=4000 --max_iterations=6000
}

recovery() {
  local run
  { run_of "$REC" "rec_seed$s" 1000 || train go1_rec_rough "rec_seed$s" --max_iterations=1000; } &&
    run=$(run_of "$REC" "rec_seed$s" 1000) &&
    $PYTHON scripts/play.py --task=go1_rec_rough --headless --load_run="$run" --checkpoint=1000
}

safety() {      # saves its best network while it runs, so ".finished" marks the end
  local run net
  run=$(run_of "$WALKING" "agile10k_seed$s" 10000) || return
  net=$WALKING/exported/RA/${run}model_10000_ra
  mkdir -p "$WALKING/exported/RA"
  rm -f "$net.pt"
  EVAL_SEED=$s $PYTHON "$SCRIPTS/testbed_seeded.py" --task=go1_pos_rough --headless --num_envs=1000 --load_run="$run" --checkpoint=10000 --trainRA &&
    [ -e "$net.pt" ] && touch "$net.finished"
}

finished() {
  case $part in
    walking) ls "$WALKING"/*_agile_seed"$s"/model_4000.pt ;;
    longer) ls "$WALKING"/*_agile10k_seed"$s"/model_10000.pt ;;
    recovery) ls "$REC"/exported/policies/*_rec_seed"$s"model_1000.pt ;;
    safety) ls "$WALKING"/exported/RA/*_agile10k_seed"$s"model_10000_ra.finished ;;
  esac
} > /dev/null 2>&1

say() { echo "$(date '+%F %T') $part seed $s $*"; }

part=${1:-}
case $part in walking | longer | recovery | safety) shift ;; *) echo "usage: train.sh walking|longer|recovery|safety SEED..."; exit 1 ;; esac
lock_gpu
for s in "$@"; do
  if finished; then say "is already finished"; continue; fi
  say "started"
  $part > "$ABS_ROOT/logs/${part}_seed$s.log" 2>&1 || true
  if finished; then say "done"; else say "failed, see logs/${part}_seed$s.log"; exit 1; fi
done
