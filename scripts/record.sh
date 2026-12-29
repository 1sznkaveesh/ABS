#!/usr/bin/env bash
# Record 10,000 episodes of the full system for each walking policy, then describe those that ran out of time.
# Results in results/timeouts. Seed 41 is used by no test.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ABS_GYM"
PYTHON=${PYTHON:-python}
OUT=$ABS_ROOT/results/timeouts
mkdir -p "$OUT"
lock_gpu
for s in 3 4 5; do
  [ -e "$OUT/seed$s.npz" ] && continue
  run=$(basename "$WALKING"/*_agile10k_seed"$s")
  echo "$(date '+%F %T') recording seed $s"
  EVAL_SEED=41 RECORD_TO=$OUT/seed$s.npz $PYTHON "$SCRIPTS/record_episodes.py" --task=go1_pos_rough --num_envs=1000 --headless --testRA --load_run="$run" --checkpoint=10000 > "$ABS_ROOT/logs/record_seed$s.log" 2>&1 ||
    { echo "$(date '+%F %T') recording seed $s failed, see logs/record_seed$s.log"; exit 1; }
done
$PYTHON "$SCRIPTS/timeouts.py" "$OUT"
echo "$(date '+%F %T') recording done"
