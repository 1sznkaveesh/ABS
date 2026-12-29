# Sourced by every run.sh: the environment, the lock on the GPU and how one simulation is run.
set -euo pipefail
source "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/../scripts/env.sh"
HERE=$(dirname "$(realpath "$0")")
SAFETY=$ABS_ROOT/experiments/safety_test
MEMORY=$ABS_ROOT/experiments/memory_test
LOG=$ABS_ROOT/logs/$(basename "$HERE").log
lock_gpu

say() { echo "$(date '+%F %T') $*"; }

# errors DRIFT TURN NOISE MISSED SLOW DELAY SPEED MOVING: what goes wrong in a world, see error_test/errors.py.
# Shares of the distance, radians a metre, log2, share of obstacles, seconds, steps, metres a second, share of obstacles.
errors() {
  printf '{"drift": %s, "turn": %s, "noise": %s, "missed": %s, "slow": %s, "delay": %s, "speed": %s, "moving": %s}' "$@"
}
CLEAR=$(errors 0 0 0 0 0.5 0 1.34 0.25)      # a quarter of the obstacles walks, exact rays
NOISY=$(errors 0 0 0.18 0 0.5 3 1.34 0.25)   # the same, and the rays are wrong and late
STILL=$(errors 0 0 0 0 0.5 0 1.34 0)         # obstacles could walk, but none does

# simulate FILE PROGRAM [OPTION...]: the walking policy of seed $s in the simulator. FILE is what the program writes; if it is there, nothing runs.
simulate() {
  local file=$1 run
  shift
  [ -e "$file" ] && return
  say "$(basename "$file")"
  run=$(basename "$WALKING"/*_agile10k_seed"$s")
  (cd "$ABS_GYM" && python "$@" --task=go1_pos_rough --num_envs=1000 --headless --load_run="$run" --checkpoint=10000) > "$LOG" 2>&1 || true
  [ -e "$file" ] || { echo "failed, see $LOG"; exit 1; }
}

# drive NAME PROGRAM ERRORS: the full system on three sets of 1,000 maps, recorded as NAME_seedS_evalE.npz.
drive() {
  local e
  export SYSTEM=${SYSTEM:-original} ERRORS=$3 EPISODES=1000
  for e in 61 62 63; do
    export EVAL_SEED=$e RECORD_TO=$HERE/$1_seed${s}_eval$e.npz
    simulate "$RECORD_TO" "$2" --testRA
  done
}

# limit FOLDER KEY...: the value above which a network warns, from the limits.json of an experiment.
limit() {
  python -c 'import json, sys
found = json.load(open(sys.argv[1] + "/limits.json"))
for key in sys.argv[2:]: found = found[key]
print(found)' "$@"
}

# file_name NETWORK: "memory, chance" as memory_chance
file_name() { local name=${1//, /_}; echo "${name// /_}"; }
