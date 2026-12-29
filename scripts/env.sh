# Source this before running anything. ABS_ENV is the folder of the conda environment, if it is not the one below.
export SCRIPTS=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
export ABS_ROOT=${ABS_ROOT:-$(dirname "$SCRIPTS")}
export ABS_ENV=${ABS_ENV:-$HOME/miniconda3/envs/abs}
export ABS_GYM=$ABS_ROOT/official/training/legged_gym/legged_gym
export WALKING=$ABS_ROOT/official/training/legged_gym/logs/go1_pos_rough
export PATH=$ABS_ENV/bin:$PATH
export LD_LIBRARY_PATH=$ABS_ENV/lib:${LD_LIBRARY_PATH:-}      # Isaac Gym needs libpython3.8 from here
export PYTHONPATH=$SCRIPTS$(printf ':%s' "$ABS_ROOT"/experiments/*_test)      # the experiments use each other's modules
export PYTHONUNBUFFERED=1

# lock_gpu: Isaac Gym crashes when two simulations run at once
lock_gpu() {
  mkdir -p "$ABS_ROOT/logs"
  exec 9> "$ABS_ROOT/logs/gpu.lock"
  flock -w 10 9 || { echo "another simulation is using the GPU"; return 1; }
}
