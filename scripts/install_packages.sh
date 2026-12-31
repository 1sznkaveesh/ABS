#!/usr/bin/env bash
# Install Isaac Gym and the official ABS packages in editable mode.
# --no-deps: PyPI has unrelated packages with the same names.
set -euo pipefail
source "$(dirname "$0")/env.sh"
for p in isaacgym/python official/training/rsl_rl official/training/legged_gym; do
  python -m pip install -q --no-deps -e "$ABS_ROOT/$p"
done
python -m pip list 2>/dev/null | grep -iE '^(isaacgym|rsl|legged|torch|torchvision|numpy|scipy|tensorboard|setuptools) '
