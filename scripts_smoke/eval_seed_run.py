"""Seeded agile-only eval wrapper (validation/test streams).

Sets torch/numpy seeds BEFORE importing testbed env/play so per-episode randomness
(goal commands, obstacle layouts via uniform_ on cuda, timer) is reproducible per
EVAL_SEED, without modifying repo code. Retains the unmodified testbed behavior.

Usage:
  EVAL_SEED=<int> python eval_seed_run.py --task=go1_pos_rough --num_envs=1000 --headless \
      --load_run=<ts>_baseline_agile_seed<S> --checkpoint=<K>
"""
import os
import sys

import isaacgym  # noqa: F401  (must precede torch)

import numpy as np
import torch

seed = int(os.environ["EVAL_SEED"])
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)

LEGGED = "/home/kaveesh/New/experiments/ABS/repo/training/legged_gym"
sys.path.insert(0, os.path.join(LEGGED, "legged_gym", "scripts"))

import testbed  # noqa: E402  (must come after seeding)

args = testbed.get_args()
print("EVAL_SEED=%d (seeded wrapper)" % seed)
testbed.play(args)