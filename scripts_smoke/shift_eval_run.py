"""Phase 2F distribution-shift eval wrapper (frozen RA + frozen agile, deployment shift only).

Usage (shifted arm):
  SHIFT=s1_friction_grippy EVAL_SEED=21 timeout 400 python shift_eval_run.py \
      --task=go1_pos_rough --num_envs=1000 --headless \
      --load_run=08_12_12-57-10_baseline_agile_seed0 --checkpoint=3000 --testRA --seed=21

Sets torch/numpy seeds BEFORE importing testbed, then monkey-patches
task_registry.make_env to inject the deployment shift into env_cfg right before
env construction. testbed.py:make_env -> set_seed(env_cfg.seed) then seeds all
per-episode randomness from args.seed; passing --seed=<EVAL_SEED> therefore gives
genuinely independent replicate streams (unlike the seed-1 default). The trained
policy, RA, and recovery policies are loaded from disk unmodified.

Shift definitions (SHIFT env var):
  s1_friction_grippy  : friction_range = [1.0, 1.25] (RA trained at ~0 -> RA-OOD;
                        agile policy trained with [-0.2,1.25] -> in-distribution)
  s2_base_mass        : randomize_base_mass=True, added_mass_range=[2.0, 3.0] kg
                        (testbed forces mass randomization OFF everywhere -> mass is
                        invisible to both policy and RA obs -> unobserved shift)
  s6_obstacle_density : object_num 8 -> 12 (re-generates test_obj_pos with n_obj=12;
                        reset-time resampling uses object_num, so density holds across
                        the whole run; RA sees denser ray scene)
  s4_ray_noise        : noise.noise_level 0.0 -> 1.0 (repo config default,
                        go1_pos_config.py:175; testbed forces 0.0). add_noise=True +
                        ray2d.illusion=True -> ray block gets uniform noise
                        (2*rand-1)*0.2 plus hallucination; commands/vel remain clean,
                        so the 11-ray block is the RA's only noisy input
                        (policy trained with noise_level=1.0 -> in-distribution)
  s5_goal_distance    : commands.ranges.pos_1 [6.0,7.5] -> [9.0,11.0] m
                        (testbed sets [6,7.5]; goal distance drawn per reset;
                        use_polar=False -> pos_1 = goal x offset)
  iid                 : no shift applied (corrected IID with --seed independent
                        replicate streams)
"""
import os
import sys

import isaacgym  # noqa: F401  (must precede torch)

import numpy as np
import torch

seed = int(os.environ.get("EVAL_SEED", 0))
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)

LEGGED = "/home/kaveesh/New/experiments/ABS/repo/training/legged_gym"
sys.path.insert(0, os.path.join(LEGGED, "legged_gym", "scripts"))

import testbed  # noqa: E402  (must come after seeding)
from legged_gym.utils import task_registry  # noqa: E402

SHIFT = os.environ.get("SHIFT", "iid")
FRICTION_RANGE = {"s1_friction_grippy": [1.0, 1.25]}.get(SHIFT, None)
ADDED_MASS_RANGE = {"s2_base_mass": [2.0, 3.0]}.get(SHIFT, None)
OBSTACLE_NUM = {"s6_obstacle_density": 12}.get(SHIFT, None)
NOISE_LEVEL = {"s4_ray_noise": 1.0}.get(SHIFT, None)
GOAL_RANGE = {"s5_goal_distance": [9.0, 11.0]}.get(SHIFT, None)

orig_make_env = task_registry.make_env


def shifted_make_env(name, args=None, env_cfg=None):
    if FRICTION_RANGE is not None:
        env_cfg.domain_rand.friction_range = FRICTION_RANGE
        print("[SHIFT %s] friction_range -> %s" % (SHIFT, FRICTION_RANGE))
    if ADDED_MASS_RANGE is not None:
        env_cfg.domain_rand.randomize_base_mass = True
        env_cfg.domain_rand.added_mass_range = ADDED_MASS_RANGE
        print("[SHIFT %s] randomize_base_mass=True, added_mass_range -> %s"
              % (SHIFT, ADDED_MASS_RANGE))
    if OBSTACLE_NUM is not None:
        env_cfg.asset.object_num = OBSTACLE_NUM
        n_env = env_cfg.env.num_envs
        xmin, xmax, ymin, ymax = testbed.init_obst_xy[testbed.difficulty]
        pos = testbed.sample_obstacle_test(xmin, xmax, ymin, ymax, n_env, OBSTACLE_NUM)
        pos[pos == 0.] = 0.01
        too_near = (pos.norm(dim=1) < 1.1).unsqueeze(1)
        pos[:, 0:1, :] += too_near * torch.sign(pos[:, 0:1, :]) * 0.9
        pos[:, 1:, :] += too_near * torch.sign(pos[:, 1:, :]) * 0.9
        env_cfg.asset.test_obj_pos = pos
        print("[SHIFT %s] object_num -> %d (test_obj_pos regenerated %s)"
              % (SHIFT, OBSTACLE_NUM, tuple(pos.shape)))
    if NOISE_LEVEL is not None:
        env_cfg.noise.noise_level = NOISE_LEVEL
        print("[SHIFT %s] noise.noise_level -> %s" % (SHIFT, NOISE_LEVEL))
    if GOAL_RANGE is not None:
        env_cfg.commands.ranges.pos_1 = GOAL_RANGE
        print("[SHIFT %s] commands.ranges.pos_1 -> %s" % (SHIFT, GOAL_RANGE))
    return orig_make_env(name, args=args, env_cfg=env_cfg)


task_registry.make_env = shifted_make_env

args = testbed.get_args()
assert args.seed is not None, "--seed must be passed (independent replicate stream)"
print("SHIFT=%s EVAL_SEED=%d (shifted wrapper)" % (SHIFT, seed))
testbed.play(args)