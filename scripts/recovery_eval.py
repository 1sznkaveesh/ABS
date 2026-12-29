"""Test one recovery policy in the official recovery environment. Same robots, terrain, starts and commands for
every policy with the same --eval_seed.
Usage: recovery_eval.py --policy official|RUN_FOLDER --out FILE.json --eval_seed N --task go1_rec_rough
--num_envs 1000 --headless
"""

import json, os, sys, time


def take(name):
    i = sys.argv.index(name)
    v = sys.argv[i + 1]
    del sys.argv[i : i + 2]
    return v


POLICY, OUT, SEED, EPISODES = take("--policy"), take("--out"), int(take("--eval_seed")), 10  # episodes of each robot
import isaacgym  # noqa: F401  must come before torch
import torch
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.utils import get_args, task_registry
from recovery_score import RecoveryScore

args = get_args()
args.seed = SEED
start = time.time()
cfg, train_cfg = task_registry.get_cfgs(args.task)
env, cfg = task_registry.make_env(args.task, args=args, env_cfg=cfg)
n = env.num_envs
env.cfg.terrain.curriculum = False  # robots keep their place: evenly over all kinds and levels
column = torch.arange(n, device=env.device) * cfg.terrain.num_cols // n
level = torch.arange(n, device=env.device) % cfg.terrain.num_rows
env.terrain_types[:] = column
env.terrain_levels[:] = level
env.env_origins[:] = env.terrain_origins[level, column]
if POLICY == "official":
    path = os.path.join(LEGGED_GYM_ROOT_DIR, "resources/policy/recover_v4_twist.pt")
    policy = torch.jit.load(path, map_location=env.device)
else:
    args.load_run, args.checkpoint, train_cfg.runner.resume = POLICY, args.checkpoint or 1000, True
    runner, _ = task_registry.make_alg_runner(env, name=args.task, args=args, train_cfg=train_cfg)
    policy = runner.get_inference_policy(env.device)
    path = task_registry.loaded_policy_path
torch.manual_seed(SEED)  # loading a policy uses random numbers, so start every policy from the same state
heights, t = torch.tensor(env.terrain.heightsamples * cfg.terrain.vertical_scale, device=env.device), cfg.terrain


def under_ground():
    i = ((env.root_states[:, :2] + t.border_size) / t.horizontal_scale).long()
    return (
        env.root_states[:, 2]
        < heights[i[:, 0].clip(0, heights.shape[0] - 1), i[:, 1].clip(0, heights.shape[1] - 1)] - 0.1
    )


sank = torch.zeros(n, dtype=torch.bool, device=env.device)
score, limit = RecoveryScore(n, EPISODES, tail=round(0.5 / env.dt)), EPISODES * (int(env.max_episode_length) + 5)
with torch.inference_mode():
    obs, _ = env.reset()
    for _ in range(limit):
        obs, _, _, done, _ = env.step(policy(obs))
        v, c = env.base_lin_vel, env.commands
        speed = torch.sqrt(
            (v[:, 0] - c[:, 0]).clip(min=0.0) ** 2 + (v[:, 1] - c[:, 1]) ** 2
        )  # as in _reward_walkback: faster backwards is not an error
        yaw = (env.base_ang_vel[:, 2] - c[:, 2]).abs()
        score.update(done.bool().cpu().numpy(), env.time_out_buf.cpu().numpy(), speed.cpu().numpy(), yaw.cpu().numpy())
        sank |= under_ground() & ~done.bool()
        if score.finished:
            break
if not score.finished:
    sys.exit(f"only {score.counted.sum()} of {n * EPISODES} episodes finished")
if sank.sum() > 0.01 * n:
    sys.exit(f"NOT VALID: {int(sank.sum())} of {n} robots went through the ground, no result written")
result = {
    "policy": POLICY,
    "file": path,
    "eval_seed": SEED,
    "robots": n,
    "went_through_ground": int(sank.sum()),
    **score.result(),
    "seconds": round(time.time() - start),
}
with open(OUT + ".tmp", "w") as f:
    json.dump(result, f, indent=1)
os.replace(OUT + ".tmp", OUT)
print("RESULT", json.dumps(result), flush=True)
os._exit(0)  # Isaac Gym can crash while closing, after the result is saved
