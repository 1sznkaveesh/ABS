"""S5 failure-mode diagnostics: per-step logging of RA inputs/outputs (ANALYSIS ONLY).

Injects logging into testbed.play() at runtime (source re-exec, repo untouched):
  - ra_obs   (n,19) fp16, every step      (goal vector = cols 6:8, rays = 8:19)
  - v_pred   (n,)   fp16, every step
  - recovery (n,)   bool, every step      (v_pred > -twist_eps)
  - collision(n,)   bool, every step      (post-filter, same def as testbed)
  - goal_dist(n,)   fp16, every step
  - dones    (n,)   bool, every step

Saves stacked tensors to OUT_PATH. No model is trained or modified; the frozen
agile policy, frozen RA, and bundled recovery are loaded exactly as in the
official shift evals. Runs the full unmodified play() logic.

Usage:
  SHIFT=iid  EVAL_SEED=21 OUT=/tmp/opencode/diag_iid_s21.pt python s5_diag_run.py \
      --task=go1_pos_rough --num_envs=1000 --headless \
      --load_run=08_12_12-57-10_baseline_agile_seed0 --checkpoint=3000 --testRA --seed=21
"""
import inspect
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
RECOVERY_OFF = int(os.environ.get("RECOVERY_OFF", 0))
GOAL_RANGE = {"s5_goal_distance": [9.0, 11.0]}.get(SHIFT, None)

orig_make_env = task_registry.make_env


def shifted_make_env(name, args=None, env_cfg=None):
    if GOAL_RANGE is not None:
        env_cfg.commands.ranges.pos_1 = GOAL_RANGE
        print("[DIAG %s] commands.ranges.pos_1 -> %s" % (SHIFT, GOAL_RANGE))
    return orig_make_env(name, args=args, env_cfg=env_cfg)


task_registry.make_env = shifted_make_env

DIAG = {"ra_obs": [], "v_pred": [], "recovery": [], "collision": [], "goal_dist": [], "dones": []}

src = inspect.getsource(testbed.play)
if RECOVERY_OFF:
    # recovery-OFF: the switch is still EVALUATED (v_pred logged) but never acts.
    off_anchor = "            recovery = (v_pred > -twist_eps).squeeze(-1)\n"
    assert off_anchor in src, "recovery anchor missing"
    src = src.replace(off_anchor,
                      "            recovery = torch.zeros_like(v_pred).squeeze(-1).bool()  # RECOVERY_OFF\n")
    print("RECOVERY_OFF: recovery execution disabled (v_pred still evaluated+logged)")
anchors = [
    ("        ra_obs = torch.cat([env.base_lin_vel, env.base_ang_vel, obs[:,10:12], obs[:,-len(env.ray2d_obs[0]):]], dim=-1)\n",
     "DIAG['ra_obs'].append(ra_obs.detach().half().cpu())\n"),
    ("            v_pred = ra_vf(ra_obs)\n",
     "DIAG['v_pred'].append(v_pred.detach().half().cpu())\n"),
    ("            recovery = (v_pred > -twist_eps).squeeze(-1)\n",
     "DIAG['recovery'].append(recovery.detach().cpu())\n"),
    ("            recovery = torch.zeros_like(v_pred).squeeze(-1).bool()  # RECOVERY_OFF\n",
     "DIAG['recovery'].append(recovery.detach().cpu())\n"),
    ("        collision = torch.logical_and(collision, _near_obj)  # filter the weird collisions from simulator that cannot be explained\n",
     "DIAG['collision'].append(collision.detach().cpu())\n"),
    ("        distance_to_goal = torch.norm(last_position_targets[:,0:2] - last_root_states[:,0:2], dim=-1) # when done is true, new env root states and position targets are updated, so we need to use last ones\n",
     "DIAG['goal_dist'].append(distance_to_goal.detach().half().cpu())\n"),
    ("        where_done = torch.where(dones)[0]\n",
     "DIAG['dones'].append(dones.detach().cpu())\nDIAG['n_steps'] = i + 1\n"),
]
for anchor, inj in anchors:
    if anchor not in src:
        assert RECOVERY_OFF and "recovery = (v_pred > -twist_eps)" in anchor, \
            "anchor missing: %r" % anchor[:60]
        continue
    indent = anchor[: len(anchor) - len(anchor.lstrip())]
    inj_indented = inj.replace("\n", "\n" + indent)
    if inj_indented.endswith(indent):
        inj_indented = inj_indented[: -len(indent)]
    src = src.replace(anchor, anchor + indent + inj_indented)

ns = dict(testbed.__dict__)
ns["DIAG"] = DIAG
exec(compile(src, "<s5_diag_play>", "exec"), ns)

import signal  # noqa: E402

OUT = os.environ.get("OUT", "/tmp/opencode/diag.pt")


def _stack_safe(name, chunks):
    """Stack saved chunks into one tensor WITHOUT doubling resident memory
    (user-approved memory-safe checkpointing: the 16 GB box OOMs on the naive
    torch.stack of multi-GB pools; output format is identical to seed-0,
    i.e. torch.stack semantics with a new leading dimension)."""
    total = len(chunks)
    if total == 0:
        return torch.empty(0)
    out = torch.empty((total,) + tuple(chunks[0].shape), dtype=chunks[0].dtype)
    for i, c in enumerate(chunks):
        out[i].copy_(c)
        del c
    del chunks[:]
    return out


def _save_diag():
    d = {}
    for k, v in DIAG.items():
        d[k] = _stack_safe(k, v) if isinstance(v, list) else v
    torch.save(d, OUT)
    return d


def _save_and_exit(signum, frame):
    _save_diag()
    print("DIAG saved on SIGTERM:", OUT)
    os._exit(0)


signal.signal(signal.SIGTERM, _save_and_exit)

args = testbed.get_args()
assert args.seed is not None
print("DIAG SHIFT=%s EVAL_SEED=%d (analysis-only logging)" % (SHIFT, seed))
ns["play"](args)

_save_diag()
print("DIAG saved:", OUT, {k: (v.shape if isinstance(v, torch.Tensor) else 0) for k, v in DIAG.items()})