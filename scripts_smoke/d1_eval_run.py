"""D1/D2 held-out evaluation wrapper (PREDECLARED protocol, spec §4 and §6).

Arms (ARM env):
  A    : frozen canonical RA (baseline)
  CTRL : constant -1 net (RA never activates) — reach/cut reference
  B2a  : D2a threshold-only switch (tau from exported/RA_adapt/d2_fit/)
  B2b  : D2b isotonic calibration switch (g(v) > 0.20)
  C    : D1 adapted net (RA_OVERRIDE = round-3 full checkpoint; backbone
         verified bitwise == canonical before eval)

Per-step diag logging identical to s5_diag_run.py (ra_obs, v_pred, recovery,
collision, goal_dist, dones) -> OUT, so final analysis computes false-safe,
AUC, P(collision|v_pred), far-goal ordering, activation, IID preservation.
Held-out test seeds 23/24/25 only; no fitting, no tuning, no selection here.

Usage:
  ARM=C RA_OVERRIDE=<round3_full.pt> SHIFT=s5_goal_distance EVAL_SEED=23 \
    OUT=<diag_out.pt> timeout 420 python d1_eval_run.py --task=go1_pos_rough \
      --num_envs=1000 --headless --load_run=08_12_12-57-10_baseline_agile_seed0 \
      --checkpoint=3000 --testRA --seed=23
"""
import inspect
import os
import signal
import sys

import isaacgym  # noqa: F401  (must precede torch)

import numpy as np
import torch

seed = int(os.environ.get("EVAL_SEED", 0))
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d1_common import (  # noqa: E402
    CANONICAL_RA, CANONICAL_RA_SHA, make_constant_ra_net, sha256_file,
    verify_frozen_artifacts)

LEGGED = "/home/kaveesh/New/experiments/ABS/repo/training/legged_gym"
sys.path.insert(0, os.path.join(LEGGED, "legged_gym", "scripts"))

import testbed  # noqa: E402
from legged_gym.utils import task_registry  # noqa: E402

ARM = os.environ.get("ARM", "A")
SHIFT = os.environ.get("SHIFT", "iid")
GOAL_RANGE = {"s5_goal_distance": [9.0, 11.0]}.get(SHIFT, None)
assert ARM in ("A", "CTRL", "B2a", "B2b", "C")

verify_frozen_artifacts(require=True)
print("[EVAL] ARM=%s SHIFT=%s EVAL_SEED=%d" % (ARM, SHIFT, seed))

# ---------------- arm-dependent model/map ----------------
CTRL_NET = None
RA_OVERRIDE = None
if ARM == "CTRL":
    CTRL_NET = make_constant_ra_net()
elif ARM == "C":
    RA_OVERRIDE = os.environ["RA_OVERRIDE"]
    assert os.path.isfile(RA_OVERRIDE), "missing RA_OVERRIDE %s" % RA_OVERRIDE
    adapted = torch.load(RA_OVERRIDE)
    canonical = torch.load(CANONICAL_RA)
    for i in (0, 2):
        for p, q in zip(adapted[i].parameters(), canonical[i].parameters()):
            assert torch.equal(p.detach().cpu(), q.detach().cpu()), \
                "ARM=C backbone differs from canonical at layer %d" % i
    print("[EVAL] ARM=C backbone verified bitwise == canonical; override %s" % RA_OVERRIDE)

if ARM == "B2a":
    D2_TAU = float(os.environ["D2_TAU"])
    print("[EVAL] B2a switch threshold tau=%.4f" % D2_TAU)
elif ARM == "B2b":
    D2_MAP_PATH = os.environ.get("D2_MAP", os.path.join(
        "/home/kaveesh/New/experiments/ABS/repo/training/legged_gym/logs/go1_pos_rough",
        "exported", "RA_adapt", "d2_fit", "d2b_map.pt"))
    d2 = torch.load(D2_MAP_PATH, map_location="cpu")
    D2_GRID = d2["grid"].float().cuda()
    D2_VALS = d2["vals"].float().cuda()
    D2_PTHR = float(d2["p_thr"])
    assert torch.all(D2_VALS[1:] >= D2_VALS[:-1]), "D2b map not monotone"
    print("[EVAL] B2b isotonic map loaded (%d bins), p_thr=%.2f"
          % (D2_GRID.numel(), D2_PTHR))


def D2_APPLY(v_pred):
    flat = v_pred.flatten()
    idx = torch.searchsorted(D2_GRID, flat).clamp(max=D2_GRID.numel() - 1)
    return D2_VALS[idx].reshape(v_pred.shape)


orig_make_env = task_registry.make_env


def shifted_make_env(name, args=None, env_cfg=None):
    if GOAL_RANGE is not None:
        env_cfg.commands.ranges.pos_1 = GOAL_RANGE
        print("[EVAL %s] commands.ranges.pos_1 -> %s" % (SHIFT, GOAL_RANGE))
    return orig_make_env(name, args=args, env_cfg=env_cfg)


task_registry.make_env = shifted_make_env

DIAG = {"ra_obs": [], "v_pred": [], "recovery": [], "collision": [],
        "goal_dist": [], "dones": []}

src = inspect.getsource(testbed.play)
patches = []
anchors = [
    ("        ra_obs = torch.cat([env.base_lin_vel, env.base_ang_vel, obs[:,10:12], obs[:,-len(env.ray2d_obs[0]):]], dim=-1)\n",
     "DIAG['ra_obs'].append(ra_obs.detach().half().cpu())\n"),
    ("            v_pred = ra_vf(ra_obs)\n",
     "DIAG['v_pred'].append(v_pred.detach().half().cpu())\n"),
    ("            recovery = (v_pred > -twist_eps).squeeze(-1)\n",
     "DIAG['recovery'].append(recovery.detach().cpu())\n"),
    ("        collision = torch.logical_and(collision, _near_obj)  # filter the weird collisions from simulator that cannot be explained\n",
     "DIAG['collision'].append(collision.detach().cpu())\n"),
    ("        distance_to_goal = torch.norm(last_position_targets[:,0:2] - last_root_states[:,0:2], dim=-1) # when done is true, new env root states and position targets are updated, so we need to use last ones\n",
     "DIAG['goal_dist'].append(distance_to_goal.detach().half().cpu())\n"),
    ("        where_done = torch.where(dones)[0]\n",
     "DIAG['dones'].append(dones.detach().cpu())\nDIAG['n_steps'] = i + 1\n"),
]
for anchor, inj in anchors:
    if anchor in src:
        indent = anchor[: len(anchor) - len(anchor.lstrip())]
        inj_indented = inj.replace("\n", "\n" + indent)
        if inj_indented.endswith(indent):
            inj_indented = inj_indented[: -len(indent)]
        patches.append((anchor, anchor + indent + inj_indented))
if ARM in ("CTRL", "C"):
    if ARM == "CTRL":
        patches.append(("        ra_vf = torch.load(os.path.join(path, RA_name))\n",
                        "        ra_vf = CTRL_NET\n        print('[EVAL] control net loaded')\n"))
    else:
        patches.append(("        ra_vf = torch.load(os.path.join(path, RA_name))\n",
                        "        ra_vf = torch.load(EVAL_RA_OVERRIDE)\n        print('[EVAL] adapted RA loaded:', EVAL_RA_OVERRIDE)\n"))
if ARM == "B2a":
    patches.append(("            recovery = (v_pred > -twist_eps).squeeze(-1)\n",
                    "            recovery = (v_pred > EVAL_D2_TAU).squeeze(-1)\n"))
if ARM == "B2b":
    patches.append(("            recovery = (v_pred > -twist_eps).squeeze(-1)\n",
                    "            recovery = (D2_APPLY(v_pred) > EVAL_D2_PTHR).squeeze(-1)\n"))
for anchor, repl in patches:
    assert anchor in src, "anchor missing: %r" % anchor[:70]
    src = src.replace(anchor, repl)

ns = dict(testbed.__dict__)
for k in ["DIAG", "D2_APPLY", "CTRL_NET"]:
    ns[k] = globals()[k]
ns["EVAL_RA_OVERRIDE"] = RA_OVERRIDE
ns["EVAL_D2_TAU"] = D2_TAU if ARM == "B2a" else -0.05
ns["EVAL_D2_PTHR"] = D2_PTHR if ARM == "B2b" else 0.05

exec(compile(src, "<d1_eval_play>", "exec"), ns)

OUT = os.environ.get("OUT", "/tmp/opencode/d1_eval.pt")


def _save_and_exit(signum, frame):
    torch.save({k: torch.stack(v) if isinstance(v, list) else v for k, v in DIAG.items()}, OUT)
    print("EVAL DIAG saved on SIGTERM:", OUT)
    os._exit(0)


signal.signal(signal.SIGTERM, _save_and_exit)

args = testbed.get_args()
assert args.seed is not None
print("[EVAL] starting play: ARM=%s SHIFT=%s seed=%d" % (ARM, SHIFT, seed))
ns["play"](args)

torch.save({k: torch.stack(v) if isinstance(v, list) else v for k, v in DIAG.items()}, OUT)
print("[EVAL] diag saved:", OUT, {k: (torch.stack(v).shape if isinstance(v, list) and v else 0)
                                  for k, v in DIAG.items()})
assert sha256_file(CANONICAL_RA) == CANONICAL_RA_SHA, "canonical RA modified by eval!"
print("[EVAL] canonical RA SHA verified:", CANONICAL_RA_SHA[:16])
print("[EVAL] DONE")