"""Final decisive experiment - eval wrapper (PREDECLARED: docs/PROJECT_ENDGAME_ROADMAP.md §6).

Arms (ARM x RULE):
  ARM=A : frozen canonical RA (baseline)
  ARM=C : O/O adapted head (RA_OVERRIDE = d1_off_l1e-3_s21 round-3 full;
          backbone verified bitwise == canonical before eval)
  RULE=base : per-step recovery switch (v_pred > -twist_eps), unchanged
  RULE=tau  : per-step threshold switch (v_pred > D2_TAU)   [Arm 1]
  RULE=latch: episode-level latch (v_pred > -twist_eps); once recovery
              activates, it remains active until the episode resets  [Arms 2,3]

Evaluation protocol identical to d1_eval_run.py: ARM=C, num_envs=1000, held-out
seeds 23/24/25, shift via commands.ranges.pos_1 (S5: [9,11]), 420s SIGTERM-save
corpus depth, identical DIAG schema (ra_obs, v_pred, recovery, collision,
goal_dist, dones) -> OUT, so final analysis reuses identical metric code.

Latch semantics (implemented as eval-time patches on the play loop only):
  used_recovery[t] = v_based[t] | latched[t]          (activation)
  latched[t+1]     = used_recovery[t] & ~dones[t]     (clear on episode reset)
No model is trained; no target/replay/architecture/baseline change.

Usage:
  ARM=C RULE=tau D2_TAU=-0.1384 RA_OVERRIDE=<oo_round3_full.pt> \
    SHIFT=s5_goal_distance EVAL_SEED=23 OUT=<eval/Ctau_s5_goal_distance_s23.pt> \
    timeout 420 python d1_decision_eval_run.py --task=go1_pos_rough \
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
    CANONICAL_RA, CANONICAL_RA_SHA, sha256_file, verify_frozen_artifacts)

LEGGED = "/home/kaveesh/New/experiments/ABS/repo/training/legged_gym"
sys.path.insert(0, os.path.join(LEGGED, "legged_gym", "scripts"))

import testbed  # noqa: E402
from legged_gym.utils import task_registry  # noqa: E402

ARM = os.environ.get("ARM", "A")
RULE = os.environ.get("RULE", "base")
SHIFT = os.environ.get("SHIFT", "iid")
GOAL_RANGE = {"s5_goal_distance": [9.0, 11.0]}.get(SHIFT, None)
assert ARM in ("A", "C")
assert RULE in ("base", "tau", "latch")

verify_frozen_artifacts(require=True)
print("[DEC-EVAL] ARM=%s RULE=%s SHIFT=%s EVAL_SEED=%d" % (ARM, RULE, SHIFT, seed))

# ---------------- arm-dependent model ----------------
RA_OVERRIDE = None
if ARM == "C":
    RA_OVERRIDE = os.environ["RA_OVERRIDE"]
    assert os.path.isfile(RA_OVERRIDE), "missing RA_OVERRIDE %s" % RA_OVERRIDE
    adapted = torch.load(RA_OVERRIDE)
    canonical = torch.load(CANONICAL_RA)
    for i in (0, 2):
        for p, q in zip(adapted[i].parameters(), canonical[i].parameters()):
            assert torch.equal(p.detach().cpu(), q.detach().cpu()), \
                "ARM=C backbone differs from canonical at layer %d" % i
    print("[DEC-EVAL] ARM=C backbone verified bitwise == canonical; override %s" % RA_OVERRIDE)

D2_TAU = float(os.environ.get("D2_TAU", "-0.05"))
if RULE == "tau":
    print("[DEC-EVAL] tau switch threshold D2_TAU=%.4f" % D2_TAU)

orig_make_env = task_registry.make_env


def shifted_make_env(name, args=None, env_cfg=None):
    if GOAL_RANGE is not None:
        env_cfg.commands.ranges.pos_1 = GOAL_RANGE
        print("[DEC-EVAL %s] commands.ranges.pos_1 -> %s" % (SHIFT, GOAL_RANGE))
    return orig_make_env(name, args=args, env_cfg=env_cfg)


task_registry.make_env = shifted_make_env

DIAG = {"ra_obs": [], "v_pred": [], "recovery": [], "collision": [],
        "goal_dist": [], "dones": []}

REC_LINE = "            recovery = (v_pred > -twist_eps).squeeze(-1)\n"
WHERE_DONE_LINE = "        where_done = torch.where(dones)[0]\n"

src = inspect.getsource(testbed.play)
patches = []
anchors = [
    ("        ra_obs = torch.cat([env.base_lin_vel, env.base_ang_vel, obs[:,10:12], obs[:,-len(env.ray2d_obs[0]):]], dim=-1)\n",
     "DIAG['ra_obs'].append(ra_obs.detach().half().cpu())\n"),
    ("            v_pred = ra_vf(ra_obs)\n",
     "DIAG['v_pred'].append(v_pred.detach().half().cpu())\n"),
    ("        collision = torch.logical_and(collision, _near_obj)  # filter the weird collisions from simulator that cannot be explained\n",
     "DIAG['collision'].append(collision.detach().cpu())\n"),
    ("        distance_to_goal = torch.norm(last_position_targets[:,0:2] - last_root_states[:,0:2], dim=-1) # when done is true, new env root states and position targets are updated, so we need to use last ones\n",
     "DIAG['goal_dist'].append(distance_to_goal.detach().half().cpu())\n"),
]
if RULE == "base":
    anchors.append((REC_LINE, "DIAG['recovery'].append(recovery.detach().cpu())\n"))
    anchors.append((WHERE_DONE_LINE,
                    "DIAG['dones'].append(dones.detach().cpu())\nDIAG['n_steps'] = i + 1\n"))
elif RULE == "tau":
    anchors.append((REC_LINE,
                    "recovery = (v_pred > EVAL_D2_TAU).squeeze(-1)\n"
                    "DIAG['recovery'].append(recovery.detach().cpu())\n"))
    anchors.append((WHERE_DONE_LINE,
                    "DIAG['dones'].append(dones.detach().cpu())\nDIAG['n_steps'] = i + 1\n"))
else:  # latch
    anchors.append((REC_LINE,
                    "recovery = recovery | LATCH_STATE\n"
                    "DIAG['recovery'].append(recovery.detach().cpu())\n"))
    anchors.append((WHERE_DONE_LINE,
                    "DIAG['dones'].append(dones.detach().cpu())\nDIAG['n_steps'] = i + 1\n"
                    "LATCH_STATE = (LATCH_STATE | recovery) & ~dones\n"))
for anchor, inj in anchors:
    if anchor in src:
        indent = anchor[: len(anchor) - len(anchor.lstrip())]
        inj_indented = inj.replace("\n", "\n" + indent)
        if inj_indented.endswith(indent):
            inj_indented = inj_indented[: -len(indent)]
        patches.append((anchor, anchor + indent + inj_indented))
if RULE == "latch":
    patches.append(("        current_recovery_status = torch.zeros(env.num_envs).to(env.device).bool()\n",
                    "        current_recovery_status = torch.zeros(env.num_envs).to(env.device).bool()\n"
                    "        LATCH_STATE = torch.zeros(env.num_envs).to(env.device).bool()\n"))
if ARM == "C":
    patches.append(("        ra_vf = torch.load(os.path.join(path, RA_name))\n",
                    "        ra_vf = torch.load(EVAL_RA_OVERRIDE)\n"
                    "        print('[DEC-EVAL] adapted RA loaded:', EVAL_RA_OVERRIDE)\n"))
for anchor, repl in patches:
    assert anchor in src, "anchor missing: %r" % anchor[:70]
    src = src.replace(anchor, repl)

ns = dict(testbed.__dict__)
for k in ["DIAG"]:
    ns[k] = globals()[k]
ns["EVAL_RA_OVERRIDE"] = RA_OVERRIDE
ns["EVAL_D2_TAU"] = D2_TAU if RULE == "tau" else -0.05

exec(compile(src, "<d1_decision_eval_play>", "exec"), ns)

if os.environ.get("DRY_RUN", "0") == "1":
    print("[DEC-EVAL] DRY_RUN: patched play compiled OK; anchors:",
          [a[:50] for a, _ in patches])
    sys.exit(0)

OUT = os.environ.get("OUT", "/tmp/opencode/d1_decision_eval.pt")


def _save_and_exit(signum, frame):
    torch.save({k: torch.stack(v) if isinstance(v, list) else v for k, v in DIAG.items()}, OUT)
    print("DEC-EVAL DIAG saved on SIGTERM:", OUT)
    os._exit(0)


signal.signal(signal.SIGTERM, _save_and_exit)

args = testbed.get_args()
assert args.seed is not None
print("[DEC-EVAL] starting play: ARM=%s RULE=%s SHIFT=%s seed=%d"
      % (ARM, RULE, SHIFT, seed))
ns["play"](args)

torch.save({k: torch.stack(v) if isinstance(v, list) else v for k, v in DIAG.items()}, OUT)
print("[DEC-EVAL] diag saved:", OUT, {k: (torch.stack(v).shape if isinstance(v, list) and v else 0)
                                      for k, v in DIAG.items()})
assert sha256_file(CANONICAL_RA) == CANONICAL_RA_SHA, "canonical RA modified by eval!"
print("[DEC-EVAL] canonical RA SHA verified:", CANONICAL_RA_SHA[:16])
print("[DEC-EVAL] DONE")