"""D1 online RA adaptation run (PREDECLARED: ONLINE_RA_EXPERIMENT_SPEC.md §2).

Source re-exec of testbed.play() (repo untouched) with the declared patches:
  - backbone (layers 0,2) frozen; head (layer 4, 65 params) trainable
  - optimizer = SGD over head only, lr 0.002, momentum 0
  - official online queue loss (byte-faithful) + replay batch 200 (1:1) + L2
    toward the canonical offline head (lambda)
  - deployment-like rollouts: difficulty=2, sample_obstacle_test per reset,
    eval friction range, S5 goal range U[9,11] (adaptation region)
  - rounds of D1_ROUND_STEPS env steps; update every 20 steps after queue
    warm-up; round checkpoints + manifests under exported/RA_adapt/<tag>/
  - canonical RA never written (auto-save disabled; SHA guarded)

Usage:
  ADAPT_SEED=21 ROUND=1 LAMBDA=1e-3 ROUND_STEPS=45000 RUN_TAG=d1_l1e-3_s21 \
    python d1_adapt_run.py --task=go1_pos_rough --num_envs=1000 --headless \
      --load_run=08_12_12-57-10_baseline_agile_seed0 --checkpoint=3000 \
      --trainRA --testRA --seed=21
"""
import inspect
import json
import os
import signal
import sys

import isaacgym  # noqa: F401  (must precede torch)

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d1_common import (  # noqa: E402
    ADAPT_ROOT, AGILE, CANONICAL_RA, CANONICAL_RA_SHA, RECOVERY, sha256_file,
    verify_frozen_artifacts, freeze_head_only, head_only_optimizer,
    ra_batch_loss, ra_batch_loss_h, ra_batch_loss_a,
    save_checkpoint, rollback_canonical)

SEED = int(os.environ.get("ADAPT_SEED", 21))
ROUND = int(os.environ.get("ROUND", 1))
LAMBDA = float(os.environ.get("LAMBDA", 1e-3))
ROUND_STEPS = int(os.environ.get("ROUND_STEPS", 45000))
NUM_ENVS = int(os.environ.get("NUM_ENVS", 1000))
RUN_TAG = os.environ.get("RUN_TAG", "d1_l1e-3_s%d" % SEED)
SANITY = int(os.environ.get("SANITY", 0))
RECOVERY_OFF = int(os.environ.get("RECOVERY_OFF", 0))
TARGET_MODE = os.environ.get("TARGET_MODE", "canonical")
assert TARGET_MODE in ("canonical", "H", "A"), \
    "TARGET_MODE must be canonical|H|A, got %r" % TARGET_MODE
_DATA_ROOT = os.environ.get("DATA_ROOT", "/home/kaveesh/New/experiments/ABS/data_s5_diag")
REPLAY_PATH = os.environ.get(
    "REPLAY_PATH",
    os.path.join(_DATA_ROOT, "replay_iid_2m_off.pt" if int(os.environ.get("RECOVERY_OFF", 0))
                 else "replay_iid_2m.pt"))
PROBE_IID = os.environ.get("PROBE_IID", os.path.join(_DATA_ROOT, "diag_iid_s21.pt"))
PROBE_S5 = os.environ.get("PROBE_S5", os.path.join(_DATA_ROOT, "diag_s5_s21.pt"))

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)

LEGGED = "/home/kaveesh/New/experiments/ABS/repo/training/legged_gym"
sys.path.insert(0, os.path.join(LEGGED, "legged_gym", "scripts"))

import testbed  # noqa: E402
from legged_gym.utils import task_registry  # noqa: E402

GOAL_RANGE = [9.0, 11.0]
orig_make_env = task_registry.make_env


def shifted_make_env(name, args=None, env_cfg=None):
    env_cfg.commands.ranges.pos_1 = GOAL_RANGE
    print("[D1] commands.ranges.pos_1 -> %s (adaptation region)" % GOAL_RANGE)
    return orig_make_env(name, args=args, env_cfg=env_cfg)


task_registry.make_env = shifted_make_env

# ---------------- frozen-artifact guards ----------------
checks = verify_frozen_artifacts(require=True)
print("[D1] frozen SHAs ok:", {k: v[:12] for k, v in checks.items()})
OUT_DIR = os.path.join(ADAPT_ROOT, RUN_TAG)
os.makedirs(OUT_DIR, exist_ok=True)
backup = os.path.join(OUT_DIR, "canonical_ra_backup.pt")
if not os.path.isfile(backup):
    import shutil
    shutil.copyfile(CANONICAL_RA, backup)
    assert sha256_file(backup) == CANONICAL_RA_SHA

# ---------------- load state ----------------
if ROUND == 1:
    LOAD_RA = CANONICAL_RA
else:
    prev = os.path.join(OUT_DIR, "%s_round%d_full.pt" % (RUN_TAG, ROUND - 1))
    assert os.path.isfile(prev), "missing previous round ckpt: %s" % prev
    LOAD_RA = prev
    print("[D1] resuming round %d from %s" % (ROUND, LOAD_RA))

head0_net = torch.load(CANONICAL_RA)
head0_w = head0_net[4].weight.detach().clone()
head0_b = head0_net[4].bias.detach().clone()

# ---------------- frozen prior for target candidates H / A ----------------
FROZEN_RA = torch.load(CANONICAL_RA)
for p in FROZEN_RA.parameters():
    p.requires_grad_(False)
FROZEN_RA.eval()
assert sha256_file(CANONICAL_RA) == CANONICAL_RA_SHA
if TARGET_MODE != "canonical":
    print("[D1] TARGET_MODE=%s: frozen prior = canonical RA (requires_grad False)" % TARGET_MODE)


def D1_TARGET_MODIFY(t_can, s_old_batch):
    """Apply the selected target formulation to a canonical-backup tensor:
      canonical -> identity (no-op)
      H         -> max{ t_can, V_frozen(s_old) }
      A         -> 0.5*t_can + 0.5*V_frozen(s_old)
    t_can: (batch,) no-grad tensor; s_old_batch: (batch, 19) at target-time t."""
    if TARGET_MODE == "canonical":
        return t_can
    with torch.no_grad():
        v_frozen = FROZEN_RA(s_old_batch).squeeze(-1)
    if TARGET_MODE == "H":
        return torch.maximum(t_can, v_frozen)
    return 0.5 * t_can + 0.5 * v_frozen

# ---------------- replay buffer ----------------
buf = torch.load(REPLAY_PATH, map_location="cuda")
N_REPLAY = buf["order"].numel()
assert N_REPLAY == 2_000_000, "replay buffer must be 2M tuples, got %d" % N_REPLAY
replay_pos = {"pos": 0}


def replay_batch():
    idx = buf["order"][(replay_pos["pos"] + torch.arange(200)) % N_REPLAY]
    replay_pos["pos"] = (replay_pos["pos"] + 200) % N_REPLAY
    return (buf["s_old"][idx], buf["s_new"][idx], buf["l"][idx],
            buf["g_hs"][idx], buf["done"][idx])


# ---------------- probe set for output-distribution check ----------------
probe_ra = []
for p in (PROBE_IID, PROBE_S5):
    d = torch.load(p, map_location="cpu")
    ra = d["ra_obs"].float().reshape(-1, 19)
    g = torch.Generator().manual_seed(SEED)
    probe_ra.append(ra[torch.randperm(ra.shape[0], generator=g)[:5000]])
probe_ra = torch.cat(probe_ra).cuda()
std_init = torch.Tensor([[0, 0, 0, 0, 0, 0, 6., 0] + [0., 0., 0., 1., 1., 2., 2., 1., 0., 0., 0.]]).cuda()
std_die = torch.Tensor([[5., 0, 0, 0, 0, 0, 6., 0] + [-2.5] * 11]).cuda()
std_turn = torch.Tensor([[0, 0, 0, 0, 0, 2.0, 0.5, 5.8] + [2.0] * 6 + [0.0] * 5]).cuda()


def probe_outputs(ra_vf):
    with torch.no_grad():
        vals = ra_vf(probe_ra)
        return dict(probe_mean=vals.mean().item(), probe_std=vals.std().item(),
                    probe_min=vals.min().item(), probe_max=vals.max().item(),
                    std_init=ra_vf(std_init).mean().item(),
                    std_die=ra_vf(std_die).mean().item(),
                    std_turn=ra_vf(std_turn).mean().item())


def hashlib_sha(t):
    import hashlib
    return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()


D1_STATS = {"online_losses": [], "replay_losses": [], "l2_losses": [],
            "grad_norms": [], "head_deltas": [], "steps": [], "updates": 0,
            "head0_w_sha": None, "probe_before": None}
D1_HOLDER = {"ra_vf": None}
with torch.no_grad():
    D1_STATS["head0_w_sha"] = hashlib_sha(head0_w)


def D1_FREEZE(ra_vf):
    """Freeze backbone after load; assert backbone == canonical bitwise."""
    cb = torch.load(CANONICAL_RA)
    for i in (0, 2):
        for p, q in zip(ra_vf[i].parameters(), cb[i].parameters()):
            assert torch.equal(p.detach().cpu(), q.detach().cpu()), \
                "backbone differs from canonical at layer %d" % i
    freeze_head_only(ra_vf)
    return ra_vf


def D1_REPLAY_LOSS(ra_vf):
    s_old, s_new, l, g_hs, done = replay_batch()
    if TARGET_MODE == "H":
        replay_loss = ra_batch_loss_h(ra_vf, FROZEN_RA, s_old, s_new, l, g_hs, done)
    elif TARGET_MODE == "A":
        replay_loss = ra_batch_loss_a(ra_vf, FROZEN_RA, s_old, s_new, l, g_hs, done)
    else:
        replay_loss = ra_batch_loss(ra_vf, s_old, s_new, l, g_hs, done)
    l2 = LAMBDA * (torch.sum((ra_vf[4].weight - head0_w) ** 2)
                   + torch.sum((ra_vf[4].bias - head0_b) ** 2))
    return replay_loss, l2


def D1_UPDATE_HOOK(i, ra_vf):
    if not torch.isfinite(ra_vf[4].weight).all() or not torch.isfinite(ra_vf[4].bias).all():
        print("[D1] F3: non-finite head params at step %d -> rollback" % i, flush=True)
        rollback_canonical(backup, OUT_DIR)
        sys.exit(3)
    D1_STATS["steps"].append(i)
    D1_STATS["updates"] += 1
    with torch.no_grad():
        D1_STATS["head_deltas"].append(
            (torch.sum((ra_vf[4].weight - head0_w) ** 2)
             + torch.sum((ra_vf[4].bias - head0_b) ** 2)).sqrt().item())
    if D1_STATS["updates"] % 500 == 0:
        save_checkpoint(RUN_TAG, ROUND, ra_vf, make_manifest(ra_vf), sub="latest")
    if D1_STATS["updates"] % 200 == 0:
        print("[D1] step %d  updates %d  head_delta %.4f" %
              (i, D1_STATS["updates"], D1_STATS["head_deltas"][-1]), flush=True)


def make_manifest(ra_vf):
    m = dict(run_tag=RUN_TAG, round=ROUND, lambda_=LAMBDA, seed=SEED,
             target_mode=TARGET_MODE,
             num_envs=NUM_ENVS, round_steps=ROUND_STEPS,
             sanity=int(SANITY), recovery_off=bool(RECOVERY_OFF),
             replay_path=REPLAY_PATH,
             replay_sha=sha256_file(REPLAY_PATH),
             replay_tuples=N_REPLAY, frozen=checks,
             head0_w_sha=D1_STATS["head0_w_sha"],
             probe_before=D1_STATS["probe_before"],
             probe_after=probe_outputs(ra_vf),
             updates=D1_STATS["updates"],
             online_loss_mean=(float(np.mean(D1_STATS["online_losses"]))
                               if D1_STATS["online_losses"] else None),
             replay_loss_mean=(float(np.mean(D1_STATS["replay_losses"]))
                               if D1_STATS["replay_losses"] else None),
             l2_loss_mean=(float(np.mean(D1_STATS["l2_losses"]))
                           if D1_STATS["l2_losses"] else None),
             grad_norm_mean=(float(np.mean(D1_STATS["grad_norms"]))
                             if D1_STATS["grad_norms"] else None),
             head_delta_final=(D1_STATS["head_deltas"][-1]
                               if D1_STATS["head_deltas"] else None),
             online_loss_last=(D1_STATS["online_losses"][-1]
                               if D1_STATS["online_losses"] else None),
             replay_loss_last=(D1_STATS["replay_losses"][-1]
                               if D1_STATS["replay_losses"] else None),
             l2_loss_last=(D1_STATS["l2_losses"][-1] if D1_STATS["l2_losses"] else None),
             grad_norm_last=(D1_STATS["grad_norms"][-1] if D1_STATS["grad_norms"] else None))
    with open(os.path.join(OUT_DIR, "%s_round%d_stats.json" % (RUN_TAG, ROUND)), "w") as f:
        json.dump({"steps": D1_STATS["steps"], "online_losses": D1_STATS["online_losses"],
                   "replay_losses": D1_STATS["replay_losses"],
                   "l2_losses": D1_STATS["l2_losses"],
                   "grad_norms": D1_STATS["grad_norms"],
                   "head_deltas": D1_STATS["head_deltas"]}, f, indent=2)
    return m


# ---------------- patch testbed.play ----------------
src = inspect.getsource(testbed.play)
if RECOVERY_OFF:
    # recovery-OFF online rollouts: the switch is still EVALUATED every step
    # (v_pred, queues, hindsight, losses unchanged); recovery never acts.
    off_anchor = "            recovery = (v_pred > -twist_eps).squeeze(-1)\n"
    assert off_anchor in src, "recovery anchor missing"
    src = src.replace(off_anchor,
                      "            recovery = torch.zeros_like(v_pred).squeeze(-1).bool()  # RECOVERY_OFF\n")
    print("[D1] RECOVERY_OFF: recovery execution disabled in online rollouts")
if TARGET_MODE != "canonical":
    tgt_anchor = ("                                            + (1-gamma) * torch.maximum(l_queue[_start:_start+batch_size], g_hs_queue[_start+1:_start+batch_size+1])\n")
    assert tgt_anchor in src, "canonical target anchor missing"
    src = src.replace(tgt_anchor,
                      tgt_anchor +
                      "                        vs_discounted_old = D1_TARGET_MODIFY(vs_discounted_old, s_queue[_start:_start+batch_size])  # \n")
    print("[D1] TARGET_MODE=%s: online target = canonical backup modified by D1_TARGET_MODIFY" % TARGET_MODE)
patches = [
    ("    if train_ra: difficulty = 1\n",
     "    if train_ra: difficulty = 1\n    difficulty = 2\n"),
    ("    if train_ra: env_cfg.domain_rand.friction_range = [-0.2, -0.2]\n",
     "    if train_ra: env_cfg.domain_rand.friction_range = [-0.2, 1.25]\n"),
    ("    if train_ra:\n        env_cfg.asset.test_obj_pos[1:,0,:] = env_cfg.asset.test_obj_pos[1:,0,:].uniform_(init_obst_xy[difficulty][0],init_obst_xy[difficulty][1])\n",
     "    if train_ra and False:\n        env_cfg.asset.test_obj_pos[1:,0,:] = env_cfg.asset.test_obj_pos[1:,0,:].uniform_(init_obst_xy[difficulty][0],init_obst_xy[difficulty][1])\n"),
    ("        if os.path.isfile(path):\n            _load = input('load existing value? y/n\\n')\n",
     "        if False:\n            _load = input('load existing value? y/n\\n')\n"),
    ("        ra_vf = torch.load(os.path.join(path, RA_name))\n",
     "        ra_vf = torch.load(D1_LOAD_RA)\n        print('[D1] loaded RA from', D1_LOAD_RA)\n"),
    ("    standard_raobs_init = torch.Tensor([[0,0,0,0,0,0,6.,0]+[0.,0.,0.,1.,1.,2.,2.,1.,0.,0.,0.]]).to(env.device)\n",
     "    ra_vf = D1_FREEZE(ra_vf)\n    D1_HOLDER['ra_vf'] = ra_vf\n    optimizer = head_only_optimizer(ra_vf)\n    with torch.no_grad():\n        D1_STATS['probe_before'] = probe_outputs(ra_vf)\n    print('[D1] trainable params:', sum(p.numel() for p in ra_vf.parameters() if p.requires_grad))\n    standard_raobs_init = torch.Tensor([[0,0,0,0,0,0,6.,0]+[0.,0.,0.,1.,1.,2.,2.,1.,0.,0.,0.]]).to(env.device)\n"),
    ("    for i in range(300*int(env.max_episode_length)):\n",
     "    for i in range(D1_ROUND_STEPS):\n"),
    ("        if i% 1000==0 and train_ra:\n",
     "        if False:\n"),
    ("        if env.do_reset and (not train_ra):\n",
     "        if env.do_reset:\n"),
    ("        v_loss = 100*torch.mean(torch.square(vs_old - vs_discounted_old) * (1.0 + weight_end * (done_queue[_start+1:_start+batch_size+1]>0)))  # \n",
     "        v_loss = 100*torch.mean(torch.square(vs_old - vs_discounted_old) * (1.0 + weight_end * (done_queue[_start+1:_start+batch_size+1]>0)))  # \n                    D1_STATS['online_losses'].append(v_loss.item())\n                    _d1_replay, _d1_l2 = D1_REPLAY_LOSS(ra_vf)\n                    D1_STATS['replay_losses'].append(_d1_replay.item())\n                    D1_STATS['l2_losses'].append(_d1_l2.item())\n                    v_loss = v_loss + _d1_replay\n"),
    ("                    torch.nn.utils.clip_grad_norm_(ra_vf.parameters(), 1.0)\n",
     "                    D1_STATS['grad_norms'].append(torch.nn.utils.clip_grad_norm_(ra_vf.parameters(), 1.0).item())\n"),
    ("                if false_safe/(n_fail+1e-8) < best_metric and die_v > 0.2 and start_v<-0.1 and turn_v<-0.1 and i > 3000:\n",
     "                if False:\n"),
    ("                                (new_loss, false_safe/(n_fail+1e-8), n_fail, false_reach/(n_reach+1e-8), n_reach, start_v, die_v, turn_v, i), end='   \\n')\n",
     "                                (new_loss, false_safe/(n_fail+1e-8), n_fail, false_reach/(n_reach+1e-8), n_reach, start_v, die_v, turn_v, i), end='   \\n')\n                D1_UPDATE_HOOK(i, ra_vf)\n"),
]
for anchor, repl in patches:
    assert anchor in src, "anchor missing: %r" % anchor[:70]
    src = src.replace(anchor, repl)

ns = dict(testbed.__dict__)
for k in ["D1_FREEZE", "D1_REPLAY_LOSS", "D1_UPDATE_HOOK", "D1_TARGET_MODIFY",
          "D1_STATS", "D1_HOLDER", "probe_outputs",
          "head_only_optimizer", "head0_w", "head0_b", "replay_batch",
          "LAMBDA", "rollback_canonical", "backup", "OUT_DIR", "RUN_TAG",
          "ROUND", "make_manifest", "save_checkpoint", "hashlib_sha",
          "FROZEN_RA", "TARGET_MODE"]:
    ns[k] = globals()[k]
ns["D1_LOAD_RA"] = LOAD_RA
ns["D1_ROUND_STEPS"] = ROUND_STEPS

exec(compile(src, "<d1_play>", "exec"), ns)


def _save_on_term(signum, frame):
    try:
        ra = D1_HOLDER.get("ra_vf")
        if ra is not None:
            save_checkpoint(RUN_TAG, ROUND, ra, make_manifest(ra), sub="latest")
            print("[D1] saved latest checkpoint on SIGTERM")
    except Exception as e:
        print("[D1] SIGTERM save failed:", e)
    os._exit(0)


signal.signal(signal.SIGTERM, _save_on_term)

args = testbed.get_args()
assert args.seed is not None
print("[D1] round %d seed %d lambda %.0e steps %d tag %s SANITY=%d" %
      (ROUND, SEED, LAMBDA, ROUND_STEPS, RUN_TAG, SANITY))
ns["play"](args)

print("[D1] round %d complete; saving final checkpoint + manifest" % ROUND, flush=True)
full_path, man_path = save_checkpoint(RUN_TAG, ROUND, D1_HOLDER["ra_vf"],
                                      make_manifest(D1_HOLDER["ra_vf"]))
print("[D1] final ckpt:", full_path)
print("[D1] manifest:", man_path)
assert sha256_file(CANONICAL_RA) == CANONICAL_RA_SHA, "canonical RA modified!"
print("[D1] canonical RA SHA verified after round:", CANONICAL_RA_SHA[:16])
print("[D1] DONE")