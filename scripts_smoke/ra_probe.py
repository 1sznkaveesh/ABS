"""Pre-flight RA verification probe (no repo code modified).

Phase A: replicates the exact RA value update math from testbed.py:530-549 on a
         synthetic queue to verify gradient flow, per-layer grad norms, update norms.
Phase B: loads the frozen baseline policy + env (same load path as eval_seed_run)
         to verify obs/ra_obs dims, policy freeze, and output range.
Also verifies the frozen baseline checkpoint SHA256 is unchanged.

Usage: conda activate abs && python scripts_smoke/ra_probe.py
"""
import os
import sys
import hashlib

import isaacgym  # noqa: F401  (must precede torch)

import torch
import torch.nn as nn

CKPT = "/home/kaveesh/New/experiments/ABS/repo/training/legged_gym/logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_3000.pt"
EXPECTED_SHA = "5cdcc780f1204ff79a28f9a988122e68e13411292c7bc849226ebb0064dd658f"
SEED = 0

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

print("=== checkpoint integrity ===")
s = sha256(CKPT)
print("sha256:", s)
print("match expected:", s == EXPECTED_SHA)
assert s == EXPECTED_SHA, "FROZEN BASELINE CHECKPOINT CHANGED"

torch.manual_seed(SEED)

# ---------- Phase A: RA update math + gradient flow (no env needed) ----------
print("\n=== Phase A: RA value update mechanics ===")
ra_vf = nn.Sequential(nn.Linear(19, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())
ra_vf.to("cuda")
opt = torch.optim.SGD(ra_vf.parameters(), lr=0.002, momentum=0.0)

n_trainable = sum(p.numel() for p in ra_vf.parameters())
print("ra_vf trainable params:", n_trainable)
assert n_trainable == 5505, "unexpected ra_vf param count"

n = 1000
s_queue = torch.randn(1001, n, 19, device="cuda")
g_queue = (torch.rand(1001, n, device="cuda") > 0.8).float() * 2 - 1
l_queue = torch.randn(1001, n, device="cuda")
done_queue = torch.rand(1001, n, device="cuda") > 0.95
gamma = 0.999999
weight_end = 0.0

start = 0
batch_size = 200
vs_old = ra_vf(s_queue[start:start + batch_size]).squeeze(-1)
with torch.no_grad():
    vs_new = ra_vf(s_queue[start + 1:start + batch_size + 1]).squeeze(-1) * (~done_queue[start + 1:start + batch_size + 1]) + 1.0 * done_queue[start + 1:start + batch_size + 1]
    target = gamma * torch.maximum(g_hs := g_queue[start + 1:start + batch_size + 1].clone(), torch.minimum(l_queue[start:start + batch_size], vs_new)) \
        + (1 - gamma) * torch.maximum(l_queue[start:start + batch_size], g_queue[start + 1:start + batch_size + 1])
v_loss = 100 * torch.mean(torch.square(vs_old - target) * (1.0 + weight_end * (done_queue[start + 1:start + batch_size + 1] > 0)))

print("loss finite:", torch.isfinite(v_loss).item(), "loss:", v_loss.item())
opt.zero_grad()
v_loss.backward()

grads = {}
for i, (name, p) in enumerate(ra_vf.named_parameters()):
    g = p.grad
    assert g is not None and g.abs().sum() > 0, f"NO GRADIENT on {name}"
    grads[name] = g.norm().item()
    print(f"layer {i} {name}: grad_norm={g.norm().item():.6f}")

opt.step()
for name, p in ra_vf.named_parameters():
    print(f"layer {name}: updated={p.grad is not None}")

print("Phase A OK: gradients reach all 6 param tensors, loss finite.")

# ---------- Phase B: env + frozen policy + obs dims ----------
print("\n=== Phase B: env, frozen policy, ra_obs construction ===")

LEGGED = "/home/kaveesh/New/experiments/ABS/repo/training/legged_gym"
sys.path.insert(0, os.path.join(LEGGED, "legged_gym", "scripts"))
sys.path.insert(0, os.path.join(LEGGED, "legged_gym", "envs"))
from legged_gym.envs import task_registry  # noqa: E402
from legged_gym.utils import get_args  # noqa: E402

sys.argv = [
    "ra_probe.py",
    "--task=go1_pos_rough",
    "--num_envs=64",
    "--headless",
    "--load_run=08_12_12-57-10_baseline_agile_seed0",
    "--checkpoint=3000",
]
args = get_args()
env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
env_cfg.env.num_envs = 64
train_cfg.runner.resume = True
env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
runner, _ = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
policy = runner.get_inference_policy(device=env.device)

obs = env.get_observations()
print("obs shape:", tuple(obs.shape))
pol_params = list(runner.alg.actor_critic.parameters())
trainable_pol = sum(p.requires_grad for p in pol_params)
n_pol = sum(p.numel() for p in pol_params)
print("policy params:", n_pol, "requires_grad=True:", trainable_pol)

ra_obs = torch.cat([env.base_lin_vel, env.base_ang_vel, obs[:, 10:12], obs[:, -len(env.ray2d_obs[0]):]], dim=-1)
print("ra_obs shape:", tuple(ra_obs.shape), "(expect 64 x 19)")
assert ra_obs.shape[-1] == 19, "ra_obs dim mismatch"

with torch.no_grad():
    v = ra_vf(ra_obs)
print("ra_vf output range: [%.3f, %.3f]" % (v.min().item(), v.max().item()))
assert v.min() >= -1.0 and v.max() <= 1.0, "output outside [-1,1]"

with torch.no_grad():
    a = policy(obs.detach())
print("policy action shape:", tuple(a.shape))

s2 = sha256(CKPT)
print("\nfinal sha256:", s2)
print("checkpoint intact after probe:", s2 == EXPECTED_SHA)
print("\nPROBE PASSED")
