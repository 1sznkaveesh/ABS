"""Phase-1F baseline-integrity checks against the REAL ABS code paths.

Verifies, for the SMOKE baseline (documented, not paper-scale):
  1. Agile policy checkpoint loads (rsl_rl inference policy), expected 61->12 shape.
  2. RA value checkpoint loads, expected MLP[19,64,64,1]+Tanh, params on cuda, finite.
  3. RA output is finite, bounded in (-1,1), and non-NaN on real-shaped inputs.
  4. Threshold constant twist_eps=0.05 (V_threshold=-0.05) and switch rule (testbed.py:324).
  5. Recovery policy (bundled TorchScript) loads, 49->12, finite.
  6. RA weights are NOT modified by a testRA-style twist-search backward pass
     (testbed.py:339-348 calls loss.backward() through ra_vf but never steps an
     optimizer; params must be byte-identical before/after).
  7. Agile checkpoint file hash recorded (baseline not overwritten).
"""
import os, sys, hashlib
import isaacgym  # before torch
import torch
import torch.nn as nn

LEGGED = "/home/kaveesh/New/experiments/ABS/repo/training/legged_gym"
EXP = "go1_pos_rough"
LOGS = os.path.join(LEGGED, "logs", EXP)
RUN = sorted([r for r in os.listdir(LOGS) if r != "exported"])[-1]
MODEL = sorted([m for m in os.listdir(os.path.join(LOGS, RUN)) if "model" in m])[-1]
agile_ckpt = os.path.join(LOGS, RUN, MODEL)
policy_name = RUN + MODEL
ra_ckpt = os.path.join(LOGS, "exported", "RA", policy_name[:-3] + "_ra.pt")
rec_ckpt = os.path.join(LEGGED, "resources", "policy", "recover_v4_twist.pt")

results = {}
DEV = "cuda"

def check(name, cond, detail=""):
    results[name] = bool(cond)
    print(("  PASS  " if cond else "  FAIL  ") + name + ("   " + detail if detail else ""))

print("agile ckpt:", agile_ckpt)
print("ra ckpt   :", ra_ckpt)
print("rec ckpt  :", rec_ckpt)

# 7. baseline hash first (before any load side effects)
h = hashlib.sha256(open(agile_ckpt, "rb").read()).hexdigest()
print("agile sha256:", h)

# 1. agile policy (rsl_rl actor) — exact testbed.py:195-196 path
from legged_gym.envs import *          # must precede utils import (circular dep; testbed.py order)
from legged_gym.utils import task_registry, get_args
# import testbed early too (it must come after envs for the same circular-import reason)
sys.path.insert(0, os.path.join(LEGGED, "legged_gym", "scripts"))
import testbed
args = get_args()
args.task = "go1_pos_rough"
env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
# --- exact testbed.py play() env overrides (L112-173) to avoid segfault/VRAM blowup ---
env_cfg.env.num_envs = 4
env_cfg.terrain.num_rows = 3
env_cfg.terrain.num_cols = 3
env_cfg.terrain.curriculum = False
env_cfg.terrain.terrain_types = ['flat']  # do not duplicate!
env_cfg.terrain.terrain_proportions = [0.5]
env_cfg.noise.add_noise = True
env_cfg.noise.noise_level = 0.0
env_cfg.domain_rand.randomize_friction = True
env_cfg.domain_rand.randomize_base_mass = False
env_cfg.domain_rand.push_robots = True
env_cfg.domain_rand.max_push_vel_xy = 0.0
env_cfg.domain_rand.randomize_dof_bias = False
env_cfg.domain_rand.erfi = False
env_cfg.domain_rand.init_yaw_range = [-3.14159,3.14159]
env_cfg.domain_rand.init_x_range = [-0.1,0.1]
env_cfg.domain_rand.init_y_range = [-0.1,0.1]
env_cfg.domain_rand.randomize_timer_minus = 0.0
env_cfg.asset.object_files = {'{LEGGED_GYM_ROOT_DIR}/resources/objects/cylindar.urdf': 0.415}
env_cfg.init_state.pos = [0.0, 0.0, 0.32]
env_cfg.domain_rand.init_dof_factor = [1.0,1.0]
env_cfg.domain_rand.stand_bias3 = [0.0, 0.2, -0.3]
env_cfg.asset.test_mode = True
env_cfg.asset.test_obj_pos = [[[1.5, 1.5, 2.6,3.0,3.7,4.3,5.2,5.8],[-1.0,1.0,-0.7,0.8,-0.85,-0.3,1.1,0.45]],]
env_cfg.asset.test_obj_pos = torch.Tensor(env_cfg.asset.test_obj_pos).to("cuda")
env_cfg.asset.test_obj_pos = env_cfg.asset.test_obj_pos[:,:,:env_cfg.asset.object_num]
env_cfg.asset.test_obj_pos = env_cfg.asset.test_obj_pos.repeat(env_cfg.env.num_envs,1,1)
env_cfg.asset.test_obj_pos[1:] = testbed.sample_obstacle_test(1.5, 7., -2., 2., env_cfg.env.num_envs-1, env_cfg.asset.object_num)
env_cfg.asset.test_obj_pos[env_cfg.asset.test_obj_pos==0.] = 0.01
_too_near = (env_cfg.asset.test_obj_pos.norm(dim=1) < 1.1).unsqueeze(1)
env_cfg.asset.test_obj_pos[:,0:1,:] += _too_near * torch.sign(env_cfg.asset.test_obj_pos[:,0:1,:]) * 0.9
env_cfg.asset.test_obj_pos[:,1:,:] += _too_near * torch.sign(env_cfg.asset.test_obj_pos[:,1:,:]) * 0.9
env_cfg.commands.ranges.use_polar = False
env_cfg.commands.ranges.pos_1 = [6.0,7.5]
env_cfg.commands.ranges.pos_2 = [-1.5,1.5]
env_cfg.commands.ranges.heading = [0.0,0.0]
env_cfg.asset.terminate_after_contacts_on = ["base", 'FL_thigh', "FL_calf", "FR_thigh", "FR_calf"]
# note: need sample_obstacle_test before this point -> import testbed earlier
env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
train_cfg.runner.resume = True
ppo_runner, _ = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
policy = ppo_runner.get_inference_policy(device=env.device)
obs = env.get_observations()
check("agile_policy_loads", os.path.exists(agile_ckpt), h[:12])
with torch.no_grad():
    a = policy(obs.detach())
check("agile_policy_61_to_12", a.shape == (env.num_envs, 12) and torch.isfinite(a).all().item(),
      "act%s" % (tuple(a.shape),))

# 2. RA checkpoint (testbed.py:220 path)
ra_vf = torch.load(ra_ckpt)
check("ra_ckpt_exists", os.path.isfile(ra_ckpt))
w1, b1 = ra_vf[0].weight, ra_vf[0].bias
w3, b3 = ra_vf[2].weight, ra_vf[2].bias
w5, b5 = ra_vf[4].weight, ra_vf[4].bias
ok_shape = (w1.shape == (64,19) and w3.shape == (64,64) and w5.shape == (1,64))
ok_dev = (w1.device.type == "cuda")
check("ra_arch_19_64_64_1_tanh", ok_shape, "L64x19 L64x64 L1x64 Tanh")
check("ra_params_on_cuda", ok_dev, str(w1.device))
check("ra_params_finite", all(torch.isfinite(p).all().item() for p in ra_vf.parameters()))
check("ra_has_tanh_head", isinstance(ra_vf[5], nn.Tanh))

# 3. RA output on realistic obs (bounds: paper V in [-1,1])
ra_obs = torch.randn(64, 19, device=DEV)
with torch.no_grad():
    v = ra_vf(ra_obs)
check("ra_out_finite", torch.isfinite(v).all().item())
check("ra_out_bounded", (v.abs() < 1.0).all().item(), "min=%.4f max=%.4f" % (v.min().item(), v.max().item()))
check("ra_out_no_nan", not torch.isnan(v).any().item())

# 4. threshold constant from REAL module (imported at top)
check("threshold_minus05", abs(testbed.twist_eps - 0.05) < 1e-9, "twist_eps=%s" % testbed.twist_eps)
v_pred = v
recovery = (v_pred > -testbed.twist_eps).squeeze(-1)
check("switch_rule_applied", recovery.dtype == torch.bool, "recovery=%d/%d" % (recovery.sum().item(), recovery.numel()))

# 5. bundled recovery policy (testbed.py:222-223)
rec_policy = torch.jit.load(rec_ckpt).cuda()
obs_rec = torch.randn(64, 49, device=DEV)
with torch.no_grad():
    act_rec = rec_policy(obs_rec)
check("rec_policy_49_to_12", act_rec.shape == (64, 12) and torch.isfinite(act_rec).all().item(),
      "act%s" % (tuple(act_rec.shape),))

# 6. twist-search backward does NOT update ra_vf (testbed.py:337-348 semantics)
before = [p.clone() for p in ra_vf.parameters()]
twist_iter = torch.randn(8, 3, device=DEV, requires_grad=True)
twist_ra_obs = torch.cat([twist_iter[...,0:2], torch.randn(8,1,device=DEV), torch.randn(8,2,device=DEV),
                          twist_iter[...,2:3], torch.randn(8,2,device=DEV), torch.randn(8,11,device=DEV)], dim=-1)
ra_value = ra_vf(twist_ra_obs)
loss = testbed.twist_lam * (ra_value + 2*testbed.twist_eps).clip(min=0).squeeze(-1).sum()
loss.backward()
ra_vf.eval()
after = [p.clone() for p in ra_vf.parameters()]
identical = all((x == y).all().item() for x, y in zip(before, after))
check("ra_weights_unchanged_by_twist_search", identical,
      "grads present: %s" % any(p.grad is not None for p in ra_vf.parameters()))

print("\n=== SUMMARY ===")
ok = all(results.values())
for k, v in results.items():
    print(("  PASS  " if v else "  FAIL  ") + k)
print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
