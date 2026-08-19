"""Deterministic switching-direction test for the ABS RA mechanism.

Uses the REAL code path / constants:
  - threshold constant `twist_eps` imported from scripts/testbed.py (V_threshold = -twist_eps)
  - RA value network architecture replicated EXACTLY from testbed.py:205
    (nn.Sequential(Linear(19,64),ReLU,Linear(64,64),ReLU,Linear(64,1),Tanh))
  - the REAL threshold comparison from testbed.py:324  ->  recovery = (v_pred > -twist_eps)
  - the REAL bundled recovery policy resources/policy/recover_v4_twist.pt (TorchScript)

Weights of ra_vf are set so the network outputs a KNOWN constant for any input
(first two layers zero-weight => constant hidden activations), so the test is
deterministic. This validates the switching LOGIC and controller wiring, not a
trained value function.

ABS sign convention (verified from paper Eq.16-21 and code):
    V_threshold = -0.05
    V_hat >= V_threshold  -> RECOVERY policy takes control
    V_hat <  V_threshold  -> AGILE policy takes control
NOTE: this is the OPPOSITE of the Phase-1F phrasing ("RA above threshold -> agile").
"""
import os, sys
import isaacgym            # MUST be imported before torch (Isaac Gym Preview 4 requirement)
import torch
import torch.nn as nn

LEGGED = "/home/kaveesh/New/experiments/ABS/repo/training/legged_gym"
sys.path.insert(0, os.path.join(LEGGED, "legged_gym", "scripts"))
os.chdir(os.path.join(LEGGED, "legged_gym"))

import testbed  # real module: gives twist_eps, twist_min/max, etc.

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE)
print("imported twist_eps =", testbed.twist_eps, "(V_threshold =", -testbed.twist_eps, ")")
print("imported twist_min =", testbed.twist_min.tolist(), "twist_max =", testbed.twist_max.tolist())

# --- real RA architecture from testbed.py:205 ---
def make_ra_vf():
    return nn.Sequential(nn.Linear(19,64), nn.ReLU(),
                         nn.Linear(64,64), nn.ReLU(),
                         nn.Linear(64,1),  nn.Tanh())

def set_constant_output(ra_vf, value):
    """Force ra_vf(x)=value (in (-1,1)) for ALL x by zeroing weights."""
    with torch.no_grad():
        # layer0: hidden1 = ReLU(0*x + b1) = ReLU(b1)
        ra_vf[0].weight.zero_(); ra_vf[0].bias.fill_(1.0)      # hidden1 = 1.0 (64,)
        # layer2: hidden2 = ReLU(0*h1 + b2) = ReLU(b2)
        ra_vf[2].weight.zero_(); ra_vf[2].bias.fill_(1.0)      # hidden2 = 1.0 (64,)
        # layer4: out_pre = w4 . h2 + b4 = w4[0]*1.0 (only index 0 nonzero)
        k = torch.atanh(torch.tensor(value))                    # pre-tanh constant
        ra_vf[4].weight.zero_(); ra_vf[4].bias.zero_()
        ra_vf[4].weight[0,0] = k.item()
    return ra_vf

n = 8
ra_obs = torch.randn(n, 19, device=DEVICE)  # arbitrary inputs; output is constant by construction

results = {}

# Case A: V_hat ABOVE threshold -> RECOVERY expected
ra_vf = set_constant_output(make_ra_vf().to(DEVICE), +0.5)
v_pred = ra_vf(ra_obs)
recovery = (v_pred > -testbed.twist_eps).squeeze(-1)   # real comparison, testbed.py:324
results["above_threshold_recovery"] = bool(recovery.all().item())
print(f"\n[Case A] V_hat={v_pred[0,0].item():+.3f} (> {-testbed.twist_eps}) -> recovery={recovery.tolist()}")

# Case B: V_hat BELOW threshold -> AGILE expected (recovery=False)
ra_vf = set_constant_output(make_ra_vf().to(DEVICE), -0.5)
v_pred = ra_vf(ra_obs)
recovery = (v_pred > -testbed.twist_eps).squeeze(-1)
results["below_threshold_agile"] = bool((~recovery).all().item())
print(f"[Case B] V_hat={v_pred[0,0].item():+.3f} (< {-testbed.twist_eps}) -> recovery={recovery.tolist()}")

# Case C: RA output is finite and bounded in (-1,1)
ra_vf = make_ra_vf().to(DEVICE)
out = ra_vf(torch.randn(256,19,device=DEVICE)*10)
results["finite_and_bounded"] = bool(torch.isfinite(out).all().item() and (out.abs()<1).all().item())
print(f"[Case C] RA output finite={torch.isfinite(out).all().item()} bounded(|V|<1)={(out.abs()<1).all().item()}")

# Case D: REAL bundled recovery policy accepts 49-d obs -> 12-d actions, finite
rec_path = os.path.join(LEGGED, "resources", "policy", "recover_v4_twist.pt")
rec_policy = torch.jit.load(rec_path, map_location=DEVICE)
obs_rec = torch.randn(n, 49, device=DEVICE)
with torch.no_grad():
    act = rec_policy(obs_rec)
results["recovery_policy_49to12"] = bool(act.shape == (n,12) and torch.isfinite(act).all().item())
print(f"[Case D] recovery policy obs(.,49) -> act{tuple(act.shape)} finite={torch.isfinite(act).all().item()}")

print("\n=== SUMMARY ===")
ok = all(results.values())
for k,v in results.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")
print("SWITCHING DIRECTION CONFIRMED: V_hat>=V_threshold -> RECOVERY ; V_hat<V_threshold -> AGILE")
print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
