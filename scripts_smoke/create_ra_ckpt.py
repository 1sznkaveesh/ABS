"""Create an RA value checkpoint so `testbed.py --testRA` can run its FULL
evaluation loop end-to-end.

This saves the REAL ra_vf architecture (testbed.py:205) with a freshly
initialized (untrained) weight set to the exact path/filename that testbed.py
--testRA expects. This is for PIPELINE-MECHANICS validation only: it exercises
RA-inference -> threshold -> twist-search -> recovery/agile switch -> env.step ->
metrics with real code. The RA values are NOT meaningful (untrained), so any
safety numbers from this run are irrelevant. A meaningful --testRA requires a
converged agile policy + RA (larger training effort, beyond smoke scope).

Expected load path (testbed.py:218-221):
    logs/<experiment>/exported/RA/<policy_name>_ra.pt
where policy_name = <run_dir> + <model_file> and the trailing '.pt' is stripped
(policy_name[:-3]) before appending '_ra.pt'.
"""
import os, sys
import isaacgym  # before torch
import torch
import torch.nn as nn

LEGGED = "/home/kaveesh/New/experiments/ABS/repo/training/legged_gym"
EXP = "go1_pos_rough"

# replicate ra_vf architecture exactly (testbed.py:205)
ra_vf = nn.Sequential(nn.Linear(19,64), nn.ReLU(),
                      nn.Linear(64,64), nn.ReLU(),
                      nn.Linear(64,1),  nn.Tanh())
ra_vf.to("cuda")  # MUST match production save semantics: testbed.py:206 moves ra_vf
                  # to cuda BEFORE training/saving (L569). torch.save preserves the
                  # device; testbed.py:220 loads WITHOUT map_location, so a CPU-saved
                  # module crashes at L319 ("cpu and cuda:0").

# find the last run + last checkpoint to derive the exact expected RA filename
logs_root = os.path.join(LEGGED, "logs", EXP)
runs = sorted([r for r in os.listdir(logs_root) if r != "exported"])
last_run = runs[-1]
models = sorted([m for m in os.listdir(os.path.join(logs_root, last_run)) if "model" in m])
last_model = models[-1]
policy_name = last_run + last_model            # e.g. 08_11_22-..._model_10.pt
RA_name = policy_name[:-3] + "_ra" + ".pt"      # strip '.pt', add '_ra.pt'

ra_dir = os.path.join(logs_root, "exported", "RA")
os.makedirs(ra_dir, exist_ok=True)
out_path = os.path.join(ra_dir, RA_name)
torch.save(ra_vf, out_path)
print("last_run   :", last_run)
print("last_model :", last_model)
print("policy_name:", policy_name)
print("RA_name    :", RA_name)
print("saved to   :", out_path)
print("exists     :", os.path.isfile(out_path))
