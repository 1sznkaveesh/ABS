"""Diagnostic control + condition-matching analysis (RECOVERY_OFF spec §14, §11a).

Two parts:

1. CONDITION MATCHING (spec §14): compare the two adaptation-target sources
   (replay_iid_2m ACTIVE vs replay_iid_2m_off OFF): tuples, goal-distance
   distribution, collision-hindsight rate, done rate, RA-input distributions.

2. DIAGNOSTIC CONTROL 11a (spec §11a): frozen RA evaluated on recovery-OFF data.
   The point: does the recovery-OFF STATE DISTRIBUTION itself degrade the
   safety mapping BEFORE any adaptation? We compute, on both ACTIVE and OFF
   diagnostic rollouts (iid + s5, seeds 21/22):
     - collision-step rate (state distribution shift)
     - v_pred distribution (mean, frac <= -0.05 = 'unsafe side')
     - hypothetical switch: if the frozen switch (v_pred > -0.05) fired,
       per-step miss rate at the switch = frac of collision steps with v <= -0.05
       (unsafe side), and activation rate
     - decision value on collision steps vs non-collision steps
   This is ANALYSIS ONLY; no training; frozen RA evaluated exactly as in the
   official shift evals.

Usage: python d1_off_control.py   (torch only)
Output: prints a compact table; json summary to /tmp/opencode/d1_off_control.json
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DATA = "/home/kaveesh/New/experiments/ABS/data_s5_diag"
TWIST_EPS = 0.05
SWITCH_SAFE = -TWIST_EPS  # v_pred > -0.05 => recovery fires (safe side)

FILES = {
    "iid_act_s21": "diag_iid_s21.pt", "iid_act_s22": "diag_iid_s22.pt",
    "iid_off_s21": "diag_iid_s21_off.pt", "iid_off_s22": "diag_iid_s22_off.pt",
    "s5_act_s21": "diag_s5_s21.pt", "s5_act_s22": "diag_s5_s22.pt",
    "s5_off_s21": "diag_s5_s21_off.pt", "s5_off_s22": "diag_s5_s22_off.pt",
}


def load_diag(path):
    d = torch.load(path, map_location="cpu")
    coll = d["collision"].bool()          # (T, n)
    dones = d["dones"].bool()             # (T, n)
    vp = d["v_pred"].float()              # (T+1, n, 1) or (T, n, 1)
    T = coll.shape[0]
    m = min(T, vp.shape[0] - 1)
    v = vp[1:1 + m].squeeze(-1)           # decision value for step t = v_pred[t+1]
    coll = coll[:m]
    return dict(coll=coll, dones=dones[:m], v=v, n_steps=m * coll.shape[1])


def diag_stats(d):
    coll = d["coll"]
    v = d["v"]
    n = coll.numel()
    coll_steps = coll.sum().item()
    unsafe = v <= SWITCH_SAFE
    act = ~unsafe
    vc = v[coll]
    vs = v[~coll]
    return dict(
        n_steps=n,
        coll_frac=coll.float().mean().item(),
        v_mean=v.mean().item(),
        v_frac_below_thr=unsafe.float().mean().item(),
        act_frac=act.float().mean().item(),
        coll_steps_unsafe_frac=(coll & unsafe).sum().item() / max(coll_steps, 1),
        coll_steps_act_frac=(coll & act).sum().item() / max(coll_steps, 1),
        v_on_coll_mean=vc.mean().item() if coll_steps else float("nan"),
        v_on_safe_mean=vs.mean().item(),
    )


def replay_stats(path):
    b = torch.load(path, map_location="cpu")
    l = b["l"]
    g = b["g_hs"]
    gn = b["s_old"][:, 6:8].norm(dim=-1)
    return dict(n_tuples=b["s_old"].shape[0],
                goal_norm_mean=gn.mean().item(), goal_norm_median=gn.median().item(),
                goal_norm_std=gn.std().item(),
                g_hs_pos_frac=(g > 0).float().mean().item(),
                g_hs_mean=g.mean().item(),
                done_frac=b["done"].float().mean().item(),
                l_mean=l.mean().item(),
                l_frac_above_thr=(l > 0).float().mean().item())


def main():
    out = {}
    print("=" * 78)
    print("PART 1: adaptation-condition matching (spec 14) - replay targets")
    print("=" * 78)
    print("%-28s %14s %14s" % ("", "ACTIVE", "OFF"))
    ra = replay_stats(os.path.join(DATA, "replay_iid_2m.pt"))
    ro = replay_stats(os.path.join(DATA, "replay_iid_2m_off.pt"))
    rows = [("n_tuples", ra["n_tuples"], ro["n_tuples"], "{:d}"),
            ("goal_norm_mean", ra["goal_norm_mean"], ro["goal_norm_mean"], "{:.4f}"),
            ("goal_norm_median", ra["goal_norm_median"], ro["goal_norm_median"], "{:.4f}"),
            ("goal_norm_std", ra["goal_norm_std"], ro["goal_norm_std"], "{:.4f}"),
            ("g_hs>0 frac", ra["g_hs_pos_frac"], ro["g_hs_pos_frac"], "{:.5f}"),
            ("g_hs mean", ra["g_hs_mean"], ro["g_hs_mean"], "{:.5f}"),
            ("done frac", ra["done_frac"], ro["done_frac"], "{:.5f}"),
            ("l mean", ra["l_mean"], ro["l_mean"], "{:.5f}"),
            ("l>0 frac", ra["l_frac_above_thr"], ro["l_frac_above_thr"], "{:.5f}")]
    for name, a, o, fmt in rows:
        print("%-28s %14s %14s" % (name, fmt.format(a), fmt.format(o)))
    out["replay_act"] = ra
    out["replay_off"] = ro

    print()
    print("=" * 78)
    print("PART 2: diagnostic control 11a - frozen RA on recovery-OFF data")
    print("(hypothetical switch metrics; recovery did NOT fire in OFF runs)")
    print("=" * 78)
    hdr = "%-14s %9s %10s %10s %10s %10s %10s %10s %10s" % (
        "file", "steps", "coll%", "v_mean", "v<=thr%", "act%",
        "coll_unsafe%", "v_coll", "v_safe")
    print(hdr)
    diags = {}
    for name, f in FILES.items():
        p = os.path.join(DATA, f)
        if not os.path.isfile(p):
            print("%-14s MISSING" % name)
            continue
        d = load_diag(p)
        s = diag_stats(d)
        diags[name] = s
        print("%-14s %9d %9.4f %10.4f %9.3f %9.3f %10.3f %10.4f %10.4f" % (
            name, s["n_steps"], 100 * s["coll_frac"], s["v_mean"],
            100 * s["v_frac_below_thr"], 100 * s["act_frac"],
            100 * s["coll_steps_unsafe_frac"], s["v_on_coll_mean"], s["v_on_safe_mean"]))
    out["diags"] = diags
    with open("/tmp/opencode/d1_off_control.json", "w") as f:
        json.dump(out, f, indent=2)
    print()
    print("saved /tmp/opencode/d1_off_control.json")


if __name__ == "__main__":
    main()