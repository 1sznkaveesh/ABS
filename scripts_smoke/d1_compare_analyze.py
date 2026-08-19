"""H-vs-A held-out comparison (predeclared protocol; docs/TARGET_FORMULATION_REVIEW.md
section 8 + docs/TARGET_FORMULATION_IMPLEMENTATION.md).

Arms (eval files, held-out seeds 23/24/25, 420s SIGTERM-save corpus depth):
  A   = frozen canonical RA (existing A_* files)
  Ca  = candidate A cell (d1_ta round-3 full, sha 164a1d0cb2f01c55)
  Ch  = candidate H cell (d1_th round-3 full, sha 591be02fbe908b69)
  Coff= O/O reference (existing Coff_* files)
  Cp  = SPCER reference (existing Cp_* files)
  CTRL= no-RA reference (existing CTRL_* files)

Metric definitions identical to d1_off_analyze.py (reused functions).
Outputs: table + gates G1-G5 + verdicts; JSON at /tmp/opencode/d1_compare_analyze.json
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d1_off_analyze as OA  # noqa: E402  (metric functions reused verbatim)

EVAL = OA.EVAL
SEEDS = OA.SEEDS
SHIFTS = OA.SHIFTS
TWIST_EPS = 0.05

ARMS = {"A": "A", "Ca": "Ca", "Ch": "Ch", "Coff": "Coff", "Cp": "Cp", "CTRL": "CTRL"}


def load_arm_ext(prefix, shift, require=True):
    eps, steps, depth = [], [], []
    for s in SEEDS:
        p = os.path.join(EVAL, "%s_%s_s%d.pt" % (prefix, shift, s))
        assert os.path.isfile(p), "missing %s" % p
        d = torch.load(p, map_location="cpu")
        keys = set(d.keys())
        assert {"ra_obs", "v_pred", "recovery", "collision", "goal_dist",
                "dones"}.issubset(keys), "schema incomplete %s: %s" % (p, keys)
        assert all(torch.isfinite(x.float()).all()
                   for k, x in d.items() if k != "n_steps" and torch.is_tensor(x)), p
        depth.append(int(d.get("n_steps", 0)))
        eps.append(OA.reconstruct_vec(d))
        steps.append(OA.step_arrays(d))
    return eps, steps, depth


def main():
    print("=" * 110)
    print("HELD-OUT H-vs-A COMPARISON - seeds 23/24/25, 420s corpus depth")
    print("=" * 110)
    out = {}
    for shift in SHIFTS:
        ctrl_eps, _, _ = load_arm_ext("CTRL", shift)
        ctrl = OA.ep_metrics(OA.pooled_eps(ctrl_eps))
        print("\n### shift %s   CTRL: coll=%.2f%% reach=%.2f%% n_episodes=%d"
              % (shift, ctrl["coll"], ctrl["reach"], ctrl["N"]))
        hdr = "%-5s %8s %8s %8s %9s %6s %7s %8s %8s %8s %8s %9s %8s %8s"
        print(hdr % ("arm", "coll%", "reach%", "time%", "fs%", "AUC", "AUCbnd",
                     "cutpp", "reachD", "actE%", "actS%", "vfar", "vnear", "depth"))
        shift_out = {}
        for arm, prefix in ARMS.items():
            if arm == "CTRL":
                continue
            eps, steps, depth = load_arm_ext(prefix, shift)
            per = [OA.ep_metrics(e) for e in eps]
            m = OA.ep_metrics(OA.pooled_eps(eps))
            sm = OA.step_metrics(steps)
            fs_ms = OA.ms([p["fs"] for p in per])
            print("%-5s %7.2f %7.2f %7.2f %8.4f %6.3f %6.3f %+8.2f %+7.2f %7.2f %7.2f %+8.3f %+7.3f  %d"
                  % (arm, m["coll"], m["reach"], m["timeout"], m["fs"], m["auc"],
                     m["auc_bnd"], m["coll"] - ctrl["coll"], m["reach"] - ctrl["reach"],
                     m["act_epi"], 100 * sm["act"], m["vfar"], m["vnear"], int(np.mean(depth))))
            shift_out[arm] = dict(
                pooled_fs=m["fs"], pooled_coll=m["coll"], pooled_reach=m["reach"],
                pooled_timeout=m["timeout"], pooled_auc=m["auc"], auc_bnd=m["auc_bnd"],
                act_epi=m["act_epi"], act_step=100 * sm["act"],
                fs_near=m["fs_near"], coll_delta=m["coll"] - ctrl["coll"],
                reach_delta=m["reach"] - ctrl["reach"],
                per_seed_fs=[p["fs"] for p in per], fs_mean=fs_ms[0], fs_std=fs_ms[1],
                per_seed_coll=[p["coll"] for p in per],
                per_seed_auc=[p["auc"] for p in per],
                per_seed_actE=[p["act_epi"] for p in per],
                vfar=m["vfar"], vnear=m["vnear"], depth=int(np.mean(depth)),
                miss_at_switch=100 * sm["miss"], above_frac=100 * sm["above"])
        out[shift] = shift_out

    # ---------------- gates ----------------
    print("\n### PREDECLARED GATES (H cell; pooled seeds 23/24/25)")
    iid, s5 = out["iid"], out["s5_goal_distance"]
    H, A, F = iid["Ch"], iid["Ca"], iid["A"]
    g1 = H["pooled_fs"] <= 0.20
    g2 = s5["Ch"]["pooled_fs"] <= 0.10
    g3 = (iid["Ch"]["act_epi"] <= 65.0 and iid["Ch"]["pooled_reach"] >= 77.0
          and s5["Ch"]["pooled_reach"] >= 55.0 and iid["Ch"]["pooled_auc"] >= 0.90
          and s5["Ch"]["pooled_auc"] >= 0.80)
    print("  G1 IID fs  = %.4f%% (<= 0.20) %s" % (H["pooled_fs"], "PASS" if g1 else "FAIL"))
    print("  G2 S5 fs   = %.4f%% (<= 0.10) %s" % (s5["Ch"]["pooled_fs"], "PASS" if g2 else "FAIL"))
    print("  G3 actE=%.2f%%(<=65) reachIID=%.2f%%(>=77) reachS5=%.2f%%(>=55) "
          "AUCiid=%.3f(>=0.90) AUCs5=%.3f(>=0.80)  %s"
          % (iid["Ch"]["act_epi"], iid["Ch"]["pooled_reach"], s5["Ch"]["pooled_reach"],
             iid["Ch"]["pooled_auc"], s5["Ch"]["pooled_auc"], "PASS" if g3 else "FAIL"))
    g5a = 0.06 < A["pooled_fs"] < 0.40
    g5b = s5["Coff"]["pooled_fs"] < s5["Ca"]["pooled_fs"] < s5["A"]["pooled_fs"]
    print("  G5 A between: IID fs=%.4f%% in (0.06,0.40) %s | S5 fs=%.4f%% "
          "between O/O %.4f and frozen %.4f %s"
          % (A["pooled_fs"], "OK" if g5a else "NO",
             s5["Ca"]["pooled_fs"], s5["Coff"]["pooled_fs"], s5["A"]["pooled_fs"],
             "OK" if g5b else "NO"))
    print("  SUCCESS = G1^G2^G3:", g1 and g2 and g3)
    if H["pooled_fs"] > 0.40:
        print("  FAILURE: IID fs > 0.40%")
    elif not (g1 and g2 and g3):
        print("  PARTIAL: G2 ok but G1/G3 breached ->", H["pooled_fs"])

    # ---------------- G4: mechanism probe on OFF-replay IID states ----------------
    print("\n### G4 mechanism probe (round-3 H on OFF-replay IID states)")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import d1_common as C  # noqa: E402
    buf = torch.load("/home/kaveesh/New/experiments/ABS/data_s5_diag/replay_iid_2m_off.pt",
                     map_location="cuda")
    head = torch.load("/home/kaveesh/New/experiments/ABS/repo/training/legged_gym/logs/"
                      "go1_pos_rough/exported/RA_adapt/d1_th/d1_th_round3_full.pt")
    for p in head.parameters():
        p.requires_grad_(False)
    head.eval()
    m_iid = buf["g_hs"] <= 0
    so = buf["s_old"][m_iid]
    with torch.no_grad():
        vals = []
        for st in range(0, so.shape[0], 65536):
            vals.append(head(so[st:st + 65536]).squeeze(-1))
        v = torch.cat(vals)
        mean_v = float(v.mean())
        act = float((v > -TWIST_EPS).float().mean()) * 100
    print("  mean value on OFF-replay IID states = %.4f (gate >= -0.75) %s"
          % (mean_v, "PASS" if mean_v >= -0.75 else "FAIL"))
    print("  per-step IID activation = %.2f%% (gate >= 6%%) %s" % (act, "PASS" if act >= 6 else "FAIL"))
    g4 = mean_v >= -0.75 and act >= 6.0
    out["g4"] = dict(offreplay_iid_mean=mean_v, offreplay_iid_act=act, pass_=g4)
    print("  G4: %s" % ("PASS" if g4 else "FAIL"))

    out["gates"] = dict(g1=g1, g2=g2, g3=g3, g5a=g5a, g5b=g5b,
                        success=g1 and g2 and g3)
    with open("/tmp/opencode/d1_compare_analyze.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved /tmp/opencode/d1_compare_analyze.json")


if __name__ == "__main__":
    main()