"""Final decisive experiment - decision-mechanism matrix analysis
(PREDECLARED: docs/PROJECT_ENDGAME_ROADMAP.md section 6).

Arms (held-out seeds 23/24/25, 420s SIGTERM-save corpus depth):
  Ctau   = O/O adapted head + D2a fitted threshold (tau=-0.1384, fit on seeds
           21/22 only, 30% unnecessary budget)                     [Arm 1]
  Clatch = O/O adapted head + episode-level latch (threshold -0.05) [Arm 2]
  Alatch = frozen canonical head + episode-level latch (-0.05)      [Arm 3]
References (existing corpus):
  A    = frozen canonical RA (per-step switch)
  Coff = O/O adapted head (per-step switch)
  CTRL = no-RA reference (reach/collision reference)

Metric definitions identical to d1_off_analyze.py (functions reused verbatim).

PRIMARY SUCCESS GATE per arm (ALL must hold):
  IID false-safe <= 0.20% ; S5 false-safe <= 0.10%
  IID reach >= 77%        ; S5 reach >= 55%
Secondary: collision, timeout, AUC, actE/actS, unnecessary recovery, switch miss.
Output: table + gates + verdict; JSON at /tmp/opencode/d1_decision_analyze.json
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d1_off_analyze as OA  # noqa: E402  (metric functions reused verbatim)
import d1_compare_analyze as CA  # noqa: E402  (load_arm_ext reused verbatim)

EVAL = OA.EVAL
SEEDS = OA.SEEDS
SHIFTS = OA.SHIFTS
TWIST_EPS = 0.05

DEC_ARMS = {"Ctau": "Ctau", "Clatch": "Clatch", "Alatch": "Alatch"}
REF_ARMS = {"A": "A", "Coff": "Coff"}

GATES = dict(iid_fs=0.20, s5_fs=0.10, iid_reach=77.0, s5_reach=55.0)


def main():
    print("=" * 110)
    print("FINAL DECISIVE EXPERIMENT - DECISION-RULE MATRIX (seeds 23/24/25)")
    print("=" * 110)
    out = {}
    for shift in SHIFTS:
        ctrl_eps, _, _ = CA.load_arm_ext("CTRL", shift)
        ctrl = OA.ep_metrics(OA.pooled_eps(ctrl_eps))
        print("\n### shift %s   CTRL: coll=%.2f%% reach=%.2f%% n_episodes=%d"
              % (shift, ctrl["coll"], ctrl["reach"], ctrl["N"]))
        hdr = "%-6s %8s %8s %8s %9s %6s %7s %8s %8s %8s %8s %9s %9s %8s"
        print(hdr % ("arm", "coll%", "reach%", "time%", "fs%", "AUC", "AUCbnd",
                     "actE%", "actS%", "unnec%", "miss@sw", "reachD", "rec_fail%", "depth"))
        shift_out = {}
        for arm, prefix in dict(list(DEC_ARMS.items()) + list(REF_ARMS.items())).items():
            eps, steps, depth = CA.load_arm_ext(prefix, shift)
            per = [OA.ep_metrics(e) for e in eps]
            m = OA.ep_metrics(OA.pooled_eps(eps))
            sm = OA.step_metrics(steps)
            fs_ms = OA.ms([p["fs"] for p in per])
            print("%-6s %7.2f %7.2f %7.2f %8.4f %6.3f %6.3f %7.2f %7.2f %8.2f %8.2f %+8.2f %9.2f  %d"
                  % (arm, m["coll"], m["reach"], m["timeout"], m["fs"], m["auc"],
                     m["auc_bnd"], m["act_epi"], 100 * sm["act"], m["rec_unnecessary"],
                     100 * sm["miss"], m["reach"] - ctrl["reach"], m["rec_fail"],
                     int(np.mean(depth))))
            shift_out[arm] = dict(
                pooled_fs=m["fs"], pooled_coll=m["coll"], pooled_reach=m["reach"],
                pooled_timeout=m["timeout"], pooled_auc=m["auc"], auc_bnd=m["auc_bnd"],
                act_epi=m["act_epi"], act_step=100 * sm["act"],
                rec_unnecessary=m["rec_unnecessary"], rec_fail=m["rec_fail"],
                miss_at_switch=100 * sm["miss"], above_frac=100 * sm["above"],
                fs_near=m["fs_near"], coll_delta=m["coll"] - ctrl["coll"],
                reach_delta=m["reach"] - ctrl["reach"],
                per_seed_fs=[p["fs"] for p in per], fs_mean=fs_ms[0], fs_std=fs_ms[1],
                per_seed_coll=[p["coll"] for p in per],
                per_seed_reach=[p["reach"] for p in per],
                per_seed_auc=[p["auc"] for p in per],
                per_seed_actE=[p["act_epi"] for p in per],
                vfar=m["vfar"], vnear=m["vnear"], depth=int(np.mean(depth)))
        out[shift] = shift_out

    # ---------------- primary gates ----------------
    print("\n### PRIMARY SUCCESS GATE (per arm; ALL must hold per arm)")
    iid, s5 = out["iid"], out["s5_goal_distance"]
    verdicts = {}
    for arm in DEC_ARMS:
        a = iid[arm]
        b = s5[arm]
        g_fs_iid = a["pooled_fs"] <= GATES["iid_fs"]
        g_fs_s5 = b["pooled_fs"] <= GATES["s5_fs"]
        g_re_iid = a["pooled_reach"] >= GATES["iid_reach"]
        g_re_s5 = b["pooled_reach"] >= GATES["s5_reach"]
        ok = g_fs_iid and g_fs_s5 and g_re_iid and g_re_s5
        verdicts[arm] = dict(g_fs_iid=g_fs_iid, g_fs_s5=g_fs_s5,
                             g_re_iid=g_re_iid, g_re_s5=g_re_s5, success=ok)
        print("  %-6s IID fs=%.4f%%(<=%.2f) %s | S5 fs=%.4f%%(<=%.2f) %s | "
              "IID reach=%.2f%%(>=%.0f) %s | S5 reach=%.2f%%(>=%.0f) %s  => %s"
              % (arm, a["pooled_fs"], GATES["iid_fs"], "PASS" if g_fs_iid else "FAIL",
                 b["pooled_fs"], GATES["s5_fs"], "PASS" if g_fs_s5 else "FAIL",
                 a["pooled_reach"], GATES["iid_reach"], "PASS" if g_re_iid else "FAIL",
                 b["pooled_reach"], GATES["s5_reach"], "PASS" if g_re_s5 else "FAIL",
                 "SUCCESS" if ok else "FAIL"))

    # ---------------- O/O vs frozen comparison ----------------
    print("\n### O/O vs FROZEN (per-step switch references)")
    for shift in SHIFTS:
        a, c = iid if shift == "iid" else s5, None
        co = out[shift]["Coff"]
        fr = out[shift]["A"]
        print("  %-3s frozen fs=%.4f%%  O/O fs=%.4f%%  | frozen reach=%.2f%%  O/O reach=%.2f%%"
              % (shift, fr["pooled_fs"], co["pooled_fs"], fr["pooled_reach"],
                 co["pooled_reach"]))

    # ---------------- verdict ----------------
    any_ok = any(v["success"] for v in verdicts.values())
    print("\n### FINAL VERDICT")
    print("  any arm passes all gates:", any_ok)
    if any_ok:
        winners = [a for a, v in verdicts.items() if v["success"]]
        print("  PASSING ARM(S):", winners)
        print("  -> candidate final method (no tuning; document and stop)")
    else:
        print("  NO ARM PASSES -> STOP method search permanently.")
        print("  Prepare the negative/mechanistic result and professor package.")

    out["gates"] = dict(thresholds=GATES, per_arm=verdicts,
                        any_success=any_ok,
                        passing_arms=[a for a, v in verdicts.items() if v["success"]])
    with open("/tmp/opencode/d1_decision_analyze.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved /tmp/opencode/d1_decision_analyze.json")


if __name__ == "__main__":
    main()