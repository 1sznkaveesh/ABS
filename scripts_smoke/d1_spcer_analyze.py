"""Final analysis: SPCER study (spec docs/SPCER_EXPERIMENT_SPEC.md).
Cells: D = SPCER (SP_*), E = no-enrich ablation (SN_*).
References (accepted corpus): O/O = Coff_*, A/A = C_*, A = frozen canonical,
CTRL = no-RA. Reuses the accepted metric definitions verbatim (d1_off_analyze).
Usage: python d1_spcer_analyze.py > /tmp/opencode/d1_spcer_analyze.txt
"""
import importlib.util
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "d1_off_analyze", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "d1_off_analyze.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

SEEDS = M.SEEDS
SHIFTS = M.SHIFTS
EVAL = M.EVAL

CELL = {"D": "SP", "E": "SN", "O/O": "Coff", "A/A": "C",
        "A": "A", "CTRL": "CTRL"}


def load_cell(prefix, shift):
    eps, steps = [], []
    for s in M.SEEDS:
        p = os.path.join(EVAL, "%s_%s_s%d.pt" % (prefix, shift, s))
        assert os.path.isfile(p), "missing %s" % p
        d = torch.load(p, map_location="cpu")
        eps.append(M.reconstruct_vec(d))
        steps.append(M.step_arrays(d))
    return eps, steps


def ms(xs):
    a = np.array([x for x in xs if x == x])
    return (a.mean(), a.std()) if len(a) else (float("nan"), float("nan"))


def main():
    print("=" * 104)
    print("SPCER STUDY - FINAL ANALYSIS (held-out seeds 23/24/25)")
    print("=" * 104)
    res = {}
    for shift in SHIFTS:
        ctrl_eps, _ = M.load_arm("CTRL", shift)
        ctrl = M.ep_metrics(M.pooled_eps(ctrl_eps))
        print("\n### shift: %s  (CTRL: coll=%.2f%% reach=%.2f%%)" % (shift, ctrl["coll"], ctrl["reach"]))
        print("%-5s %8s %8s %8s %9s %6s %7s %9s %8s %8s %8s %8s %8s %9s"
              % ("cell", "coll%", "reach%", "time%", "fs%", "AUC", "AUCbnd",
                 "cutpp", "reachD", "actE%", "actS%", "miss@sw", "above%", "fs_near"))
        shift_res = {}
        for cell in ("D", "E", "O/O", "A/A", "A"):
            eps, steps = load_cell(CELL[cell], shift)
            per = [M.ep_metrics(e) for e in eps]
            m = M.ep_metrics(M.pooled_eps(eps))
            sm = M.step_metrics(steps)
            print("%-5s %7.2f %7.2f %7.2f %8.4f %6.3f %6.3f %+8.2f %+7.2f %7.2f %7.2f %8.2f %8.2f %9.4f"
                  % (cell, m["coll"], m["reach"], m["timeout"], m["fs"], m["auc"],
                     m["auc_bnd"], m["coll"] - ctrl["coll"], m["reach"] - ctrl["reach"],
                     m["act_epi"], 100 * sm["act"], 100 * sm["miss"], 100 * sm["above"],
                     m["fs_near"]))
            shift_res[cell] = dict(
                per_seed_fs=[p["fs"] for p in per], fs_ms=ms([p["fs"] for p in per]),
                per_seed_coll=[p["coll"] for p in per], coll_ms=ms([p["coll"] for p in per]),
                per_seed_reach=[p["reach"] for p in per], reach_ms=ms([p["reach"] for p in per]),
                per_seed_auc=[p["auc"] for p in per], auc_ms=ms([p["auc"] for p in per]),
                per_seed_act=[p["act_epi"] for p in per], act_ms=ms([p["act_epi"] for p in per]),
                act_step=float(sm["act"]), miss=float(sm["miss"]), above=float(sm["above"]),
                fs_near=m["fs_near"], pooled_fs=m["fs"], pooled_coll=m["coll"],
                pooled_reach=m["reach"], pooled_auc=m["auc"])
        res[shift] = shift_res

    print("\n### DECISION RULES (spec Section 7; pooled IID fs)")
    iid = res["iid"]
    s5 = res["s5_goal_distance"]
    f_d = iid["D"]["pooled_fs"]
    f_e = iid["E"]["pooled_fs"]
    f_oo = iid["O/O"]["pooled_fs"]
    f_aa = iid["A/A"]["pooled_fs"]
    f_a = iid["A"]["pooled_fs"]
    s5_d = s5["D"]["pooled_fs"]
    s5_oo = s5["O/O"]["pooled_fs"]
    s5_e = s5["E"]["pooled_fs"]
    print("IID fs:  D=%.4f%%  E=%.4f%%  O/O=%.4f%%  A/A=%.4f%%  frozen=%.4f%%"
          % (f_d, f_e, f_oo, f_aa, f_a))
    print("S5  fs:  D=%.4f%%  E=%.4f%%  O/O=%.4f%%" % (s5_d, s5_e, s5_oo))
    print("SUCCESS gate 1 (IID fs(D) <= 0.20%%): %s" % (f_d <= 0.20))
    print("SUCCESS gate 2 (S5 fs(D) <= 0.10%%):  %s" % (s5_d <= 0.10))
    d_iid = iid["D"]
    gates = {
        "IID actE <= 65": d_iid["act_ms"][0] <= 65.0,
        "IID AUC >= 0.90": d_iid["pooled_auc"] >= 0.90,
        "IID reach >= 77": d_iid["pooled_reach"] >= 77.0,
        "S5 reach >= 55": s5["D"]["pooled_reach"] >= 55.0,
        "S5 coll <= 3.5": s5["D"]["pooled_coll"] <= 3.5,
    }
    for k, v in gates.items():
        print("STABILITY %s: %s" % (k, v))
    print("ABLATION control (E IID fs >= 0.84%% = 0.5 x A/O): %s" % (f_e >= 0.84))
    print("PARTIAL: S5 met & IID in (0.20,0.40]: %s" % (s5_d <= 0.10 and 0.20 < f_d <= 0.40))
    print("PARTIAL: IID met & S5 in (0.10,0.50]: %s" % (f_d <= 0.20 and 0.10 < s5_d <= 0.50))
    print("FAILURE: S5 > 0.50: %s | IID >= O/O: %s" % (s5_d > 0.50, f_d >= f_oo))
    with open("/tmp/opencode/d1_spcer_analyze.json", "w") as f:
        json.dump(res, f, indent=2, default=str)


if __name__ == "__main__":
    main()
