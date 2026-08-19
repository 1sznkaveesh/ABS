"""Final analysis: OFF-replay content attribution (spec
docs/OFF_REPLAY_CONTENT_ATTRIBUTION_SPEC.md). Cells:
  E/O = ACTIVE states + OFF-level collision content (files EO_*)
  M/O = OFF content + ACTIVE-conditional goal-norm states (files MO_*)
References (accepted 2x2 corpus): O/O = Coff_*, A/O = AO_*, A/A = C_*,
A = frozen canonical, CTRL = no-RA.

Reuses the accepted study's metric definitions verbatim (d1_off_analyze).

Usage: python d1_content_analyze.py > /tmp/opencode/d1_content_analyze.txt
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

CELL = {"E/O": "EO", "M/O": "MO", "O/O": "Coff", "A/O": "AO", "A/A": "C",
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
    print("OFF-REPLAY CONTENT-ATTRIBUTION STUDY - FINAL ANALYSIS (held-out seeds 23/24/25)")
    print("=" * 104)
    res = {}
    for shift in SHIFTS:
        ctrl_eps, _ = M.load_arm("CTRL", shift)
        ctrl = M.ep_metrics(M.pooled_eps(ctrl_eps))
        print("\n### shift: %s  (CTRL: coll=%.2f%% reach=%.2f%%)" % (shift, ctrl["coll"], ctrl["reach"]))
        print("%-5s %8s %8s %8s %9s %6s %7s %9s %8s %8s %8s %8s %9s %10s"
              % ("cell", "coll%", "reach%", "time%", "fs%", "AUC", "AUCbnd",
                 "cutpp", "reachD", "actE%", "actS%", "miss@sw", "above%", "fs_near"))
        shift_res = {}
        for cell in ("E/O", "M/O", "O/O", "A/O", "A/A", "A"):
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

    print("\n### DECISION RULES (spec Section 3; pooled IID fs)")
    iid = res["iid"]
    f_eo = iid["E/O"]["pooled_fs"]
    f_mo = iid["M/O"]["pooled_fs"]
    f_oo = iid["O/O"]["pooled_fs"]
    f_ao = iid["A/O"]["pooled_fs"]
    print("E/O fs = %.4f%% | M/O fs = %.4f%% | O/O fs = %.4f%% | A/O fs = %.4f%%" %
          (f_eo, f_mo, f_oo, f_ao))
    print("H1 supported (E/O <= 2x O/O = %.4f%%): %s" % (2 * f_oo, f_eo <= 2 * f_oo))
    print("H1 falsified (E/O >= 0.5 x A/O = %.4f%%): %s" % (0.5 * f_ao, f_eo >= 0.5 * f_ao))
    print("M/O <= 2x O/O (= %.4f%%) -> H1 (states irrelevant): %s" % (2 * f_oo, f_mo <= 2 * f_oo))
    print("M/O >= 2x O/O -> H2 (state distribution raises fs): %s" % (f_mo >= 2 * f_oo))
    # secondary pattern checks
    for cell in ("E/O", "M/O"):
        c = iid[cell]
        s5 = res["s5_goal_distance"][cell]
        print("%s: IID fs=%.4f%% actE=%.2f%% AUC=%.3f | S5 fs=%.4f%% coll=%.2f%% actE=%.2f%% AUC=%.3f"
              % (cell, c["pooled_fs"], c["act_ms"][0], c["pooled_auc"],
                 s5["pooled_fs"], s5["pooled_coll"], s5["act_ms"][0], s5["pooled_auc"]))
    with open("/tmp/opencode/d1_content_analyze.json", "w") as f:
        json.dump(res, f, indent=2, default=str)


if __name__ == "__main__":
    main()