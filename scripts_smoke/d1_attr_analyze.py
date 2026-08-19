"""Final analysis: 2x2 channel-attribution study (spec docs/RA_CHANNEL_ATTRIBUTION_SPEC.md).

Cells (eval files, held-out seeds 23/24/25):
  A/A = ACTIVE replay + ACTIVE online  = EXISTING D1-ACTIVE (files C_*)
  A/O = ACTIVE replay + OFF online    = NEW (files AO_*)
  O/A = OFF replay + ACTIVE online    = NEW (files OA_*)
  O/O = OFF replay + OFF online       = EXISTING D1-OFF (files Coff_*)
  A   = frozen canonical (files A_*), CTRL = no-RA reference.

Reuses the accepted study's metric definitions verbatim (reconstruct_vec,
step_arrays, ep_metrics, step_metrics from d1_off_analyze.py).

Usage: python d1_attr_analyze.py > /tmp/opencode/d1_attr_analyze.txt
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

# cell -> file prefix
CELL = {"A/A": "C", "A/O": "AO", "O/A": "OA", "O/O": "Coff", "A": "A", "CTRL": "CTRL"}


def load_cell(prefix, shift):
    """Like d1_off_analyze.load_arm but with an explicit file prefix."""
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
    out = {}
    print("=" * 104)
    print("2x2 CHANNEL-ATTRIBUTION STUDY - FINAL ANALYSIS (held-out seeds 23/24/25)")
    print("=" * 104)
    for shift in SHIFTS:
        ctrl_eps, _ = M.load_arm("CTRL", shift)
        ctrl = M.ep_metrics(M.pooled_eps(ctrl_eps))
        print("\n### shift: %s  (CTRL: coll=%.2f%% reach=%.2f%%)" % (shift, ctrl["coll"], ctrl["reach"]))
        print("%-5s %8s %8s %8s %9s %6s %7s %9s %8s %8s %8s %8s %9s %10s"
              % ("cell", "coll%", "reach%", "time%", "fs%", "AUC", "AUCbnd",
                 "cutpp", "reachD", "actE%", "actS%", "miss@sw", "above%", "fs_near"))
        res = {}
        for cell in ("A/A", "A/O", "O/A", "O/O", "A"):
            eps, steps = load_cell(CELL[cell], shift)
            per = [M.ep_metrics(e) for e in eps]
            m = M.ep_metrics(M.pooled_eps(eps))
            sm = M.step_metrics(steps)
            print("%-5s %7.2f %7.2f %7.2f %8.4f %6.3f %6.3f %+8.2f %+7.2f %7.2f %7.2f %8.2f %8.2f %9.4f"
                  % (cell, m["coll"], m["reach"], m["timeout"], m["fs"], m["auc"],
                     m["auc_bnd"], m["coll"] - ctrl["coll"], m["reach"] - ctrl["reach"],
                     m["act_epi"], 100 * sm["act"], 100 * sm["miss"], 100 * sm["above"],
                     m["fs_near"]))
            res[cell] = dict(
                per_seed_fs=[p["fs"] for p in per], fs_ms=ms([p["fs"] for p in per]),
                per_seed_coll=[p["coll"] for p in per], coll_ms=ms([p["coll"] for p in per]),
                per_seed_auc=[p["auc"] for p in per],
                pooled_fs=m["fs"], pooled_coll=m["coll"], pooled_reach=m["reach"],
                pooled_timeout=m["timeout"], pooled_auc=m["auc"], pooled_auc_bnd=m["auc_bnd"],
                coll_delta=m["coll"] - ctrl["coll"], reach_delta=m["reach"] - ctrl["reach"],
                act_epi=m["act_epi"], act_step=sm["act"],
                miss_at_switch=sm["miss"], above_frac=sm["above"],
                fs_near=m["fs_near"], rec_success=m["rec_success"], rec_fail=m["rec_fail"],
                rec_unnecessary=m["rec_unnecessary"], p_bin=sm["p_bin"],
                n_steps=sm["n_steps"], unsafe_frac=sm["unsafe_frac"])
        out[shift] = res
    # ----- P(collision | bin) S5 -----
    print("\n### P(collision | v_pred bin), S5 (pooled 23/24/25)")
    print("%-14s %-14s %-14s %-14s %-14s" % ("bin", "A/A", "A/O", "O/A", "O/O"))
    _, stb = load_cell(CELL["A/A"], "s5_goal_distance")
    _, sto = load_cell(CELL["A/O"], "s5_goal_distance")
    _, sta = load_cell(CELL["O/A"], "s5_goal_distance")
    _, stc = load_cell(CELL["O/O"], "s5_goal_distance")
    smb, smo, sma, smc = (M.step_metrics(x) for x in (stb, sto, sta, stc))
    for k in smb["p_bin"]:
        print("%-14s %12s %12s %12s %12s" % (k, "%.4f (n=%d)" % smb["p_bin"][k],
                                             "%.4f (n=%d)" % smo["p_bin"][k],
                                             "%.4f (n=%d)" % sma["p_bin"][k],
                                             "%.4f (n=%d)" % smc["p_bin"][k]))
    # ----- causal pattern (predeclared rules, spec 11) -----
    print("\n### causal pattern (spec 11; primary endpoint = pooled IID fs)")
    iid, s5 = out["iid"], out["s5_goal_distance"]
    f = lambda c: iid[c]["pooled_fs"]  # noqa: E731
    print("IID fs:  A/A=%.4f  A/O=%.4f  O/A=%.4f  O/O=%.4f  (frozen A=%.4f)"
          % (f("A/A"), f("A/O"), f("O/A"), f("O/O"), iid["A"]["pooled_fs"]))
    print("IID coll: A/A=%.2f  A/O=%.2f  O/A=%.2f  O/O=%.2f"
          % (iid["A/A"]["pooled_coll"], iid["A/O"]["pooled_coll"],
             iid["O/A"]["pooled_coll"], iid["O/O"]["pooled_coll"]))
    print("IID actE: A/A=%.2f  A/O=%.2f  O/A=%.2f  O/O=%.2f"
          % (iid["A/A"]["act_epi"], iid["A/O"]["act_epi"],
             iid["O/A"]["act_epi"], iid["O/O"]["act_epi"]))
    print("S5 fs:   A/A=%.4f  A/O=%.4f  O/A=%.4f  O/O=%.4f"
          % (s5["A/A"]["pooled_fs"], s5["A/O"]["pooled_fs"],
             s5["O/A"]["pooled_fs"], s5["O/O"]["pooled_fs"]))
    print("S5 coll: A/A=%.2f  A/O=%.2f  O/A=%.2f  O/O=%.2f"
          % (s5["A/A"]["pooled_coll"], s5["A/O"]["pooled_coll"],
             s5["O/A"]["pooled_coll"], s5["O/O"]["pooled_coll"]))
    print("S5 above-thr: A/A=%.2f  A/O=%.2f  O/A=%.2f  O/O=%.2f"
          % (100 * s5["A/A"]["above_frac"], 100 * s5["A/O"]["above_frac"],
             100 * s5["O/A"]["above_frac"], 100 * s5["O/O"]["above_frac"]))
    print("S5 AUC: A/A=%.3f  A/O=%.3f  O/A=%.3f  O/O=%.3f"
          % (s5["A/A"]["pooled_auc"], s5["A/O"]["pooled_auc"],
             s5["O/A"]["pooled_auc"], s5["O/O"]["pooled_auc"]))
    with open("/tmp/opencode/d1_attr_analyze.json", "w") as fp:
        json.dump(out, fp, indent=2)
    print("\nsaved /tmp/opencode/d1_attr_analyze.json")


if __name__ == "__main__":
    main()