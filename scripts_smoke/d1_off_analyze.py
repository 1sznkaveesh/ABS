"""Final analysis: RECOVERY_OFF target-isolation study (spec 12-13, 11a, 17).

Arms (eval files, seeds 23/24/25):
  A    = frozen canonical RA (EXISTING)
  B    = D1-ACTIVE (previous arm C files; ckpt d1_l1e-3_s21_round3_full.pt)
  C    = D1-OFF (NEW Coff files; ckpt d1_off_l1e-3_s21_round3_full.pt)
  CTRL = no-RA reference (EXISTING)

Computes, per arm x shift: episodic outcome rates, fs, AUC, decision-boundary
AUC, collision cut / reach delta vs CTRL, activation (episodic + per-step),
recovery success / failed-recovery / unnecessary, per-step miss rate at the
switch, P(collision | v_pred bin) on fixed bins, fs near threshold; then the
predeclared verdicts C1-C5 + AUC guards; then the diagnostic control (frozen RA
on recovery-OFF data) and the condition-matching table.

Usage: python d1_off_analyze.py > /tmp/opencode/d1_off_analyze.txt
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SEEDS = [23, 24, 25]
SHIFTS = ["iid", "s5_goal_distance"]
_DATA_ROOT = os.environ.get("DATA_ROOT", "/home/kaveesh/New/experiments/ABS/data_s5_diag")
EVAL = os.path.join(_DATA_ROOT, "eval")
DATA = _DATA_ROOT
TWIST_EPS = 0.05
BINS = [(-1.0, -0.3), (-0.3, -0.15), (-0.15, -0.10), (-0.10, -0.07),
        (-0.07, -0.05), (-0.05, -0.03), (-0.03, -0.01), (-0.01, 0.01),
        (0.01, 0.05), (0.05, 0.10), (0.10, 0.30), (0.30, 1.0)]


def pct(x):
    return 100.0 * float(x)


def reconstruct_vec(d):
    """Byte-equivalent to d1_analyze.reconstruct_vec (verified in prev exp)."""
    vp = d["v_pred"].float()
    rec = d["recovery"].bool()
    coll = d["collision"].bool()
    gd = d["goal_dist"].float()
    dones = d["dones"].bool()
    T, n = dones.shape
    eps = []
    for e in range(n):
        u = torch.nonzero(dones[:, e]).flatten()
        if u.numel() == 0:
            continue
        u = u.tolist()
        for k, uk in enumerate(u):
            bk = (u[k - 1] + 1) if k else 0
            seg = vp[bk:uk, e]
            if seg.numel() == 0:
                vmin = vmax = vmean = 0.0
                vprev = 0.0
            else:
                vmin, vmax = seg.min().item(), seg.max().item()
                vmean = seg.sum().item()
                vprev = vp[uk - 1, e].item() if uk > bk else 0.0
            g_reset = gd[bk, e].item() if uk > bk else float("nan")
            eps.append(dict(
                goal_reset=g_reset, goal_end=gd[uk, e].item(),
                vmin=vmin, vmax=vmax, vmean=vmean, vlast=vp[uk, e].item(),
                vprev=vprev, recovery=bool(rec[bk:uk, e].any().item()),
                outcome=0 if coll[uk, e].item() else (1 if gd[uk, e].item() < 0.65 else 2),
                steps=int(uk - bk)))
    return eps


def step_arrays(d):
    T, n = d["dones"].shape
    vp = d["v_pred"].squeeze(-1).float()
    m = min(T, vp.shape[0] - 1)
    v = vp[1:1 + m]
    c = d["collision"].bool()[:m]
    r = d["recovery"].bool()[1:1 + m]
    return v, c, r


FILE_PREFIX = {"A": "A", "B": "C", "C": "Coff", "CTRL": "CTRL"}


def load_arm(arm, shift):
    eps, steps = [], []
    for s in SEEDS:
        p = os.path.join(EVAL, "%s_%s_s%d.pt" % (FILE_PREFIX[arm], shift, s))
        assert os.path.isfile(p), "missing %s" % p
        d = torch.load(p, map_location="cpu")
        eps.append(reconstruct_vec(d))
        steps.append(step_arrays(d))
    return eps, steps


def ep_metrics(eps):
    oc = np.array([e["outcome"] for e in eps])
    vlast = np.array([e["vlast"] for e in eps])
    vmax = np.array([e["vmax"] for e in eps])
    rec = np.array([e["recovery"] for e in eps])
    goal_r = np.array([e["goal_reset"] for e in eps])
    coll = oc == 0
    reach = oc == 1
    fs = coll & ~rec
    from scipy import stats as ss
    def auc_sel(sel):
        return (ss.mannwhitneyu(vlast[sel & coll], vlast[sel & ~coll], alternative="greater").statistic /
                (max((sel & coll).sum(), 1) * max((sel & ~coll).sum(), 1))
                if (sel & coll).sum() and (sel & ~coll).sum() else float("nan"))
    auc_all = auc_sel(np.ones(len(eps), bool))
    bnd = (vlast >= -0.20) & (vlast <= 0.10)
    auc_bnd = auc_sel(bnd)
    fs_near = (coll & ~rec & (vmax > -0.05) & (vmax <= 0.10)).mean() * 100 if len(eps) else float("nan")
    far = goal_r >= 9.0
    return dict(N=len(eps), coll=pct(coll.mean()), reach=pct(reach.mean()),
                timeout=pct((oc == 2).mean()),
                fs=pct(fs.mean()), auc=auc_all, auc_bnd=auc_bnd, act_epi=pct(rec.mean()),
                rec_success=pct((rec & reach).mean()), rec_fail=pct((rec & coll).mean()),
                rec_unnecessary=pct((rec & reach).mean()),
                coll_no_rec=pct((coll & ~rec).mean()),
                fs_near=fs_near,
                vfar=float(vlast[far].mean()) if far.sum() else float("nan"),
                vnear=float(vlast[~far].mean()) if (~far).sum() else float("nan"),
                vfar_coll=float(vlast[far & coll].mean()) if (far & coll).sum() else float("nan"),
                vfar_non=float(vlast[far & ~coll].mean()) if (far & ~coll).sum() else float("nan"))


def step_metrics(steps):
    """Per-step decision-boundary metrics across seeds."""
    v = torch.cat([s[0] for s in steps])
    c = torch.cat([s[1] for s in steps])
    r = torch.cat([s[2] for s in steps])
    n = v.numel()
    coll = c.bool()
    unsafe = v <= -TWIST_EPS
    miss = (coll & unsafe).sum().item() / max(coll.sum().item(), 1)   # per-step miss rate at switch
    above = (coll & ~unsafe).sum().item() / max(coll.sum().item(), 1)  # collision steps above threshold
    act = r.float().mean().item()
    p_bin = {}
    for lo, hi in BINS:
        m = (v >= lo) & (v < hi)
        p = coll[m].float().mean().item() if m.sum() else float("nan")
        p_bin["[%.2f,%.2f)" % (lo, hi)] = (p, int(m.sum()))
    return dict(miss=miss, above=above, act=act, p_bin=p_bin, n_steps=n,
                unsafe_frac=unsafe.float().mean().item())


def pooled_eps(seeds_eps):
    return [e for eps in seeds_eps for e in eps]


def ms(xs):
    a = np.array([x for x in xs if x == x])
    return (a.mean(), a.std()) if len(a) else (float("nan"), float("nan"))


def main():
    out = {}
    print("=" * 100)
    print("RECOVERY-OFF TARGET-ISOLATION STUDY - FINAL ANALYSIS (seeds 23/24/25)")
    print("=" * 100)
    for shift in SHIFTS:
        ctrl_eps, _ = load_arm("CTRL", shift)
        ctrl = ep_metrics(pooled_eps(ctrl_eps))
        print("\n### shift: %s  (CTRL: coll=%.2f%% reach=%.2f%%)" % (shift, ctrl["coll"], ctrl["reach"]))
        hdr = "%-5s %8s %8s %8s %9s %6s %7s %9s %8s %8s %8s %9s %8s %8s %10s %10s"
        print(hdr % ("arm", "coll%", "reach%", "time%", "fs%", "AUC", "AUCbnd",
                     "cutpp", "reachD", "actE%", "actS%", "vfar", "vnear",
                     "fs_near", "vfar_coll", "vfar_non"))
        arm_eps, arm_steps = {}, {}
        for arm in ("A", "B", "C"):
            eps, steps = load_arm(arm, shift)
            arm_eps[arm] = eps
            arm_steps[arm] = steps
            per = [ep_metrics(e) for e in eps]
            m = ep_metrics(pooled_eps(eps))
            sm = step_metrics(steps)
            print("%-5s %7.2f %7.2f %7.2f %8.4f %6.3f %6.3f %+8.2f %+7.2f %7.2f %7.2f %+8.3f %+7.3f %8.4f %+9.3f %+9.3f"
                  % (arm, m["coll"], m["reach"], m["timeout"], m["fs"], m["auc"],
                     m["auc_bnd"], m["coll"] - ctrl["coll"], m["reach"] - ctrl["reach"],
                     m["act_epi"], 100 * sm["act"], m["vfar"], m["vnear"],
                     m["fs_near"], m["vfar_coll"], m["vfar_non"]))
            out.setdefault(shift, {})[arm] = dict(
                per_seed_fs=[p["fs"] for p in per], fs_ms=ms([p["fs"] for p in per]),
                per_seed_coll=[p["coll"] for p in per],
                per_seed_auc=[p["auc"] for p in per],
                pooled_fs=m["fs"], pooled_coll=m["coll"], pooled_reach=m["reach"],
                pooled_auc=m["auc"], pooled_auc_bnd=m["auc_bnd"],
                coll_delta=m["coll"] - ctrl["coll"], reach_delta=m["reach"] - ctrl["reach"],
                act_epi=m["act_epi"], act_step=sm["act"],
                miss_at_switch=sm["miss"], above_frac=sm["above"],
                fs_near=m["fs_near"], rec_success=m["rec_success"],
                rec_fail=m["rec_fail"], rec_unnecessary=m["rec_unnecessary"],
                p_bin=sm["p_bin"])
    # ----- per-step miss rate + above-threshold fraction (mechanism metrics) -----
    print("\n### per-step decision-boundary metrics (pooled seeds 23/24/25)")
    for shift in SHIFTS:
        print("shift", shift)
        for arm in ("A", "B", "C"):
            eps, steps = load_arm(arm, shift)
            sm = step_metrics(steps)
            print("  %-4s miss@switch(unsafe side)=%6.2f%%  above-thr=%6.2f%%  activation(step)=%6.2f%%"
                  % (arm, 100 * sm["miss"], 100 * sm["above"], 100 * sm["act"]))
    # ----- P(collision | bin) -----
    print("\n### P(collision | v_pred bin), S5 (pooled 23/24/25)")
    _, steps_b = load_arm("B", "s5_goal_distance")
    _, steps_c = load_arm("C", "s5_goal_distance")
    _, steps_a = load_arm("A", "s5_goal_distance")
    sm_b, sm_c, sm_a = step_metrics(steps_b), step_metrics(steps_c), step_metrics(steps_a)
    print("%-14s %-18s %-18s %-18s" % ("bin", "A P(coll|v)", "B P(coll|v)", "C P(coll|v)"))
    for k in sm_a["p_bin"]:
        print("%-14s %12s %12s %12s" % (k,
                                        "%.4f (n=%d)" % sm_a["p_bin"][k],
                                        "%.4f (n=%d)" % sm_b["p_bin"][k],
                                        "%.4f (n=%d)" % sm_c["p_bin"][k]))
    # ----- success criteria -----
    print("\n### predeclared success criteria (pooled seeds 23/24/25)")
    s5 = out["s5_goal_distance"]
    iid = out["iid"]
    def crit(name, cond, detail):
        print("  %-4s %s  %s" % ("PASS" if cond else "FAIL", name, detail))
        return cond
    c1 = crit("C1", s5["C"]["pooled_fs"] <= 0.50, "S5 fs = %.3f%% (<= 0.50)" % s5["C"]["pooled_fs"])
    c2 = crit("C2", iid["C"]["pooled_fs"] <= 0.08, "IID fs = %.4f%% (<= 0.08)" % iid["C"]["pooled_fs"])
    c3 = crit("C3", s5["C"]["coll_delta"] >= -6.5, "S5 cut = %+.2fpp (>= -6.5)" % s5["C"]["coll_delta"])
    c4 = crit("C4", s5["C"]["reach_delta"] >= -8.5, "S5 reachD = %+.2fpp (>= -8.5)" % s5["C"]["reach_delta"])
    c5 = crit("C5", iid["C"]["reach_delta"] >= -1.5, "IID reachD = %+.2fpp (>= -1.5)" % iid["C"]["reach_delta"])
    g1 = crit("G1", s5["C"]["pooled_auc"] >= 0.80, "S5 AUC = %.3f (>= 0.80)" % s5["C"]["pooled_auc"])
    g2 = crit("G2", iid["C"]["pooled_auc"] >= 0.85, "IID AUC = %.3f (>= 0.85)" % iid["C"]["pooled_auc"])
    # mechanism metrics
    print("\n### mechanism/process metrics (reported, not gating)")
    print("  S5 collision-step above-threshold: A=%.2f%% B=%.2f%% C=%.2f%% (target C >= B+10pp)"
          % (100 * s5["A"]["above_frac"], 100 * s5["B"]["above_frac"], 100 * s5["C"]["above_frac"]))
    print("  IID episodic activation: A=%.2f%% B=%.2f%% C=%.2f%% (target C >= 40)"
          % (iid["A"]["act_epi"], iid["B"]["act_epi"], iid["C"]["act_epi"]))
    print("  IID collision: A=%.2f%% B=%.2f%% C=%.2f%% (target C <= 10)"
          % (iid["A"]["pooled_coll"], iid["B"]["pooled_coll"], iid["C"]["pooled_coll"]))
    # ----- diagnostic control 11a -----
    print("\n### diagnostic control 11a: frozen RA on recovery-OFF data (seeds 21/22)")
    ctrl_f = "/tmp/opencode/d1_off_control.json"
    if os.path.isfile(ctrl_f):
        dj = json.load(open(ctrl_f))
        print("%-14s %10s %10s %10s %10s %10s" % ("file", "coll%", "v_mean",
                                                  "v<=thr%", "act%", "collunsafe%"))
        for name, s in dj["diags"].items():
            print("%-14s %9.4f %10.4f %9.3f %9.3f %10.3f" % (
                name, 100 * s["coll_frac"], s["v_mean"], 100 * s["v_frac_below_thr"],
                100 * s["act_frac"], 100 * s["coll_steps_unsafe_frac"]))
    # ----- condition matching 17 -----
    print("\n### condition matching (replay targets, spec 17)")
    for tag, f in [("ACTIVE", "replay_iid_2m_manifest.json"),
                   ("OFF", "replay_iid_2m_off_manifest.json")]:
        mj = json.load(open(os.path.join(DATA, f)))
        cs = mj["condition_stats"]
        print("  %-6s sources=%s n=%d sha=%s g_hs>0=%.5f coll=%.5f done=%.5f goal=%.3f"
              % (tag, [s["file"] for s in mj["sources"]], mj["tuples"],
                 mj["out_sha256"][:12], cs["g_hs_pos_frac"], cs["collision_steps_frac"],
                 cs["done_frac"], cs["goal_norm_mean"]))
    with open("/tmp/opencode/d1_off_analyze.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved /tmp/opencode/d1_off_analyze.json")


if __name__ == "__main__":
    main()