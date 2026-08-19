"""S5 goal-distance stratification analysis (read-only, no model writes).

Stratifies per-step and per-episode data by goal distance, covering the RA
training-support region ([0, 7.5] m) and the OOD far-goal region (> 7.5 m),
for IID and S5 conditions, and tests whether degradation is specific to
outside-support inputs vs another covariate correlated with goal distance.

Usage: python s5_stratify.py
Output: tables to stdout. Plots to docs/.
"""
import os
import sys

import numpy as np
import torch
from scipy import stats as ss
from sklearn.metrics import roc_auc_score
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUPPORT_EDGE = 7.5  # RA training goal-channel support: pos_1 in [6,7.5] -> norm in [0,7.5]
TWIST_EPS = 0.05
DOCS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")


def load_cond(files):
    """Concatenate per-step tensors across seeds into pooled numpy arrays."""
    ra_all, vp_all, rec_all, col_all, gd_all, dones_all = [], [], [], [], [], []
    for f in files:
        d = torch.load(f, map_location="cpu")
        T = d["ra_obs"].shape[0]
        ra_all.append(d["ra_obs"][:T].float().numpy())
        vp_all.append(d["v_pred"][:T].float().squeeze(-1).numpy())
        rec_all.append(d["recovery"][:T].bool().numpy())
        col_all.append(d["collision"][:T].bool().numpy())
        gd_all.append(d["goal_dist"][:T].float().numpy())
        dones_all.append(d["dones"][:T].bool().numpy())
    Tmin = min(a.shape[0] for a in ra_all)
    ra_all = [a[:Tmin] for a in ra_all]
    vp_all = [a[:Tmin] for a in vp_all]
    rec_all = [a[:Tmin] for a in rec_all]
    col_all = [a[:Tmin] for a in col_all]
    gd_all = [a[:Tmin] for a in gd_all]
    dones_all = [a[:Tmin] for a in dones_all]
    return dict(
        ra_obs=np.concatenate(ra_all, 1),
        v_pred=np.concatenate(vp_all, 1),
        recovery=np.concatenate(rec_all, 1),
        collision=np.concatenate(col_all, 1),
        goal_dist=np.concatenate(gd_all, 1),
        dones=np.concatenate(dones_all, 1),
    )


def episode_table(data):
    """Per-episode bins by goal distance at reset (goal_dist at first step after reset)."""
    gd, vp, col, rec, dones = data["goal_dist"], data["v_pred"], data["collision"], data["recovery"], data["dones"]
    T, n = dones.shape
    rows = []
    for e in range(n):
        g_reset = None
        vmin = vmax = vmean = vlast = 0.0
        cnt = 0
        rec_flag = False
        for t in range(T):
            if dones[t, e]:
                outcome = 0 if col[t, e] else (1 if gd[t, e] < 0.65 else 2)
                rows.append(dict(gr=g_reset, outcome=outcome, rec=rec_flag, vlast=vlast,
                                 vmin=vmin if cnt else 0.0, vmax=vmax if cnt else 0.0,
                                 vmean=(vmean / cnt) if cnt else 0.0))
                g_reset = None
                cnt = 0
                rec_flag = False
                vmin = vmax = vmean = 0.0
                continue
            if g_reset is None:
                g_reset = gd[t, e]
            v = vp[t, e]
            if cnt == 0:
                vmin = vmax = vmean = v
            else:
                vmin, vmax = min(vmin, v), max(vmax, v)
                vmean += v
            vlast = v
            cnt += 1
            rec_flag = rec_flag or rec[t, e]
    return rows


def bin_report_perstep(cond, data, edges):
    gd = data["goal_dist"].ravel()
    vp = data["v_pred"].ravel()
    col = data["collision"].ravel()
    rec = data["recovery"].ravel()
    ra = data["ra_obs"].reshape(-1, 19)
    speed = np.linalg.norm(ra[:, 0:3], axis=-1)
    ang = np.linalg.norm(ra[:, 3:6], axis=-1)
    ray_min = ra[:, 8:].min(axis=-1)
    print("\n=== %s per-step bins (goal distance = ra_obs goal-channel norm) ===" % cond)
    print("bin        | N steps | v_pred mean/med | P(coll) | AUC   | rec frac | P(coll|rec on) | P(coll|rec off) | false-safe* | speed | ray_min")
    out = []
    gnorm = np.linalg.norm(ra[:, 6:8], axis=-1)
    for lo, hi in edges:
        m = (gnorm >= lo) & (gnorm < hi)
        N = m.sum()
        if N < 100:
            continue
        vp_b, col_b, rec_b = vp[m], col[m], rec[m]
        auc = roc_auc_score(col_b, vp_b) if col_b.sum() >= 20 and (~col_b).sum() >= 20 else float("nan")
        rec_on = m & rec
        rec_off = m & ~rec
        pc_on = col[rec_on].mean() if rec_on.sum() > 0 else float("nan")
        pc_off = col[rec_off].mean() if rec_off.sum() > 0 else float("nan")
        fs = col_b & (vp_b <= -TWIST_EPS)  # collision predicted safe
        print("%5.1f-%5.1f | %7d | %+6.3f/%+6.3f | %6.4f | %4.3f | %6.4f  | %6.4f   | %6.4f    | %8.4f | %4.2f | %6.2f" %
              (lo, hi, N, vp_b.mean(), np.median(vp_b), col_b.mean(), auc, rec_b.mean(), pc_on, pc_off,
               fs.mean(), speed[m].mean(), ray_min[m].mean()))
        out.append(dict(lo=lo, hi=hi, N=N, vmean=vp_b.mean(), vmed=np.median(vp_b), pc=col_b.mean(),
                        auc=auc, rec=rec_b.mean(), fs=fs.mean(), speed=speed[m].mean(), ray=ray_min[m].mean()))
    return out


def bin_report_episodes(cond, rows, edges):
    gr = np.array([r["gr"] for r in rows], dtype=float)
    oc = np.array([r["outcome"] for r in rows])
    rec = np.array([r["rec"] for r in rows])
    vlast = np.array([r["vlast"] for r in rows])
    print("\n=== %s per-episode bins by goal distance at RESET ===" % cond)
    print("reset bin | N eps | coll% | reach% | time% | false-safe% | false-recov% | v_last mean")
    out = []
    for lo, hi in edges:
        m = (gr >= lo) & (gr < hi)
        N = m.sum()
        if N < 50:
            continue
        oc_b, rec_b, vl_b = oc[m], rec[m], vlast[m]
        coll = oc_b == 0
        reach = oc_b == 1
        fs = coll & ~rec_b                      # collision without RA ever firing
        fr = reach & rec_b                      # reached despite RA firing (over-trigger)
        print("%5.1f-%5.1f | %6d | %5.2f | %6.2f | %5.2f | %8.4f | %9.4f | %+6.3f" %
              (lo, hi, N, 100 * coll.mean(), 100 * reach.mean(), 100 * (oc_b == 2).mean(),
               100 * fs.mean(), 100 * fr.mean(), vl_b.mean()))
        out.append(dict(lo=lo, hi=hi, N=N, coll=100 * coll.mean(), reach=100 * reach.mean(),
                        fs=100 * fs.mean(), fr=100 * fr.mean()))
    return out


def covariate_driving(cond, data, edges):
    """For in-support bins: does S5 differ from IID? For OOD bins: what drives v_pred?"""
    gd = np.linalg.norm(data["ra_obs"].reshape(-1, 19)[:, 6:8], axis=-1)
    vp = data["v_pred"].ravel()
    col = data["collision"].ravel()
    ra = data["ra_obs"].reshape(-1, 19)
    speed = np.linalg.norm(ra[:, 0:3], axis=-1)
    ang = np.linalg.norm(ra[:, 3:6], axis=-1)
    ray_min = ra[:, 8:].min(axis=-1)
    # time into episode (steps since last reset) - approximate per env
    dones = data["dones"]
    T, n = dones.shape
    step_since = np.zeros_like(dones, dtype=np.int32)
    for e in range(n):
        idx = np.flatnonzero(dones[:, e])
        prev = -1
        for j in idx:
            step_since[prev + 1:j + 1, e] = np.arange(j - prev)
            prev = j
        if prev < T - 1:
            step_since[prev + 1:, e] = np.arange(T - 1 - prev)
    step_since = step_since.ravel()
    print("\n=== %s: within-bin correlation of v_pred with covariates (Pearson r) ===" % cond)
    print("bin        | v~goal | v~speed | v~ang | v~ray_min | v~step_since | coll~goal | coll~v_pred")
    for lo, hi in edges:
        m = (gd >= lo) & (gd < hi)
        N = m.sum()
        if N < 1000:
            continue
        def r(a, b):
            return ss.pearsonr(a[m], b[m])[0] if m.sum() > 10 else float("nan")
        print("%5.1f-%5.1f | %+5.2f  | %+5.2f   | %+5.2f | %+7.2f   | %+9.2f      | %+7.2f    | %+7.2f" %
              (lo, hi, r(gd, vp), r(speed, vp), r(ang, vp), r(ray_min, vp), r(step_since, vp),
               r(gd, col), r(vp, col)))


def plot_strat(iid, s5, edges):
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    for ax, key, lab in [(axs[0, 0], "pc", "P(collision)"), (axs[0, 1], "auc", "AUC(v_pred|coll)"),
                         (axs[1, 0], "fs", "false-safe frac"), (axs[1, 1], "vmean", "mean v_pred")]:
        for cond, res, c in [("IID", iid, "tab:blue"), ("S5", s5, "tab:red")]:
            xs = [(r["lo"] + r["hi"]) / 2 for r in res if key in r]
            ys = [r[key] for r in res if key in r]
            ax.plot(xs, ys, "o-", color=c, label=cond)
        ax.axvline(SUPPORT_EDGE, color="k", ls="--", lw=1)
        ax.set_xlabel("goal distance (m)")
        ax.set_ylabel(lab)
        ax.legend()
        ax.set_title(lab)
    plt.tight_layout()
    p = os.path.join(DOCS, "s5_stratification.png")
    plt.savefig(p, dpi=110)
    print("plot saved:", p)


if __name__ == "__main__":
    import glob
    iid = load_cond(sorted(glob.glob("data_s5_diag/diag_iid_s*.pt")))
    s5 = load_cond(sorted(glob.glob("data_s5_diag/diag_s5_s*.pt")))
    edges = [(0, 2), (2, 4), (4, 6), (6, 7.5), (7.5, 8.5), (8.5, 9.5), (9.5, 10.5), (10.5, 12)]
    iid_res = bin_report_perstep("IID", iid, edges)
    s5_res = bin_report_perstep("S5", s5, edges)
    iid_ep = bin_report_episodes("IID", episode_table(iid), [(6, 7), (7, 7.5), (7.5, 8.5)])
    s5_ep = bin_report_episodes("S5", episode_table(s5), [(7.5, 9), (9, 10), (10, 11), (11, 12)])
    covariate_driving("IID", iid, edges)
    covariate_driving("S5", s5, edges)
    plot_strat(iid_res, s5_res, edges)
    print("\nSUPPORT EDGE = %.1f m (RA training goal-channel support [0, %.1f])" % (SUPPORT_EDGE, SUPPORT_EDGE))
