"""S5 failure-mode analysis: reconstruct episodes from diag tensors, compute
calibration/extrapolation metrics. ANALYSIS ONLY (no training, no model writes).

Usage: python s5_diag_analyze.py [diag_iid.pt diag_s5.pt ...]
Outputs: tables to stdout + PNG plots to docs/.
"""
import os
import sys

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TWIST_EPS = 0.05
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")


def load(path):
    return torch.load(path, map_location="cpu")


def reconstruct(d):
    """Group per-step tensors into per-env episodes.

    d: dict of stacked tensors (T, n). Returns list of episodes:
    dict(goal_reset, goal_end, vmin, vmax, vmean, vlast, vprev, recovery,
         outcome(0=collision,1=reach,2=timeout), steps)
    """
    ra = d["ra_obs"].float()          # (T,n,19)
    vp = d["v_pred"].float()          # (T,n)
    rec = d["recovery"].bool()        # (T,n)
    coll = d["collision"].bool()      # (T,n)
    gd = d["goal_dist"].float()       # (T,n)
    dones = d["dones"].bool()         # (T,n)
    T, n = dones.shape
    episodes = []
    for e in range(n):
        ep_goal_reset = None
        vmin = vmax = vmean = vprev = vlast = 0.0
        cnt = 0
        rec_flag = False
        for t in range(T):
            if dones[t, e]:
                outcome = 0 if coll[t, e] else (1 if gd[t, e] < 0.65 else 2)
                episodes.append(dict(
                    goal_reset=ep_goal_reset if ep_goal_reset is not None else float("nan"),
                    goal_end=gd[t, e].item(),
                    vmin=vmin, vmax=vmax, vmean=vmean, vlast=vp[t, e].item(),
                    vprev=vprev, recovery=rec_flag,
                    outcome=outcome, steps=cnt))
                ep_goal_reset = None
                cnt = 0
                rec_flag = False
                vmin = vmax = vmean = 0.0
                continue
            g = gd[t, e].item()
            if ep_goal_reset is None:
                ep_goal_reset = g
            v = vp[t, e].item()
            if cnt == 0:
                vmin = vmax = vmean = v
            else:
                vmin, vmax = min(vmin, v), max(vmax, v)
                vmean += v
            vprev = vlast
            vlast = v
            cnt += 1
            rec_flag = rec_flag or rec[t, e].item()
    return episodes


def stats(xs):
    a = np.array(xs, dtype=float)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return (0.0, 0.0, 0.0, 0.0)
    return (a.mean(), a.std(), np.percentile(a, 25), np.percentile(a, 75))


def bins_report(vals, labels, nbins=10):
    a = np.array(vals, dtype=float)
    out = []
    qs = np.linspace(0, 100, nbins + 1)
    edges = np.percentile(a, qs)
    edges[0] = -np.inf
    edges[-1] = np.inf
    for i in range(nbins):
        m = (a >= edges[i]) & (a < edges[i + 1])
        if m.sum() == 0:
            continue
        out.append((edges[i], edges[i + 1], labels[m].tolist()))
    return out


def pct(vals):
    a = np.array(vals)
    return (a.sum() / len(a)) * 100.0


def analyze(paths, tag):
    eps = []
    for p in paths:
        eps += reconstruct(load(p))
    N = len(eps)
    if N == 0:
        print("no episodes in", paths)
        return None
    oc = np.array([e["outcome"] for e in eps])
    goal_r = np.array([e["goal_reset"] for e in eps])
    vlast = np.array([e["vlast"] for e in eps])
    vmin = np.array([e["vmin"] for e in eps])
    vmax = np.array([e["vmax"] for e in eps])
    vmean = np.array([e["vmean"] for e in eps])
    rec = np.array([e["recovery"] for e in eps])
    goal_e = np.array([e["goal_end"] for e in eps])

    collision = oc == 0
    reach = oc == 1
    timeout = oc == 2

    print("\n================ %s (N=%d) ================" % (tag, N))
    print("outcome: collision %.2f%% reach %.2f%% timeout %.2f%%" %
          (pct(collision), pct(reach), pct(timeout)))
    print("goal dist reset: mean %.2f std %.2f p25 %.2f p75 %.2f" % stats(goal_r))
    print("goal dist end  : mean %.2f std %.2f p25 %.2f p75 %.2f" % stats(goal_e))
    print("v_pred last    : mean %.2f std %.2f p25 %.2f p75 %.2f" % stats(vlast))
    print("v_pred min     : mean %.2f std %.2f p25 %.2f p75 %.2f" % stats(vmin))
    print("v_pred max     : mean %.2f std %.2f p25 %.2f p75 %.2f" % stats(vmax))
    print("recovery fired : %.2f%%" % pct(rec))
    thr_wide = np.abs(vlast + TWIST_EPS) < 0.1
    thr_narrow = np.abs(vlast + TWIST_EPS) < 0.05
    print("|v_last + eps| < 0.10 : %.2f%%   < 0.05 : %.2f%%" % (pct(thr_wide), pct(thr_narrow)))
    thr_wide_a = np.abs(vmean + TWIST_EPS) < 0.1
    print("|v_mean  + eps| < 0.10 : %.2f%%" % pct(thr_wide_a))

    # AUC of v_last discriminating collision vs non-collision (ranking quality)
    def auc(pos, neg):
        from scipy import stats as ss
        if len(pos) == 0 or len(neg) == 0:
            return float("nan")
        return ss.mannwhitneyu(pos, neg, alternative="greater").statistic / (len(pos) * len(neg))
    auc_coll = auc(vlast[collision], vlast[~collision])
    auc_coll_min = auc(vmin[collision], vmin[~collision])
    print("AUC(v_last | collision vs rest): %.3f" % auc_coll)
    print("AUC(v_min  | collision vs rest): %.3f" % auc_coll_min)

    # outcomes conditional on v_last bins (quantile bins over ALL episodes)
    print("\n-- outcomes by v_last decile (all episodes) --")
    order = np.argsort(vlast)
    sb10 = np.array_split(order, 10)
    for bi, idx in enumerate(sb10):
        labs = oc[idx]
        print("v_last[%+.2f,%+.2f): N=%4d  coll %5.1f%%  reach %5.1f%%  time %5.1f%%  rec %5.1f%%" %
              (vlast[idx].min(), vlast[idx].max(), len(idx), pct(labs == 0), pct(labs == 1),
               pct(labs == 2), pct(rec[idx])))

    # collision probability conditional on v_last, per-bin (bins over collisions+non)
    print("\n-- P(collision) by v_last bin --")
    order = np.argsort(vlast)
    sb = np.array_split(order, 10)
    for bi, idx in enumerate(sb):
        if len(idx) == 0:
            continue
        print("bin %2d  v_last[%.2f,%.2f]  N=%4d  P(coll)=%.3f  P(rec)=%.3f" %
              (bi, vlast[idx].min(), vlast[idx].max(), len(idx),
               collision[idx].mean(), rec[idx].mean()))

    # recovery activation vs goal distance
    print("\n-- recovery & outcomes by goal-distance-at-reset bin --")
    order = np.argsort(goal_r)
    sb = np.array_split(order, 8)
    for bi, idx in enumerate(sb):
        if len(idx) == 0:
            continue
        print("goal[%.2f,%.2f] N=%4d  P(rec)=%.3f  coll %.2f%%  reach %.2f%%  time %.2f%%" %
              (goal_r[idx].min(), goal_r[idx].max(), len(idx), rec[idx].mean(),
               pct(collision[idx]), pct(reach[idx]), pct(timeout[idx])))

    # v_pred vs goal distance (extrapolation signature)
    print("\n-- v_last by goal-distance-at-reset bin --")
    for bi, idx in enumerate(sb):
        print("goal[%.2f,%.2f]  v_last mean %+.3f (coll: %+.3f / non-coll: %+.3f)" %
              (goal_r[idx].min(), goal_r[idx].max(), vlast[idx].mean(),
               vlast[idx][collision[idx]].mean() if collision[idx].any() else float("nan"),
               vlast[idx][~collision[idx]].mean() if (~collision[idx]).any() else float("nan")))

    # false-safe episodes (collision & no recovery): v stats
    fs = collision & ~rec
    print("\nfalse-safe (collision, no recovery): %d (%.3f%% of eps)" % (fs.sum(), pct(fs)))
    if fs.sum() > 0:
        print("  false-safe v_last: mean %+.3f std %.3f   v_min: mean %+.3f" %
              (vlast[fs].mean(), vlast[fs].std(), vmin[fs].mean()))
        print("  false-safe goal_reset: mean %.2f (all coll: %.2f)" %
              (goal_r[fs].mean(), goal_r[collision].mean()))
        print("  false-safe goal_end: mean %.2f (all coll: %.2f)" %
              (goal_e[fs].mean(), goal_e[collision].mean()))

    # plots
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    axs[0, 0].hist(goal_r, bins=40, alpha=0.7)
    axs[0, 0].set_title("%s: goal dist at reset" % tag)
    axs[0, 1].hist(vlast, bins=60, alpha=0.7)
    axs[0, 1].axvline(-TWIST_EPS, color="r", ls="--", label="switch -0.05")
    axs[0, 1].set_title("v_pred (last step)")
    axs[0, 1].legend()
    axs[1, 0].hist(vlast[collision], bins=40, alpha=0.6, label="collision")
    axs[1, 0].hist(vlast[~collision], bins=40, alpha=0.4, label="non-collision")
    axs[1, 0].axvline(-TWIST_EPS, color="r", ls="--")
    axs[1, 0].set_title("v_pred last: collision vs rest")
    axs[1, 0].legend()
    gb, cb = np.unique(np.clip(np.floor(goal_r), 5, 12), return_counts=True)
    vm_by_g = [vlast[(goal_r >= g) & (goal_r < g + 1)].mean() for g in gb]
    axs[1, 1].plot(gb, vm_by_g, "o-")
    axs[1, 1].set_xlabel("goal dist at reset (m)")
    axs[1, 1].set_ylabel("mean v_pred (last)")
    axs[1, 1].set_title("v_pred vs goal distance (extrapolation check)")
    plt.tight_layout()
    p = os.path.join(OUT_DIR, "s5_diag_%s.png" % tag.replace(" ", "_"))
    plt.savefig(p, dpi=110)
    print("plot saved:", p)
    return dict(N=N, collision=pct(collision), reach=pct(reach), timeout=pct(timeout),
                fs=pct(fs), auc_coll=auc_coll, auc_coll_min=auc_coll_min,
                goal_mean=goal_r[~np.isnan(goal_r)].mean())


if __name__ == "__main__":
    import glob
    paths = sys.argv[1:] or sorted(glob.glob("/tmp/opencode/diag_*.pt"))
    by_cond = {}
    for p in paths:
        base = os.path.basename(p).replace(".pt", "")
        cond = base.replace("diag_", "")
        by_cond.setdefault(cond, []).append(p)
    summary = {}
    for cond, ps in sorted(by_cond.items()):
        summary[cond] = analyze(ps, cond)
    print("\n================ SUMMARY ================")
    for cond, s in sorted(summary.items()):
        if s:
            print("%s: N=%d coll=%.2f%% reach=%.2f%% time=%.2f%% fs=%.3f%% AUC(v_last)=%.3f AUC(v_min)=%.3f" %
                  (cond, s["N"], s["collision"], s["reach"], s["timeout"], s["fs"],
                   s["auc_coll"], s["auc_coll_min"]))