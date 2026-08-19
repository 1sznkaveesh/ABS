"""READ-ONLY mechanistic postmortem of the D1/D2 experiment.

Uses ONLY existing artifacts:
  - data_s5_diag/eval/{A,C,Cp,B2a,B2b,CTRL}_{iid,s5_goal_distance}_s{23,24,25}.pt
  - canonical RA net + D1 round-3 nets (head-swap / same-state analysis)
  - replay buffer composition, D2 fit outputs, training manifests + runlogs

Pairing (verified): decision value for step t (t=0..T-1) is v_pred[t+1]
(= net(ra_obs[t])); recovery[t] == (v_pred[t+1] > -0.05). v_pred[0] is a
pre-loop leftover and is excluded. Net load validated: MAE ~1e-4 vs recorded.

All stats are accumulated per seed and aggregated (pooled) with counts, so
nothing materializes more than one (T_i, n) array at a time.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d1_common import CANONICAL_RA, ADAPT_ROOT  # noqa: E402

EVAL = "/home/kaveesh/New/experiments/ABS/data_s5_diag/eval"
SEEDS = [23, 24, 25]
ARMS = ["A", "C", "Cp"]
SHIFTS = ["iid", "s5_goal_distance"]
TAU0 = -0.05

BINS = np.array([-1.0, -0.3, -0.15, -0.10, -0.07, -0.05, -0.03, -0.01,
                 0.01, 0.05, 0.10, 0.30, 1.0])
SWEEP = np.array([-0.5, -0.3, -0.2, -0.1, -0.07, -0.05, -0.03, 0.0, 0.05, 0.1, 0.2, 0.35, 0.5])

net_frozen = torch.load(CANONICAL_RA, map_location="cpu")
net_c = torch.load(os.path.join(ADAPT_ROOT, "d1_l1e-3_s21", "d1_l1e-3_s21_round3_full.pt"), map_location="cpu")
net_cp = torch.load(os.path.join(ADAPT_ROOT, "d1_l1e-2_s21", "d1_l1e-2_s21_round3_full.pt"), map_location="cpu")

torch.set_grad_enabled(False)
STRIDE = 20  # subsample stride for quantile/corr stats (deterministic)


def step_arrays(d):
    """Aligned step-level arrays. Decision value for step t is v_pred[t+1]
    (one file, C_iid_s24, has v_pred with T rows instead of T+1 -> the final
    step simply has no recorded decision value; aligned via [:m])."""
    T, n = d["dones"].shape
    vp = d["v_pred"].squeeze(-1).float()
    m = min(T, vp.shape[0] - 1)
    v = vp[1:1 + m]
    c = d["collision"].float()[:m]
    r = d["recovery"].float()[1:1 + m]
    g = d["goal_dist"].float()[:m]
    return v, c, r, g


def load(arm, shift, seed):
    return torch.load(os.path.join(EVAL, "%s_%s_s%d.pt" % (arm, shift, seed)), map_location="cpu")


def pct(x):
    return 100.0 * float(x)


def qs_t(x, ps=(5, 10, 25, 50, 75, 90, 95)):
    """Quantiles on a subsample (torch.quantile chokes on >2^31 elements)."""
    f = x.flatten()
    f = f[::STRIDE].float()
    return [round(float(f.quantile(p / 100)), 4) for p in ps]


def bin_risk_counts(v, coll, rec=None, edges=BINS):
    """Accumulate per-bin counts and collision counts for one (T,n) seed."""
    idx = torch.bucketize(v, torch.tensor(edges[1:-1])).flatten().long()
    cnt = torch.bincount(idx, minlength=len(edges) - 1)
    ccnt = torch.bincount(idx[coll.flatten().bool()], minlength=len(edges) - 1)
    if rec is None:
        return cnt, ccnt
    m = (rec == 0).flatten()
    mcnt = torch.bincount(idx[m], minlength=len(edges) - 1)
    mccnt = torch.bincount(idx[m & coll.flatten().bool()], minlength=len(edges) - 1)
    return cnt, ccnt, mcnt, mccnt


def episode_views(d):
    vf = d["v_pred"].float()
    rec = d["recovery"].bool()
    coll = d["collision"].bool()
    gd = d["goal_dist"].float()
    dones = d["dones"].bool()
    T, n = dones.shape
    eps = []
    for e in range(n):
        u = torch.nonzero(dones[:, e]).flatten().tolist()
        if not u:
            continue
        for k, uk in enumerate(u):
            b = (u[k - 1] + 1) if k else 0
            seg = vf[b:uk, e]
            if seg.numel() == 0:
                vlast = vmax = float("nan")
            else:
                vlast, vmax = seg[-1].item(), seg.max().item()
            rseg = rec[b:uk, e]
            any_rec = bool(rseg.any().item())
            first = int(rseg.float().argmax()) if any_rec else -1
            act_gd = float(gd[b + first, e].item()) if any_rec else float("nan")
            act_pos = (first / (uk - b)) if any_rec else float("nan")
            dur = 1.0
            if any_rec:
                runs = torch.diff(torch.cat([torch.tensor([-1.0]), rseg.nonzero().flatten().float()]))
                dur = float(runs.max().item()) if runs.numel() else 1.0
            out = 0 if coll[uk, e].item() else (1 if gd[uk, e].item() < 0.65 else 2)
            eps.append(dict(vlast=vlast, vmax=vmax, rec=any_rec,
                            coll=out == 0, reach=out == 1, gd_end=gd[uk, e].item(),
                            steps=int(uk - b), act_gd=act_gd, act_pos=act_pos,
                            rec_run=dur))
    return eps


def main():
    print("================ 0. NET VALIDATION ================")
    d = load("A", "s5_goal_distance", 23)
    vA = net_frozen(d["ra_obs"].reshape(-1, 19).float()).squeeze(-1).view(d["v_pred"][1:].shape)
    print("canonical vs recorded v_pred[1:]: MAE=%.5f" % (vA - d["v_pred"][1:].float()).abs().mean().item())
    for arm, net in (("C", net_c), ("Cp", net_cp)):
        dd = load(arm, "iid", 23)
        vv = net(dd["ra_obs"].reshape(-1, 19).float()).squeeze(-1).view(dd["v_pred"][1:].shape)
        print("%s net vs recorded: MAE=%.5f" % (arm, (vv - dd["v_pred"][1:].float()).abs().mean().item()))

    print("\n================ 1. VALUE SCALE / THRESHOLD (step-level) ================")
    for shift in SHIFTS:
        for arm in ARMS:
            tot = dict(N=0, coll=0, gt=0, le=0, near=0, just=0, wide=0,
                       vsum=0.0, v2sum=0.0, csum=0.0, cgt=0.0, cle=0.0)
            qacc = []
            for s in SEEDS:
                v, c, r, g = step_arrays(load(arm, shift, s))
                tot["N"] += v.numel(); tot["coll"] += int(c.sum())
                tot["gt"] += int((v > TAU0).sum()); tot["le"] += int((v <= TAU0).sum())
                tot["near"] += int(((v > TAU0 - 0.05) & (v <= TAU0)).sum())
                tot["just"] += int(((v > TAU0) & (v <= TAU0 + 0.05)).sum())
                tot["wide"] += int(((v > -0.15) & (v <= 0.05)).sum())
                tot["vsum"] += float(v.sum()); tot["v2sum"] += float(v.square().sum())
                vc = v[c == 1]
                tot["csum"] += float(vc.sum()); tot["cgt"] += int((vc > TAU0).sum())
                tot["cle"] += int((vc <= TAU0).sum())
                qacc.append(vc)
            vc = torch.cat([x for x in qacc])
            N = tot["N"]; coll = tot["coll"]
            mean = tot["vsum"] / N
            std = (tot["v2sum"] / N - mean * mean) ** 0.5
            print("\n[%s %s] N_steps=%d coll_steps=%d" % (arm, shift, N, coll))
            print("  v: mean=%+.4f std=%.4f | frac v<=-0.05=%.2f%%  v>-0.05=%.2f%%  (-0.10,-0.05]=%.2f%%  (-0.05,0.00]=%.2f%%  (-0.15,0.05]=%.2f%%"
                  % (mean, std, 100 * tot["le"] / N, 100 * tot["gt"] / N,
                     100 * tot["near"] / N, 100 * tot["just"] / N, 100 * tot["wide"] / N))
            print("  v at collision steps: mean=%+.4f q25/50/75=%s  >-0.05: %.2f%%  <=-0.05: %.2f%%"
                  % (tot["csum"] / coll, qs_t(vc)[1:4], 100 * tot["cgt"] / coll, 100 * tot["cle"] / coll))
            # step-value quantiles on subsample
            qv = []
            for s in SEEDS:
                qv.append(step_arrays(load(arm, shift, s))[0].flatten()[::STRIDE])
            print("  v quantiles(q10/50/90) on subsample: %s" % qs_t(torch.cat(qv), (10, 50, 90)))

    print("\n================ 2. CONDITIONAL RISK P(collision | v) ================")
    for shift in SHIFTS:
        print("\n-- %s --" % shift)
        for arm in ARMS:
            cnt, ccnt, mcnt, mccnt = None, None, None, None
            for s in SEEDS:
                v, c, rec, g = step_arrays(load(arm, shift, s))
                a, b, c_, d_ = bin_risk_counts(v, c, rec)
                cnt = a if cnt is None else cnt + a
                ccnt = b if ccnt is None else ccnt + b
                mcnt = c_ if mcnt is None else mcnt + c_
                mccnt = d_ if mccnt is None else mccnt + d_
            print("\n[%s] step-level (all steps):" % arm)
            for i in range(len(BINS) - 1):
                n = int(cnt[i]); rate = ccnt[i] / n if n else float("nan")
                print("    v in [%6.2f,%6.2f): N=%8d coll_rate=%s%%" %
                      (BINS[i], BINS[i + 1], n, "   nan" if rate != rate else "%7.4f" % (100 * rate)))
            print("    step-level, recovery-OFF steps (true agile risk):")
            for i in range(len(BINS) - 1):
                n = int(mcnt[i]); rate = mccnt[i] / n if n else float("nan")
                print("    v in [%6.2f,%6.2f): N=%8d coll_rate=%s%%" %
                      (BINS[i], BINS[i + 1], n, "   nan" if rate != rate else "%7.4f" % (100 * rate)))

    print("\n================ 3+4. EPISODIC VIEW / DECOMPOSITION ================")
    for shift in SHIFTS:
        for arm in ARMS:
            eps = [e for s in SEEDS for e in episode_views(load(arm, shift, s))]
            coll = np.array([e["coll"] for e in eps]); rec = np.array([e["rec"] for e in eps])
            reach = np.array([e["reach"] for e in eps])
            vlast = np.array([e["vlast"] for e in eps])
            act_gds = np.array([e["act_gd"] for e in eps if e["rec"]])
            act_pos = np.array([e["act_pos"] for e in eps if e["rec"]])
            runlen = np.array([e["rec_run"] for e in eps if e["rec"]])
            N = len(eps)
            print("\n[%s %s] N_episodes=%d" % (arm, shift, N))
            print("  coll=%.2f%% reach=%.2f%% | fs(coll&~rec)=%.3f%% failed-rec(coll&rec)=%.3f%% unnec(reach&rec)=%.2f%% act_epi=%.2f%%"
                  % (pct(coll.mean()), pct(reach.mean()), pct((coll & ~rec).mean()),
                     pct((coll & rec).mean()), pct((reach & rec).mean()), pct(rec.mean())))
            print("  rec-only-on-collision frac of activated episodes: %.2f%%; activation saved (reach&rec)/act: %.2f%%"
                  % (pct((coll & rec).mean() / max(rec.mean(), 1e-9)), pct((reach & rec).mean() / max(rec.mean(), 1e-9))))
            print("  activation: median gd@1st act=%.2f m, median pos-in-ep=%.2f, median rec-run=%.1f steps"
                  % (float(np.nanmedian(act_gds)), float(np.nanmedian(act_pos)), float(np.nanmedian(runlen))))
            print("  vlast: coll mean=%+.4f  non-coll mean=%+.4f" % (float(vlast[coll].mean()), float(vlast[~coll].mean())))

    print("\n================ 5. SAME-STATE delta-v (head swap) ================")
    for shift in SHIFTS:
        for arm in ("C", "Cp"):
            net = net_c if arm == "C" else net_cp
            agg = dict(dv_sum=0.0, dv2_sum=0.0, n=0, fire=0, sup=0, add=0,
                       coll=0, cf_gt=0, cd_gt=0, cf_sum=0.0, cd_sum=0.0, dv_coll_sum=0.0)
            cc = []
            corr_gd = []
            for s in SEEDS:
                d = load(arm, shift, s)
                obs = d["ra_obs"].reshape(-1, 19).float()
                vf = net_frozen(obs).squeeze(-1).view(d["dones"].shape)
                vd = net(obs).squeeze(-1).view(d["dones"].shape)
                c = d["collision"].float()
                dv = vd - vf
                gd_obs = obs[:, 6:8].norm(dim=1).view(d["dones"].shape)
                sub = torch.arange(0, dv.numel(), 97)
                corr_gd.append(torch.corrcoef(
                    torch.stack([dv.flatten()[sub].float(), gd_obs.flatten()[sub].float()]))[0, 1].item())
                agg["n"] += dv.numel()
                agg["dv_sum"] += float(dv.sum()); agg["dv2_sum"] += float(dv.square().sum())
                agg["fire"] += int((vf > TAU0).sum())
                agg["sup"] += int(((vf > TAU0) & (vd <= TAU0)).sum())
                agg["add"] += int(((vf <= TAU0) & (vd > TAU0)).sum())
                agg["coll"] += int(c.sum())
                agg["cf_gt"] += int((c == 1).__and__(vf > TAU0).sum())
                agg["cd_gt"] += int((c == 1).__and__(vd > TAU0).sum())
                agg["cf_sum"] += float(vf[c == 1].sum()); agg["cd_sum"] += float(vd[c == 1].sum())
                agg["dv_coll_sum"] += float(dv[c == 1].sum())
                cc.append((vf[::37].flatten(), vd[::37].flatten()))
            n = agg["n"]; coll = agg["coll"]
            vfq = torch.cat([a for a, b in cc]); vdq = torch.cat([b for a, b in cc])
            r = torch.corrcoef(torch.stack([vfq, vdq]))[0, 1].item()
            dv_mean = agg["dv_sum"] / n
            dv_std = (agg["dv2_sum"] / n - dv_mean * dv_mean) ** 0.5
            print("\n[%s %s] delta-v = v_d1 - v_frozen on identical states (pooled %d steps)"
                  % (arm, shift, n))
            print("  dv: mean=%+.4f std=%.4f | corr(v_frozen, v_d1)=%.4f (representation/ordering preserved?)"
                  % (dv_mean, dv_std, r))
            print("  frozen fires %.2f%% steps; D1 suppresses to off %.2f%% of all steps; D1 adds fire %.2f%%"
                  % (100 * agg["fire"] / n, 100 * agg["sup"] / n, 100 * agg["add"] / n))
            print("  collision steps (n=%d): frozen v mean=%+.4f  D1 v mean=%+.4f  dv mean=%+.4f"
                  % (coll, agg["cf_sum"] / coll, agg["cd_sum"] / coll, agg["dv_coll_sum"] / coll))
            print("  collision steps with v>-0.05: frozen %.2f%% | D1 %.2f%%"
                  % (100 * agg["cf_gt"] / coll, 100 * agg["cd_gt"] / coll))
            print("  corr(dv, goal_distance): mean over seeds = %+.4f" % float(np.mean(corr_gd)))

    print("\n================ 6. TARGET / DISTRIBUTION MISMATCH ================")
    rp = torch.load("/home/kaveesh/New/experiments/ABS/data_s5_diag/replay_iid_2m.pt")
    g = rp["g_hs"]
    print("replay 2M tuples: g_hs>0=%.4f%%  g_hs<0=%.4f%%  g_hs==0=%.4f%%  mean=%.4f"
          % (100 * (g > 0).float().mean(), 100 * (g < 0).float().mean(),
             100 * (g == 0).float().mean(), g.float().mean()))
    done1 = (rp["done"] == 1).float().mean()
    print("  done=1 (recovery-terminal transitions): %.4f%% | of those, g_hs>0: %.4f%%"
          % (100 * done1, 100 * (g[rp["done"] == 1] > 0).float().mean()))
    for shift in SHIFTS:
        for arm in ("A", "CTRL"):
            gdsum = spdsum = n = 0
            for s in SEEDS:
                d = load(arm, shift, s)
                obs = d["ra_obs"].reshape(-1, 19).float()
                gdsum += float(obs[:, 6:8].norm(dim=1).sum()); spdsum += float(obs[:, 0:3].norm(dim=1).sum())
                n += obs.shape[0]
            print("[%s %s] visited states: gd mean=%.3f m  speed mean=%.3f m/s" %
                  (arm, shift, gdsum / n, spdsum / n))

    print("\n================ 7. FEEDBACK LOOP (training logs) ================")
    for lam in ("1e-3", "1e-2"):
        for rnd in (1, 2, 3):
            fn = "/home/kaveesh/New/experiments/ABS/runlogs/d1_l%s_r%d.log" % (lam, rnd)
            if not os.path.isfile(fn):
                continue
            with open(fn) as f:
                lines = [l for l in f if "false safe rate" in l]
            init_vals = [l.split("standard values ")[1].split(",")[0] for l in lines if "standard values" in l]
            fs_first = lines[0].split("false safe rate ")[1].split(",")[0] if lines else "?"
            fs_last = lines[-1].split("false safe rate ")[1].split(",")[0] if lines else "?"
            print("lam=%s round=%d: fs_first=%s fs_last=%s std_init_first=%s std_init_last=%s"
                  % (lam, rnd, fs_first, fs_last, init_vals[0] if init_vals else "?", init_vals[-1] if init_vals else "?"))

    print("\n================ 8. THRESHOLD SWEEP (decision-utility curves) ================")
    for shift in SHIFTS:
        print("\n-- %s: fs(tau), act(tau), unnec(tau) [episodic] --" % shift)
        for arm in ARMS:
            eps = [e for s in SEEDS for e in episode_views(load(arm, shift, s))]
            rec = np.array([e["rec"] for e in eps]); coll = np.array([e["coll"] for e in eps])
            reach = np.array([e["reach"] for e in eps]); vmax = np.array([e["vmax"] for e in eps])
            N = len(eps)
            print("[%s]" % arm)
            for tau in SWEEP:
                fire = vmax > tau
                fs = coll & ~fire
                unnec = fire & reach
                mark = " <== operating point" if abs(tau - TAU0) < 1e-9 else ""
                print("   tau=%+5.2f  fs=%6.3f%%  act=%6.2f%%  unnec=%6.2f%%%s"
                      % (tau, pct(fs.mean()), pct(fire.mean()), pct(unnec.mean()), mark))

    print("\n================ 9. D2 INTERPRETATION ================")
    fm = json.load(open(os.path.join(ADAPT_ROOT, "d2_fit", "fit_manifest.json")))
    print(json.dumps(fm, indent=1)[:1600])
    t2 = json.load(open(os.path.join(ADAPT_ROOT, "d2_fit", "d2a_tau.json")))
    print("d2a: tau=%.4f  fs_fit(=frac coll steps w/ v<=tau)=%.4f  unnec_fit=%.4f"
          % (t2["tau"], t2["false_safe_rate_at_tau"], t2["unnecessary_rate_at_tau"]))
    for arm in ARMS:
        n1 = n2 = c1 = c2 = 0
        for s in SEEDS:
            v, c, r, g = step_arrays(load(arm, "s5_goal_distance", s))
            m1 = (v > -0.03) & (v <= 0.01); m2 = v > 0.05
            n1 += int(m1.sum()); c1 += int(c[m1].sum())
            n2 += int(m2.sum()); c2 += int(c[m2].sum())
        print("[%s S5] P(coll|v in (-0.03,0.01]) = %s%% (N=%d); P(coll|v>0.05) = %s%% (N=%d)"
              % (arm, "nan" if n1 == 0 else "%.4f" % (100 * c1 / n1), n1,
                 "nan" if n2 == 0 else "%.4f" % (100 * c2 / n2), n2))
    print("\nDONE")


if __name__ == "__main__":
    main()