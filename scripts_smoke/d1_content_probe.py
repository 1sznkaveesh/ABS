"""Mechanism-resolution analytic probe (READ-ONLY, existing artifacts only).

1. VERIFY the 2x2 channel-attribution headline numbers by recomputing them from
   the eval files (per-seed fs/coll/reach/AUC/activation).
2. REPLAY-CONTENT decomposition: ACTIVE vs OFF replay tensors (2M tuples each,
   mmap) -- target distribution (g_hs, done, collision-terminals), state/goal
   distribution (s_old), and the actual Bellman target computed with the FROZEN
   canonical RA head (the head both adaptations start from).
3. RESIDUAL IID fs decomposition: for every false-safe episode in the O/O
   (Coff) and frozen (A) IID eval files -- goal_reset, episode length, v_max
   (must be <= -0.05 for fs by construction), v at collision, state at
   collision, goal distance at collision; compare fs vs failed-recovery vs
   reach episodes to locate where the residual 0.40% comes from.

Usage: python d1_content_probe.py > /tmp/opencode/d1_content_probe.txt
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

EVAL = M.EVAL
DATA = "/home/kaveesh/New/experiments/ABS/data_s5_diag"
SEEDS = M.SEEDS
TWIST_EPS = 0.05


def load_cell(prefix, shift):
    eps, steps, raw = [], [], []
    for s in SEEDS:
        p = os.path.join(EVAL, "%s_%s_s%d.pt" % (prefix, shift, s))
        assert os.path.isfile(p), "missing %s" % p
        d = torch.load(p, map_location="cpu")
        eps.append(M.reconstruct_vec(d))
        steps.append(M.step_arrays(d))
        raw.append(d)
    return eps, steps, raw


def section(t):
    print("\n" + "=" * 100)
    print(t)
    print("=" * 100)


# ---------------------------------------------------------------- 1. VERIFY
section("1. VERIFY 2x2 headline numbers recomputed from eval files")
for shift in M.SHIFTS:
    print("\n### shift %s (pooled 23/24/25)" % shift)
    print("%-5s %8s %8s %8s %9s %6s %7s %8s %8s" % ("cell", "coll%", "reach%",
                                                    "time%", "fs%", "AUC",
                                                    "actE%", "per-seed fs", "per-seed AUC"))
    for cell, pref in [("A/A", "C"), ("A/O", "AO"), ("O/A", "OA"), ("O/O", "Coff"), ("A", "A")]:
        eps, _, _ = load_cell(pref, shift)
        per = [M.ep_metrics(e) for e in eps]
        m = M.ep_metrics(M.pooled_eps(eps))
        print("%-5s %7.2f %7.2f %7.2f %8.4f %6.3f %7.2f %13s %13s"
              % (cell, m["coll"], m["reach"], m["timeout"], m["fs"], m["auc"],
                 m["act_epi"], ["%.4f" % p["fs"] for p in per],
                 ["%.3f" % p["auc"] for p in per]))

# --------------------------------------------------- 2. REPLAY CONTENT
section("2. REPLAY-CONTENT decomposition (actual replay tensors, 2M tuples each)")


def replay_stats(tag):
    d = torch.load(os.path.join(DATA, "replay_iid_2m%s.pt" % ("_off" if tag == "OFF" else "")),
                   map_location="cpu", mmap=True)
    g = d["g_hs"].float()
    done = d["done"].bool()
    s_old = d["s_old"].float()
    goal_n = s_old[:, 6:8].norm(dim=-1)
    vel_n = s_old[:, 0:3].norm(dim=-1)
    coll_term = done & (g > 0.5)
    safe_term = done & (g <= 0.5)
    man = json.load(open(os.path.join(DATA, "replay_iid_2m%s_manifest.json" % ("_off" if tag == "OFF" else ""))))
    return dict(tag=tag, N=int(d["s_old"].shape[0]), g=g, done=done, goal_n=goal_n,
                vel_n=vel_n, coll_term=coll_term, safe_term=safe_term, man=man)


for tag in ("ACTIVE", "OFF"):
    st = replay_stats(tag)
    g = st["g"]
    print("\n### replay %s (sha %s...)" % (tag, st["man"]["out_sha256"][:12]))
    print("  g_hs>0:  %.5f%%   g_hs>0.5: %.5f%%   g_hs>=0.99: %.5f%%   g_hs mean %.5f  q10/q50/q90 %.4f/%.4f/%.4f"
          % (100 * (g > 0).float().mean(), 100 * (g > 0.5).float().mean(),
             100 * (g >= 0.99).float().mean(), g.mean().item(),
             g.quantile(0.10).item(), g.quantile(0.50).item(), g.quantile(0.90).item()))
    print("  done frac: %.5f%%  collision-terminals (done & g>0.5): %.5f%%  safe-terminals (done & g<=0.5): %.5f%%"
          % (100 * st["done"].float().mean(), 100 * st["coll_term"].float().mean(),
             100 * st["safe_term"].float().mean()))
    print("  s_old goal-norm: mean %.4f q25/q50/q75 %.4f/%.4f/%.4f ; speed-norm: mean %.3f"
          % (st["goal_n"].mean().item(), st["goal_n"].quantile(0.25).item(),
             st["goal_n"].quantile(0.50).item(), st["goal_n"].quantile(0.75).item(),
             st["vel_n"].mean().item()))
    print("  g_hs distribution on collision-terminals: mean %.4f, on safe-terminals: mean %.4f"
          % (g[st["coll_term"]].mean().item(), g[st["safe_term"]].mean().item()))

# ------------------------------------------------------------ target values
section("2b. Bellman target distribution with the FROZEN canonical head (T0)")
import d1_common as C  # noqa: E402
canonical = torch.load(C.CANONICAL_RA, map_location="cpu")
canonical.eval()
bs = 65536
for tag in ("ACTIVE", "OFF"):
    d = torch.load(os.path.join(DATA, "replay_iid_2m%s.pt" % ("_off" if tag == "OFF" else "")),
                   map_location="cpu", mmap=True)
    g = d["g_hs"].float()
    l = d["l"].float()
    done = d["done"].bool()
    vnew = torch.empty(d["s_new"].shape[0])
    with torch.no_grad():
        for i in range(0, d["s_new"].shape[0], bs):
            vnew[i:i + bs] = canonical(d["s_new"][i:i + bs].float()).squeeze(-1)
    tgt = C.GAMMA * torch.maximum(g, torch.minimum(l, vnew)) + (1 - C.GAMMA) * torch.maximum(l, g)
    print("\n### frozen-head Bellman targets, replay %s" % tag)
    print("  target mean %.5f  q10/q50/q90 %.4f/%.4f/%.4f   frac(target>-0.05) %.4f%%   frac(target>0) %.4f%%"
          % (tgt.mean().item(), tgt.quantile(0.10).item(), tgt.quantile(0.50).item(),
             tgt.quantile(0.90).item(), 100 * (tgt > -TWIST_EPS).float().mean(),
             100 * (tgt > 0).float().mean()))
    print("  target on collision-terminals: mean %.4f (n=%d) ; target on safe-terminals: mean %.4f"
          % (tgt[done & (g > 0.5)].mean().item(), (done & (g > 0.5)).sum().item(),
             tgt[done & (g <= 0.5)].mean().item()))
    print("  vnew on collision-terminals: mean %.4f" % vnew[done & (g > 0.5)].mean().item())

# ------------------------------------------------- 3. RESIDUAL IID fs analysis
section("3. RESIDUAL IID fs decomposition (episode level, pooled seeds 23/24/25)")


def fs_profiles(pref, shift):
    eps, steps, raw = load_cell(pref, shift)
    all_eps = [e for e_ in eps for e in eps]
    eps_flat = [e for es in eps for e in es]
    fs = [e for e in eps_flat if e["outcome"] == 0 and not e["recovery"]]
    fr = [e for e in eps_flat if e["outcome"] == 0 and e["recovery"]]
    re = [e for e in eps_flat if e["outcome"] == 1]
    def prof(sel, name):
        if not sel:
            print("  %-14s n=0" % name)
            return
        print("  %-14s n=%-5d  goal_reset mean %.2f m  steps mean %5.1f  vmax mean %.3f  vlast mean %.3f"
              % (name, len(sel), np.mean([e["goal_reset"] for e in sel]),
                 np.mean([e["steps"] for e in sel]), np.mean([e["vmax"] for e in sel]),
                 np.mean([e["vlast"] for e in sel])))
    print("\n### %s iid" % pref)
    prof(fs, "fs (coll,no rec)")
    prof(fr, "failed-rec")
    prof(re, "reach")
    # collision-step value context for fs episodes: pull step arrays per seed and
    # locate collision steps inside fs episodes
    n_fs_steps = 0
    for (es, st, d) in zip(eps, steps, raw):
        vp = d["v_pred"].squeeze(-1).float()
        coll = d["collision"].bool()
        rec = d["recovery"].bool()
        T, n = coll.shape
        for e in range(n):
            u = torch.nonzero(d["dones"][:, e]).flatten()
            if u.numel() == 0:
                continue
            # skip: episode-level profiling above suffices
        # simpler: per-step stats at collision steps
        m = min(T, vp.shape[0] - 1)
        v = vp[1:1 + m]
        cs = coll[:m]
        n_fs_steps += cs.sum().item()
    return fs


for pref in ("Coff", "A"):
    fs_profiles(pref, "iid")

# collision-step value distributions (IID) - A vs O/O
section("3b. IID collision-step values and boundary position")
for pref, name in [("C", "A/A"), ("AO", "A/O"), ("OA", "O/A"), ("Coff", "O/O"), ("A", "frozen")]:
    _, steps, _ = load_cell(pref, "iid")
    v = torch.cat([s[0] for s in steps])
    c = torch.cat([s[1] for s in steps]).bool()
    print("  %-6s coll-steps n=%7d  v mean %.4f  q25/q50/q75 %.4f/%.4f/%.4f  above-thr %.2f%%  in(-0.07,-0.03] %.2f%%"
          % (name, c.sum().item(), v[c].mean().item(), v[c].quantile(0.25).item(),
             v[c].quantile(0.50).item(), v[c].quantile(0.75).item(),
             100 * (v[c] > -TWIST_EPS).float().mean(),
             100 * ((v[c] > -0.07) & (v[c] <= -0.03)).float().mean()))

# goal distance at collision for IID (via reconstruction)
print("\n### IID: goal_reset of fs episodes (mean m)")
for pref, name in [("C", "A/A"), ("Coff", "O/O"), ("A", "frozen")]:
    eps, _, _ = load_cell(pref, "iid")
    flat = [e for es in eps for e in es]
    fs = [e for e in flat if e["outcome"] == 0 and not e["recovery"]]
    re = [e for e in flat if e["outcome"] == 1]
    print("  %-6s fs: n=%d goal_reset %.2f+/-%.2f ; reach: n=%d goal_reset %.2f+/-%.2f"
          % (name, len(fs), np.mean([e["goal_reset"] for e in fs]),
             np.std([e["goal_reset"] for e in fs]), len(re),
             np.mean([e["goal_reset"] for e in re]), np.std([e["goal_reset"] for e in re])))