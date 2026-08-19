"""Analytic tests for the mechanism study (READ-ONLY; existing artifacts only).

A1. SAME-STATE HEAD SWAP on the O/O (Coff) IID eval rollouts: apply the FROZEN
    head to the recorded states; for every O/O fs episode, determine whether the
    frozen head's value crossed -0.05 (would have fired). Separates
    "O/O actively removed protection on these states" from "both heads miss".
A2. PER-ROUND VALUE DRIFT (online-S5-channel test, H4): values assigned by the
    d1_off (O/O) round-1/2/3 heads to (a) OFF-replay IID states and (b) S5-online
    states (diag_s5_s21_off). If IID-state values are flat while S5 values move,
    the online S5 stream is not re-scaling IID states (H4 weak).
A3. FS-EPISODE STATE PROFILE: collision-step features (goal dist, speed, rays)
    of fs episodes vs failed-recovery vs reach, O/O vs frozen -- are the
    residual fs episodes a new state class or the same class at higher rate?
Usage: python d1_mech_analyze.py > /tmp/opencode/d1_mech_analyze.txt
"""
import importlib.util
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
import d1_common as C  # noqa: E402

EVAL = M.EVAL
DATA = "/home/kaveesh/New/experiments/ABS/data_s5_diag"
SEEDS = M.SEEDS
TWIST_EPS = 0.05
RA_ADAPT = ("/home/kaveesh/New/experiments/ABS/repo/training/legged_gym/logs/"
            "go1_pos_rough/exported/RA_adapt")
BS = 262144


def section(t):
    print("\n" + "=" * 100)
    print(t)
    print("=" * 100)


def load_raw(pref, shift):
    out = []
    for s in SEEDS:
        p = os.path.join(EVAL, "%s_%s_s%d.pt" % (pref, shift, s))
        assert os.path.isfile(p), "missing %s" % p
        out.append(torch.load(p, map_location="cpu"))
    return out


def v_of(net, obs):
    net.eval()
    out = torch.empty(obs.shape[0])
    with torch.no_grad():
        for i in range(0, obs.shape[0], BS):
            out[i:i + BS] = net(obs[i:i + BS].float()).squeeze(-1)
    return out


# ---------------------------------------------------------------------- A1
section("A1. Same-state head swap: frozen head on O/O (Coff) IID rollouts")
frozen = torch.load(C.CANONICAL_RA, map_location="cpu")
for shift in ("iid",):
    raw = load_raw("Coff", shift)
    tot_fs, frozen_would_fire, frozen_also_miss, both_fire = 0, 0, 0, 0
    fire_rate_on_all = 0
    n_eps = 0
    for d in raw:
        ra = d["ra_obs"].float()
        T, n = ra.shape[0], ra.shape[1]
        rec = d["recovery"].bool()
        coll = d["collision"].bool()
        dones = d["dones"].bool()
        vp = d["v_pred"].squeeze(-1).float()
        vf = v_of(frozen, ra.reshape(-1, 19)).view(T, n)
        for e in range(n):
            u = torch.nonzero(dones[:, e]).flatten().tolist()
            for k, uk in enumerate(u):
                bk = u[k - 1] + 1 if k else 0
                n_eps += 1
                coll_ep = coll[uk, e].item()
                rec_ep = rec[bk:uk, e].any().item()
                fire_frozen = (vf[bk:uk + 1, e] > -TWIST_EPS).any().item()
                fire_oo = (vp[bk:uk + 1, e] > -TWIST_EPS).any().item()
                if coll_ep and not rec_ep:
                    tot_fs += 1
                    if fire_frozen:
                        frozen_would_fire += 1
                    else:
                        frozen_also_miss += 1
                if fire_frozen:
                    both_fire += 1
    print("  O/O IID eval (pooled 23/24/25): episodes=%d" % n_eps)
    print("  O/O fs episodes: %d" % tot_fs)
    print("    frozen head WOULD have fired (v>-0.05 somewhere): %d (%.1f%% of fs eps)"
          % (frozen_would_fire, 100.0 * frozen_would_fire / max(tot_fs, 1)))
    print("    frozen head ALSO misses (never crosses): %d (%.1f%%)"
          % (frozen_also_miss, 100.0 * frozen_also_miss / max(tot_fs, 1)))

section("A1b. Same-state head swap: O/O head on FROZEN (A) IID rollouts")
oo = torch.load(os.path.join(RA_ADAPT, "d1_off_l1e-3_s21",
                             "d1_off_l1e-3_s21_round3_full.pt"), map_location="cpu")
for shift in ("iid",):
    raw = load_raw("A", shift)
    a_fs, oo_would_fire, oo_misses = 0, 0, 0
    n_eps = 0
    for d in raw:
        ra = d["ra_obs"].float()
        T, n = ra.shape[0], ra.shape[1]
        rec = d["recovery"].bool()
        coll = d["collision"].bool()
        dones = d["dones"].bool()
        vo = v_of(oo, ra.reshape(-1, 19)).view(T, n)
        for e in range(n):
            u = torch.nonzero(dones[:, e]).flatten().tolist()
            for k, uk in enumerate(u):
                bk = u[k - 1] + 1 if k else 0
                n_eps += 1
                coll_ep = coll[uk, e].item()
                rec_ep = rec[bk:uk, e].any().item()
                fire_oo = (vo[bk:uk + 1, e] > -TWIST_EPS).any().item()
                if coll_ep and not rec_ep:
                    a_fs += 1
                    if fire_oo:
                        oo_would_fire += 1
                    else:
                        oo_misses += 1
    print("  frozen IID eval (pooled): episodes=%d, fs episodes=%d" % (n_eps, a_fs))
    print("    O/O head WOULD have fired on those fs episodes: %d (%.1f%%)"
          % (oo_would_fire, 100.0 * oo_would_fire / max(a_fs, 1)))
    print("    O/O head also misses: %d" % oo_misses)

# ---------------------------------------------------------------------- A2
section("A2. Per-round value drift: IID (OFF-replay) states vs S5-online states")
rep_off = torch.load(os.path.join(DATA, "replay_iid_2m_off.pt"), map_location="cpu", mmap=True)
s5_off = torch.load(os.path.join(DATA, "diag_s5_s21_off.pt"), map_location="cpu", mmap=True)
ridx = np.random.RandomState(0).choice(rep_off["s_old"].shape[0], 500000, replace=False)
iid_states = rep_off["s_old"][ridx].float()
s5_states = s5_off["ra_obs"].reshape(-1, 19).float()
s5_sel = np.random.RandomState(1).choice(s5_states.shape[0], 500000, replace=False)
s5_states = s5_states[s5_sel]
print("%8s %12s %12s %12s %12s %12s %12s" % ("round", "IID v mean", "IID v std",
                                              "IID >-0.05%", "S5 v mean", "S5 v std",
                                              "S5 >-0.05%"))
for r in (1, 2, 3):
    net = torch.load(os.path.join(RA_ADAPT, "d1_off_l1e-3_s21",
                                  "d1_off_l1e-3_s21_round%d_full.pt" % r),
                     map_location="cpu")
    vi = v_of(net, iid_states)
    vs = v_of(net, s5_states)
    print("  R%-4d %11.4f %11.4f %11.4f %11.4f %11.4f %11.4f"
          % (r, vi.mean().item(), vi.std().item(), 100 * (vi > -TWIST_EPS).float().mean(),
             vs.mean().item(), vs.std().item(), 100 * (vs > -TWIST_EPS).float().mean()))
print("  frozen head on the same states:")
vi = v_of(frozen, iid_states)
vs = v_of(frozen, s5_states)
print("  FROZEN %11.4f %11.4f %11.4f %11.4f %11.4f %11.4f"
      % (vi.mean().item(), vi.std().item(), 100 * (vi > -TWIST_EPS).float().mean(),
         vs.mean().item(), vs.std().item(), 100 * (vs > -TWIST_EPS).float().mean()))

# ---------------------------------------------------------------------- A3
section("A3. fs-episode collision-step state profile (IID, pooled 23/24/25)")


def ep_profile(pref, shift):
    raw = load_raw(pref, shift)
    profs = {"fs": [], "failed_rec": [], "reach": []}
    for d in raw:
        ra = d["ra_obs"].float()
        vp = d["v_pred"].squeeze(-1).float()
        rec = d["recovery"].bool()
        coll = d["collision"].bool()
        dones = d["dones"].bool()
        gd = d["goal_dist"].float()
        T, n = coll.shape
        m = min(T, vp.shape[0] - 1)
        v = vp[1:1 + m]
        for e in range(n):
            u = torch.nonzero(dones[:, e]).flatten().tolist()
            for k, uk in enumerate(u):
                bk = u[k - 1] + 1 if k else 0
                c = coll[bk:uk + 1, e]
                cs = torch.nonzero(c).flatten()
                if cs.numel() == 0:
                    key = "reach"
                    t = uk
                else:
                    t = bk + cs[-1].item()
                    rec_ep = rec[bk:uk, e].any().item()
                    key = "failed_rec" if rec_ep else "fs"
                st = ra[t, e]
                profs[key].append(st.numpy())
    out = {}
    print("  %-11s %8s %8s %9s %9s %9s" % ("class", "n", "goal", "speed",
                                            "ray-min", "v-at-coll"))
    for k, arr in profs.items():
        if not arr:
            continue
        a = np.array(arr)
        goal = np.linalg.norm(a[:, 6:8], axis=-1)
        speed = np.linalg.norm(a[:, 0:3], axis=-1)
        rays = a[:, 8:19]
        print("  %-11s %8d %8.2f %8.2f %9.3f" % (k, len(arr), goal.mean(),
                                                 speed.mean(), rays.min(axis=-1).mean()))
        out[k] = (len(arr), goal.mean(), speed.mean())
    return out


for pref, name in [("Coff", "O/O"), ("A", "frozen")]:
    print("### %s IID" % name)
    ep_profile(pref, "iid")

print("\ndone")