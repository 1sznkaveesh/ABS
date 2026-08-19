"""Content-matched replay builders for the OFF-replay content-attribution study
(spec docs/OFF_REPLAY_CONTENT_ATTRIBUTION_SPEC.md section 7).

BUILD=enriched (E/O cell):
  ACTIVE sources (diag_iid_s21/s22, recovery-active), N=2,000,000;
  g_hs>0 fraction matched to the OFF replay's 0.2227% by deterministic
  subsampling of positive/negative pool rows (seed 0).
BUILD=goalmatch (M/O cell):
  OFF sources (diag_iid_s21_off/s22_off), N=2,000,000; s_old goal-norm
  histogram (20 bins) matched to the ACTIVE replay's histogram by per-bin
  stratified subsampling (seed 0); target content per tuple unchanged.

Same tuple rule, same schema, same cyclic-walk semantics as the standard
build (d1_replay_build.py). Sources 21/22 only (asserted).

Usage: BUILD=goalmatch python d1_content_build.py
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d1_common import HINDSIGHT, sha256_file, hindsight_per_env  # noqa: E402

DATA = "/home/kaveesh/New/experiments/ABS/data_s5_diag"
BUILD = os.environ.get("BUILD", "enriched")
N_TARGET = 2_000_000
SUBSAMPLE_SEED = 0
GOAL_BINS = 20
ENRICHED_POS_FRAC = 0.002227  # measured OFF replay g_hs>0 fraction


def load_source(path):
    d = torch.load(path, map_location="cpu", mmap=True)
    ra = d["ra_obs"]
    coll = d["collision"].bool()
    dones = d["dones"].bool()
    assert ra.ndim == 3 and ra.shape[2] == 19
    return ra, coll, dones


def build_enriched():
    SOURCES = ["diag_iid_s21.pt", "diag_iid_s22.pt"]
    OUT = os.path.join(DATA, "replay_iid_2m_enriched.pt")
    print("BUILD=enriched (ACTIVE sources, g_hs>0 -> %.4f%%)" % (100 * ENRICHED_POS_FRAC), flush=True)
    pos_g, neg_g = torch.Generator().manual_seed(SUBSAMPLE_SEED), torch.Generator().manual_seed(SUBSAMPLE_SEED)
    all_pos_rows, all_neg_rows = [], []
    metas = []
    for src in SOURCES:
        p = os.path.join(DATA, src)
        assert os.path.isfile(p), "missing %s" % p
        assert "s23" not in src and "s24" not in src and "s25" not in src
        ra, coll, dones = load_source(p)
        T, n, n_tup = ra.shape[0], ra.shape[1], (ra.shape[0] - 1) * ra.shape[1]
        metas.append(dict(file=src, sha=sha256_file(p), T=T, n=n, n_tup=n_tup,
                          ra=ra, coll=coll, dones=dones))
        g_hs = hindsight_per_env(collision=coll, dones=dones, hindsight=HINDSIGHT)
        g_next = g_hs[1:].reshape(-1)
        is_pos = g_next > 0
        ridx = torch.arange(n_tup, dtype=torch.long)
        all_pos_rows.append((ridx[is_pos] + sum(m["n_tup"] for m in metas[:-1])))
        all_neg_rows.append((ridx[~is_pos] + sum(m["n_tup"] for m in metas[:-1])))
        print("  %s: %d tuples, %d positive-hindsight" % (src, n_tup, int(is_pos.sum())), flush=True)
        del g_hs, g_next, is_pos, ridx
    pos_rows = torch.cat(all_pos_rows)
    neg_rows = torch.cat(all_neg_rows)
    n_pos = int(round(N_TARGET * ENRICHED_POS_FRAC))
    n_neg = N_TARGET - n_pos
    assert pos_rows.numel() >= n_pos, "pool has only %d positive rows" % pos_rows.numel()
    sel_pos = pos_rows[torch.randperm(pos_rows.numel(), generator=pos_g)[:n_pos]]
    sel_neg = neg_rows[torch.randperm(neg_rows.numel(), generator=neg_g)[:n_neg]]
    order = torch.cat([sel_pos, sel_neg])
    order = order[torch.randperm(N_TARGET, generator=torch.Generator().manual_seed(SUBSAMPLE_SEED))]
    return OUT, metas, order, "enriched"


def build_goalmatch():
    ACT_SRC = os.path.join(DATA, "replay_iid_2m.pt")
    SOURCES = ["diag_iid_s21_off.pt", "diag_iid_s22_off.pt"]
    OUT = os.path.join(DATA, "replay_iid_2m_goalmatch.pt")
    print("BUILD=goalmatch (OFF sources, goal-norm -> ACTIVE conditional histogram)", flush=True)
    act = torch.load(ACT_SRC, map_location="cpu", mmap=True)
    ag = act["s_old"][:, 6:8].float().norm(dim=-1)
    lo, hi = float(ag.min()), float(ag.max())
    edges = torch.linspace(lo, hi, GOAL_BINS + 1)
    h_act = torch.histc(ag, bins=GOAL_BINS, min=lo, max=hi).double() / ag.numel()
    print("  ACTIVE goal-norm: mean %.4f q50 %.4f  range [%.3f, %.3f]" %
          (ag.mean().item(), ag.quantile(0.50).item(), lo, hi), flush=True)
    del act, ag
    if h_act[0] > 0:
        target_frac = h_act.clone()
        target_frac[0] = 0.0
        target_frac = target_frac / target_frac.sum()
        print("  AMENDED TARGET (pre-training): bin 0 infeasible -> ACTIVE conditional"
              " given goal-norm > %.3f m; bin-0 mass %.2f%% excluded" %
              (float(edges[1]), 100 * float(h_act[0])), flush=True)
    else:
        target_frac = h_act
    target_counts = (target_frac * N_TARGET).long()
    target_counts[-1] += N_TARGET - int(target_counts.sum())
    metas = []
    gen = torch.Generator().manual_seed(SUBSAMPLE_SEED)
    sel_rows = []
    pos = 0
    pool_counts = torch.zeros(GOAL_BINS, dtype=torch.double)
    for src in SOURCES:
        p = os.path.join(DATA, src)
        assert os.path.isfile(p), "missing %s" % p
        assert "s23" not in src and "s24" not in src and "s25" not in src
        ra, coll, dones = load_source(p)
        T, n, n_tup = ra.shape[0], ra.shape[1], (ra.shape[0] - 1) * ra.shape[1]
        metas.append(dict(file=src, sha=sha256_file(p), T=T, n=n, n_tup=n_tup,
                          ra=ra, coll=coll, dones=dones))
        s_old = ra.reshape(-1, 19)[:-n]  # rows 0..T-2 = (T-1)*n tuples
        g = s_old[:, 6:8].float().norm(dim=-1)
        b = (torch.bucketize(g, edges, right=False) - 1).clamp(min=0, max=GOAL_BINS - 1)
        pool_counts += torch.bincount(b, minlength=GOAL_BINS).double()
        for bi in range(GOAL_BINS):
            rows = torch.nonzero(b == bi).squeeze(-1)
            k = int(target_counts[bi].item())
            if k == 0:
                continue
            if rows.numel() < k:
                raise RuntimeError("bin %d: pool has %d rows, need %d" % (bi, rows.numel(), k))
            sel_rows.append((rows[torch.randperm(rows.numel(), generator=gen)[:k]] + pos).long())
        pos += n_tup
        print("  %s: %d tuples" % (src, n_tup), flush=True)
        del s_old, g, b
    order = torch.cat(sel_rows)
    order = order[torch.randperm(N_TARGET, generator=torch.Generator().manual_seed(SUBSAMPLE_SEED))]
    assert order.numel() == N_TARGET
    return OUT, metas, order, "goalmatch", dict(edges=edges, h_act=h_act,
                                                pool_counts=pool_counts,
                                                target_frac=target_frac,
                                                target_counts=target_counts)


def main():
    if BUILD == "enriched":
        OUT, metas, order, kind = build_enriched()
    elif BUILD == "goalmatch":
        OUT, metas, order, kind, gm = build_goalmatch()
    else:
        raise SystemExit("BUILD must be enriched or goalmatch")
    manifest = {"spec": "OFF_REPLAY_CONTENT_ATTRIBUTION_SPEC.md section 7",
                "build": kind, "sources": [], "n_target": N_TARGET,
                "subsample_seed": SUBSAMPLE_SEED, "hindsight": HINDSIGHT,
                "note": ("content-matched replay; schema/rule identical to the "
                         "standard build; rows in deterministic seed-0 order; "
                         "cyclic-walk training semantics")}
    buf = {}
    for field in ("s_old", "s_new", "l", "g_hs", "done"):
        vec = field in ("s_old", "s_new")
        buf[field] = torch.empty((N_TARGET,) + ((19,) if vec else ()),
                                 dtype=torch.float32 if field != "done" else torch.bool)
    order_sorted, order_idx = order.sort()
    pos = 0
    for m in metas:
        p = m["file"]
        lo, hi = pos, pos + m["n_tup"]
        sel_global = order_sorted[(order_sorted >= lo) & (order_sorted < hi)]
        sel_local = (sel_global - lo).long()
        src_idx = (order_idx[(order_sorted >= lo) & (order_sorted < hi)]).long()
        ra, coll, dones = m["ra"], m["coll"], m["dones"]
        n = m["n"]
        t = sel_local // n
        e = sel_local % n
        s_old = ra[t, e].float()
        s_new = ra[t + 1, e].float()
        l = torch.tanh(torch.log2(torch.norm(s_old[:, 6:8], dim=-1) / 0.65 + 1e-8))
        g_hs = hindsight_per_env(collision=coll, dones=dones, hindsight=HINDSIGHT)
        g_next = g_hs[1:].reshape(-1)[sel_local]
        done_next = dones[1:].reshape(-1)[sel_local]
        buf["s_old"][src_idx] = s_old
        buf["s_new"][src_idx] = s_new
        buf["l"][src_idx] = l
        buf["g_hs"][src_idx] = g_next
        buf["done"][src_idx] = done_next
        del g_hs, g_next, done_next
        manifest["sources"].append({"file": p, "sha256": m["sha"], "n_tuples": m["n_tup"]})
        print("  gathered %d rows from %s" % (sel_local.numel(), p), flush=True)
        pos = hi
    out_buf = {"s_old": buf["s_old"].contiguous(), "s_new": buf["s_new"].contiguous(),
               "l": buf["l"].contiguous(), "g_hs": buf["g_hs"].contiguous(),
               "done": buf["done"].contiguous(),
               "order": torch.arange(N_TARGET).long()}
    torch.save(out_buf, OUT)
    sha = sha256_file(OUT)
    manifest["out"] = OUT
    manifest["out_sha256"] = sha
    g = out_buf["g_hs"].float()
    goal_n = out_buf["s_old"][:, 6:8].float().norm(dim=-1)
    done = out_buf["done"].bool()
    cs = {"g_hs_pos_frac": float((g > 0).double().mean()),
          "g_hs_ge0.99_frac": float((g >= 0.99).double().mean()),
          "collision_term_frac": float((done & (g > 0.5)).double().mean()),
          "done_frac": float(done.double().mean()),
          "goal_norm_mean": float(goal_n.mean()),
          "goal_norm_q50": float(goal_n.quantile(0.50))}
    manifest["condition_stats"] = cs
    if kind == "goalmatch":
        got = torch.histc(goal_n, bins=GOAL_BINS, min=float(gm["edges"][0]),
                          max=float(gm["edges"][-1])).double() / goal_n.numel()
        tf = gm["target_frac"]
        bdiff = (got - tf).abs().max().item()
        act = torch.load(os.path.join(DATA, "replay_iid_2m.pt"), map_location="cpu", mmap=True)
        ag = act["s_old"][:, 6:8].float().norm(dim=-1)
        act_cond = ag[ag >= float(gm["edges"][1])]
        mean_ref = float(act_cond.mean())
        tol_mean = abs(goal_n.mean().item() - mean_ref)
        print("  goalmatch checks: max bin diff %.4f pp  |mean-tgt| %.4f m  q50 %.4f"
              % (100 * bdiff, tol_mean, float(goal_n.quantile(0.50))), flush=True)
        assert bdiff <= 0.015, "bin tolerance FAILED"
        assert tol_mean <= 0.10, "mean tolerance FAILED"
        manifest["feasibility"] = {
            "amendment": "bin 0 infeasible (OFF pool has no goal-reached states);"
                         " target = ACTIVE conditional given goal-norm > bin0 edge",
            "bin0_edge": float(gm["edges"][1]),
            "active_hist": [round(x, 5) for x in gm["h_act"].tolist()],
            "off_pool_hist": [round(x, 5) for x in
                              (gm["pool_counts"] / gm["pool_counts"].sum()).tolist()],
            "bin0_off_pool_rows": int(gm["pool_counts"][0].item()),
            "target_hist": [round(x, 5) for x in tf.tolist()],
            "achieved_hist": [round(x, 5) for x in got.tolist()],
            "mean_active_conditional": mean_ref,
            "q50_active_conditional": float(act_cond.quantile(0.50))}
    with open(OUT.replace(".pt", "_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("OUT: %s\nsha256: %s" % (OUT, sha), flush=True)
    print("condition_stats:", {k: round(v, 5) for k, v in cs.items()}, flush=True)


if __name__ == "__main__":
    main()