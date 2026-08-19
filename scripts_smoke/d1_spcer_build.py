"""SPCER replay builders (spec docs/SPCER_EXPERIMENT_SPEC.md sections 2-3).

BUILD=spcer (cell D):
  support  = ACTIVE pool (diag_iid_s21/s22), per-bin stratified to the
             canonical ACTIVE replay's goal-norm histogram (20 bins), N=2M;
  content  = per-bin positive (g_hs>0) fraction matched to the OFF pool's
             WITHIN-BIN positive density (density-matched enrichment);
             positives from the OFF pool; where the OFF pool has no
             positives in a bin (bin 0 expected: 9 rows, 0 positive), the
             bin falls back to the ACTIVE pool's own within-bin density
             (bin 0 then retains canonical ACTIVE collision content);
             negatives from the ACTIVE pool (support rows).
BUILD=noenrich (cell E, ablation):
  identical support construction; per-bin positive fraction = ACTIVE pool's
  own within-bin density; positives+negatives from the ACTIVE pool only.

Same tuple rule, same schema, same cyclic-walk semantics as all accepted
builds. Sources 21/22 only (asserted). Deterministic (seed 0), randperm call
sequence fixed: per bin, OFF-pos selection (if OFF density), ACTIVE-pos
fill, ACTIVE-neg selection, then one final seed-0 shuffle.

Usage: BUILD=spcer python d1_spcer_build.py
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d1_common import HINDSIGHT, sha256_file, hindsight_per_env  # noqa: E402

DATA = "/home/kaveesh/New/experiments/ABS/data_s5_diag"
BUILD = os.environ.get("BUILD", "spcer")
N_TARGET = 2_000_000
GOAL_BINS = 20
SEED = 0
ACT_POOL = ["diag_iid_s21.pt", "diag_iid_s22.pt"]
OFF_POOL = ["diag_iid_s21_off.pt", "diag_iid_s22_off.pt"]


def load_source(path):
    d = torch.load(path, map_location="cpu", mmap=True)
    ra = d["ra_obs"]
    coll = d["collision"].bool()
    dones = d["dones"].bool()
    assert ra.ndim == 3 and ra.shape[2] == 19
    return ra, coll, dones


def load_bins(path, edges):
    """Per-source per-bin row ids (local): pos_ids[b], neg_ids[b], counts."""
    assert "s23" not in path and "s24" not in path and "s25" not in path
    ra, coll, dones = load_source(path)
    n = ra.shape[1]
    n_tup = (ra.shape[0] - 1) * n
    s_old = ra.reshape(-1, 19)[:-n]
    g = s_old[:, 6:8].float().norm(dim=-1)
    del s_old
    b = (torch.bucketize(g, edges, right=False) - 1).clamp(min=0, max=GOAL_BINS - 1)
    del g
    g_hs = hindsight_per_env(collision=coll, dones=dones, hindsight=HINDSIGHT)
    pos = g_hs[1:].reshape(-1) > 0
    del g_hs
    pos_ids, neg_ids = [], []
    for bi in range(GOAL_BINS):
        m = b == bi
        pos_ids.append(torch.nonzero(m & pos).squeeze(-1))
        neg_ids.append(torch.nonzero(m & ~pos).squeeze(-1))
    del b, pos
    return dict(file=os.path.basename(path), sha=sha256_file(path), n_tup=n_tup,
                pos_ids=pos_ids, neg_ids=neg_ids)


def pick(rows, k, gen):
    if rows.numel() <= k:
        return rows
    return rows[torch.randperm(rows.numel(), generator=gen)[:k]]


def build():
    if BUILD not in ("spcer", "noenrich"):
        raise SystemExit("BUILD must be spcer or noenrich")
    OUT = os.path.join(DATA, "replay_iid_2m_spcer%s.pt" %
                       ("" if BUILD == "spcer" else "_noenrich"))
    print("BUILD=%s" % BUILD, flush=True)
    act = torch.load(os.path.join(DATA, "replay_iid_2m.pt"), map_location="cpu", mmap=True)
    ag = act["s_old"][:, 6:8].float().norm(dim=-1)
    lo, hi = float(ag.min()), float(ag.max())
    edges = torch.linspace(lo, hi, GOAL_BINS + 1)
    h_act = torch.histc(ag, bins=GOAL_BINS, min=lo, max=hi).double() / ag.numel()
    print("  ACTIVE replay hist:", [round(x, 4) for x in h_act.tolist()], flush=True)
    del act, ag
    n_b = (h_act * N_TARGET).long()
    n_b[-1] += N_TARGET - int(n_b.sum())
    gen = torch.Generator().manual_seed(SEED)
    apool = [load_bins(os.path.join(DATA, f), edges) for f in ACT_POOL]
    opool = [load_bins(os.path.join(DATA, f), edges) for f in OFF_POOL]
    for pf in apool + opool:
        print("  %s: %d tuples" % (pf["file"], pf["n_tup"]), flush=True)
    act_offs = [0]
    for pf in apool[:-1]:
        act_offs.append(act_offs[-1] + pf["n_tup"])
    off_offs = [sum(pf["n_tup"] for pf in apool)]
    for pf in opool[:-1]:
        off_offs.append(off_offs[-1] + pf["n_tup"])
    act_total = off_offs[0]
    off_bin_total = torch.zeros(GOAL_BINS, dtype=torch.long)
    act_bin_total = torch.zeros(GOAL_BINS, dtype=torch.long)
    for b in range(GOAL_BINS):
        off_bin_total[b] = sum(int(pf["pos_ids"][b].numel() + pf["neg_ids"][b].numel())
                               for pf in opool)
        act_bin_total[b] = sum(int(pf["pos_ids"][b].numel() + pf["neg_ids"][b].numel())
                               for pf in apool)
    per_bin = []
    for b in range(GOAL_BINS):
        nb = int(n_b[b].item())
        apos_tot = sum(int(pf["pos_ids"][b].numel()) for pf in apool)
        opos_tot = sum(int(pf["pos_ids"][b].numel()) for pf in opool)
        if BUILD == "spcer" and off_bin_total[b] > 0 and opos_tot > 0:
            use_off = True
            target = int(round(nb * opos_tot / off_bin_total[b].item()))
        else:
            use_off = False
            target = int(round(nb * apos_tot / act_bin_total[b].item()))
        off_sel = torch.empty(0, dtype=torch.long)
        if use_off:
            rows = torch.cat([pf["pos_ids"][b] + o for pf, o in zip(opool, off_offs)])
            off_sel = pick(rows, target, gen)
        fill = torch.empty(0, dtype=torch.long)
        if off_sel.numel() < target:
            arows = torch.cat([pf["pos_ids"][b] + o for pf, o in zip(apool, act_offs)])
            fill = pick(arows, target - off_sel.numel(), gen)
        n_neg = nb - off_sel.numel() - fill.numel()
        assert n_neg >= 0
        nrows = torch.cat([pf["neg_ids"][b] + o for pf, o in zip(apool, act_offs)])
        assert nrows.numel() >= n_neg, "bin %d: only %d ACTIVE negatives" % (b, nrows.numel())
        neg_sel = pick(nrows, n_neg, gen)
        rows = torch.cat([off_sel, fill, neg_sel])
        assert rows.numel() == nb
        per_bin.append(dict(bin=b, n=nb, off_density=use_off, target_pos=target,
                            off_pos_total=opos_tot, act_pos_total=apos_tot,
                            achieved_pos=int(off_sel.numel() + fill.numel()),
                            fill_from_act=int(fill.numel()), rows=rows))
    order = torch.cat([pb["rows"] for pb in per_bin])
    assert order.numel() == N_TARGET
    order = order[torch.randperm(N_TARGET, generator=torch.Generator().manual_seed(SEED))]
    metas = apool if BUILD == "noenrich" else apool + opool
    buf = {}
    for field in ("s_old", "s_new", "l", "g_hs", "done"):
        vec = field in ("s_old", "s_new")
        buf[field] = torch.empty((N_TARGET,) + ((19,) if vec else ()),
                                 dtype=torch.float32 if field != "done" else torch.bool)
    order_sorted, order_idx = order.sort()
    pos = 0
    for pf in metas:
        p = os.path.join(DATA, pf["file"])
        lo2, hi2 = pos, pos + pf["n_tup"]
        sel_global = order_sorted[(order_sorted >= lo2) & (order_sorted < hi2)]
        if sel_global.numel() == 0:
            pos = hi2
            continue
        sel_local = (sel_global - lo2).long()
        src_idx = (order_idx[(order_sorted >= lo2) & (order_sorted < hi2)]).long()
        ra, coll, dones = load_source(p)
        n = ra.shape[1]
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
        pos = hi2
    out_buf = {"s_old": buf["s_old"].contiguous(), "s_new": buf["s_new"].contiguous(),
               "l": buf["l"].contiguous(), "g_hs": buf["g_hs"].contiguous(),
               "done": buf["done"].contiguous(),
               "order": torch.arange(N_TARGET).long()}
    torch.save(out_buf, OUT)
    sha = sha256_file(OUT)
    g = out_buf["g_hs"].float()
    goal_n = out_buf["s_old"][:, 6:8].float().norm(dim=-1)
    done = out_buf["done"].bool()
    got = torch.histc(goal_n, bins=GOAL_BINS, min=lo, max=hi).double() / goal_n.numel()
    bdiff = (got - h_act).abs().max().item()
    print("  support check: max bin diff %.4f pp  (tolerance 1.5 pp)" % (100 * bdiff), flush=True)
    assert bdiff <= 0.015, "support tolerance FAILED"
    manifest = {"spec": "SPCER_EXPERIMENT_SPEC.md sections 2-3", "build": BUILD,
                "n_target": N_TARGET, "subsample_seed": SEED, "hindsight": HINDSIGHT,
                "sources": [{"file": pf["file"], "sha256": pf["sha"], "n_tuples": pf["n_tup"]}
                            for pf in metas],
                "per_bin": [{k: (int(v) if isinstance(v, torch.Tensor) else v)
                             for k, v in pb.items() if k != "rows"} for pb in per_bin],
                "condition_stats": {
                    "g_hs_pos_frac": float((g > 0).double().mean()),
                    "g_hs_ge0.99_frac": float((g >= 0.99).double().mean()),
                    "collision_term_frac": float((done & (g > 0.5)).double().mean()),
                    "done_frac": float(done.double().mean()),
                    "goal_norm_mean": float(goal_n.mean()),
                    "goal_norm_q50": float(goal_n.quantile(0.50))},
                "out": OUT, "out_sha256": sha}
    with open(OUT.replace(".pt", "_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("OUT: %s\nsha256: %s" % (OUT, sha), flush=True)
    print("condition_stats:", {k: round(v, 5) for k, v in manifest["condition_stats"].items()},
          flush=True)


if __name__ == "__main__":
    build()
