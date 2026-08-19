"""D1 replay-buffer builder (PREDECLARED: ONLINE_RA_EXPERIMENT_SPEC.md §2.2 / RECOVERY_OFF spec).

Source: ONLY the existing IID diagnostic rollouts of adaptation seeds 21/22:
  ACTIVE: data_s5_diag/diag_iid_s21.pt, diag_iid_s22.pt
  OFF   : data_s5_diag/diag_iid_s21_off.pt, diag_iid_s22_off.pt  (RECOVERY_OFF=1)
Seeds 23/24/25 NEVER enter the buffer (asserted).

Tuples (official target rule, testbed.py:502-503, 513-528, 540-545):
  s_old  = ra_obs[t]            (post-step, same semantics as s_queue[-1])
  s_new  = ra_obs[t+1]
  l      = tanh(log2(norm(ra_obs[t][:,6:8])/0.65 + 1e-8))   (goal body-frame == obs[:,10:12])
  g_hs   = hindsight-softened gs at step t+1                (per-env reconstruction)
  done   = dones[t+1]
Target at update: gamma*max(g_hs, min(l, V(s_new))) + (1-gamma)*max(l, g_hs).

Output: data_s5_diag/replay_iid_2m.pt or replay_iid_2m_off.pt (N=2,000,000 tuples)
+ manifest, with a deterministic random subset of the pooled seed-21/22 tuples
(fixed RNG seed 0), rows stored in that random order; the training walk scans
rows cyclically.

Memory-safe gather build: sources are mmap-loaded; the seed-0 randperm of the
pooled row index space is drawn once; only the N_TARGET selected rows are
materialized per source and scattered into global (permutation) order. For the
ACTIVE pool this reproduces the legacy pooled-cat build BITWISE (verified by
the recorded replay sha256 in the manifest).
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d1_common import HINDSIGHT, sha256_file, hindsight_per_env  # noqa: E402

DATA = os.environ.get("DATA_ROOT", "/home/kaveesh/New/experiments/ABS/data_s5_diag")
RECOVERY_OFF = int(os.environ.get("RECOVERY_OFF", 0))
if RECOVERY_OFF:
    SOURCES = ["diag_iid_s21_off.pt", "diag_iid_s22_off.pt"]
    OUT = os.path.join(DATA, "replay_iid_2m_off.pt")
else:
    SOURCES = ["diag_iid_s21.pt", "diag_iid_s22.pt"]
    OUT = os.path.join(DATA, "replay_iid_2m.pt")
N_TARGET = 2_000_000
SUBSAMPLE_SEED = 0


def load_source(path):
    d = torch.load(path, map_location="cpu", mmap=True)
    ra = d["ra_obs"]                # (T, n, 19) fp16, mmap
    coll = d["collision"].bool()    # (T, n)
    dones = d["dones"].bool()       # (T, n)
    assert ra.ndim == 3 and ra.shape[2] == 19
    assert coll.shape == dones.shape == (ra.shape[0], ra.shape[1])
    return ra, coll, dones


def source_meta(ra):
    T, n, _ = ra.shape
    return T, n, (T - 1) * n


def main():
    for src in SOURCES:
        p = os.path.join(DATA, src)
        assert os.path.isfile(p), "missing source %s" % p
        assert "s23" not in src and "s24" not in src and "s25" not in src
    manifest = {"spec": "ONLINE_RA_EXPERIMENT_SPEC.md section 2.2",
                "sources": [], "n_target": N_TARGET,
                "subsample_seed": SUBSAMPLE_SEED,
                "hindsight": HINDSIGHT,
                "recovery_off": bool(RECOVERY_OFF),
                "note": (("IID deployment rollouts (recovery OFF / agile-only), seeds 21/22; "
                          "2M fixed random subset (seed 0) stored in random row order; "
                          "walk scans rows cyclically; ra_obs stored fp16, upcast fp32")
                         if RECOVERY_OFF else
                         ("IID deployment rollouts (recovery active), seeds 21/22; "
                          "2M fixed random subset (seed 0) stored in random row order; "
                          "walk scans rows cyclically; ra_obs stored fp16, upcast fp32"))}
    metas = []
    for src in SOURCES:
        p = os.path.join(DATA, src)
        ra, coll, dones = load_source(p)
        T, n, n_tup = source_meta(ra)
        metas.append(dict(file=src, path=p, sha=sha256_file(p), T=T, n=n, n_tup=n_tup,
                          ra=ra, coll=coll, dones=dones))
        manifest["sources"].append({"file": src, "sha256": metas[-1]["sha"],
                                    "n_tuples": n_tup})
        print("%s: %d tuples" % (src, n_tup), flush=True)
    total = sum(m["n_tup"] for m in metas)
    assert total >= N_TARGET, "insufficient tuples: %d < %d" % (total, N_TARGET)
    gen = torch.Generator().manual_seed(SUBSAMPLE_SEED)
    order = torch.randperm(total, generator=gen)[:N_TARGET].long()  # global row ids
    # per-source selected rows + their positions in the permutation
    pos = 0
    parts = []
    for m in metas:
        lo, hi = pos, pos + m["n_tup"]
        sel_global = order[(order >= lo) & (order < hi)]
        sel_local = (sel_global - lo).long()
        pos_in_order = torch.nonzero((order >= lo) & (order < hi)).squeeze(-1).long()
        parts.append(dict(m=m, sel_local=sel_local, pos_in_order=pos_in_order))
        print("  %s: %d selected rows" % (m["file"], sel_local.numel()), flush=True)
        pos = hi
    # gather selected fields per source (only selected rows materialized)
    buf = {}
    for field in ("s_old", "s_new", "l", "g_hs", "done"):
        vec = field in ("s_old", "s_new")
        buf[field] = torch.empty((N_TARGET,) + ((19,) if vec else ()),
                                 dtype=torch.float32 if field != "done" else torch.bool)
    for part in parts:
        m = part["m"]
        ra, coll, dones = m["ra"], m["coll"], m["dones"]
        n = m["n"]
        sel = part["sel_local"]
        t = sel // n
        e = sel % n
        s_old = ra[t, e].float()
        s_new = ra[t + 1, e].float()
        l = torch.tanh(torch.log2(torch.norm(s_old[:, 6:8], dim=-1) / 0.65 + 1e-8))
        g_hs = hindsight_per_env(collision=coll, dones=dones, hindsight=HINDSIGHT)
        g_hs_next = g_hs[1:].reshape(-1)[sel]
        done_next = dones[1:].reshape(-1)[sel]
        ppos = part["pos_in_order"]
        buf["s_old"][ppos] = s_old
        buf["s_new"][ppos] = s_new
        buf["l"][ppos] = l
        buf["g_hs"][ppos] = g_hs_next
        buf["done"][ppos] = done_next
        del g_hs
    out_buf = {"s_old": buf["s_old"].contiguous(), "s_new": buf["s_new"].contiguous(),
               "l": buf["l"].contiguous(), "g_hs": buf["g_hs"].contiguous(),
               "done": buf["done"].contiguous(),
               "order": torch.arange(N_TARGET).long()}
    torch.save(out_buf, OUT)
    sha = sha256_file(OUT)
    manifest["out"] = OUT
    manifest["out_sha256"] = sha
    manifest["shapes"] = {k: list(v.shape) for k, v in out_buf.items()}
    manifest["tuples"] = N_TARGET
    manifest["condition_stats"] = {
        "collision_steps_frac": float(torch.cat([m["coll"].float().mean().reshape(1)
                                                 for m in metas]).mean().item()),
        "g_hs_pos_frac": float((out_buf["g_hs"] > 0).float().mean().item()),
        "done_frac": float(out_buf["done"].float().mean().item()),
        "goal_norm_mean": float(out_buf["s_old"][:, 6:8].norm(dim=-1).mean().item()),
    }
    with open(OUT.replace(".pt", "_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("saved %d tuples -> %s (sha256 %s...)" % (N_TARGET, OUT, sha[:16]))
    print("manifest:", OUT.replace(".pt", "_manifest.json"))


if __name__ == "__main__":
    main()