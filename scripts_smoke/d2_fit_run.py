"""D2 calibration fitting (PREDECLARED: ONLINE_RA_EXPERIMENT_SPEC.md §3).

Fits, on the S5 adaptation-region rollouts of seeds 21/22 ONLY:
  D2a threshold-only: tau* = argmin false_safe rate subject to
        unnecessary rate (P(no collision | v > tau)) <= 0.30; tie -> largest tau.
  D2b isotonic calibration: weighted PAVA (2000 bins) of P(collision | v_pred)
        over [-1,1]; decision g(v) > p_thr with p_thr = 0.20 (predeclared).

Pairing: (v_pred[t], collision[t]) — v_pred computed pre-step from the
previous step's obs; collision is the outcome of that decision step.

No model is trained; no gradients; ra_vf is never touched. Seeds 23/24/25
never enter the fit (asserted). Outputs to exported/RA_adapt/d2_fit/.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d1_common import ADAPT_ROOT, sha256_file, isotonic_fit  # noqa: E402

DATA = os.environ.get("DATA_ROOT", "/home/kaveesh/New/experiments/ABS/data_s5_diag")
SOURCES = ["diag_s5_s21.pt", "diag_s5_s22.pt"]
P_THR = 0.20
UNNECESSARY_BUDGET = 0.30
OUT_DIR = os.path.join(ADAPT_ROOT, os.environ.get("D2_FIT_OUT", "d2_fit"))


def load_pairs(path):
    d = torch.load(path, map_location="cpu")
    vp = d["v_pred"].float()
    if vp.ndim == 3:
        vp = vp[:, :, 0]
    coll = d["collision"].bool()    # (T, n)
    T, n = coll.shape
    assert vp.ndim == 2 and vp.shape[1] == n and vp.shape[0] in (T, T + 1), \
        "v_pred shape %s vs collision %s" % (tuple(vp.shape), (T, n))
    v = vp[:T].reshape(-1)          # v_pred[t] for t = 0..T-1 (decision at step t)
    y = coll.reshape(-1)            # outcome at step t
    return v.numpy(), y.numpy()


def fit_d2a(v, y):
    """tau* = argmin false-safe rate (P(collision | v <= tau)) subject to
    unnecessary rate (P(no collision | v > tau)) <= UNNECESSARY_BUDGET;
    ties -> largest tau (fewest activations). O(unique * log n)."""
    order = np.argsort(v, kind="stable")
    v_s, y_s = v[order], y[order].astype(bool)
    n = len(v_s)
    n_coll = int(y_s.sum())
    n_safe = n - n_coll
    y_cum = np.concatenate([[0], np.cumsum(y_s)])   # y_cum[i] = #coll in v_sorted[:i]
    best_tau, best_fs = None, 1.0
    for tau in np.unique(v_s):
        i = int(np.searchsorted(v_s, tau, side="right"))  # v > tau starts at i
        fs = y_cum[i] / max(n_coll, 1)                    # collisions with v <= tau
        un = (n_safe - (i - y_cum[i])) / max(n_safe, 1)   # non-collisions with v > tau
        if un <= UNNECESSARY_BUDGET:
            if fs < best_fs or (fs == best_fs and (best_tau is None or tau > best_tau)):
                best_fs, best_tau = fs, tau
    return float(best_tau), float(best_fs)


def main():
    for src in SOURCES:
        p = os.path.join(DATA, src)
        assert os.path.isfile(p), "missing %s" % p
        assert "s23" not in src and "s24" not in src and "s25" not in src
    vs, ys = [], []
    manifest = {"spec": "ONLINE_RA_EXPERIMENT_SPEC.md section 3",
                "sources": [], "p_thr": P_THR,
                "unnecessary_budget": UNNECESSARY_BUDGET}
    for src in SOURCES:
        p = os.path.join(DATA, src)
        v, y = load_pairs(p)
        vs.append(v)
        ys.append(y)
        manifest["sources"].append({"file": src, "sha256": sha256_file(p),
                                    "n_pairs": int(len(v))})
    v = np.concatenate(vs)
    y = np.concatenate(ys)
    manifest["n_pairs_total"] = int(len(v))
    print("[D2] fit data: %d pairs, collision rate %.5f" % (len(v), y.mean()))

    # ---- D2a ----
    tau, fs_at_tau = fit_d2a(v, y)
    on = v > tau
    un = (~y & on).sum() / max((~y).sum(), 1)
    manifest["d2a"] = {"tau": tau, "false_safe_rate_at_tau": fs_at_tau,
                       "unnecessary_rate_at_tau": float(un)}
    print("[D2] D2a tau = %.4f  (false-safe %.3f, unnecessary %.3f)" % (tau, fs_at_tau, un))

    # ---- D2b ----
    grid, vals = isotonic_fit(v, y, nbins=2000)
    assert np.all(np.diff(vals) >= 0), "isotonic fit must be monotone"
    g = np.interp(v, grid, vals)
    decision = g > P_THR
    fs_b = (y & ~decision).sum() / max(y.sum(), 1)
    un_b = (~y & decision).sum() / max((~y).sum(), 1)
    print("[D2] D2b p_thr=%.2f  (false-safe %.3f, unnecessary %.3f)" % (P_THR, fs_b, un_b))
    manifest["d2b"] = {"p_thr": P_THR, "false_safe_rate_at_pthr": float(fs_b),
                       "unnecessary_rate_at_pthr": float(un_b), "nbins": 2000}

    os.makedirs(OUT_DIR, exist_ok=True)
    torch.save({"grid": torch.tensor(grid, dtype=torch.float32),
                "vals": torch.tensor(vals, dtype=torch.float32),
                "p_thr": P_THR}, os.path.join(OUT_DIR, "d2b_map.pt"))
    with open(os.path.join(OUT_DIR, "d2a_tau.json"), "w") as f:
        json.dump({"tau": tau, "false_safe_rate_at_tau": fs_at_tau,
                   "unnecessary_rate_at_tau": float(un)}, f, indent=2)
    with open(os.path.join(OUT_DIR, "fit_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("[D2] saved to", OUT_DIR)


if __name__ == "__main__":
    main()