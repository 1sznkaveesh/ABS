"""Final decisive experiment - Arm 1 calibration (PREDECLARED: docs/PROJECT_ENDGAME_ROADMAP.md §6).

Fits the D2a threshold-only tau for the O/O adapted head (d1_off_l1e-3_s21
round-3 full), using EXACTLY the D2a procedure of d2_fit_run.py:
  tau* = argmin false-safe rate (P(collision | v <= tau)) subject to
         unnecessary rate (P(no collision | v > tau)) <= 0.30; tie -> largest tau.

Calibration data: S5 adaptation-region rollouts diag_s5_s21.pt / diag_s5_s22.pt
(seeds 21/22 ONLY; asserted). v_pred values are RE-COMPUTED with the O/O head
on the SAME stored ra_obs (fp16 -> net -> fp16 store, identical to the eval
DIAG pipeline), paired with the SAME collision[t] outcomes, so the pairing
(v[t], collision[t]) is identical to the D2a procedure.

No model is trained; no gradients; the O/O head is never modified.
Seeds 23/24/25 never enter the fit (asserted).
Outputs to exported/RA_adapt/d2_fit_oo/.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d1_common import ADAPT_ROOT, sha256_file  # noqa: E402
import d2_fit_run as D2  # noqa: E402  (load_pairs, fit_d2a reused verbatim)

DATA = D2.DATA
SOURCES = D2.SOURCES
UNNECESSARY_BUDGET = D2.UNNECESSARY_BUDGET
OO_TAG = os.environ.get("OO_TAG", "d1_off_l1e-3_s21")
OO_ROUND3 = os.path.join(ADAPT_ROOT, OO_TAG, "%s_round3_full.pt" % OO_TAG)
OUT_DIR = os.path.join(ADAPT_ROOT, os.environ.get("OO_FIT_OUT", "d2_fit_oo"))


def compute_oo_vpred(path, head, chunk=2048):
    d = torch.load(path, map_location="cpu")
    obs = d["ra_obs"]  # (T, n, 19) fp16, pre-step obs
    T, n, _ = obs.shape
    assert obs.dtype == torch.float16, "ra_obs dtype %s" % obs.dtype
    head = head.cuda().eval()
    with torch.no_grad():
        out = []
        for st in range(0, T, chunk):
            out.append(head(obs[st:st + chunk].float().cuda()).detach().half().cpu())
    vp = torch.cat(out, dim=0)  # (T, n, 1) fp16, same as eval DIAG
    assert vp.shape == (T, n, 1), vp.shape
    return vp


def main():
    assert os.path.isfile(OO_ROUND3), "missing %s" % OO_ROUND3
    head = torch.load(OO_ROUND3)
    for p in head.parameters():
        p.requires_grad_(False)
    print("[FIT-OO] head: %s (%d parameters, no grad)"
          % (os.path.basename(OO_ROUND3), sum(p.numel() for p in head.parameters())))
    print("[FIT-OO] O/O head SHA: %s" % sha256_file(OO_ROUND3)[:16])

    manifest = {"spec": "docs/PROJECT_ENDGAME_ROADMAP.md section 6 (Arm 1)",
                "procedure": "D2a of d2_fit_run.py applied to O/O-head values",
                "head": {"file": OO_ROUND3, "sha256": sha256_file(OO_ROUND3)},
                "unnecessary_budget": UNNECESSARY_BUDGET, "sources": []}
    vs, ys = [], []
    for src in SOURCES:
        assert "s23" not in src and "s24" not in src and "s25" not in src, src
        p = os.path.join(DATA, src)
        assert os.path.isfile(p), "missing %s" % p
        vp = compute_oo_vpred(p, head)
        tmp = os.path.join("/tmp/opencode", "d2_oo_%s_%s_vpred.pt" % (OO_TAG, src.split(".")[0]))
        torch.save({"v_pred": vp,
                    "collision": torch.load(p, map_location="cpu")["collision"]}, tmp)
        v, y = D2.load_pairs(tmp)
        vs.append(v)
        ys.append(y)
        manifest["sources"].append({"file": src, "sha256": sha256_file(p),
                                    "n_pairs": int(len(v)),
                                    "vpred_recomputed_with": "O/O round-3 head"})
        print("[FIT-OO] %s: %d pairs" % (src, len(v)))
    v = np.concatenate(vs)
    y = np.concatenate(ys)
    manifest["n_pairs_total"] = int(len(v))
    print("[FIT-OO] calibration: %d pairs, collision rate %.5f" % (len(v), y.mean()))

    tau, fs_at_tau = D2.fit_d2a(v, y)
    on = v > tau
    un = (~y & on).sum() / max((~y).sum(), 1)
    manifest["d2a_oo"] = {"tau": tau, "false_safe_rate_at_tau": fs_at_tau,
                          "unnecessary_rate_at_tau": float(un)}
    print("[FIT-OO] D2a tau (O/O head) = %.4f  (false-safe %.3f, unnecessary %.3f)"
          % (tau, fs_at_tau, un))

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "d2a_tau_oo.json"), "w") as f:
        json.dump({"tau": tau, "false_safe_rate_at_tau": fs_at_tau,
                   "unnecessary_rate_at_tau": float(un)}, f, indent=2)
    with open(os.path.join(OUT_DIR, "fit_oo_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("[FIT-OO] saved to", OUT_DIR)


if __name__ == "__main__":
    main()