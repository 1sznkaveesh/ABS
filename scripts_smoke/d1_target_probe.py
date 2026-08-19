"""Phase-3 analytic probe (docs/TARGET_FORMULATION_REVIEW.md section 8):

Run Candidate H and Candidate A targets through the existing stored OFF replay
tuples WITHOUT updating the model. No training is performed here.

Targets (frozen canonical head serves as both V_old and V_frozen, matching the
round-1 training state where the adapted head is initialized from canonical):

  T_can   = gamma*max(g_hs(s'), min(l(s), V_old(s'))) + (1-gamma)*max(l(s), g_hs(s'))
  T_H     = max(T_can, V_frozen(s))
  T_A     = 0.5*T_can + 0.5*V_frozen(s)

Metrics (chunked, exact bitwise comparisons):
  - frac H differs from canonical (exact) and materially (>1e-5)
  - mean target delta H-can, overall / IID-like (g_hs<=0) / collision-window (g_hs>0)
  - frac where H binds
  - frac where A materially differs
  - expected switch-boundary effect: target crossings of the -0.05 threshold
  - drift-suppression test: mean T_H on ordinary IID states vs mean T_can
  - signal-preservation test: frac of window tuples where H binds (expect ~0)

Output: prints + JSON at OUT.
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d1_common as C  # noqa: E402

REPLAY = os.environ.get("REPLAY_PATH", "/home/kaveesh/New/experiments/ABS/data_s5_diag/replay_iid_2m_off.pt")
OUT = os.environ.get("PROBE_OUT", "/tmp/opencode/d1_target_probe.json")
CHUNK = 65536
TOL = 1e-5


def main():
    t0 = time.time()
    print("[probe] loading %s" % REPLAY)
    buf = torch.load(REPLAY, map_location="cuda")
    N = buf["s_old"].shape[0]
    print("[probe] %d tuples, chunk %d" % (N, CHUNK))

    frozen = torch.load(C.CANONICAL_RA)
    for p in frozen.parameters():
        p.requires_grad_(False)
    frozen.eval()
    assert C.sha256_file(C.CANONICAL_RA) == C.CANONICAL_RA_SHA

    tot = {"n": N, "n_coll_term": 0, "n_window": 0, "n_iid": 0, "n_done": 0,
           "n_near": 0, "n_far": 0}
    agg = {"h_diff_exact": 0, "h_diff_mat": 0, "a_diff_mat": 0,
           "h_bind": 0, "a_bind": 0,
           "h_delta_sum": 0.0, "h_delta_iid_sum": 0.0, "h_delta_win_sum": 0.0,
           "h_delta_near_sum": 0.0, "h_delta_far_sum": 0.0,
           "h_delta_sq_sum": 0.0,
           "tcan_sum": 0.0, "th_sum": 0.0, "ta_sum": 0.0, "vf_sum": 0.0,
           "tcan_win_sum": 0.0, "th_win_sum": 0.0,
           "tcan_iid_sum": 0.0, "th_iid_sum": 0.0, "vf_iid_sum": 0.0,
           "cross_up": 0, "cross_dn": 0,
           "tcan_above_thr": 0, "th_above_thr": 0,
           "h_bind_win": 0, "h_bind_iid": 0}
    n_win = 0
    with torch.no_grad():
        for st in range(0, N, CHUNK):
            en = min(st + CHUNK, N)
            s_old = buf["s_old"][st:en]
            s_new = buf["s_new"][st:en]
            l = buf["l"][st:en]
            g_hs = buf["g_hs"][st:en]
            done = buf["done"][st:en]

            vs_new = frozen(s_new).squeeze(-1)
            t_can = C.ra_target_can(vs_new, l, g_hs, done)
            v_frozen = frozen(s_old).squeeze(-1)
            t_h = C.ra_target_h(vs_new, l, g_hs, done, v_frozen)
            t_a = C.ra_target_a(vs_new, l, g_hs, done, v_frozen)

            m_win = g_hs > 0
            m_iid = ~m_win
            m_done = done > 0
            m_coll = m_win & m_done
            m_near = m_iid & (l < 0)
            m_far = m_iid & (l >= 0.5)
            n = en - st

            d = (t_h - t_can).double()
            tot["n_window"] += int(m_win.sum())
            tot["n_iid"] += int(m_iid.sum())
            tot["n_done"] += int(m_done.sum())
            tot["n_coll_term"] += int(m_coll.sum())
            tot["n_near"] += int(m_near.sum())
            tot["n_far"] += int(m_far.sum())
            agg["h_diff_exact"] += int((t_h != t_can).sum())
            agg["h_diff_mat"] += int((d.abs() > TOL).sum())
            agg["a_diff_mat"] += int(((t_a - t_can).abs() > TOL).sum())
            agg["h_bind"] += int((t_h != t_can).sum())
            agg["h_bind_win"] += int((t_h != t_can)[m_win].sum())
            agg["h_bind_iid"] += int((t_h != t_can)[m_iid].sum())
            agg["a_bind"] += int((t_a != t_can).sum())
            agg["h_delta_sum"] += float(d.sum())
            agg["h_delta_iid_sum"] += float(d[m_iid].sum())
            agg["h_delta_win_sum"] += float(d[m_win].sum())
            agg["h_delta_near_sum"] += float(d[m_near].sum())
            agg["h_delta_far_sum"] += float(d[m_far].sum())
            agg["h_delta_sq_sum"] += float((d * d).sum())
            agg["tcan_sum"] += float(t_can.double().sum())
            agg["th_sum"] += float(t_h.double().sum())
            agg["ta_sum"] += float(t_a.double().sum())
            agg["vf_sum"] += float(v_frozen.double().sum())
            agg["tcan_win_sum"] += float(t_can[m_win].double().sum())
            agg["th_win_sum"] += float(t_h[m_win].double().sum())
            agg["tcan_iid_sum"] += float(t_can[m_iid].double().sum())
            agg["th_iid_sum"] += float(t_h[m_iid].double().sum())
            agg["vf_iid_sum"] += float(v_frozen[m_iid].double().sum())
            agg["cross_up"] += int(((t_can <= -0.05) & (t_h > -0.05)).sum())
            agg["cross_dn"] += int(((t_can > -0.05) & (t_h <= -0.05)).sum())
            agg["tcan_above_thr"] += int((t_can > -0.05).sum())
            agg["th_above_thr"] += int((t_h > -0.05).sum())
            if n_win < 0:  # never true; keep region bookkeeping trivial
                pass
            del s_old, s_new, l, g_hs, done, vs_new, t_can, t_h, t_a, d

    Nw = tot["n_window"] or 1
    Ni = tot["n_iid"] or 1
    res = {
        "replay": os.path.basename(REPLAY),
        "replay_sha256": C.sha256_file(REPLAY),
        "canonical_sha256": C.CANONICAL_RA_SHA,
        "tuples": tot["n"],
        "regions": {k: v for k, v in tot.items() if k != "n"},
        "h_differs_exact_frac": agg["h_diff_exact"] / tot["n"],
        "h_differs_material_frac": agg["h_diff_mat"] / tot["n"],
        "h_binds_frac": agg["h_bind"] / tot["n"],
        "a_differs_material_frac": agg["a_diff_mat"] / tot["n"],
        "a_binds_frac": agg["a_bind"] / tot["n"],
        "h_mean_delta_all": agg["h_delta_sum"] / tot["n"],
        "h_mean_delta_iid": agg["h_delta_iid_sum"] / Ni,
        "h_mean_delta_window": agg["h_delta_win_sum"] / Nw,
        "h_mean_delta_near": agg["h_delta_near_sum"] / (tot["n_near"] or 1),
        "h_mean_delta_far": agg["h_delta_far_sum"] / (tot["n_far"] or 1),
        "h_rmse_delta": (agg["h_delta_sq_sum"] / tot["n"]) ** 0.5,
        "mean_t_can": agg["tcan_sum"] / tot["n"],
        "mean_t_h": agg["th_sum"] / tot["n"],
        "mean_t_a": agg["ta_sum"] / tot["n"],
        "mean_v_frozen": agg["vf_sum"] / tot["n"],
        "window_mean_t_can": agg["tcan_win_sum"] / Nw,
        "window_mean_t_h": agg["th_win_sum"] / Nw,
        "window_h_bind_frac": agg["h_bind_win"] / Nw,
        "iid_h_bind_frac": agg["h_bind_iid"] / Ni,
        "iid_mean_t_can": agg["tcan_iid_sum"] / Ni,
        "iid_mean_t_h": agg["th_iid_sum"] / Ni,
        "iid_mean_v_frozen": agg["vf_iid_sum"] / Ni,
        "cross_above_threshold_up": agg["cross_up"] / tot["n"],
        "cross_below_threshold_down": agg["cross_dn"] / tot["n"],
        "frac_t_can_above_minus_0p05": agg["tcan_above_thr"] / tot["n"],
        "frac_t_h_above_minus_0p05": agg["th_above_thr"] / tot["n"],
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    print("[probe] %.1fs -> %s" % (time.time() - t0, OUT))


if __name__ == "__main__":
    main()