"""D1/D2 shared machinery: frozen-artifact guards, official RA target math
(refactor of testbed.py:540-545), hindsight reconstruction (testbed.py:513-528),
freeze/optimizer helpers, checkpointing, rollback, PAVA isotonic fit.

Everything here is a REFACTOR of the official code path; the unit tests in
test_d1_units.py verify bitwise equivalence against verbatim transcriptions.
"""
import hashlib
import json
import os

import numpy as np
import torch
import torch.nn as nn

LEGGED = "/home/kaveesh/New/experiments/ABS/repo/training/legged_gym"
EXP = "go1_pos_rough"
LOGS = os.path.join(LEGGED, "logs", EXP)

# Instance resolution (PLUMBING ONLY, SECOND_INSTANCE_REPLICATION_SPEC.md):
# INSTANCE=seed0 (default) preserves the historical behavior EXACTLY;
# INSTANCE=seed1 resolves to the seed-1 C2000 agile checkpoint and the seed-1
# RA path once that RA is produced by the replication pipeline. RA_SHA env can
# pin the RA sha256 for instances whose RA is produced by the pipeline (the
# replication runner computes it after RA training).
INSTANCE = os.environ.get("INSTANCE", "seed0")

_INSTANCE_CFG = {
    "seed0": dict(
        run_name="08_12_12-57-10_baseline_agile_seed0",
        checkpoint="3000",
        ra_sha="4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6",
        agile_sha_prefix="5cdcc780",
    ),
    "seed1": dict(
        run_name="08_13_12-55-59_baseline_agile_seed1",
        checkpoint="2000",
        ra_sha=None,
        agile_sha_prefix="039e88a3",
    ),
}
assert INSTANCE in _INSTANCE_CFG, "unknown INSTANCE %r" % INSTANCE
_icfg = _INSTANCE_CFG[INSTANCE]

CANONICAL_RA = os.path.join(
    LOGS, "exported", "RA",
    "%smodel_%s_ra.pt" % (_icfg["run_name"], _icfg["checkpoint"]))
AGILE = os.path.join(LOGS, _icfg["run_name"], "model_%s.pt" % _icfg["checkpoint"])
RECOVERY = os.path.join(LEGGED, "resources", "policy", "recover_v4_twist.pt")

CANONICAL_RA_SHA = os.environ.get("RA_SHA") or _icfg["ra_sha"]
AGILE_SHA_PREFIX = _icfg["agile_sha_prefix"]
ADAPT_ROOT = os.path.join(LOGS, "exported", "RA_adapt")

GAMMA = 0.999999
HINDSIGHT = 10
BATCH = 200
LAMBDA_PRI = 1e-3
LAMBDA_SEC = 1e-2


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_artifacts(require=True):
    """Return dict of sha256 for the frozen artifacts; assert canonical SHA."""
    checks = {}
    for name, path in [("canonical_ra", CANONICAL_RA), ("agile", AGILE), ("recovery", RECOVERY)]:
        if os.path.isfile(path):
            checks[name] = sha256_file(path)
        else:
            checks[name] = None
    ok = checks["canonical_ra"] == CANONICAL_RA_SHA
    ok = ok and (checks["agile"] is None or checks["agile"].startswith(AGILE_SHA_PREFIX))
    if require:
        assert ok, "frozen artifact SHA mismatch: %s" % {k: (v[:12] if v else None)
                                                         for k, v in checks.items()}
    return checks


def freeze_head_only(ra_vf):
    """Freeze RA backbone (layers 0 and 2), keep head (layer 4) trainable.
    Exactly 65 trainable params (Linear(64,1): 64 w + 1 b)."""
    for p in ra_vf[0].parameters():
        p.requires_grad_(False)
    for p in ra_vf[2].parameters():
        p.requires_grad_(False)
    assert ra_vf[4].weight.requires_grad and ra_vf[4].bias.requires_grad
    n_train = sum(p.numel() for p in ra_vf.parameters() if p.requires_grad)
    assert n_train == 65, "expected 65 trainable params, got %d" % n_train
    return ra_vf


def head_only_optimizer(ra_vf):
    params = [p for p in ra_vf.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == 65
    return torch.optim.SGD(params, lr=0.002, momentum=0.0)


def ra_batch_loss(ra_vf, s_old, s_new, l, g_hs_new, done_new, gamma=GAMMA, weight_end=0.0):
    """Official target refactor of testbed.py:540-545 (bitwise-equivalent given
    identical inputs; verified in test_d1_units.py T3)."""
    vs_old = ra_vf(s_old).squeeze(-1)
    with torch.no_grad():
        vs_new = ra_vf(s_new).squeeze(-1) * (~done_new) + 1.0 * done_new
        vs_discounted_old = gamma * torch.maximum(
            g_hs_new, torch.minimum(l, vs_new)) + (1 - gamma) * torch.maximum(
                l, g_hs_new)
    return 100 * torch.mean(torch.square(vs_old - vs_discounted_old)
                            * (1.0 + weight_end * (done_new > 0)))


def ra_target_can(vs_new, l, g_hs_new, done_new, gamma=GAMMA):
    """Canonical Bellman target tensor (testbed.py:543-544, same op order):
    vs_new is the old-head value at s_{t+1} BEFORE the done mask; the mask
    (done -> +1.0, the Tanh maximum / paper's +inf) is applied here."""
    vs_new_ = vs_new * (~done_new) + 1.0 * done_new
    return gamma * torch.maximum(g_hs_new, torch.minimum(l, vs_new_)) \
        + (1 - gamma) * torch.maximum(l, g_hs_new)


def ra_target_h(vs_new, l, g_hs_new, done_new, v_frozen, gamma=GAMMA):
    """Candidate H (TARGET_FORMULATION_REVIEW.md section 4):
    T_H = max{ T_can, V_frozen(s_t) } -- one-sided clamp to the frozen prior."""
    t_can = ra_target_can(vs_new, l, g_hs_new, done_new, gamma)
    return torch.maximum(t_can, v_frozen)


def ra_target_a(vs_new, l, g_hs_new, done_new, v_frozen, alpha=0.5, gamma=GAMMA):
    """Candidate A (review section 4): T_A = alpha*T_can + (1-alpha)*V_frozen(s_t)."""
    t_can = ra_target_can(vs_new, l, g_hs_new, done_new, gamma)
    return alpha * t_can + (1 - alpha) * v_frozen


def ra_batch_loss_h(ra_vf, frozen_vf, s_old, s_new, l, g_hs_new, done_new,
                    gamma=GAMMA, weight_end=0.0):
    """Candidate H loss: MSE to the clamped target. frozen_vf = canonical frozen
    RA (requires_grad False) evaluated at the SAME target-time state s_old."""
    vs_old = ra_vf(s_old).squeeze(-1)
    with torch.no_grad():
        vs_new = ra_vf(s_new).squeeze(-1)
        v_frozen = frozen_vf(s_old).squeeze(-1)
        t_h = ra_target_h(vs_new, l, g_hs_new, done_new, v_frozen, gamma)
    return 100 * torch.mean(torch.square(vs_old - t_h) * (1.0 + weight_end * (done_new > 0)))


def ra_batch_loss_a(ra_vf, frozen_vf, s_old, s_new, l, g_hs_new, done_new,
                    alpha=0.5, gamma=GAMMA, weight_end=0.0):
    """Candidate A loss: MSE to the 0.5 convex-anchored target."""
    vs_old = ra_vf(s_old).squeeze(-1)
    with torch.no_grad():
        vs_new = ra_vf(s_new).squeeze(-1)
        v_frozen = frozen_vf(s_old).squeeze(-1)
        t_a = ra_target_a(vs_new, l, g_hs_new, done_new, v_frozen, alpha, gamma)
    return 100 * torch.mean(torch.square(vs_old - t_a) * (1.0 + weight_end * (done_new > 0)))


def hindsight_per_env(collision, dones, hindsight=HINDSIGHT):
    """Per-env reconstruction of the official g_hs soft values
    (testbed.py:513-528). collision/dones: (T, n) bool -> (T, n) g_hs float.

    Rule (queue semantics, per env): g_hs[s] = 1.0 if collision[s] (terminal
    frame itself); else 1 - (u - s)*2/hindsight if the NEXT terminal u after s
    is a collision and u - s <= hindsight; else -1.0. Windows of successive
    terminals are disjoint (the official span0=span1_old+1 bookkeeping), so
    each step is written exactly once, at the arrival of its next terminal.
    """
    T, n = collision.shape
    gs = collision.float() * 2 - 1
    g_hs = gs.clone()
    for e in range(n):
        terms = torch.nonzero(dones[:, e]).flatten()
        if terms.numel() == 0:
            continue
        col_t = collision[terms, e]
        next_t = torch.searchsorted(terms, torch.arange(T), right=False)
        next_t = next_t.clamp(max=terms.numel() - 1)
        nxt = terms[next_t]
        nxt_is_next = nxt > torch.arange(T)
        gap = (nxt - torch.arange(T)).float()
        coll_next = col_t[next_t]
        # bitwise-faithful to official: (span1 - range)*2/hindsight (testbed.py:527)
        soft = 1.0 - (gap * 2) / hindsight
        eligible = nxt_is_next & (gap <= hindsight) & coll_next & ~collision[:, e]
        g_hs[eligible, e] = soft[eligible]
    return g_hs


def make_constant_ra_net(value_scale=-1.0):
    """Constant-output RA net: v_pred = tanh(-1) ~ -0.762 < -0.05, so the
    switch never activates (functionally 'RA off', as in Phase 2F control)."""
    net = nn.Sequential(nn.Linear(19, 1), nn.Tanh())
    with torch.no_grad():
        net[0].weight.zero_()
        net[0].bias.fill_(value_scale)
    net.to("cuda")
    return net


def pava_weighted(x_centers, y_means, counts):
    """Pool-adjacent-violators isotonic regression (non-decreasing) on binned
    data. Deterministic, numpy. Returns fitted values at the given centers."""
    x = np.asarray(x_centers, dtype=float)
    y = np.asarray(y_means, dtype=float)
    w = np.asarray(counts, dtype=float)
    order = np.argsort(x)
    x, y, w = x[order], y[order], w[order]
    n = len(x)
    yv = list(y)
    wv = list(w)
    xv = list(x)
    i = 0
    while i < n - 1:
        j = i + 1
        while j < n and yv[j] < yv[i]:
            j += 1
        if j == i + 1:
            i += 1
            continue
        yv[i] = float(np.sum(np.array(yv[i:j]) * np.array(wv[i:j])) / np.sum(wv[i:j]))
        wv[i] = float(np.sum(wv[i:j]))
        xv[i] = xv[i]
        del yv[i + 1:j]
        del wv[i + 1:j]
        del xv[i + 1:j]
        n = len(xv)
        if i > 0:
            i -= 1
    return np.asarray(yv), np.asarray(xv)


def isotonic_fit(v, y, nbins=2000):
    """Weighted PAVA over equal-width bins of v. Returns (grid, vals) where
    grid = ascending bin centers with count>0, vals = monotone P̂ aligned to
    grid (step function, pooled blocks expanded back to the grid)."""
    v = np.asarray(v, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    edges = np.linspace(-1.0, 1.0, nbins + 1)
    idx = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, nbins - 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    counts = np.bincount(idx, minlength=nbins).astype(float)
    sums = np.bincount(idx, weights=y, minlength=nbins)
    means = np.where(counts > 0, sums / np.maximum(counts, 1e-12), np.nan)
    keep = counts > 0
    yv, xv = pava_weighted(centers[keep], means[keep], counts[keep])
    blk = np.clip(np.searchsorted(xv, centers[keep], side="right") - 1, 0, len(xv) - 1)
    return centers[keep], yv[blk]


def save_checkpoint(tag, round_no, ra_vf, manifest, sub="full"):
    d = os.path.join(ADAPT_ROOT, tag)
    os.makedirs(d, exist_ok=True)
    base = "%s_round%d_%s" % (tag, round_no, sub)
    head = nn.Linear(64, 1)
    head.to("cuda")
    with torch.no_grad():
        head.weight.copy_(ra_vf[4].weight)
        head.bias.copy_(ra_vf[4].bias)
    full_path = os.path.join(d, base + ".pt")
    torch.save(ra_vf, full_path)
    torch.save(head, os.path.join(d, base + "_head.pt"))
    man_path = os.path.join(d, base + "_manifest.json")
    with open(man_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return full_path, man_path


def rollback_canonical(backup_path, report_dir):
    """On D1 failure (F3): restore canonical RA from backup bytes and verify.
    Canonical file itself is only written if it was modified (it never is in
    the real run). Returns restored sha (or None if untouched)."""
    cur = sha256_file(CANONICAL_RA) if os.path.isfile(CANONICAL_RA) else None
    if cur != CANONICAL_RA_SHA:
        import shutil
        shutil.copyfile(backup_path, CANONICAL_RA)
        restored = sha256_file(CANONICAL_RA)
    else:
        restored = cur
    assert restored == CANONICAL_RA_SHA, "rollback failed to restore canonical RA"
    os.makedirs(report_dir, exist_ok=True)
    with open(os.path.join(report_dir, "rollback_report.json"), "w") as f:
        json.dump({"restored_sha": restored, "before_sha": cur}, f, indent=2)
    return restored