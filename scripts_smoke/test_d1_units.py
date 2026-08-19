"""Unit/integration tests for the D1/D2 implementation (PREDECLARED protocol).

T1 parameter isolation      : exactly 65 trainable; backbone requires_grad False
T2 optimizer groups         : SGD groups contain ONLY the head
T3 target equivalence       : D1 target bitwise == verbatim official rule (L540-545)
T4 replay buffer            : real build; only seeds 21/22; deterministic; shapes; 2M
T5 delayed targets/hindsight: per-env reconstruction bitwise == verbatim queue
                              simulation (testbed.py:513-528); eligibility after
                              terminal arrival only
T6 checkpoints              : head-only / full / manifest; canonical untouched
T7 rollback                 : corrupt -> restore -> SHA verified
T8 D2                       : monotone isotonic; threshold honors 30% budget;
                              only seeds 21/22 accepted; no model/grad involved
T9 recovery-off patch       : RECOVERY_OFF forces recovery False, keeps v_pred
                              (exact transformation locked in diag + adapt scripts;
                              eval script untouched)
T10 OFF replay              : schema identical to ACTIVE replay; materially higher
                              g_hs>0 fraction; deterministic (defers until OFF
                              diag files exist)
T11 OFF isolation           : OFF sources seeds 21/22 only; manifest flag;
                              no eval seeds hardcoded anywhere
T17 target candidate H      : one-sided clamp T_H = max(T_can, V_frozen(s_t));
                              canonical unchanged; H>=V_frozen; H==canonical when
                              T_can>=V_frozen; frozen requires_grad False; 65
                              trainable; finite; deterministic; toy cases
T18 target candidate A      : exact 0.5 convex anchor T_A = 0.5*T_can+0.5*V_frozen;
                              strictly between; canonical SHA unchanged

Run:  python test_d1_units.py   (torch only, no isaacgym; T4 needs ~2-4 min)
"""
import inspect
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d1_common as C  # noqa: E402
import d1_replay_build as RB  # noqa: E402
import d2_fit_run as D2F  # noqa: E402

PASS = []


def check(name, cond, detail=""):
    ok = bool(cond)
    PASS.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + name + ("   " + detail if detail else ""))


def make_net(seed=7):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(19, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                        nn.Linear(64, 1), nn.Tanh())
    return net


# ============================ T1: parameter isolation ============================
print("\n== T1: D1 parameter isolation ==")
net = make_net()
before = {n: p.detach().clone() for n, p in net.named_parameters()}
C.freeze_head_only(net)
n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
n_total = sum(p.numel() for p in net.parameters())
check("exactly_65_trainable", n_train == 65, "trainable=%d total=%d" % (n_train, n_total))
check("backbone_frozen", all(not p.requires_grad for p in net[0].parameters())
      and all(not p.requires_grad for p in net[2].parameters()))
check("head_trainable", net[4].weight.requires_grad and net[4].bias.requires_grad)
for n, p in net.named_parameters():
    if not p.requires_grad:
        check("frozen_param_unchanged_%s" % n.replace(".", "_"), torch.equal(p.detach(), before[n]))
canon = torch.load(C.CANONICAL_RA, map_location="cpu")
c_back = [p.detach().cpu().clone() for p in canon[0].parameters()] + \
         [p.detach().cpu().clone() for p in canon[2].parameters()]
c_head = [p.detach().cpu().clone() for p in canon[4].parameters()]
check("canonical_loads", len(c_back) + len(c_head) == 6 and all(p.shape[0] == 64 for p in c_back))
check("canonical_sha", C.sha256_file(C.CANONICAL_RA) == C.CANONICAL_RA_SHA)

# ============================ T2: optimizer groups ============================
print("\n== T2: optimizer groups ==")
opt = C.head_only_optimizer(net)
grp = opt.param_groups[0]["params"]
check("single_group", len(opt.param_groups) == 1)
check("group_only_head", len(grp) == 2 and grp[0] is net[4].weight and grp[1] is net[4].bias)
check("group_65_params", sum(p.numel() for p in grp) == 65)
check("sgd_lr_mom", opt.defaults["lr"] == 0.002 and opt.defaults["momentum"] == 0.0)

# ============================ T3: target equivalence ============================
print("\n== T3: official target bitwise equivalence ==")
torch.manual_seed(11)
queue_len, batch, gamma, weight_end = 1001, 200, 0.999999, 0.0
s_q = torch.randn(queue_len, 64, 19)   # toy queue, 64 envs
l_q = torch.rand(queue_len, 64) * 2 - 1
g_hs_q = torch.rand(queue_len, 64) * 2 - 1
done_q = torch.rand(queue_len, 64) > 0.7
ra = make_net(3)
ra.eval()


def official_target(s_queue, l_queue, g_hs_queue, done_queue, ra_vf, _start, batch_size):
    """VERBATIM transcription of testbed.py:540-545."""
    vs_old = ra_vf(s_queue[_start:_start + batch_size]).squeeze(-1)
    with torch.no_grad():
        vs_new = ra_vf(s_queue[_start + 1:_start + batch_size + 1]).squeeze(-1) * \
            (~done_queue[_start + 1:_start + batch_size + 1]) + 1.0 * \
            done_queue[_start + 1:_start + batch_size + 1]
        vs_discounted_old = gamma * torch.maximum(
            g_hs_queue[_start + 1:_start + batch_size + 1],
            torch.minimum(l_queue[_start:_start + batch_size], vs_new)) \
            + (1 - gamma) * torch.maximum(
                l_queue[_start:_start + batch_size],
                g_hs_queue[_start + 1:_start + batch_size + 1])
    return 100 * torch.mean(torch.square(vs_old - vs_discounted_old)
                            * (1.0 + weight_end * (done_queue[_start + 1:_start + batch_size + 1] > 0)))


for _start in (0, 250, 800):
    ref = official_target(s_q, l_q, g_hs_q, done_q, ra, _start, batch)
    mine = C.ra_batch_loss(ra, s_q[_start:_start + batch], s_q[_start + 1:_start + batch + 1],
                           l_q[_start:_start + batch], g_hs_q[_start + 1:_start + batch + 1],
                           done_q[_start + 1:_start + batch + 1])
    check("target_bitwise_start%d" % _start, torch.equal(ref, mine),
          "ref=%.10f mine=%.10f" % (ref.item(), mine.item()))

# ============================ T5: hindsight / delayed targets ============================
print("\n== T5: hindsight (delayed target) bitwise equivalence ==")


def official_hindsight(gs_seq, dones_seq, queue_len=1001, hindsight=10):
    """VERBATIM transcription of testbed.py:513-528 (single env, 1-D)."""
    gs_seq = gs_seq.squeeze(1)
    dones_seq = dones_seq.squeeze(1)
    g_hs_queue = torch.zeros(queue_len)
    span0 = torch.zeros(1)
    span1 = torch.zeros(1)
    for u in range(len(gs_seq)):
        g_hs_queue[:-1] = g_hs_queue[1:].clone()
        g_hs_queue[-1] = gs_seq[u].clone()
        span0 -= 1
        span1 -= 1
        if dones_seq[u]:
            span0 = torch.tensor(span1.item() + 1.0)
            span1 = torch.tensor(float(queue_len - 1))
        span0 = torch.maximum(span0, span1 - hindsight)
        span0 = span0 * (span0 >= 0)
        range_tensor = torch.arange(queue_len).float()
        mask = (range_tensor >= span0) & (range_tensor < span1)
        new_values = gs_seq[u].repeat(queue_len)
        mask = mask & (new_values > 0)
        new_values = new_values - (span1 - range_tensor) * 2 / hindsight * mask
        g_hs_queue[mask] = new_values[mask].clone()
    return g_hs_queue


def toy_hindsight_case(seed):
    torch.manual_seed(seed)
    T = 300
    dones = torch.zeros(T, 1, dtype=torch.bool)
    coll = torch.zeros(T, 1, dtype=torch.bool)
    # collision terminal at u=120 (standard, >10 from start)
    dones[120] = True
    coll[120] = True
    # reach terminal at u=150 (gs=-1, no softening)
    dones[150] = True
    # collision terminal at u=156 (6 steps later: within-hindsight window shrink)
    dones[156] = True
    coll[156] = True
    # timeout at 200, collision at 260, collision at 265 (close pair)
    dones[200] = True
    dones[260] = True
    coll[260] = True
    dones[265] = True
    coll[265] = True
    return coll, dones


for tseed in (1, 2):
    coll_b, dones_b = toy_hindsight_case(tseed)
    gs = coll_b.float() * 2 - 1
    ref_q = official_hindsight(gs, dones_b)
    ref = ref_q  # queue[k] = step T-1-(queue_len-1-k) = T-1000+k
    mine = C.hindsight_per_env(collision=coll_b, dones=dones_b, hindsight=10).squeeze(1)
    ok = True
    for k in range(queue_len):
        s = len(gs) - 1 - (queue_len - 1 - k)
        if s < 0:
            continue
        if not torch.equal(ref[k], mine[s]):
            ok = False
            print("   mismatch k=%d s=%d ref=%.6f mine=%.6f" % (k, s, ref[k].item(), mine[s].item()))
            break
    check("hindsight_bitwise_seed%d" % tseed, ok)
    # explicit ramp check for the terminal at u=120 (collision, standard window)
    # expected values computed with the official arithmetic: 1 - (back*2)/10
    s = 120
    for back in range(1, 11):
        expect = torch.tensor(1.0) - (torch.tensor(float(back)) * 2) / 10
        check("ramp_u120_s%d" % (s - back), torch.equal(mine[s - back], expect),
              "got %.6f want %.6f" % (mine[s - back].item(), expect.item()))
    check("terminal_keeps_1", torch.equal(mine[120], torch.tensor(1.0)))
    check("reach_terminal_minus1", torch.equal(mine[150], torch.tensor(-1.0)))
    # delay semantics: before terminal arrival value was -1, final value per rule
    check("soft_step_between_150_156",
          torch.equal(mine[153], torch.tensor(1.0) - (torch.tensor(3.0) * 2) / 10))
    check("pre_window_steps_plain",
          all(torch.equal(mine[s2], torch.tensor(-1.0)) for s2 in (105, 145, 165, 230)))

# ============================ T4: replay buffer (real data) ============================
print("\n== T4: replay buffer (real diag data, integration) ==")
# sha of the ACTIVE replay artifact verified at the end of the previous
# experiment (docs/ONLINE_RA_EXPERIMENT_SPEC.md + manifest) — the new
# memory-safe gather build must reproduce it bitwise.
LEGACY_ACTIVE_SHA = "30026371b88bf701b3af0cc490f92fdc9ab3ba5d82316e77960864485d0ac52f"
RB.main()
buf = torch.load(RB.OUT, map_location="cpu")
check("replay_2M_tuples", buf["s_old"].shape[0] == 2_000_000, str(buf["s_old"].shape))
check("replay_shapes", buf["s_old"].shape == (2_000_000, 19)
      and buf["s_new"].shape == (2_000_000, 19)
      and buf["l"].shape == (2_000_000,) and buf["g_hs"].shape == (2_000_000,)
      and buf["done"].shape == (2_000_000,) and buf["done"].dtype == torch.bool)
check("replay_finite", torch.isfinite(buf["s_old"]).all()
      and torch.isfinite(buf["l"]).all() and torch.isfinite(buf["g_hs"]).all())
check("replay_vals_bounds", (buf["l"].abs() <= 1).all() and (buf["g_hs"].abs() <= 1).all())
check("replay_done_collision_consistent",
      (buf["done"] & (buf["g_hs"] == 1)).any() and (buf["done"] & ~(buf["g_hs"] == 1)).any())
man = json.load(open(RB.OUT.replace(".pt", "_manifest.json")))
check("replay_sources_21_22_only",
      [s["file"] for s in man["sources"]] == ["diag_iid_s21.pt", "diag_iid_s22.pt"])
check("replay_no_s23_24_25",
      all("s23" not in s["file"] and "s24" not in s["file"] and "s25" not in s["file"]
          for s in man["sources"]))
check("replay_gather_build_bitwise_legacy",
      C.sha256_file(RB.OUT) == LEGACY_ACTIVE_SHA,
      "new gather build must reproduce the pre-existing ACTIVE replay bitwise")
check("replay_order_permutation",
      torch.equal(buf["order"], torch.arange(2_000_000)))
# walk determinism + wrap
pos = 0
walk = []
for _ in range(30):
    idx = buf["order"][(pos + torch.arange(200)) % 2_000_000]
    walk.append(idx[0].item())
    pos = (pos + 200) % 2_000_000
check("replay_walk_deterministic", walk == list(buf["order"][(np.arange(30) * 200) % 2_000_000].tolist()))

# ============================ T6: checkpoints ============================
print("\n== T6: checkpoints / canonical integrity ==")
tmp = tempfile.mkdtemp(prefix="d1test_")
orig_root = C.ADAPT_ROOT
C.ADAPT_ROOT = tmp
canon_before = C.sha256_file(C.CANONICAL_RA)
net2 = make_net(5)
C.freeze_head_only(net2)
m = {"round": 1, "lambda_": 1e-3, "probe_before": None, "probe_after": None,
     "updates": 10, "online_loss_mean": 1.0, "replay_loss_mean": 0.5,
     "l2_loss_mean": 0.1, "grad_norm_mean": 0.8, "head_delta_final": 0.1,
     "online_loss_last": 1.0, "replay_loss_last": 0.5, "l2_loss_last": 0.1,
     "grad_norm_last": 0.8, "frozen": {}, "replay_tuples": 2_000_000,
     "replay_sha": "x", "head0_w_sha": "y", "round_steps": 100, "seed": 21,
     "num_envs": 100, "sanity": 0, "run_tag": "t6", "replay_path": "p"}
full_p, man_p = C.save_checkpoint("t6", 1, net2, m)
head = torch.load(os.path.join(tmp, "t6", "t6_round1_full_head.pt"), map_location="cpu")
full = torch.load(full_p, map_location="cpu")
check("head_ckpt_only_head", isinstance(head, nn.Linear) and head.weight.shape == (1, 64)
      and sum(p.numel() for p in head.parameters()) == 65)
check("full_ckpt_all_params", sum(p.numel() for p in full.parameters()) == 5505)
check("head_matches_full", torch.equal(head.weight, full[4].weight)
      and torch.equal(head.bias, full[4].bias))
check("manifest_written", os.path.isfile(man_p) and json.load(open(man_p))["round"] == 1)
check("canonical_untouched", C.sha256_file(C.CANONICAL_RA) == canon_before)
C.ADAPT_ROOT = orig_root
shutil.rmtree(tmp)

# ============================ T7: rollback ============================
print("\n== T7: rollback restores canonical ==")
tmp2 = tempfile.mkdtemp(prefix="d1test_")
fake_canon = os.path.join(tmp2, "canonical.pt")
shutil.copyfile(C.CANONICAL_RA, fake_canon)
fake_sha = C.sha256_file(fake_canon)
backup = os.path.join(tmp2, "backup.pt")
shutil.copyfile(fake_canon, backup)
saved = (C.CANONICAL_RA, C.CANONICAL_RA_SHA)
C.CANONICAL_RA = fake_canon
C.CANONICAL_RA_SHA = fake_sha
with open(fake_canon, "wb") as f:  # corrupt the "canonical"
    f.write(b"corrupt")
try:
    restored = C.rollback_canonical(backup, tmp2)
    check("rollback_restored", restored == fake_sha and C.sha256_file(fake_canon) == fake_sha)
finally:
    C.CANONICAL_RA, C.CANONICAL_RA_SHA = saved
    shutil.rmtree(tmp2)

# ============================ T8: D2 ============================
print("\n== T8: D2 fit ==")
rng = np.random.RandomState(42)
v = np.concatenate([rng.uniform(-1, 1, 20000), rng.uniform(0.2, 1, 2000)])
y = (v > 0.4).astype(float) * rng.binomial(1, 0.7, len(v)) + \
    (v <= 0.4).astype(float) * rng.binomial(1, 0.05, len(v))
y = (y > 0).astype(float)
grid, vals = C.isotonic_fit(v, y, nbins=200)
check("d2b_monotone", np.all(np.diff(vals) >= 0), "min diff %.2e" % np.min(np.diff(vals)))
check("d2b_ordered_grid", np.all(np.diff(grid) > 0))
check("d2b_probability_range", (vals >= 0).all() and (vals <= 1).all())
check("d2_sources_21_22_only", D2F.SOURCES == ["diag_s5_s21.pt", "diag_s5_s22.pt"])
# real fit on the actual calibration data (seeds 21/22) — writes the artifacts
# the experiment will use; asserts source guards hold.
D2F.main()
fit_man = json.load(open(os.path.join(D2F.OUT_DIR, "fit_manifest.json")))
check("d2_real_fit_sources", [s["file"] for s in fit_man["sources"]] == D2F.SOURCES)
check("d2_no_s23", all("s23" not in s["file"] and "s24" not in s["file"] and "s25" not in s["file"]
                       for s in fit_man["sources"]))
d2map = torch.load(os.path.join(D2F.OUT_DIR, "d2b_map.pt"), map_location="cpu")
check("d2b_map_monotone", torch.all(d2map["vals"][1:] >= d2map["vals"][:-1]))
check("d2b_pthr_020", d2map["p_thr"] == 0.20)
tau_real = json.load(open(os.path.join(D2F.OUT_DIR, "d2a_tau.json")))
check("d2a_tau_finite", -1.0 < tau_real["tau"] < 1.0, "tau=%.4f" % tau_real["tau"])
check("d2a_budget_respected", tau_real["unnecessary_rate_at_tau"] <= D2F.UNNECESSARY_BUDGET + 1e-9,
      "un=%.3f" % tau_real["unnecessary_rate_at_tau"])
check("d2_no_model_grad", "nn.Sequential" not in open(
    os.path.join(os.path.dirname(os.path.abspath(D2F.__file__)), "d2_fit_run.py")).read()
    and "requires_grad" not in open(os.path.join(
        os.path.dirname(os.path.abspath(C.__file__)), "d2_fit_run.py")).read())

# ============================ T9: recovery-off patch semantics ============================
print("\n== T9: RECOVERY_OFF patch (semantics + source lock) ==")
OFF_ANCHOR = "recovery = (v_pred > -twist_eps).squeeze(-1)\n"
OFF_REPLACEMENT = "recovery = torch.zeros_like(v_pred).squeeze(-1).bool()  # RECOVERY_OFF\n"
OFF_ANCHOR_ESC = "recovery = (v_pred > -twist_eps).squeeze(-1)\\n"
OFF_REPLACEMENT_ESC = "torch.zeros_like(v_pred).squeeze(-1).bool()  # RECOVERY_OFF\\n"
for fname in ("s5_diag_run.py", "d1_adapt_run.py"):
    txt = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)).read()
    check("t9_%s_has_off_block" % fname,
          "RECOVERY_OFF" in txt and OFF_REPLACEMENT_ESC in txt and OFF_ANCHOR_ESC in txt)
eval_txt = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "d1_eval_run.py")).read()
check("t9_eval_untouched_by_off",
      "RECOVERY_OFF" not in eval_txt and "recovery = torch.zeros_like" not in eval_txt)


def _mini_play():
    # structural twin of testbed.py:324-325 + downstream log, with v_pred > threshold
    v_pred = torch.tensor([[0.500], [-0.200], [0.100]])
    twist_eps = 0.05
    recovery = (v_pred > -twist_eps).squeeze(-1)
    log = (recovery.clone(), v_pred.clone())
    return log


src2 = inspect.getsource(_mini_play)
orig2 = src2
src2 = src2.replace(OFF_ANCHOR, OFF_REPLACEMENT)
check("t9_patch_actually_applied", src2 != orig2,
      "anchor must exist in play() source (indentation-independent)")
check("t9_patch_forces_all_false", "recovery = torch.zeros_like(v_pred).squeeze(-1).bool()" in src2)
ns2 = {"torch": torch}
exec(compile(src2, "<off_sim>", "exec"), ns2)
log2 = ns2["_mini_play"]()
check("t9_patch_forces_all_false_runtime", not log2[0].any(), str(log2[0].tolist()))
check("t9_patch_keeps_v_pred", torch.equal(log2[1], torch.tensor([[0.500], [-0.200], [0.100]])),
      "v_pred must still be evaluated (queues/loss/targets unchanged)")
check("t9_patch_preserves_recovery_semantics_source",
      "recovery = torch.zeros_like(v_pred).squeeze(-1).bool()" in src2)

# ============================ T10: OFF replay (integration; deferred until OFF diag exist) ============================
print("\n== T10: OFF replay buffer (schema identical, materially more positive targets) ==")
OFF_SOURCES = ["diag_iid_s21_off.pt", "diag_iid_s22_off.pt"]
OFF_OUT = os.path.join(RB.DATA, "replay_iid_2m_off.pt")
DEFERRED = []


def check_defer(name, cond, detail="", needs=()):
    if all(os.path.isfile(p) for p in needs):
        check(name, cond, detail)
        return True
    DEFERRED.append(name)
    print("  SKIP  " + name + "   (deferred: needs %s)" % ", ".join(needs))
    return False


src_txt = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "d1_replay_build.py")).read()
check_defer("t10_off_sources_locked",
            "diag_iid_s21_off.pt" in src_txt and "diag_iid_s22_off.pt" in src_txt
            and "replay_iid_2m_off.pt" in src_txt, needs=())
os.environ["RECOVERY_OFF"] = "1"
import importlib  # noqa: E402
RBO = importlib.reload(RB)
if check_defer("t10_off_replay_built", os.path.isfile(OFF_OUT),
               "missing %s" % OFF_OUT,
               needs=[os.path.join(RB.DATA, s) for s in OFF_SOURCES]):
    RBO.main()
    obuf = torch.load(OFF_OUT, map_location="cpu")
    act = torch.load(os.path.join(RB.DATA, "replay_iid_2m.pt"), map_location="cpu")
    check("t10_off_shapes", obuf["s_old"].shape == (2_000_000, 19)
          and obuf["s_new"].shape == (2_000_000, 19) and obuf["l"].shape == (2_000_000,)
          and obuf["g_hs"].shape == (2_000_000,) and obuf["done"].shape == (2_000_000,)
          and obuf["done"].dtype == torch.bool)
    check("t10_off_keys_identical", set(obuf.keys()) == set(act.keys()))
    check("t10_off_finite_bounds", torch.isfinite(obuf["s_old"]).all()
          and torch.isfinite(obuf["l"]).all() and torch.isfinite(obuf["g_hs"]).all()
          and (obuf["l"].abs() <= 1).all() and (obuf["g_hs"].abs() <= 1).all())
    f_off = (obuf["g_hs"] > 0).float().mean().item()
    f_act = (act["g_hs"] > 0).float().mean().item()
    check("t10_off_more_positive_targets", f_off > max(f_act, 1e-6) * 1.5,
          "off=%.4f%% active=%.4f%%" % (100 * f_off, 100 * f_act))
    # determinism: sample-based gather verification (gather math + row mapping
    # bitwise, incl. hindsight reconstruction), using the same seed-0 randperm
    gen = torch.Generator().manual_seed(RB.SUBSAMPLE_SEED)
    total = sum(s["n_tuples"] for s in json.load(
        open(OFF_OUT.replace(".pt", "_manifest.json")))["sources"])
    order2 = torch.randperm(total, generator=gen)[:RB.N_TARGET].long()
    rng = np.random.RandomState(0)
    probe = np.sort(rng.choice(RB.N_TARGET, 200, replace=False))
    meta = []
    for src in OFF_SOURCES:
        ra, coll, dones = RBO.load_source(os.path.join(RBO.DATA, src))
        g_hs_full = C.hindsight_per_env(collision=coll, dones=dones)
        meta.append((ra, coll, dones, g_hs_full))
    offs = [sum((m2[0].shape[0] - 1) * m2[0].shape[1] for m2 in meta[:i])
            for i in range(len(meta))]
    ok = True
    for gid in order2[probe].tolist():
        src_i = next(i for i, o in enumerate(offs)
                     if (gid >= o and gid < o + (meta[i][0].shape[0] - 1) * meta[i][0].shape[1]))
        ra, coll, dones, g_hs_full = meta[src_i]
        n = ra.shape[1]
        r = gid - offs[src_i]
        t, e = r // n, r % n
        s_old = ra[t, e].float()
        s_new = ra[t + 1, e].float()
        l = torch.tanh(torch.log2(torch.norm(s_old[6:8], dim=-1) / 0.65 + 1e-8))
        g_hs_next = g_hs_full[1:].reshape(-1)[r]
        done_next = dones[1:].reshape(-1)[r]
        j = probe[list(order2[probe].tolist()).index(gid)]
        if (not torch.equal(obuf["s_old"][j], s_old)
                or not torch.equal(obuf["s_new"][j], s_new)
                or not torch.equal(obuf["l"][j], l)
                or not torch.equal(obuf["g_hs"][j], g_hs_next)
                or not torch.equal(obuf["done"][j], done_next)):
            ok = False
            print("   mismatch at global row %d buffer row %d" % (gid, j))
            break
    check("t10_off_gather_deterministic_sample", ok)
os.environ["RECOVERY_OFF"] = "0"
importlib.reload(RB)

# ============================ T11: OFF seed isolation + manifest ============================
print("\n== T11: OFF seed isolation / anti-leakage ==")
check_defer("t11_off_manifest", os.path.isfile(OFF_OUT.replace(".pt", "_manifest.json")),
            needs=[OFF_OUT])
if os.path.isfile(OFF_OUT.replace(".pt", "_manifest.json")):
    offman = json.load(open(OFF_OUT.replace(".pt", "_manifest.json")))
    check("t11_off_sources_21_22_only",
          [s["file"] for s in offman["sources"]] == OFF_SOURCES
          and all("s23" not in s["file"] and "s24" not in s["file"] and "s25" not in s["file"]
                  for s in offman["sources"]))
    check("t11_off_manifest_flag", offman.get("recovery_off") is True)
    check("t11_off_same_subsample_seed", offman.get("subsample_seed") == RB.SUBSAMPLE_SEED)
check("t11_replay_guard_present",
      'assert "s23" not in src and "s24" not in src and "s25" not in src' in src_txt)
check("t11_no_diag_iid_s23_25_source", "diag_iid_s23" not in src_txt
      and "diag_iid_s24" not in src_txt and "diag_iid_s25" not in src_txt)
for fname in ("s5_diag_run.py", "d1_adapt_run.py"):
    txt = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)).read()
    check("t11_%s_no_hardcoded_eval_seeds" % fname,
          "s23" not in txt and "s24" not in txt and "s25" not in txt)

# ============================ T12: 2x2 cell control matrix ============================
print("\n== T12: channel-attribution cell control matrix ==")
ad = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "d1_adapt_run.py")).read()
check("t12_cell_vars_parsed",
      'RECOVERY_OFF = int(os.environ.get("RECOVERY_OFF", 0))' in ad
      and 'REPLAY_PATH = os.environ.get(' in ad)
check("t12_cell_default_off_replay", 'replay_iid_2m_off.pt' in ad and 'replay_iid_2m.pt' in ad)
# replay shas recorded by the build (verified in T4/T10) must be immutable inputs
REP = os.path.join(RB.DATA, "replay_iid_2m.pt")
REP_OFF = os.path.join(RB.DATA, "replay_iid_2m_off.pt")
ACT_SHA = "30026371b88bf701b3af0cc490f92fdc9ab3ba5d82316e77960864485d0ac52f"
OFF_SHA = "844a57a721035fbf"
check("t12_act_replay_sha", C.sha256_file(REP) == ACT_SHA,
      C.sha256_file(REP)[:12])
check("t12_off_replay_sha_prefix", C.sha256_file(REP_OFF).startswith(OFF_SHA),
      C.sha256_file(REP_OFF)[:12])
for f, tag in [(REP, "ACT"), (REP_OFF, "OFF")]:
    man = json.load(open(f.replace(".pt", "_manifest.json")))
    check("t12_%s_sources_21_22_only" % tag,
          [s["file"] for s in man["sources"]] ==
          (["diag_iid_s21.pt", "diag_iid_s22.pt"] if tag == "ACT"
           else ["diag_iid_s21_off.pt", "diag_iid_s22_off.pt"])
          and all("s23" not in s["file"] and "s24" not in s["file"] and "s25" not in s["file"]
                  for s in man["sources"]))
check("t12_cell_matrix_shas",
      man_ok := all(os.path.isfile(f) for f in (REP, REP_OFF)), "")
ev = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "d1_eval_run.py")).read()
check("t12_eval_untouched_for_cells",
      "RECOVERY_OFF" not in ev and "replay_iid_2m" not in ev and "s23" not in ev
      and "s24" not in ev and "s25" not in ev)
check("t12_no_eval_seeds_in_train_scripts",
      all((("s23" not in t and "s24" not in t and "s25" not in t)
           or 'assert "s23" not in src' in t)
          for f in ("d1_adapt_run.py", "d1_replay_build.py", "d1_common.py")
          for t in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f)).read().splitlines()))

# ============================ T13: enriched replay (E/O cell) ============================
print("\n== T13: enriched replay (E/O cell: ACTIVE content, OFF g_hs>0 level) ==")
ENR_OUT = os.path.join(RB.DATA, "replay_iid_2m_enriched.pt")
ENR_MAN = ENR_OUT.replace(".pt", "_manifest.json")
ACT_SRC_POOL = ["diag_iid_s21.pt", "diag_iid_s22.pt"]
CB = __import__("d1_content_build")
ENR_POS_FRAC = CB.ENRICHED_POS_FRAC
if check_defer("t13_enriched_built", os.path.isfile(ENR_OUT) and os.path.isfile(ENR_MAN),
               "missing %s" % ENR_OUT,
               needs=[os.path.join(RB.DATA, s) for s in ACT_SRC_POOL]):
    ebuf = torch.load(ENR_OUT, map_location="cpu")
    actr = torch.load(os.path.join(RB.DATA, "replay_iid_2m.pt"), map_location="cpu")
    check("t13_enriched_keys_identical", set(ebuf.keys()) == set(actr.keys()))
    check("t13_enriched_shapes", ebuf["s_old"].shape == (2_000_000, 19)
          and ebuf["s_new"].shape == (2_000_000, 19) and ebuf["l"].shape == (2_000_000,)
          and ebuf["g_hs"].shape == (2_000_000,) and ebuf["done"].shape == (2_000_000,)
          and ebuf["done"].dtype == torch.bool)
    check("t13_enriched_finite", torch.isfinite(ebuf["s_old"]).all()
          and torch.isfinite(ebuf["l"]).all() and torch.isfinite(ebuf["g_hs"]).all()
          and (ebuf["l"].abs() <= 1).all() and (ebuf["g_hs"].abs() <= 1).all())
    f_enr = (ebuf["g_hs"] > 0).float().mean().item()
    f_actr = (actr["g_hs"] > 0).float().mean().item()
    check("t13_enriched_pos_frac_in_target_band",
          0.0020 <= f_enr <= 0.0025,
          "g_hs>0 = %.4f%% (target %.4f%%)" % (100 * f_enr, 100 * ENR_POS_FRAC))
    check("t13_enriched_materially_above_active", f_enr > f_actr * 3,
          "enriched=%.4f%% active=%.4f%%" % (100 * f_enr, 100 * f_actr))
    enm = json.load(open(ENR_MAN))
    check("t13_enriched_manifest_sources",
          [s["file"] for s in enm["sources"]] == ACT_SRC_POOL
          and all("s23" not in s["file"] and "s24" not in s["file"] and "s25" not in s["file"]
                  for s in enm["sources"]))
    check("t13_enriched_manifest_build", enm.get("build") == "enriched"
          and enm.get("subsample_seed") == 0)
    check("t13_enriched_sha_recorded", enm.get("out_sha256") == C.sha256_file(ENR_OUT))
    # determinism: re-derive the selection algorithm and probe 200 buffer rows
    pos_g = torch.Generator().manual_seed(0)
    neg_g = torch.Generator().manual_seed(0)
    all_pos, all_neg = [], []
    offs = 0
    for src in ACT_SRC_POOL:
        ra, coll, dones = CB.load_source(os.path.join(CB.DATA, src))
        g_full = C.hindsight_per_env(collision=coll, dones=dones)
        g_next = g_full[1:].reshape(-1)
        ridx = torch.arange(g_next.numel(), dtype=torch.long) + offs
        all_pos.append(ridx[g_next > 0])
        all_neg.append(ridx[g_next <= 0])
        offs += g_next.numel()
    pos_rows = torch.cat(all_pos)
    neg_rows = torch.cat(all_neg)
    n_pos = int(round(2_000_000 * ENR_POS_FRAC))
    sel_pos = pos_rows[torch.randperm(pos_rows.numel(), generator=pos_g)[:n_pos]]
    sel_neg = neg_rows[torch.randperm(neg_rows.numel(), generator=neg_g)[:2_000_000 - n_pos]]
    order2 = torch.cat([sel_pos, sel_neg])
    order2 = order2[torch.randperm(2_000_000, generator=torch.Generator().manual_seed(0))]
    rng = np.random.RandomState(0)
    probe = np.sort(rng.choice(2_000_000, 200, replace=False))
    meta2 = []
    for src in ACT_SRC_POOL:
        ra, coll, dones = CB.load_source(os.path.join(CB.DATA, src))
        meta2.append((ra, coll, dones))
    offs2 = [sum((m[0].shape[0] - 1) * m[0].shape[1] for m in meta2[:i])
             for i in range(len(meta2))]
    ok = True
    for gid in order2[probe].tolist():
        src_i = next(i for i, o in enumerate(offs2)
                     if gid >= o and gid < o + (meta2[i][0].shape[0] - 1) * meta2[i][0].shape[1])
        ra, coll, dones = meta2[src_i]
        n = ra.shape[1]
        r = gid - offs2[src_i]
        t, e = r // n, r % n
        s_old = ra[t, e].float()
        s_new = ra[t + 1, e].float()
        l = torch.tanh(torch.log2(torch.norm(s_old[6:8], dim=-1) / 0.65 + 1e-8))
        j = probe[list(order2[probe].tolist()).index(gid)]
        if (not torch.equal(ebuf["s_old"][j], s_old)
                or not torch.equal(ebuf["s_new"][j], s_new)
                or not torch.equal(ebuf["l"][j], l)):
            ok = False
            print("   mismatch at global row %d buffer row %d" % (gid, j))
            break
    check("t13_enriched_gather_deterministic_sample", ok)

# ============================ T14: goalmatch replay (M/O cell) ============================
print("\n== T14: goalmatch replay (M/O cell: OFF content, ACTIVE goal-norm histogram) ==")
GM_OUT = os.path.join(RB.DATA, "replay_iid_2m_goalmatch.pt")
GM_MAN = GM_OUT.replace(".pt", "_manifest.json")
OFF_SRC_POOL = ["diag_iid_s21_off.pt", "diag_iid_s22_off.pt"]
if check_defer("t14_goalmatch_built", os.path.isfile(GM_OUT) and os.path.isfile(GM_MAN),
               "missing %s" % GM_OUT,
               needs=[os.path.join(RB.DATA, s) for s in OFF_SRC_POOL]):
    gbuf = torch.load(GM_OUT, map_location="cpu")
    actr = torch.load(os.path.join(RB.DATA, "replay_iid_2m.pt"), map_location="cpu")
    check("t14_goalmatch_keys_identical", set(gbuf.keys()) == set(actr.keys()))
    check("t14_goalmatch_shapes", gbuf["s_old"].shape == (2_000_000, 19)
          and gbuf["s_new"].shape == (2_000_000, 19) and gbuf["l"].shape == (2_000_000,)
          and gbuf["g_hs"].shape == (2_000_000,) and gbuf["done"].shape == (2_000_000,))
    check("t14_goalmatch_finite", torch.isfinite(gbuf["s_old"]).all()
          and torch.isfinite(gbuf["l"]).all() and torch.isfinite(gbuf["g_hs"]).all()
          and (gbuf["l"].abs() <= 1).all() and (gbuf["g_hs"].abs() <= 1).all())
    ag = actr["s_old"][:, 6:8].float().norm(dim=-1)
    gg = gbuf["s_old"][:, 6:8].float().norm(dim=-1)
    lo, hi = float(ag.min()), float(ag.max())
    edges = torch.linspace(lo, hi, CB.GOAL_BINS + 1)
    h_act = torch.histc(ag, bins=CB.GOAL_BINS, min=lo, max=hi).double() / ag.numel()
    # amended target: ACTIVE conditional given goal-norm > bin-0 edge
    act_cond = ag[ag >= float(edges[1])]
    tgt = h_act.clone()
    tgt[0] = 0.0
    tgt = tgt / tgt.sum()
    check("t14_goalmatch_mean_tol", abs(gg.mean().item() - act_cond.mean().item()) <= 0.10,
          "mean %.4f vs cond-ACTIVE %.4f" % (gg.mean().item(), act_cond.mean().item()))
    check("t14_goalmatch_q50_tol", abs(gg.quantile(0.50).item() - act_cond.quantile(0.50).item()) <= 0.15,
          "q50 %.4f vs %.4f" % (gg.quantile(0.50).item(), act_cond.quantile(0.50).item()))
    h_gm = torch.histc(gg, bins=CB.GOAL_BINS, min=lo, max=hi).double() / gg.numel()
    check("t14_goalmatch_hist_bins_1.5pp", (tgt - h_gm).abs().max().item() <= 0.015,
          "max bin diff %.3fpp (target: ACTIVE conditional, bin 0 excluded)"
          % (100 * (tgt - h_gm).abs().max().item()))
    check("t14_goalmatch_bin0_excluded", h_gm[0].item() == 0.0,
          "bin-0 frac %.5f" % h_gm[0].item())
    f_gm = (gbuf["g_hs"] > 0).float().mean().item()
    f_actr = (actr["g_hs"] > 0).float().mean().item()
    check("t14_goalmatch_keeps_off_content", f_gm > f_actr * 3,
          "goalmatch g_hs>0 = %.4f%% (active %.4f%%)" % (100 * f_gm, 100 * f_actr))
    gmm = json.load(open(GM_MAN))
    check("t14_goalmatch_manifest_sources",
          [s["file"] for s in gmm["sources"]] == OFF_SRC_POOL
          and all("s23" not in s["file"] and "s24" not in s["file"] and "s25" not in s["file"]
                  for s in gmm["sources"]))
    check("t14_goalmatch_manifest_build", gmm.get("build") == "goalmatch"
          and gmm.get("subsample_seed") == 0)
    check("t14_goalmatch_sha_recorded", gmm.get("out_sha256") == C.sha256_file(GM_OUT))
    # determinism: re-derive per-bin stratified selection from the OFF pool
    gen2 = torch.Generator().manual_seed(0)
    target_counts = (tgt * 2_000_000).long()
    target_counts[-1] += 2_000_000 - int(target_counts.sum())
    sel2 = []
    offs3 = 0
    for src in OFF_SRC_POOL:
        ra, coll, dones = CB.load_source(os.path.join(CB.DATA, src))
        n = ra.shape[1]
        s_old = ra.reshape(-1, 19)[:-n]
        g = s_old[:, 6:8].float().norm(dim=-1)
        b = (torch.bucketize(g, edges, right=False) - 1).clamp(min=0, max=CB.GOAL_BINS - 1)
        for bi in range(CB.GOAL_BINS):
            rows = torch.nonzero(b == bi).squeeze(-1)
            k = int(target_counts[bi].item())
            if k == 0:
                continue
            sel2.append((rows[torch.randperm(rows.numel(), generator=gen2)[:k]] + offs3).long())
        offs3 += (ra.shape[0] - 1) * n
    order3 = torch.cat(sel2)
    order3 = order3[torch.randperm(2_000_000, generator=torch.Generator().manual_seed(0))]
    rng = np.random.RandomState(0)
    probe = np.sort(rng.choice(2_000_000, 200, replace=False))
    meta3 = []
    for src in OFF_SRC_POOL:
        ra, coll, dones = CB.load_source(os.path.join(CB.DATA, src))
        meta3.append((ra, coll, dones))
    offs4 = [sum((m[0].shape[0] - 1) * m[0].shape[1] for m in meta3[:i])
             for i in range(len(meta3))]
    ok = True
    for gid in order3[probe].tolist():
        src_i = next(i for i, o in enumerate(offs4)
                     if gid >= o and gid < o + (meta3[i][0].shape[0] - 1) * meta3[i][0].shape[1])
        ra, coll, dones = meta3[src_i]
        n = ra.shape[1]
        r = gid - offs4[src_i]
        t, e = r // n, r % n
        s_old = ra[t, e].float()
        s_new = ra[t + 1, e].float()
        l = torch.tanh(torch.log2(torch.norm(s_old[6:8], dim=-1) / 0.65 + 1e-8))
        j = probe[list(order3[probe].tolist()).index(gid)]
        if (not torch.equal(gbuf["s_old"][j], s_old)
                or not torch.equal(gbuf["s_new"][j], s_new)
                or not torch.equal(gbuf["l"][j], l)):
            ok = False
            print("   mismatch at global row %d buffer row %d" % (gid, j))
            break
    check("t14_goalmatch_gather_deterministic_sample", ok)

# ============================ T15: SPCER replay (cell D) ============================
print("\n== T15: SPCER replay (ACTIVE support + OFF within-bin density enrichment) ==")
SP_OUT = os.path.join(RB.DATA, "replay_iid_2m_spcer.pt")
SP_MAN = SP_OUT.replace(".pt", "_manifest.json")
SB = __import__("d1_spcer_build")
ALL_POOL = ACT_SRC_POOL + OFF_SRC_POOL
if check_defer("t15_spcer_built", os.path.isfile(SP_OUT) and os.path.isfile(SP_MAN),
               "missing %s" % SP_OUT,
               needs=[os.path.join(RB.DATA, s) for s in ALL_POOL]):
    sbuf = torch.load(SP_OUT, map_location="cpu")
    actr = torch.load(os.path.join(RB.DATA, "replay_iid_2m.pt"), map_location="cpu")
    check("t15_spcer_keys_identical", set(sbuf.keys()) == set(actr.keys()))
    check("t15_spcer_shapes", sbuf["s_old"].shape == (2_000_000, 19)
          and sbuf["s_new"].shape == (2_000_000, 19) and sbuf["l"].shape == (2_000_000,)
          and sbuf["g_hs"].shape == (2_000_000,) and sbuf["done"].shape == (2_000_000,)
          and sbuf["done"].dtype == torch.bool)
    check("t15_spcer_finite", torch.isfinite(sbuf["s_old"]).all()
          and torch.isfinite(sbuf["l"]).all() and torch.isfinite(sbuf["g_hs"]).all()
          and (sbuf["l"].abs() <= 1).all() and (sbuf["g_hs"].abs() <= 1).all())
    ag = actr["s_old"][:, 6:8].float().norm(dim=-1)
    sg = sbuf["s_old"][:, 6:8].float().norm(dim=-1)
    lo, hi = float(ag.min()), float(ag.max())
    edges = torch.linspace(lo, hi, CB.GOAL_BINS + 1)
    h_act = torch.histc(ag, bins=CB.GOAL_BINS, min=lo, max=hi).double() / ag.numel()
    h_sp = torch.histc(sg, bins=CB.GOAL_BINS, min=lo, max=hi).double() / sg.numel()
    check("t15_spcer_support_hist_1.5pp", (h_act - h_sp).abs().max().item() <= 0.015,
          "max bin diff %.3fpp (bin 0 incl: ACTIVE %.4f spcer %.4f)"
          % (100 * (h_act - h_sp).abs().max().item(), h_act[0].item(), h_sp[0].item()))
    check("t15_spcer_bin0_present", h_sp[0].item() > 0.35,
          "bin-0 frac %.4f (OFF pool cannot express bin 0)" % h_sp[0].item())
    spm = json.load(open(SP_MAN))
    pb = spm["per_bin"]
    n_b = (h_act * 2_000_000).long()
    n_b[-1] += 2_000_000 - int(n_b.sum())
    check("t15_spcer_per_bin_counts", [p["n"] for p in pb] == n_b.tolist())
    act_ok, off_ok = True, True
    for p in pb:
        if p["achieved_pos"] != p["target_pos"]:
            act_ok = False
        if p["off_density"] and p["target_pos"] > p["off_pos_total"]:
            off_ok = False
    check("t15_spcer_achieved_equals_target", act_ok)
    check("t15_spcer_off_pos_never_exceeded", off_ok)
    f_sp = (sbuf["g_hs"] > 0).float().mean().item()
    f_actr = (actr["g_hs"] > 0).float().mean().item()
    check("t15_spcer_pos_frac_off_level", 0.0015 <= f_sp <= 0.0045,
          "g_hs>0 = %.4f%% (ACTIVE replay %.4f%%)" % (100 * f_sp, 100 * f_actr))
    check("t15_spcer_materially_above_active", f_sp > f_actr * 3,
          "spcer=%.4f%% active=%.4f%%" % (100 * f_sp, 100 * f_actr))
    check("t15_spcer_manifest_sources",
          [s["file"] for s in spm["sources"]] == ALL_POOL
          and all("s23" not in s["file"] and "s24" not in s["file"] and "s25" not in s["file"]
                  for s in spm["sources"]))
    check("t15_spcer_manifest_build", spm.get("build") == "spcer"
          and spm.get("subsample_seed") == 0)
    check("t15_spcer_sha_recorded", spm.get("out_sha256") == C.sha256_file(SP_OUT))
    sp_txt = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "d1_spcer_build.py")).read()
    check("t15_spcer_seed_isolation",
          'assert "s23" not in path and "s24" not in path and "s25" not in path' in sp_txt)
    # determinism: re-derive the selection (incl. fallback + randperm order) and probe
    gen = torch.Generator().manual_seed(0)

    def pick(rows, k, g):
        if rows.numel() <= k:
            return rows
        return rows[torch.randperm(rows.numel(), generator=g)[:k]]

    bin_src = {}
    offs = 0
    n_tup_map = {}
    for src in ALL_POOL:
        ra, coll, dones = SB.load_source(os.path.join(SB.DATA, src))
        n = ra.shape[1]
        n_tup = (ra.shape[0] - 1) * n
        n_tup_map[src] = n_tup
        s_old = ra.reshape(-1, 19)[:-n]
        g = s_old[:, 6:8].float().norm(dim=-1)
        b = (torch.bucketize(g, edges, right=False) - 1).clamp(min=0, max=CB.GOAL_BINS - 1)
        g_full = C.hindsight_per_env(collision=coll, dones=dones)
        pos = g_full[1:].reshape(-1) > 0
        bp, bn = [], []
        for bi in range(CB.GOAL_BINS):
            m = b == bi
            bp.append(torch.nonzero(m & pos).squeeze(-1) + offs)
            bn.append(torch.nonzero(m & ~pos).squeeze(-1) + offs)
        bin_src[src] = (bp, bn)
        offs += n_tup
        del s_old, g, b, g_full, pos
    act_total = sum(n_tup_map[s] for s in ACT_SRC_POOL)
    sel_rows = []
    for bi in range(CB.GOAL_BINS):
        nb = int(n_b[bi].item())
        off_pos_tot = sum(bin_src[s][0][bi].numel() for s in OFF_SRC_POOL)
        off_bin_tot = sum(bin_src[s][0][bi].numel() + bin_src[s][1][bi].numel()
                          for s in OFF_SRC_POOL)
        act_pos_tot = sum(bin_src[s][0][bi].numel() for s in ACT_SRC_POOL)
        act_bin_tot = sum(bin_src[s][0][bi].numel() + bin_src[s][1][bi].numel()
                          for s in ACT_SRC_POOL)
        use_off = off_bin_tot > 0 and off_pos_tot > 0
        target = int(round(nb * off_pos_tot / off_bin_tot)) if use_off else \
            int(round(nb * act_pos_tot / act_bin_tot))
        off_sel = torch.empty(0, dtype=torch.long)
        if use_off:
            rows = torch.cat([bin_src[s][0][bi] for s in OFF_SRC_POOL])
            off_sel = pick(rows, target, gen)
        fill = torch.empty(0, dtype=torch.long)
        if off_sel.numel() < target:
            arows = torch.cat([bin_src[s][0][bi] for s in ACT_SRC_POOL])
            fill = pick(arows, target - off_sel.numel(), gen)
        n_neg = nb - off_sel.numel() - fill.numel()
        nrows = torch.cat([bin_src[s][1][bi] for s in ACT_SRC_POOL])
        neg_sel = pick(nrows, n_neg, gen)
        sel_rows.append(torch.cat([off_sel, fill, neg_sel]))
        assert sel_rows[-1].numel() == nb
    order2 = torch.cat(sel_rows)
    order2 = order2[torch.randperm(2_000_000,
                                   generator=torch.Generator().manual_seed(0))]
    rng = np.random.RandomState(0)
    probe = np.sort(rng.choice(2_000_000, 200, replace=False))
    meta4 = {}
    for src in ALL_POOL:
        ra, coll, dones = SB.load_source(os.path.join(SB.DATA, src))
        meta4[src] = (ra, coll, dones)
    offs5 = {}
    acc = 0
    for src in ALL_POOL:
        offs5[src] = acc
        acc += n_tup_map[src]
    ok = True
    for j in probe.tolist():
        gid = order2[j].item()
        src_i = next(s for s in ALL_POOL
                     if gid >= offs5[s] and gid < offs5[s] + n_tup_map[s])
        ra, coll, dones = meta4[src_i]
        n = ra.shape[1]
        r = gid - offs5[src_i]
        t, e = r // n, r % n
        s_old = ra[t, e].float()
        s_new = ra[t + 1, e].float()
        l = torch.tanh(torch.log2(torch.norm(s_old[6:8], dim=-1) / 0.65 + 1e-8))
        if (not torch.equal(sbuf["s_old"][j], s_old)
                or not torch.equal(sbuf["s_new"][j], s_new)
                or not torch.equal(sbuf["l"][j], l)):
            ok = False
            print("   mismatch at global row %d buffer row %d" % (gid, j))
            break
    check("t15_spcer_gather_deterministic_sample", ok)

# ============================ T16: SPCER no-enrich ablation (cell E) ============================
print("\n== T16: SPCER no-enrich ablation (ACTIVE support + ACTIVE densities) ==")
SN_OUT = os.path.join(RB.DATA, "replay_iid_2m_spcer_noenrich.pt")
SN_MAN = SN_OUT.replace(".pt", "_manifest.json")
if check_defer("t16_noenrich_built", os.path.isfile(SN_OUT) and os.path.isfile(SN_MAN),
               "missing %s" % SN_OUT,
               needs=[os.path.join(RB.DATA, s) for s in ACT_SRC_POOL]):
    nbuf = torch.load(SN_OUT, map_location="cpu")
    actr = torch.load(os.path.join(RB.DATA, "replay_iid_2m.pt"), map_location="cpu")
    check("t16_noenrich_keys_identical", set(nbuf.keys()) == set(actr.keys()))
    check("t16_noenrich_shapes", nbuf["s_old"].shape == (2_000_000, 19)
          and nbuf["s_new"].shape == (2_000_000, 19) and nbuf["l"].shape == (2_000_000,)
          and nbuf["g_hs"].shape == (2_000_000,) and nbuf["done"].shape == (2_000_000,))
    check("t16_noenrich_finite", torch.isfinite(nbuf["s_old"]).all()
          and torch.isfinite(nbuf["l"]).all() and torch.isfinite(nbuf["g_hs"]).all()
          and (nbuf["l"].abs() <= 1).all() and (nbuf["g_hs"].abs() <= 1).all())
    ag = actr["s_old"][:, 6:8].float().norm(dim=-1)
    ng = nbuf["s_old"][:, 6:8].float().norm(dim=-1)
    lo, hi = float(ag.min()), float(ag.max())
    edges = torch.linspace(lo, hi, CB.GOAL_BINS + 1)
    h_act = torch.histc(ag, bins=CB.GOAL_BINS, min=lo, max=hi).double() / ag.numel()
    h_ne = torch.histc(ng, bins=CB.GOAL_BINS, min=lo, max=hi).double() / ng.numel()
    n_b16 = (h_act * 2_000_000).long()
    n_b16[-1] += 2_000_000 - int(n_b16.sum())
    check("t16_noenrich_support_hist_1.5pp", (h_act - h_ne).abs().max().item() <= 0.015,
          "max bin diff %.3fpp" % (100 * (h_act - h_ne).abs().max().item()))
    f_ne = (nbuf["g_hs"] > 0).float().mean().item()
    f_actr = (actr["g_hs"] > 0).float().mean().item()
    check("t16_noenrich_pos_frac_active_level", 0.0003 <= f_ne <= 0.0010,
          "g_hs>0 = %.4f%% (ACTIVE replay %.4f%%)" % (100 * f_ne, 100 * f_actr))
    snm = json.load(open(SN_MAN))
    check("t16_noenrich_manifest_sources",
          [s["file"] for s in snm["sources"]] == ACT_SRC_POOL
          and all("s23" not in s["file"] and "s24" not in s["file"] and "s25" not in s["file"]
                  for s in snm["sources"]))
    check("t16_noenrich_manifest_build", snm.get("build") == "noenrich"
          and snm.get("subsample_seed") == 0)
    check("t16_noenrich_sha_recorded", snm.get("out_sha256") == C.sha256_file(SN_OUT))
    # determinism: re-derive per-bin ACTIVE-density selection and probe
    gen = torch.Generator().manual_seed(0)

    def pick2(rows, k, g):
        if rows.numel() <= k:
            return rows
        return rows[torch.randperm(rows.numel(), generator=g)[:k]]

    bin_src2 = {}
    offs = 0
    n_tup_map2 = {}
    for src in ACT_SRC_POOL:
        ra, coll, dones = SB.load_source(os.path.join(SB.DATA, src))
        n = ra.shape[1]
        n_tup = (ra.shape[0] - 1) * n
        n_tup_map2[src] = n_tup
        s_old = ra.reshape(-1, 19)[:-n]
        g = s_old[:, 6:8].float().norm(dim=-1)
        b = (torch.bucketize(g, edges, right=False) - 1).clamp(min=0, max=CB.GOAL_BINS - 1)
        g_full = C.hindsight_per_env(collision=coll, dones=dones)
        pos = g_full[1:].reshape(-1) > 0
        bp, bn = [], []
        for bi in range(CB.GOAL_BINS):
            m = b == bi
            bp.append(torch.nonzero(m & pos).squeeze(-1) + offs)
            bn.append(torch.nonzero(m & ~pos).squeeze(-1) + offs)
        bin_src2[src] = (bp, bn)
        offs += n_tup
        del s_old, g, b, g_full, pos
    sel_rows2 = []
    for bi in range(CB.GOAL_BINS):
        nb = int(n_b16[bi].item())
        act_pos_tot = sum(bin_src2[s][0][bi].numel() for s in ACT_SRC_POOL)
        act_bin_tot = sum(bin_src2[s][0][bi].numel() + bin_src2[s][1][bi].numel()
                          for s in ACT_SRC_POOL)
        target = int(round(nb * act_pos_tot / act_bin_tot))
        arows = torch.cat([bin_src2[s][0][bi] for s in ACT_SRC_POOL])
        pos_sel = pick2(arows, target, gen)
        n_neg = nb - pos_sel.numel()
        nrows = torch.cat([bin_src2[s][1][bi] for s in ACT_SRC_POOL])
        neg_sel = pick2(nrows, n_neg, gen)
        sel_rows2.append(torch.cat([pos_sel, neg_sel]))
        assert sel_rows2[-1].numel() == nb
    order3 = torch.cat(sel_rows2)
    order3 = order3[torch.randperm(2_000_000,
                                   generator=torch.Generator().manual_seed(0))]
    rng = np.random.RandomState(0)
    probe = np.sort(rng.choice(2_000_000, 200, replace=False))
    meta6 = {}
    for src in ACT_SRC_POOL:
        ra, coll, dones = SB.load_source(os.path.join(SB.DATA, src))
        meta6[src] = (ra, coll, dones)
    offs7 = {}
    acc = 0
    for src in ACT_SRC_POOL:
        offs7[src] = acc
        acc += n_tup_map2[src]
    ok = True
    for j in probe.tolist():
        gid = order3[j].item()
        src_i = next(s for s in ACT_SRC_POOL
                     if gid >= offs7[s] and gid < offs7[s] + n_tup_map2[s])
        ra, coll, dones = meta6[src_i]
        n = ra.shape[1]
        r = gid - offs7[src_i]
        t, e = r // n, r % n
        s_old = ra[t, e].float()
        s_new = ra[t + 1, e].float()
        l = torch.tanh(torch.log2(torch.norm(s_old[6:8], dim=-1) / 0.65 + 1e-8))
        if (not torch.equal(nbuf["s_old"][j], s_old)
                or not torch.equal(nbuf["s_new"][j], s_new)
                or not torch.equal(nbuf["l"][j], l)):
            ok = False
            print("   mismatch at global row %d buffer row %d" % (gid, j))
            break
    check("t16_noenrich_gather_deterministic_sample", ok)

# ================= T17/T18: target candidates H and A (design authority:
# ================= docs/TARGET_FORMULATION_REVIEW.md section 4) =================
print("\n== T17: Candidate H target (one-sided clamp to frozen prior) ==")
torch.manual_seed(5)
net_h = make_net(5)
frozen_h = make_net(6)
for p in frozen_h.parameters():
    p.requires_grad_(False)
frozen_h.eval()
C.freeze_head_only(net_h)
check("t17_frozen_requires_grad_false",
      all(not p.requires_grad for p in frozen_h.parameters()))
check("t17_only_65_trainable",
      sum(p.numel() for p in net_h.parameters() if p.requires_grad) == 65)

B, D = 1000, 19
torch.manual_seed(11)
s_old = torch.randn(B, D)
s_new = torch.randn(B, D)
l = torch.rand(B) * 2 - 1
g_hs = torch.rand(B) * 2 - 1
done = torch.rand(B) > 0.85

with torch.no_grad():
    vs_old = net_h(s_old).squeeze(-1)
    vs_new = net_h(s_new).squeeze(-1)
    vs_new_d = vs_new * (~done) + 1.0 * done
    t_can = C.GAMMA * torch.maximum(g_hs, torch.minimum(l, vs_new_d)) \
        + (1 - C.GAMMA) * torch.maximum(l, g_hs)
    v_frozen = frozen_h(s_old).squeeze(-1)
    t_h_ref = torch.maximum(t_can, v_frozen)
    t_a_ref = 0.5 * t_can + 0.5 * v_frozen
    t_h = C.ra_target_h(vs_new, l, g_hs, done, v_frozen)
    t_a = C.ra_target_a(vs_new, l, g_hs, done, v_frozen)
    t_can2 = C.ra_target_can(vs_new, l, g_hs, done)

check("t17_canonical_target_unchanged", torch.equal(t_can2, t_can))
check("t17_canonical_loss_unchanged",
      torch.equal(C.ra_batch_loss(net_h, s_old, s_new, l, g_hs, done),
                  100 * torch.mean(torch.square(vs_old - t_can))))
mask_h = t_can >= v_frozen
check("t17_H_eq_canonical_when_can_ge_frozen",
      mask_h.any().item() and torch.equal(t_h[mask_h], t_can[mask_h]),
      "masked %d/%d" % (int(mask_h.sum()), B))
check("t17_H_ge_frozen_always", bool((t_h >= v_frozen).all()))
check("t17_H_never_lowers_canonical", bool((t_h >= t_can).all()))
check("t17_H_finite", bool(torch.isfinite(t_h).all()))
check("t17_A_exact_0p5_convex", torch.equal(t_a, t_a_ref))
check("t17_A_finite", bool(torch.isfinite(t_a).all()))

with torch.no_grad():
    loss_h = C.ra_batch_loss_h(net_h, frozen_h, s_old, s_new, l, g_hs, done)
    loss_h_ref = 100 * torch.mean(torch.square(vs_old - t_h_ref))
    loss_a = C.ra_batch_loss_a(net_h, frozen_h, s_old, s_new, l, g_hs, done)
    loss_a_ref = 100 * torch.mean(torch.square(vs_old - t_a_ref))
check("t17_H_loss_bitwise", torch.equal(loss_h, loss_h_ref))
check("t17_A_loss_bitwise", torch.equal(loss_a, loss_a_ref))

with torch.no_grad():
    t_h2 = C.ra_target_h(vs_new, l, g_hs, done, v_frozen)
    t_a2 = C.ra_target_a(vs_new, l, g_hs, done, v_frozen)
check("t17_deterministic_repeat", torch.equal(t_h, t_h2) and torch.equal(t_a, t_a2))

print("\n-- T17 toy cases (hand-constructed; exact expected values) --")


def tcan_toy(vs, lv, gh, dn):
    vs_d = vs * (~dn) + 1.0 * dn
    return C.GAMMA * torch.maximum(gh, torch.minimum(lv, vs_d)) \
        + (1 - C.GAMMA) * torch.maximum(lv, gh)


def th_toy(vs, lv, gh, dn, vf):
    return C.ra_target_h(vs, lv, gh, dn, vf)


def ta_toy(vs, lv, gh, dn, vf):
    return C.ra_target_a(vs, lv, gh, dn, vf)


def vec(*xs):
    return torch.tensor([x for x in xs])


# 1) ordinary IID-like: clamp must bind  -> T_H == V_frozen exactly
vs1, l1, g1, d1, vf1 = vec(-0.65), vec(0.9), vec(-1.0), vec(0), vec(-0.5)
t1 = tcan_toy(vs1, l1, g1, d1.bool())
check("toy1_iid_clamp_binds",
      float(t1[0]) < -0.6 and torch.equal(th_toy(vs1, l1, g1, d1.bool(), vf1), vf1),
      "t_can=%.6f v_frozen=-0.5" % float(t1[0]))
# 2) collision/hindsight terminal: clamp must NOT bind -> T_H == 1.0 == T_can
vs2, l2, g2, d2, vf2 = vec(-0.6), vec(0.9), vec(1.0), vec(0), vec(-0.5)
t2 = tcan_toy(vs2, l2, g2, d2.bool())
check("toy2_collision_no_bind",
      torch.equal(th_toy(vs2, l2, g2, d2.bool(), vf2), t2)
      and torch.equal(th_toy(vs2, l2, g2, d2.bool(), vf2), vec(1.0)),
      "t_can=%.6f" % float(t2[0]))
# 3) hindsight window (not terminal): clamp must NOT bind -> T_H == T_can bitwise
vs3, l3, g3, d3, vf3 = vec(-0.6), vec(0.9), vec(0.8), vec(0), vec(-0.7)
t3 = tcan_toy(vs3, l3, g3, d3.bool())
check("toy3_hindsight_no_bind",
      torch.equal(th_toy(vs3, l3, g3, d3.bool(), vf3), t3)
      and float(t3[0]) > 0.7,
      "t_can=%.6f" % float(t3[0]))
# 4) terminal state: T_can == max(l, g_hs) == 0.9 -> no bind
vs4, l4, g4, d4, vf4 = vec(0.3), vec(0.9), vec(-1.0), vec(1), vec(-0.3)
t4 = tcan_toy(vs4, l4, g4, d4.bool())
check("toy4_terminal_no_bind",
      torch.equal(th_toy(vs4, l4, g4, d4.bool(), vf4), vec(0.9))
      and torch.equal(th_toy(vs4, l4, g4, d4.bool(), vf4), t4),
      "t_can=%.6f" % float(t4[0]))
# 5) far-goal state: clamp must bind -> T_H == V_frozen exactly
vs5, l5, g5, d5, vf5 = vec(-0.6), vec(0.999), vec(-1.0), vec(0), vec(-0.55)
t5 = tcan_toy(vs5, l5, g5, d5.bool())
check("toy5_fargoal_binds",
      float(t5[0]) < -0.59 and torch.equal(th_toy(vs5, l5, g5, d5.bool(), vf5), vf5),
      "t_can=%.6f v_frozen=-0.55" % float(t5[0]))
# 6) already-high canonical target: clamp must NOT bind -> T_H == T_can
vs6, l6, g6, d6, vf6 = vec(0.3), vec(0.9), vec(0.5), vec(0), vec(-0.2)
t6 = tcan_toy(vs6, l6, g6, d6.bool())
check("toy6_high_canonical_no_bind",
      torch.equal(th_toy(vs6, l6, g6, d6.bool(), vf6), t6)
      and float(t6[0]) > 0.49,
      "t_can=%.6f" % float(t6[0]))
# A toy: exactly 0.5 convex combination on cases 1 and 3
check("toyA_iid_exact",
      torch.equal(ta_toy(vs1, l1, g1, d1.bool(), vf1), 0.5 * t1 + 0.5 * vf1))
check("toyA_window_exact",
      torch.equal(ta_toy(vs3, l3, g3, d3.bool(), vf3), 0.5 * t3 + 0.5 * vf3))
# A strictly between on the binding case
ta1 = ta_toy(vs1, l1, g1, d1.bool(), vf1)
check("toyA_strictly_between",
      float(t1[0]) < float(ta1[0]) < float(vf1[0]),
      "t_can=%.6f t_a=%.6f v_frozen=-0.5" % (float(t1[0]), float(ta1[0])))

print("\n-- T17 end-to-end states (real 19-dim obs, frozen net on CPU) --")


def mkstate(goal, rays, vel=(1.2, 0.0), ang=(0.0, 0.0, 0.0), h=0.2):
    v = torch.zeros(19)
    v[0:2] = torch.tensor(ang[:2])
    v[2] = ang[2]
    v[3:6] = torch.tensor([1.0, 0.0, 0.0])
    v[6:8] = torch.tensor(goal)
    v[8:11] = torch.tensor([0.0, 0.0, 1.0])
    v[11] = h
    v[12:15] = torch.tensor([vel[0], vel[1], 0.0])
    v[15:19] = torch.tensor(rays)
    return v


def l_of(goal):
    return torch.tanh(torch.log2(torch.tensor(goal).norm() / 0.65 + 1e-8))


with torch.no_grad():
    pairs = [
        (mkstate((8.0, 0.5), (3.0, 3.0, 3.0, 3.0)), mkstate((8.2, 0.6), (2.8, 2.8, 2.8, 2.8)),
         l_of((8.0, 0.5)), torch.tensor(-1.0), torch.tensor(0), "iid_safe"),
        (mkstate((8.0, 0.5), (3.0, 3.0, 3.0, 3.0)), mkstate((0.5, 0.3), (0.2, 0.2, 0.2, 0.2)),
         l_of((8.0, 0.5)), torch.tensor(1.0), torch.tensor(0), "collision_hindsight"),
        (mkstate((8.0, 0.5), (0.7, 0.7, 0.7, 0.7)), mkstate((8.4, 0.7), (3.0, 3.0, 3.0, 3.0)),
         l_of((8.0, 0.5)), torch.tensor(-1.0), torch.tensor(0), "dangerous_calm"),
        (mkstate((8.0, 0.5), (3.0, 3.0, 3.0, 3.0)), mkstate((8.0, 0.5), (3.0, 3.0, 3.0, 3.0)),
         l_of((8.0, 0.5)), torch.tensor(0.5), torch.tensor(0), "window_not_terminal"),
    ]
    e2e_ok, e2e_binds = True, False
    e2e_info = []
    for so, sn, lv, gh, dn, tag in pairs:
        so, sn = so.unsqueeze(0), sn.unsqueeze(0)
        lv, gh, dn = lv.unsqueeze(0), gh.unsqueeze(0), dn.bool().unsqueeze(0)
        vs_new_ee = net_h(sn).squeeze(-1)
        v_fr_ee = frozen_h(so).squeeze(-1)
        t_c_ee = tcan_toy(vs_new_ee, lv, gh, dn)
        t_h_ee = th_toy(vs_new_ee, lv, gh, dn, v_fr_ee)
        t_a_ee = ta_toy(vs_new_ee, lv, gh, dn, v_fr_ee)
        ok = torch.equal(t_h_ee, torch.maximum(t_c_ee, v_fr_ee)) \
            and torch.equal(t_a_ee, 0.5 * t_c_ee + 0.5 * v_fr_ee) \
            and torch.equal(C.ra_target_h(vs_new_ee, lv, gh, dn, v_fr_ee), t_h_ee) \
            and torch.equal(C.ra_target_a(vs_new_ee, lv, gh, dn, v_fr_ee), t_a_ee)
        e2e_ok = e2e_ok and ok
        e2e_binds = e2e_binds or bool((t_c_ee < v_fr_ee).item())
        e2e_info.append("%s t_can=%.3f v_frozen=%.3f binds=%s" %
                        (tag, float(t_c_ee[0]), float(v_fr_ee[0]),
                         bool((t_c_ee < v_fr_ee).item())))
    check("t17_end2end_states_eq", e2e_ok, " | ".join(e2e_info))
    check("t17_end2end_at_least_one_binds", e2e_binds)

print("\n== T18: Candidate A target + canonical SHA integrity ==")
check("t18_A_strictly_between_material",
      bool((t_can < v_frozen - 1e-6).any())
      and bool(((t_a > t_can + 1e-6) & (t_a < v_frozen - 1e-6))
               [t_can < v_frozen - 1e-6].all()))
check("t18_canonical_sha_unchanged",
      C.sha256_file(C.CANONICAL_RA) == C.CANONICAL_RA_SHA)

print("\n=== SUMMARY ===")
npass = sum(PASS)
print("PASS %d / %d" % (npass, len(PASS)))
if DEFERRED:
    print("DEFERRED (not yet collected): %s" % ", ".join(DEFERRED))
    sys.exit(2)
sys.exit(0 if npass == len(PASS) else 1)