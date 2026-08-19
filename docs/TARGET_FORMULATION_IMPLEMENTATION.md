# Target-Formulation Experiment: Implementation Audit

Status: IMPLEMENTED + UNIT-TESTED + ANALYTIC PROBED + SANITY-RUN (Phases 1-4 complete).
Full 3x45k training NOT started (STOP after sanity, per design authority).
Design authority: `docs/TARGET_FORMULATION_REVIEW.md` (Candidate H, sensitivity arm A).

## 1. Candidate definitions (exact equations)

Canonical target (unchanged, bitwise identical to `testbed.py:540-545`):

    T_can = gamma * max( g_hs(s_{t+1}), min( l(s_t), V_old(s_{t+1}) ) )
            + (1-gamma) * max( l(s_t), g_hs(s_{t+1}) )
    gamma = 0.999999
    V_old(s_{t+1}) = V_adapted(s_{t+1}) * (~done_{t+1}) + 1.0 * done_{t+1}   (Tanh max; "done -> +1.0")

Candidate H (one-sided clamp to frozen prior, evaluated at the SAME target-time
state s_t):

    T_H = max( T_can, V_frozen(s_t) )

Candidate A (sensitivity arm, alpha = 0.5 exactly, no other alpha):

    T_A = 0.5 * T_can + 0.5 * V_frozen(s_t)

V_frozen = SHA-pinned canonical frozen RA head (`4aeb832f9ae0d484...`), loaded
as a SEPARATE network object with `requires_grad=False`, `eval()` mode. It is
never updated and never part of the optimizer.

Properties:
- T_H >= T_can and T_H >= V_frozen pointwise (clamp is one-sided; it never
  lowers either the canonical target or the frozen prior).
- T_H == T_can whenever T_can >= V_frozen (unmodified canonical region).
- On the frozen map: mean V_frozen over the OFF replay = -0.7186 (canonical map),
  so the clamp pins the bulk of IID targets at/above the frozen map.
- T_A is strictly between T_can and V_frozen wherever they differ materially
  (verified: 0.5-convex exact in fp32, with the proviso of fp32 rounding on
  adjacent-float pairs, gap < ~2e-6).

## 2. Exact file changes

### 2.1 `scripts_smoke/d1_common.py` (added, canonical functions untouched)

New isolated tensor-level target functions (all inputs explicit tensors):

    ra_target_can(vs_new, l, g_hs_new, done_new, gamma=GAMMA) -> (batch,)
        vs_new: (batch,) pre-mask old-head value at s_{t+1}
        l:      (batch,)  tanh(log2(||goal(s_t)||/0.65)); [-1, 1]
        g_hs_new: (batch,) hindsight reward at s_{t+1}; [-1, 1]
        done_new: (batch,) bool terminal at t+1
    ra_target_h(vs_new, l, g_hs_new, done_new, v_frozen, gamma=GAMMA) -> (batch,)
    ra_target_a(vs_new, l, g_hs_new, done_new, v_frozen, alpha=0.5, gamma=GAMMA) -> (batch,)

Batch losses (same weight `100*`, same L1 weights, same done-weighted factor as
the canonical `ra_batch_loss`; the canonical `ra_batch_loss` is not modified):

    ra_batch_loss_h(ra_vf, frozen_vf, s_old, s_new, l, g_hs_new, done_new, gamma, weight_end)
    ra_batch_loss_a(ra_vf, frozen_vf, s_old, s_new, l, g_hs_new, done_new, alpha=0.5, gamma, weight_end)

Shapes: s_old/s_new (batch, 19); l/g_hs_new/done_new (batch,); outputs (batch,)
targets; scalar loss. frozen_vf is evaluated under no_grad.

### 2.2 `scripts_smoke/d1_adapt_run.py` (training script; only place that changes behavior)

- `TARGET_MODE` env var, one of `canonical | H | A`, default `canonical`
  (default behavior bitwise identical to prior runs; no patch applied in
  canonical mode).
- `FROZEN_RA`: separate `torch.load(CANONICAL_RA)`, `requires_grad_(False)`,
  `eval()`; SHA-asserted equal to `4aeb832f9ae0d484...` at startup.
- `D1_TARGET_MODIFY(t_can, s_old_batch)`: applied INSIDE the online no_grad
  block of the re-executed `testbed.play()` source, immediately after the
  canonical backup line (anchor: `testbed.py:544`, the `(1-gamma)` continuation
  line). Patch is applied ONLY when `TARGET_MODE != canonical`; `testbed.py`
  itself is never modified (SHA before/after identical: `8d12872a...`).
- `D1_REPLAY_LOSS` dispatches by mode: `ra_batch_loss_h` / `ra_batch_loss_a` /
  `ra_batch_loss` on the OFF replay (200-tuple batches, same sampling).
- Manifest records `target_mode` and the frozen SHA; existing keys unchanged.
- The head-only optimizer (65 params), freeze of the backbone, lr/momentum/
  clip, lambda=1e-3, 1:1 online/replay cadence, RECOVERY_OFF, seed 21, and the
  switch threshold (-0.05) are untouched.

### 2.3 `scripts_smoke/test_d1_units.py` (added T17/T18)

See section 4. No existing test was modified except adding the T17/T18 blocks
and the docstring lines.

### 2.4 `scripts_smoke/d1_target_probe.py` (new, Phase 3)

Reads `data_s5_diag/replay_iid_2m_off.pt` (2,000,000 tuples, sha
`844a57a721035fbf...`), computes T_can / T_H / T_A with the frozen canonical
head on cuda in 65,536-tuple chunks, no gradient, no updates. Metrics written
to `/tmp/opencode/d1_target_probe.json`.

## 3. Canonical-vs-H and canonical-vs-A target comparison

Both targets are pure functions of (T_can, V_frozen(s_t)):

- H: T_can -> max(T_can, V_frozen(s_t)). Differs from T_can iff
  T_can < V_frozen(s_t) ("clamp binds"). Monotone non-decreasing in T_can;
  identity on the region T_can >= V_frozen; constant = V_frozen(s_t) below.
- A: T_can -> 0.5*T_can + 0.5*V_frozen(s_t). Differs from T_can almost
  everywhere (differs iff T_can != V_frozen); strictly between the two when
  they differ by > ~2e-6 fp32 resolution.

V_frozen is a network evaluation, not a stored quantity; identical computation
path in replay loss, online loss, probe, and unit tests (same frozen checkpoint,
same input layout s_t = s_old of the tuple).

## 4. Unit tests (T17/T18) — results

Suite: `python test_d1_units.py` (torch only, no isaacgym).

    PASS 180 / 180   (previously 154/154; T17/T18 = 26 new checks)

All 10 required properties verified:
1. canonical target unchanged (ra_target_can bitwise == official rule;
   ra_batch_loss bitwise == official transcription)
2. H == canonical wherever T_can >= V_frozen (masked bitwise, 507/1000 tuples)
3. H >= V_frozen always (pointwise)
4. H never lowers the frozen prior (H >= T_can and H >= V_frozen pointwise)
5. A is exactly the 0.5 convex combination (bitwise vs 0.5*T_can + 0.5*V_frozen)
6. frozen RA has requires_grad=False
7. only the final 65-parameter head is trainable
8. target tensors finite (no NaN/Inf on random + real-state batches)
9. deterministic: repeated computation bitwise identical
10. canonical checkpoint SHA unchanged after the whole suite

Toy cases (hand-constructed, exact expected values):
- ordinary IID-like (clamp binds):   T_H == V_frozen == -0.5 (t_can=-0.649998)
- collision/hindsight terminal:      T_H == T_can == 1.0 (no bind)
- hindsight window (non-terminal):   T_H == T_can == 0.8 (no bind)
- terminal state:                    T_H == T_can == 0.9 (no bind)
- far-goal state (clamp binds):      T_H == V_frozen == -0.55 (t_can=-0.599998)
- already-high canonical:            T_H == T_can == 0.5 (no bind)
- A on binding + window cases:       exact 0.5 combination, strictly between
End-to-end real 19-dim states through the frozen net on CPU: 4 hand-constructed
pairs, equality holds for all, clamp binds on >= 1 pair.

One fp32 subtlety found and fixed during testing: on adjacent-float pairs
(0 < V_frozen - T_can < ~2e-6), A's 0.5 combination rounds to an endpoint; the
"strictly between" check therefore uses a 1e-6 material margin.

## 5. Analytic data test (Phase 3) — results on replay_iid_2m_off.pt

    tuples 2,000,000 (replay sha 844a57a721035fbf...; canonical 4aeb832f9ae0d484...)
    regions: window (g_hs>0) 4,453 | iid 1,995,547 | done 5,028 | coll-term 907
    frac H differs (exact)     0.7135
    frac H binds               0.7135   (iid 0.7144, window 0.3164)
    frac A differs materially  0.9994
    mean delta (H-can) all     +0.0442
    mean delta (H-can) iid     +0.0443   (near-goal +0.0609, far +0.0201)
    mean delta (H-can) window  +0.0199
    mean T_can / T_H / T_A     -0.7537 / -0.7095 / -0.7361   (V_frozen -0.7186)
    window mean T_can / T_H    +0.8198 / +0.8397
    switch boundary: frac moved above -0.05 by H: 0.00311; below: 0.00000
    frac T_can > -0.05: 0.03806   ->   frac T_H > -0.05: 0.04118

Consistency with the hypothesis:
- Downward-drift suppression on ordinary IID states: CONFIRMED. H binds 71.4%
  of IID tuples, raising the IID target mean from -0.757 to -0.713 (toward the
  frozen map mean -0.722), i.e., the bulk target is pinned at/above the frozen
  prior instead of sinking with the bootstrap.
- Collision/hindsight signal preservation: CONFIRMED (monotonically). T_H >=
  T_can everywhere; window targets stay positive (mean +0.840); collision-
  terminal targets remain exactly 1.0; H never lowers any target (0.00000
  fraction moved below -0.05).
- Switch boundary: H repopulates the -0.05 boundary from above (+0.31pp), never
  from below — direction consistent with the review's mechanism.

Discrepancy vs review wording (reported, not blocking): the review expected the
clamp to NOT bind on window states; on real data it binds on 31.6% of window
tuples (1,407 of 4,453; 0.07% of all tuples) because V_frozen(s_t) exceeds the
window target on early-window / near-terminal states where the frozen map is
high. Since binds only RAISE targets toward the SHA-pinned canonical map and
never lower them, the upward signal is preserved and strengthened, not
suppressed. This is a qualitative detail, not a falsification; G2 will decide.

## 6. Sanity runs (Phase 4) — SANITY=1, ROUND_STEPS=2000, seed 21, RECOVERY_OFF=1

    tag           d1_th_sanity (TARGET_MODE=H)   d1_ta_sanity (TARGET_MODE=A)
    updates       49                             49
    online loss   0.2117                         0.0981
    replay loss   0.2223                         0.1123
    l2 loss       4.43e-06                       6.02e-07
    grad norm mean 5.77 (clipped at 1.0)         10.16 (clipped at 1.0)
    head delta    0.0908                         0.0352
    probe mean    -0.5537 -> -0.3320             -0.5537 -> -0.5674
    std_init      0.24 -> 0.11                   -0.29 -> -0.30
    std_die       1.00 -> 1.00                   1.00 -> 1.00
    std_turn      -0.49 -> -0.40                 -0.49 -> -0.51
    NaN/Inf       none                           none
    canonical SHA 4aeb832f9ae0d484 (before/after) 4aeb832f9ae0d484 (before/after)
    testbed.py    unmodified (sha 8d12872a...)     unmodified

Both runs complete without errors; both manifests record target_mode and the
frozen SHA. These are sanity diagnostics only, NOT scientific evidence.

## 7. Implementation-status summary

- Phase 1: DONE (this document; code changes in d1_common.py, d1_adapt_run.py
  only; testbed.py untouched and SHA-pinned).
- Phase 2: DONE (180/180 pass).
- Phase 3: DONE (analytic test consistent with the hypothesis).
- Phase 4: DONE (sanity runs healthy).
- Full 3x45k training: NOT started (per design authority, next decision
  depends on this report).
