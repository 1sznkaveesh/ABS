# RA_BASELINE_RESULTS.md — Paper-faithful Recovery-Awareness (RA) Baseline

Date: 2026-08-14. Repo commit `9b95329`. GPU: RTX 4060 8GB. All evals in the
test_ra environment (identical conditions for control and RA runs, seeded per
CHECKPOINT_SELECTION_PROTOCOL test stream: EVAL_SEED 21/22/23, num_envs=1000,
difficulty=2 hard, flat 3×3, >=10k episodes per run).

## 1. What was run

| Phase | Content | Result |
|---|---|---|
| Audit | RA_READINESS.md / RA_CODE_TRACE.md / PAPER_CODE_DISCREPANCIES.md | COMPLETE, verdict READY |
| Pre-flight probe | scripts_smoke/ra_probe.py | PASSED (see §3) |
| RA training | testbed.py --trainRA on frozen seed-0 C3000, official loop (135,280 steps) | COMPLETE, healthy (see §4) |
| Eval A | testRA, RA-disabled control (constant −1 value net) × EVAL_SEED 21/22/23 | COMPLETE (see §5) |
| Eval B | testRA, trained RA × EVAL_SEED 21/22/23 | COMPLETE (see §5) |

## 2. Exact checkpoint / config

- Frozen agile baseline (start point, immutable): seed 0 → C3000
  `5cdcc780f1204ff79a28f9a988122e68e13411292c7bc849226ebb0064dd658f`
  (SHA re-verified before and after all RA work).
- Trained RA value net: `logs/go1_pos_rough/exported/RA/08_12_12-57-10_baseline_agile_seed0model_3000_ra.pt`
  SHA256 `4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6` (restored, verified).
- RA net: MLP 19→64→64→1 + Tanh (5,505 params), SGD lr=0.002, clip 1.0.
- Recovery policy: bundled `resources/policy/recover_v4_twist.pt` (TorchScript, in_dim 49) — frozen, official.
- RA training config (official testbed): difficulty=1, friction μ=0.6 fixed (friction_range [−0.2,−0.2]),
  obstacle resample every 1000 steps, queue_len=1001, gamma=0.999999, hindsight=10, V_thr=−0.05,
  twist search 10 iters lr=0.5 clip 1.0, twist constraint margin −0.10.
- Eval command (each run):
  `EVAL_SEED=<s> python eval_seed_run.py --task=go1_pos_rough --num_envs=1000 --headless
   --load_run=08_12_12-57-10_baseline_agile_seed0 --checkpoint=3000 --testRA`

## 3. Pre-flight verification (probe, ra_probe.py)

- Frozen baseline SHA intact through probe ✓
- RA net trainable params = 5505 ✓
- Gradients reach all 6 param tensors; grad_norms 1.0–10.5; update norms > 0 ✓
- Loss finite ✓; ra_obs (n,19) ✓; policy obs (n,61) ✓; actions (n,12) ✓; RA output ∈ [−1,1] ✓
- Policy loaded via the exact baseline load path; RA optimizer only ever holds ra_vf params ✓

## 4. RA training health (official run, log `logs_smoke/ra_train_seed0_c3000.log`)

| Metric | Early (step ~3k) | Final (step ~135k) |
|---|---|---|
| RA loss (100×MSE) | 0.766 | 0.307 (decreasing, finite) |
| false-safe rate | 1.00 | 0.21 (79% of failures flagged) |
| false-reach rate | 0.00 | 0.00 (no reach episodes falsely flagged) |
| standard values init/die/turn | −0.65/−0.16/−0.87 | −0.36/1.00/−0.52 |
| save criteria (init<−0.1, die>0.2, turn<−0.1, i>3000) | not met | MET, 263 auto-saves |

No NaN/Inf, no device mismatch, GPU ≤ 4 GB, checkpoint saved to exported/RA/ only (baseline dir untouched).

## 5. Results — test_ra environment (apples-to-apples: identical env, seeds 21/22/23)

### A. RA-disabled control (constant −1 value net → recovery never triggers; pure agile policy)

| run | reach | collision | timeout | eps |
|---|---|---|---|---|
| s21 | 80.17% | 18.42% | 1.41% | 21,521 |
| s22 | 80.35% | 18.17% | 1.48% | 21,383 |
| s23 | 80.26% | 18.33% | 1.41% | 21,421 |
| mean±std | 80.26±0.09% | 18.31±0.13% | 1.43±0.04% | |

### B. Trained RA (full ABS dual-policy switching)

| run | reach | collision | timeout | eps | recovery activation | recovery success (safe) | RA-on @ collision |
|---|---|---|---|---|---|---|---|
| s21 | 79.47% | 5.12% | 15.41% | 14,215 | 53.68% | 90.55% | 36.95% |
| s22 | 79.43% | 5.07% | 15.50% | 14,500 | 53.38% | 90.71% | 35.37% |
| s23 | 79.97% | 4.80% | 15.22% | 14,530 | 52.69% | 90.99% | 37.39% |
| mean±std | 79.62±0.30% | 5.00±0.17% | 15.38±0.14% | | 53.25±0.51% | 90.75±0.22% | 36.57±1.04% |

### C. Absolute / relative differences (RA vs control, identical env)

| metric | control | RA | abs Δ | rel Δ |
|---|---|---|---|---|
| reach | 80.26% | 79.62% | **−0.64 pp** | −0.8% |
| collision | 18.31% | 5.00% | **−13.31 pp** | −72.7% |
| timeout | 1.43% | 15.38% | **+13.95 pp** | +975% |

### D. Reference: frozen baseline held-out test (protocol env, difficulty=2)

Seed-0 C3000 held-out test stream (testbed default env, not test_ra): reach 74.43±0.02%,
collision 24.35±0.04%, timeout 1.21%. (test_ra env is slightly different by design:
cylindar mass 0.415, timer_minus=0 — see PAPER_CODE_DISCREPANCIES.md #3; hence the
apples-to-apples comparison is A vs B, with the protocol test as reference.)

## 6. Is RA behaving as intended? — YES

- Collision rate cut 18.3% → 5.0% (−72.7% relative) while reach nearly preserved (−0.64 pp).
- Recovery activates in ~53% of episodes; when activated, episodes end safe 90.75% of the time.
- RA-on rate at collision moments ~36.6% (the remaining collisions are where RA was off or
  recovery still collided); false-safe rate 0.21 during training is consistent.
- No false-reach alarms (0.00) → RA does not over-trigger toward the goal.
- Switching is real: timeout rises because recovery episodes that survive usually consume
  the episode budget (recovery slows the robot; safety trades off against reach time).
- The agile policy is never modified; RA is purely an auxiliary layer (verified: frozen
  baseline SHAs unchanged; git clean; RA only writes to exported/RA/).

## 7. Discrepancies / notes

1. Timeout +13.95 pp is the main cost: recovery prioritizes safety over reaching in time.
   This is the paper's design (agility preserved, safety enforced) and matches the
   agility-vs-safety tradeoff question. Not treated as a bug.
2. test_ra env differs from the baseline protocol env (asset mass, timer randomization) —
   documented, and handled via the control arm; do not compare C numbers directly against A/B.
3. Earlier stale RA file `08_11_22-29-53_model_10_ra.pt` exists in exported/RA/ (pre-baseline
   exploration); never loaded by our runs (name-keyed by policy path). Left untouched.
4. Control net regenerated this session (constant −1, CUDA) because /tmp was cleaned;
   canonical path restored to the trained net after evals (SHA verified).

## 8. Verdict

- The ABS+RA baseline (seed-0 C3000 + trained RA + bundled recovery) is now **trustworthy**:
  official training, seeded evals, verified checkpoint integrity, clean separation.
- RA behaves as intended: collision −72.7% rel, reach −0.8% rel, recovery success 90.75%,
  no false reaches, no NaN/device/gradient anomalies.
- **READY for the later distribution-shift research stage** (online RA / D1-D3 / dynamic
  obstacles are NOT started; this doc is the stopping point for the RA baseline).

## 9. Files

- Logs: `logs_smoke/ra_train_seed0_c3000.log`, `logs_smoke/test_ra_trained_c3000_s{21,22,23}.log`,
  `logs_smoke/test_ra_control_c3000_s{21,22,23}.log`
- Checkpoints: trained RA (SHA above), frozen baselines ×3 (unchanged), control net (regenerated),
  backup `ra_trained_backup2.pt` (was in /tmp/opencode — may be cleaned; trained RA at canonical path is authoritative)
- Docs: RA_READINESS.md, RA_CODE_TRACE.md, PAPER_CODE_DISCREPANCIES.md, notes/SESSION_HANDOFF.md (superseded by this file)
