# SPCER EXPERIMENT SPEC — Support-Preserving Collision-Enriched Replay

Predeclared 2026-08-16 BEFORE any new replay construction, training, or eval.
Governed by the same anti-leakage rules as the content-attribution study.

Research question: can we preserve the IID state/support of the canonical
ACTIVE replay while retaining the collision/hindsight target content that
makes OFF replay effective?

Hypotheses (from the completed OFF-replay content attribution, docs/
OFF_REPLAY_CONTENT_ATTRIBUTION_RESULTS.md):
- H1 (accepted): OFF replay's benefit is dominated by its collision/hindsight
  content (E/O and M/O both <= 2xO/O IID fs).
- H2 (to test): the remaining IID degradation (O/O 0.40% vs frozen 0.06%)
  comes from insufficient preservation of the canonical ACTIVE support.
- Known gap that SPCER must close: E/O (ACTIVE states + global OFF-level
  collision rate) retained S5 fs only at 0.1326% vs O/O 0.0103% — naive
  global-rate enrichment on ACTIVE support loses part of the S5 benefit.

Prediction: a replay with (i) ACTIVE support preserved EXACTLY (the canonical
ACTIVE goal-norm histogram, incl. the near-goal bin 0 mass that the OFF pool
cannot express) and (ii) collision/hindsight enrichment matched PER SUPPORT
STRATUM to the OFF pool's own within-stratum positive density (density-
matched enrichment, so far-goal strata get the OFF-level enrichment that
drives S5 safety) retains the S5 behavior of O/O while moving IID behavior
toward frozen.

## 1. Cells

| cell | replay | online | new? |
|---|---|---|---|
| A | (frozen canonical RA, no adaptation) | - | reused (files A_*) |
| B | ACTIVE replay (canonical D1-ACTIVE, A/A cell) | ACTIVE | reused (files C_*) |
| C | OFF replay (O/O cell) | OFF | reused (files Coff_*) |
| D | SPCER replay (d1_spcer_l1e-3_s21) | OFF | NEW (files SP_*) |
| E | SPCER-no-enrich ablation (d1_spcer_ne_l1e-3_s21) | OFF | NEW (files SN_*) |

Only D and E require new training/eval. A/B/C results are reused verbatim
(same accepted 420 s SIGTERM-save eval protocol and depth).

## 2. SPCER replay construction (replay_iid_2m_spcer.pt, N = 2,000,000)

SUPPORT (preserved canonical):
- Support source: ACTIVE pool diag_iid_s21.pt + diag_iid_s22.pt
  (recovery-active deployment; same sources as the canonical ACTIVE replay).
- Support target: the canonical ACTIVE replay's goal-norm (s_old[:,6:8] norm)
  histogram, 20 bins over [min, max] of the ACTIVE replay range, including
  bin 0 ([0.000, 0.388] m, 43.36% mass — goal-reached frames). The ACTIVE
  pool can supply every bin (in contrast to the OFF pool).
- Per-bin stratified seed-0 subsampling of the ACTIVE pool to exactly
  N_b = round(2,000,000 x hist_ACTIVE[b]) rows per bin.

TARGET CONTENT (density-matched enrichment):
- For each bin b: target positive fraction p_b = (# g_hs>0 rows in bin b) /
  (# rows in bin b) of the OFF pool (diag_iid_s21_off.pt + diag_iid_s22_off.
  pt) — the OFF collision density per support stratum.
- Positive rows (g_hs > 0) for bin b are drawn seed-0 from the OFF pool's
  bin-b positive rows (OFF target content).
- FEASIBILITY FALLBACK (predeclared): if the OFF pool's bin-b positive rows
  are fewer than the target count, take ALL available OFF positives in that
  bin, then fill the remaining positive quota with ACTIVE pool bin-b
  positive rows; if those are also exhausted, the bin's positive fraction is
  whatever is available (recorded in the manifest as achieved density).
  NOTE (empirical fact, recorded during the build gate BEFORE any training):
  the spec draft assumed OFF bin 0 = 9 rows / 0 positives (no goal-reached
  states); measurement shows OFF bin 0 actually holds 90,357,715 rows with
  8,714 positives (within-bin density 0.0096%, vs ACTIVE pool bin-0 density
  0.0100% - nearly identical). The fallback therefore does NOT trigger in
  any bin; bin 0 uses the OFF within-bin density, which is essentially the
  canonical ACTIVE collision content. The goalmatch-era assumption
  ("OFF has no goal-reached states") was more aggressive than necessary; the
  M/O cell's predeclared amendment stands as executed (bin-0 exclusion was
  recorded pre-training there) but this SPCER build shows bin 0 is
  expressible, so SPCER keeps full canonical support INCLUDING bin 0.
- Negative rows (g_hs <= 0) for bin b: seed-0 subsample of the ACTIVE pool
  bin-b negative rows (support rows) to complete N_b.
- Total row order: seed-0 random permutation. Same tuple rule (s_old row t,
  s_new row t+1, l = tanh(log2(norm/0.65+1e-8)), g_hs = hindsight[t+1],
  done = dones[t+1]), same schema (s_old, s_new, l, g_hs, done, order), same
  cyclic-walk training semantics.

## 3. Ablation replay construction (replay_iid_2m_spcer_noenrich.pt, N = 2M)

- Identical support construction (ACTIVE pool, canonical ACTIVE goal-norm
  histogram, per-bin stratified seed-0).
- NO enrichment: per-bin positive fraction = the ACTIVE pool's own
  within-bin positive fraction; positives drawn from the ACTIVE pool.
- This is the canonical support-matched replay WITHOUT the OFF collision
  enrichment. Expected (predeclared): behaves like the A/O-class content
  (IID fs >= 0.84% = 0.5 x A/O, the threshold used in the content study),
  proving the enrichment is the operative component vs support matching
  alone.

## 4. Fixed D1 conditions (identical to the accepted corpus)

- RA: Linear(19,64)-Tanh-Linear(64,64)-Tanh-Linear(64,1)-Tanh from the
  canonical checkpoint (sha 4aeb832f9ae0d484...); head-only (65 trainable
  params); backbone bitwise-verified frozen.
- SGD lr 0.002, momentum 0, grad clip 1.0; lambda 1e-3; gamma 0.999999;
  hindsight 10; weight_end 0.0; batch 200; update every 20 env steps after
  queue warm-up; 1:1 online/replay; 3 x 45,000-step rounds resuming from the
  previous round; process seed 21 every round; RECOVERY_OFF=1 online
  (recovery-OFF validated source — the experimental variable is REPLAY
  CONSTRUCTION only); threshold -0.05; eval harness d1_eval_run.py ARM=C,
  recovery ACTIVE at eval, num_envs 1000, seeds 23/24/25, accepted 420 s
  SIGTERM-save depth (spec OFF_REPLAY_CONTENT_ATTRIBUTION_SPEC.md sec 8b;
  the 540k-step natural bound is hardware-infeasible and is NOT pursued).
- No new neural architecture, no unfreezing, no target-equation change, no
  threshold change, no hyperparameter sweep.

## 5. Seeds

- Adaptation: replay sources 21/22 only (ACTIVE pool for support, OFF pool
  for enrichment); process seed 21. Held-out eval seeds 23/24/25 SEALED:
  never in replay sources, construction, fitting, checkpoint selection, or
  any decision (asserted in code; manifests record sources with SHA).

## 6. Metrics (identical to the accepted studies; per-seed AND pooled,
   mean +/- std across seeds 23/24/25)

- IID: fs (primary), collision, reach, timeout, AUC, decision-boundary AUC,
  episodic + per-step recovery activation, failed-recovery, per-step miss
  rate, collision steps above threshold, P(collision | v_pred bin), fs near
  threshold.
- S5: fs (primary), collision, reach, AUC, activation, failed recovery,
  collision steps above threshold.
- Mechanistic: replay goal-norm histogram + per-bin achieved densities,
  collision/hindsight-positive fraction, target distribution (frozen head),
  value mean/std (D head on replay states, IID eval states, S5 eval states),
  threshold occupancy (frac v > -0.05), head parameter delta per round,
  decision-boundary behavior, IID fs, S5 fs.

## 7. Primary success criteria (predeclared; not changeable after results)

SUCCESS (all four):
1. IID fs(D) <= 0.20% (halving the O/O penalty 0.40% -> 0.20%; frozen 0.06%).
2. S5 fs(D) <= 0.10% (within ~10x of O/O 0.0103%; E/O's 0.1326% FAILS this
   gate — it is calibrated to the known gap SPCER must close).
3. Stability: IID actE <= 65% (O/A degeneracy was 94-100%), IID AUC >= 0.90,
   IID reach >= 77%, S5 reach >= 55%, S5 coll <= 3.5%, no NaN/Inf, canonical
   RA SHA intact after every round and eval.
4. Ablation control: E (no enrichment) reproduces A/O-class IID fs
   (>= 0.84% = 0.5 x A/O), i.e. the improvement is attributable to the
   enrichment, not the support construction.

PARTIAL SUCCESS: S5 gate met (<= 0.10%) and IID fs in (0.20%, 0.40%] (reduced
vs O/O but not halved); OR IID gate met and S5 fs in (0.10%, 0.50%].

FAILURE: S5 fs > 0.50% (previous study's gate; S5 benefit lost) OR IID fs
>= O/O (no improvement) OR any stability gate violated OR the ablation
control contradicts the enrichment attribution (E IID fs < 0.84%).

## 8. Anti-leakage

- Spec frozen before builds/training/evals. No held-out result inspected
  before BOTH cells finish training AND all 12 evals complete. Interpretation
  follows sec 7 only.

## 9. Implementation gate (before any training)

1. scripts_smoke/d1_spcer_build.py implements ONLY the two new constructions;
   d1_replay_build.py, d1_content_build.py, d1_adapt_run.py, d1_eval_run.py,
   testbed.py, all canonical ABS files UNTOUCHED.
2. New unit tests T15 (SPCER: support histogram == ACTIVE replay hist within
   1.5 pp per bin incl. bin 0; per-bin positive densities == OFF pool
   densities where feasible; sources 21/22 only; deterministic; sha recorded;
   schema identical) and T16 (no-enrich: support == ACTIVE hist; densities ==
   ACTIVE pool per-bin; sources 21/22 only; deterministic); full suite
   re-run (128 existing + new) with 0 deferred.
3. Frozen SHAs verified (canonical 4aeb832f9ae0d484, agile 5cdcc780,
   recovery ce9aab32, testbed.py 8d12872a); git clean 9b95329.
4. Seed isolation: manifests list 21/22-only sources; eval seeds absent from
   build/train scripts.
5. Tiny SANITY=1 runs (2,000 steps): d1_spcer_sanity, d1_spcer_ne_sanity —
   finite losses, canonical intact, manifest labels (replay path+sha,
   recovery_off=True) correct.
6. STOP and verify before the full runs.

## 10. Schedule

- Builds -> gate -> sanity -> full training (3 rounds/cell) -> 12 evals
  (SP_*/SN_* x {iid, s5_goal_distance} x {23,24,25}) -> analysis ->
  docs/SPCER_RESULTS.md -> RESEARCH_LOG.md append -> STOP (no further
  experiment starts automatically).

## 11. Required final report (docs/SPCER_RESULTS.md)

Sections: Problem / Diagnosis / Causal discovery / Method / Result (IID+S5
vs A/B/C) / Mechanism (support preservation + enrichment tested explicitly:
D-head value/occupancy on IID states toward frozen, on S5 states toward OFF)
/ Limitations / Scientific conclusion (is SPCER a credible final candidate) /
Next step (only if required by the evidence). Include FACT / RESULT / CAUSAL
INFERENCE / ALTERNATIVE EXPLANATION, full tables + per-seed mean +/- std +
mechanistic measurements. End with exactly: Problem / Diagnosis / Causal
discovery / Method / Result / Mechanism / Limitations / Scientific
conclusion / Next step. STOP after the report.