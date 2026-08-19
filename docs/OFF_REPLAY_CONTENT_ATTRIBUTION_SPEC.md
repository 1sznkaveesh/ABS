# OFF_REPLAY_CONTENT_ATTRIBUTION_SPEC.md

Mechanism-resolution study. PREDECLARED on 2026-08-16, after the accepted 2x2
channel-attribution study (docs/RA_CHANNEL_ATTRIBUTION_RESULTS.md) and BEFORE
any new collection, replay construction, or training. This document locks every
quantity and every interpretation rule.

Prior experiments (FINAL): docs/ONLINE_RA_RESULTS.md, D1_FAILURE_POSTMORTEM.md,
RECOVERY_OFF_TARGET_ISOLATION_RESULTS.md, RA_CHANNEL_ATTRIBUTION_RESULTS.md.

---

## 0. State of knowledge (from the accepted studies, all numbers pooled seeds 23/24/25)

- IID fs: frozen A 0.060%, A/A 2.511%, A/O 1.678%, O/A 0.062% (vacuous: actE 94%,
  reach collapse), O/O 0.404%.
- S5 fs: A 0.974%, A/A 0.825%, A/O 0.126%, O/A 0.000% (vacuous), O/O 0.010%.
- Replay content (ACTIVE vs OFF, actual tensors, this study's pre-analysis):
  | quantity | ACTIVE | OFF |
  |---|---|---|
  | g_hs > 0 | 0.05295% | 0.22265% (4.2x) |
  | g_hs >= 0.99 | 0.01210% | 0.04670% |
  | collision-terminals (done & g>0.5) | 0.01065% (213) | 0.04535% (907) |
  | done frac | 0.22115% | 0.25140% |
  | s_old goal-norm mean | 2.367 | 1.988 |
  | s_old goal-norm q25/q50/q75 | 0.22/0.69/4.76 | 0.20/0.36/3.99 |
  | speed-norm mean | 0.902 | 0.959 |
  | frozen-head Bellman target mean | -0.677 | -0.754 |
  | frozen-head target frac > -0.05 | 7.51% | 3.80% |
- Pre-analysis of existing eval artifacts (scripts_smoke/d1_mech_analyze.py,
  read-only; reported here for design, not used to tune anything):
  A1 same-state head swap on O/O IID rollouts: of 188 O/O fs episodes the
  frozen head's value crossed -0.05 in 170 (90.4%); both heads miss in 18.
  On frozen IID rollouts the O/O head would have fired in 13/28 of frozen fs
  episodes. -> the residual fs is value-mapping drift on IID states, not an
  uncatchable state class.
  A2 per-round value drift (O/O heads R1..R3): on OFF-replay IID states v mean
  -0.831/-0.839/-0.842 (frac>-0.05 2.79/2.52/2.45%); on S5-online states
  -0.480/-0.477/-0.479 (frac 21.7/23.4/24.8%); frozen on the same states:
  IID -0.718 (3.78%), S5 -0.499 (12.7%). -> the IID value drift is driven by
  the replay target content (direction = OFF bulk target mean -0.754), NOT by
  the S5 online stream (which is flat across rounds).
  A3 fs-episode collision-state profile (IID): O/O fs episodes: goal 6.89 m,
  speed 1.94 m/s, ray-min 1.856; frozen fs episodes: goal 6.36 m, speed
  1.30 m/s, ray-min 1.542. Same class of states (fast, no close obstacle) at
  different rate.

## 1. Research question

WHY does the recovery-OFF replay work, and what causes the residual IID fs
(0.404% vs frozen 0.060%)? Which component of the OFF replay is causal?

Candidate factors (do NOT assume which is causal):
A. collision/hindsight target enrichment (g_hs>0 fraction, collision-terminals);
B. state/goal-distance distribution of the replay (goal-norm 1.99 vs 2.37);
C. terminal-event frequency (done 0.251 vs 0.221; collision-terminals are the
   A tail);
D. target-value distribution (mean -0.754 vs -0.677; frac>-0.05 3.8 vs 7.5%);
E. replay composition (which trajectories; subsumed by A-D).

STATUS OF D, E: D is NOT an independent control — targets are a deterministic
function of (state, g_hs, l, done) under the frozen target equation; E is
subsumed by A-D. The controlled factors are therefore A (collision content)
and B (state distribution); C is coupled to A (collision-terminals are the
positive tail) and is nearly matched (1.14x) so it is NOT separately
controlled in this study. This is predeclared; the report will not claim
C-level separation.

## 2. Hypotheses (predeclared; evaluated on the FULL metric pattern, IID primary)

- H1 (collision/hindsight content causal): the OFF replay works because it
  contains ~4.2x more collision-hindsight targets. Prediction: matching the
  collision content while keeping the ACTIVE state distribution reproduces the
  O/O outcome; reweighting OFF states to the ACTIVE distribution does not
  change the O/O outcome.
- H2 (state distribution causal): the OFF replay works because its states
  (closer to goal, faster) drive the effect. Prediction: the collision-content
  match alone does NOT reproduce O/O; the OFF content with ACTIVE-like states
  does NOT reproduce O/O.
- H3 (both required): neither single-factor match reproduces O/O; both are
  needed.
- H4 (residual IID fs from the online S5 channel): the S5-region online
  adaptation stream pushes the head away from the IID mapping, causing the
  residual. PRE-ANALYSIS (A2) already shows the IID drift is replay-driven and
  the S5 stream is flat across rounds; a training-free no-online control is
  impossible without changing the fixed 1:1 online/replay protocol, so H4 is
  tested INDIRECTLY: the two ablations share the identical OFF online stream
  with O/O, so any difference between ablation and O/O is attributed to the
  replay, and any replay-only reproduction of the residual bounds H4.

## 3. The two minimum ablations (only these two are trained)

All hyperparameters, architecture, schedule, seeds, threshold, target
equation, hindsight construction, evaluation harness: IDENTICAL to O/O
(65-param head, SGD lr 0.002 mom 0 clip 1.0, lambda 1e-3, 1:1 online/replay,
batch 200, 3x45k steps, seed 21, recovery OFF online, threshold -0.05, eval
seeds 23/24/25, recovery ACTIVE at eval).

### Cell E/O — "collision-content match, ACTIVE states"
- What changes: the REPLAY ONLY. A new 2M replay is built from the ACTIVE
  sources (diag_iid_s21.pt + diag_iid_s22.pt, recovery-active) in which the
  g_hs>0 fraction is raised to the OFF level (0.2227%) by including ALL
  positive-hindsight tuples of the pool and subsampling the negative tuples
  (deterministic seed 0, same tuple rule, same schema, same cyclic walk).
- What remains fixed: online stream (recovery OFF, S5 region, seed 21), all
  training/eval settings; states come from recovery-ACTIVE trajectories.
- Why this isolates A: vs O/O — same collision content, different states
  (ACTIVE-like); vs A/O — same ACTIVE states, collision content raised to OFF
  level. Online identical in all three.
- Supports H1 if E/O IID fs <= 2x O/O (<= 0.81%) with S5 fs <= 0.50%.
- Falsifies H1 (supports H2) if E/O IID fs >= 0.5 x A/O (>= 0.84%) i.e. the
  ACTIVE state/bulk-target distribution alone is decisive.

### Cell M/O — "state-distribution match, OFF content"
- What changes: the REPLAY ONLY. A new 2M replay is built from the OFF
  sources (diag_iid_s21_off.pt + diag_iid_s22_off.pt) subsampled so that the
  s_old goal-norm distribution matches the ACTIVE replay's goal-norm
  histogram (20 quantile bins, deterministic seed 0, rejection sampling;
  tolerance predeclared below). Target content per tuple unchanged.
- What remains fixed: online stream and all settings as in O/O; targets
  unchanged (OFF content).
- Why this isolates B: vs O/O — same OFF content, states reweighted to the
  ACTIVE distribution; vs A/O — different content, same state distribution
  (approximately).
- Supports H1 (states irrelevant) if M/O IID fs <= 2x O/O (<= 0.81%).
- Supports H2 if M/O IID fs >= 2x O/O (>= 0.81%) — the ACTIVE-like state
  distribution raises fs back toward A/O even with OFF content.

### Decision rules (predeclared; IID fs pooled; secondary checks on the full
pattern incl. S5, activation, AUC, collision)
- E/O low AND M/O low  -> H1 (collision content dominant; states irrelevant).
- E/O high AND M/O low -> H2b variant: ACTIVE states + OFF content is fine
  (states not causal) but content match from the ACTIVE pool is insufficient
  -> the bulk target/state difference beyond collision content matters.
- E/O low AND M/O high -> H2a: states matter even with OFF content.
- E/O high AND M/O high -> H3 (interaction).
- The residual question (0.404 vs 0.060): if E/O lands near O/O, the residual
  is reproduced with ACTIVE states + enriched content -> content-driven
  (H4 rejected). If E/O lands near A/O, the residual is state/bulk-target
  driven -> the pre-analysis A2 drift explanation is confirmed (H2).

## 4. Fixed conditions (all cells, identical to O/O)
- RA arch Linear(19,64)-Tanh-Linear(64,64)-Tanh-Linear(64,1)-Tanh from the
  canonical checkpoint (sha 4aeb832f9ae0d484...); head-only (65 params),
  backbone bitwise-verified; SGD lr 0.002 mom 0 clip 1.0; lambda 1e-3;
  gamma 0.999999; hindsight 10; weight_end 0.0; batch 200; update every 20
  env steps after queue warm-up; 3x45,000-step rounds resuming from the
  previous round; process seed 21 every round; difficulty 2, friction
  [-0.2,1.25], S5 goal range U[9,11] for online rollouts; RECOVERY_OFF=1
  (switch evaluated, never executes) in training rollouts; threshold -0.05;
  eval harness d1_eval_run.py ARM=C, train RA: False, seeds 23/24/25, 420 s
  wall cap, recovery ACTIVE at eval. No other variable differs.

## 5. Changing variables (exactly one replay per new cell, see Section 3)
Run tags:
- E/O: d1_eo_l1e-3_s21  (REPLAY_PATH=replay_iid_2m_enriched.pt, RECOVERY_OFF=1)
- M/O: d1_mo_l1e-3_s21  (REPLAY_PATH=replay_iid_2m_goalmatch.pt, RECOVERY_OFF=1)

## 6. Adaptation seeds and held-out test seeds
- Adaptation data: seeds 21/22 only (ACTIVE diag for E/O, OFF diag for M/O);
  process seed 21 for training. Held-out eval seeds 23/24/25 SEALED: never in
  replay sources, tuple construction, fitting, checkpoint selection, probes,
  debugging, or any tuning decision (asserted in code; both new replay
  manifests record sources with SHA).

## 7. Exact replay datasets (new; built by scripts_smoke/d1_content_build.py,
   extending the memory-safe gather build; same tuple rule, same schema
   (s_old, s_new, l, g_hs, done, order), same cyclic-walk training semantics)
- replay_iid_2m_enriched.pt (E/O): sources diag_iid_s21.pt + diag_iid_s22.pt;
  target g_hs>0 fraction = 0.2227% (the OFF level, measured on the OFF replay);
  construction: positive-hindsight pool tuples (g_hs > 0) subsampled
  deterministically (seed 0) to exactly N_pos = round(2,000,000 x 0.2227%)
  and negative tuples (g_hs <= 0) subsampled deterministically (seed 0) to
  N - N_pos; random row order fixed by seed 0; sha recorded in manifest.
- replay_iid_2m_goalmatch.pt (M/O): sources diag_iid_s21_off.pt +
  diag_iid_s22_off.pt; goal-norm (s_old[:,6:8] norm) histogram matched to the
  ACTIVE replay's histogram (20 quantile bins over the union range) by
  seed-0 deterministic rejection sampling, N=2,000,000; sha recorded.
  TOLERANCE: |mean_goal - mean_ACTIVE| <= 0.10 m and |q50_goal - q50_ACTIVE|
  <= 0.15 m and max bin-wise |frac - frac_ACTIVE| <= 1.5 pp (checked at build).

  BUILD AMENDMENT (pre-training, 2026-08-16, documented at first build
  attempt): the exact ACTIVE histogram match is INFEASIBLE with OFF-sourced
  tuples. ACTIVE bin 0 ([0.000, 0.388] m) holds 43.36% of ACTIVE replay mass
  (goal-reached frames); the OFF pool (174,455,000 tuples) contains only 9
  tuples in that bin: recovery-OFF deployment never produces goal-reached
  states. Measured OFF pool histogram: bin 0 0.00%, bin 1 [0.388, 0.776] m
  51.91%, bins 2-19 1.66-4.05%; ACTIVE: bin 0 43.36%, bin 1 7.19%, bins 2-19
  0.85-4.32%. The infeasibility is itself a pre-training finding: the OFF
  pool cannot express ACTIVE's near-goal mass, i.e. the state distributions
  differ fundamentally (OFF over-represents the 0.39-0.78 m band and the far
  tail; it has no goal-reached states). AMENDED CONSTRUCTION: bin-0 target
  mass is set to 0 and ACTIVE's conditional goal-norm distribution given
  goal-norm > 0.388 m (bins 1-19, renormalized) is matched exactly by
  per-bin stratified seed-0 subsampling; all bins checked for pool supply at
  build. AMENDED TOLERANCE: max bin-wise |frac - target_frac| <= 1.5 pp for
  bins 1-19, bin-0 frac = 0, |mean - mean_amended_target| <= 0.10 m and
  |q50 - q50_amended_target| <= 0.15 m, where the amended target is the
  ACTIVE conditional distribution; the ACTIVE pool histogram, the OFF pool
  histogram, and the bin-0 counts are recorded in the manifest as
  feasibility evidence. The report MUST state this infeasibility explicitly.
  INTERPRETATION CHANGE: M/O now tests H2 over the feasible support only; the
  bin-0 (near-goal) factor is resolved jointly by E/O vs M/O (E/O contains
  bin-0 mass, M/O cannot).

## 8. Training schedule / failure criteria
- Same as O/O: 3 rounds x 45,000 steps, resume-from-last-round, canonical SHA
  verified before/after every round, NaN/Inf triggers rollback+rerun of the
  affected round (infrastructure only). Manifests record replay_path,
  replay_sha, recovery_off, per-round losses/probe/head_delta.
- If a manifest's source labels are inconsistent with the cell definition,
  the cell is re-run from round 1.

### 8b. Accepted evaluation depth (amendment, 2026-08-16, post-training infra
documentation; does NOT change any predeclared scientific condition)
- The accepted evaluation depth for this study is the 420 s SIGTERM-save
  depth produced by the documented wrapper invocation
  (`timeout 420 python d1_eval_run.py ...`), in which the eval script's
  SIGTERM handler (d1_eval_run.py:161-163) saves the complete DIAG artifact
  and exits; `timeout` returns 124 by design. This is byte-identical to the
  protocol that produced the ENTIRE accepted Phase-2F and 2x2 corpus
  (60+ artifacts); no eval in the project has ever completed the natural
  540,000-step bound.
- Hardware limitation (recorded, verified by measurement): the natural
  evaluation bound of play() is 300 x max_episode_length = 300 x 1800 =
  540,000 steps (dt 0.005 s, episode_length_s 9 s). DIAG accumulates
  ~45 KB/step in RAM (measured: 883,535,388 B at 19,634 steps in a 20-min
  probe; 312 MB at 6,801 steps at 420 s), i.e. ~24 GB at the natural bound
  plus a second ~24 GB stacked copy at torch.save, against 15 GB total RAM
  (~11 GB available). OOM is therefore guaranteed at ~245k steps (~4 h), and
  the save itself would OOM. A larger wrapper timeout CANNOT produce a
  complete natural-end artifact with the frozen eval code; it would produce
  a crash with no artifact. The 420 s depth is the maximum reliably
  collectable depth and is corpus-consistent. Measured step rate ~16.8
  steps/s (1000 envs).
- The 12 study artifacts (6 EO + 6 MO) were all produced with this exact
  420 s protocol; the earlier short EO_iid_s23 artifact (8,522 dones, slow
  window) was re-collected (15,707 dones) and the short artifact preserved
  as EO_iid_s23_short_backup.pt. Both replay artifacts and the canonical RA
  (4aeb832f9ae0d484) were SHA-verified before/after every training round
  and eval batch.

## 9. Metrics (identical to the accepted studies; per-seed AND pooled,
   mean +/- std across seeds 23/24/25)
- IID and S5: fs (primary), collision, reach, timeout, AUC(v_last|coll vs
  rest), decision-boundary AUC (v_last in [-0.20,+0.10]), cut/reach delta vs
  CTRL, episodic + per-step activation, failed-recovery, per-step miss rate
  at the switch, collision steps above threshold, P(collision | v_pred bin)
  on the fixed bins, fs near threshold.
- Mechanistic: replay target distribution (g_hs>0 fraction, collision-terminal
  fraction, frozen-head target mean/frac>-0.05), value mean/std (probe),
  fraction below/above threshold, head parameter delta, online/replay loss,
  grad norm, NaN/Inf count, state/goal-distance distribution of the replay.

## 10. Implementation gate (before any long training)
1. scripts_smoke/d1_content_build.py implements ONLY the two new replay
   constructions (Section 7); d1_replay_build.py, d1_adapt_run.py,
   d1_eval_run.py, testbed.py, all canonical ABS files UNTOUCHED.
2. New unit tests T13 (enriched build: deterministic; g_hs>0 fraction in
   [0.20%, 0.25%]; sources 21/22 ACTIVE-only; sha recorded; schema identical)
   and T14 (goalmatch build: deterministic; tolerance of Section 7 met;
   sources 21/22 OFF-only; sha recorded); full suite re-run (105 existing +
   new) with 0 deferred.
3. Frozen artifact SHAs verified (canonical 4aeb832f9ae0d484, agile 5cdcc780,
   recovery ce9aab32, testbed.py 8d12872a); git clean at 9b95329; target
   equation/hindsight/head-65 asserted bitwise (existing T1-T3).
4. Seed isolation: both new replay manifests list 21/22-only sources; eval
   seeds 23/24/25 absent from all training/build scripts.
5. Tiny SANITY=1 runs (2000 steps) for E/O (d1_eo_sanity) and M/O
   (d1_mo_sanity): finite losses, canonical intact, manifest labels correct.
6. STOP and verify before the full runs.

## 11. Anti-leakage rules
- The spec is frozen BEFORE replay construction, training, or evals. No eval
  result (23/24/25) is inspected before BOTH new cells complete all 6
  training rounds AND all 12 eval runs. No ablation is added, removed, or
  re-weighted based on interim results. Interpretation follows Section 3's
  decision rules only.

## 12. Required final report (docs/OFF_REPLAY_CONTENT_ATTRIBUTION_RESULTS.md)
Answer: (1) why does OFF replay work; (2) which replay-content factor is
dominant (A vs B vs interaction); (3) is the residual IID degradation caused
by replay content or online S5 adaptation; (4) does OFF/OFF have a principled
interpretation; (5) what part of the original ABS RA failure is now causally
explained; (6) what remains unexplained; (7) is there now a minimal,
defensible final method worth validating across additional shifts. Separate
FACT / RESULT / CAUSAL INFERENCE / ALTERNATIVE EXPLANATION; include full
2-cell tables + per-seed mean +/- std + the analytic pre-analysis (A1-A3).
End with exactly: Original ABS limitation / Observed failure / Failed naive
adaptation / Causal diagnosis / Controlled interventions / Current best method
/ Remaining limitation / Next experiment. STOP after the report.