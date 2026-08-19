# RECOVERY_OFF_TARGET_ISOLATION_SPEC.md

Target-source isolation study. PREDECLARED on 2026-08-15, before any data
collection or training for the D1-OFF arm. This document locks every quantity;
no result inspection occurred before this spec was written.

Status: previous D1/D2 experiment (docs/ONLINE_RA_EXPERIMENT_SPEC.md,
docs/ONLINE_RA_RESULTS.md) is FINAL and treated as a fixed result. Its frozen
artifacts, thresholds, and evaluation files are reused only as predeclared below.

---

## 1. Hypothesis

The failure of D1 (head-only online RA adaptation; S5 false-safe not reduced,
IID false-safe catastrophic 0.060% -> 2.511%) was caused primarily by the
**supervision/target distribution**, specifically that the adaptation targets
were generated from **recovery-ACTIVE deployment rollouts**. In those rollouts
the canonical RA's own interventions prevented most collisions from ever
appearing, so the hindsight targets overwhelmingly say "no collision, value -1"
(measured: 99.94% of the 2M replay tuples, mean g_hs = -0.9988), teaching the
adapted head a shifted safety/value mapping that improves global AUC while
emptying the decision region around the fixed switch threshold v = -0.05.

Formal claim: with adaptation targets generated from **recovery-OFF
(agile-only) trajectories** — same algorithm, same head, same optimizer, same
lambda, same schedule — the same head should learn a value function whose
decision region is not empty and whose safety behavior on S5 and IID is not
degraded. The head is NOT the binding constraint.

## 2. Null hypothesis

D1-OFF does not improve over D1-ACTIVE on the predeclared primary criteria
(Section 14): the failure is then independent of the trajectory source used to
generate targets, and target/distribution mismatch is falsified as the primary
causal mechanism (capacity/objective mismatch remains to be investigated).

## 3. Causal variable (the ONLY change)

**Trajectory source used to construct adaptation targets**:

| channel | D1-ACTIVE (arm B) | D1-OFF (arm C) |
|---|---|---|
| online adaptation rollouts (S5 region, seed 21) | recovery ACTIVE (official switch executes recovery) | recovery OFF (switch evaluated, never acts; agile policy always executes) |
| replay buffer (IID, seeds 21/22) | existing `replay_iid_2m.pt` (recovery-active sources, sha 30026371b88bf701) | NEW `replay_iid_2m_off.pt` (recovery-OFF sources, seeds 21/22 only) |

In D1-OFF the recovery switch is still **evaluated** at every step (v_pred
computed, recovery flag computed and logged) — only its EXECUTION is disabled.
The hindsight/TD target equation is untouched (Section 6).

## 4. Quantities held constant (both arms, identical)

- official RA architecture: `nn.Sequential(Linear(19,64), Tanh, Linear(64,64), Tanh, Linear(64,1), Tanh)` loaded from the canonical offline checkpoint;
- trainable set: head (layer 4) only, exactly 65 parameters; layers 0/2 frozen and asserted bitwise equal to canonical;
- optimizer: SGD lr 0.002, momentum 0; grad clip 1.0;
- lambda = 1e-3 (L2 toward canonical head weights, applied to replay loss);
- gamma = 0.999999; hindsight = 10; weight_end = 0.0; batch 200;
- update cadence: every 20 env steps, first update after queue warm-up (i > queue_len), per official testbed logic;
- ratio online/replay = 1:1 (one 200-tuple replay batch per online batch);
- schedule: 3 rounds x 45,000 env steps; round r resumes from round r-1 final checkpoint (spec of the previous experiment, section 2.7 semantics);
- rollout configuration: difficulty = 2; friction range [-0.2, 1.25]; obstacle sampling per reset (`sample_obstacle_test`); S5 goal range U[9,11] for adaptation online rollouts;
- recovery switch threshold: v_pred > -0.05 (twist_eps unchanged);
- recovery policy, agile policy, rewards, environment, baseline: untouched (SHA-guarded);
- process-level seeding of the official play(): seed 21 for all adaptation runs (same as previous experiment).

## 5. Adaptation data source

- D1-ACTIVE: existing replay `data_s5_diag/replay_iid_2m.pt` (sha 30026371b88bf701; 2M tuples, recovery-active IID rollouts of seeds 21/22) and online rollouts (S5, recovery active).
- D1-OFF: new replay `data_s5_diag/replay_iid_2m_off.pt` built with the EXACT same procedure (deterministic subset seed 0, 2M tuples, cyclic walk) from NEW recovery-OFF IID diagnostic rollouts of seeds 21/22 (`diag_iid_s21_off.pt`, `diag_iid_s22_off.pt`), plus online rollouts (S5, recovery OFF).
- New recovery-OFF diagnostic rollouts are also collected on the S5 domain for the diagnostic control (Section 11): `diag_s5_s21_off.pt`, `diag_s5_s22_off.pt`. They are NOT used in training (replay stays IID, matching arm B).

## 6. Target-generation procedure (unchanged, official)

Trajectory -> terminal outcome -> hindsight target -> TD target -> tuple:

1. rollout step produces: pre-step RA obs `s = ra_obs[t]`; collision outcome `gs = collision*2 - 1`; reach factor `ls = tanh(log2(norm(obs[:,10:12])/0.65 + 1e-8))`; done flag `dones`.
2. hindsight: `g_hs = 1 - (u - s)*2/hindsight` for steps within `hindsight` steps before a collision terminal, else `-1` (official testbed.py:513-528, refactor `hindsight_per_env`, bitwise-verified by test T4).
3. TD target (official testbed.py:540-545): `gamma*max(g_hs_next, min(l, V(s_new))) + (1-gamma)*max(l, g_hs_next)`; loss `100*mean(square(V(s_old) - target) * (1 + weight_end*done))`, weight_end = 0.
4. tuple = (s_old = ra_obs[t], s_new = ra_obs[t+1], l, g_hs at t+1, done at t+1).

The hindsight refactor is verified bitwise against a verbatim transcription of
testbed.py:513-528 (test_d1_units.py T4); the TD target refactor is verified
against testbed.py:540-545 (T3). These tests are re-run unchanged in this
study's test gate (Section 16). NO new label, NO oracle danger, NO future
information beyond the official rule.

## 7. Seeds

- Adaptation / replay / fitting / probes: 21 and 22 only (21 = training seed, 21/22 = replay and diagnostic sources, matching the previous experiment).
- Held-out evaluation: 23/24/25, SEALED. They never enter replay, target construction, checkpoint selection, debugging, or fitting (anti-leakage, Section 15).

## 8. Training schedule

Three rounds of 45,000 env steps each, one process per round, resuming the
round-1-start canonical head from the previous round's final checkpoint. Every
artifact SHA-verified before/after each round; canonical RA SHA verified after
every round (F3-style rollback machinery unchanged).

## 9. Lambda

lambda = 1e-3 for both arms. The D1-ACTIVE arm is the previous experiment's
"arm C" exactly (λ=1e-3, tag d1_l1e-3_s21). No second lambda is run.

## 10. Replay ratio

1:1. One 200-tuple online batch + one 200-tuple replay batch per update;
replay walk scans rows cyclically from a deterministic 2M subset (RNG seed 0,
rows in random order, `order = arange(2M)`).

## 11. Evaluation protocol

All eval arms use the SAME protocol as the previous experiment (d1_eval_run.py:
per-step diag logging, 420 s wall cap per run, recovery ACTIVE during eval —
the adapted heads are DEPLOYED with the switch working normally).

Arms (per-seed files `data_s5_diag/eval/{ARM}_{shift}_s{seed}.pt`, seeds 23/24/25,
shifts `iid` and `s5_goal_distance`):

| arm | definition | source |
|---|---|---|
| A | frozen canonical RA, no adaptation | EXISTING eval files (predeclared reuse) |
| B | D1-ACTIVE head (λ=1e-3, 3 rounds) | EXISTING eval files of the previous arm C (predeclared reuse, same ckpt sha) |
| C | D1-OFF head (λ=1e-3, 3 rounds, NEW) | NEW eval runs with the OFF round-3 checkpoint |
| CTRL | no-RA reference (constant net) | EXISTING eval files (predeclared reuse) |

Diagnostic control (Section 11a) additionally uses the NEW recovery-OFF diag
files of seeds 21/22.

### 11a. Diagnostic control: frozen RA evaluated on recovery-OFF data

Computed from `diag_{iid,s5}_s{21,22}_off.pt` (frozen canonical RA value
function recorded on recovery-OFF rollouts): hypothetical-switch metrics
(per-step fraction of collision steps with v_pred > -0.05; episodic fs/act
sweeps) compared against the same quantities from the EXISTING recovery-ACTIVE
diag files of seeds 21/22. This is analysis-only, no training. It tells us
whether the recovery-OFF state distribution itself degrades the frozen value
function before adaptation. It is NOT arm C.

## 12. Primary metrics (all per-seed AND pooled; mean +/- std reported)

On each eval arm x shift (pooled and per seed 23/24/25):

- episodic outcome rates: collision %, reach %, timeout %;
- false-safe rate (episodic: collision, no recovery activation);
- AUC(v_last | collision vs rest), overall; decision-boundary AUC = same
  statistic restricted to episodes with v_last in [-0.20, +0.10];
- collision cut vs CTRL (percentage points);
- reach delta vs CTRL (percentage points);
- recovery activation (episodic % and per-step %);
- recovery success: episodic activation ending reach (saved), failed-recovery
  episodes (collision with activation);
- unnecessary recovery (reach with activation);
- per-step decision-boundary metrics: fraction of collision STEPS with
  v_pred <= -0.05 (per-step miss rate at the switch; the unsafe-side fraction);
  P(collision | v_pred bin) with the fixed bins
  [-1,-0.3), [-0.3,-0.15), [-0.15,-0.10), [-0.10,-0.07), [-0.07,-0.05),
  [-0.05,-0.03), [-0.03,-0.01), [-0.01,0.01), [0.01,0.05), [0.05,0.10),
  [0.10,0.30), [0.30,1.0);
- false-safe rate near threshold: fs episodes whose episode-max v lies in
  (-0.05, +0.10];
- IID preservation: the IID columns of everything above (fs, AUC, cut, reach,
  activation).

## 13. Success criteria (D1-OFF vs D1-ACTIVE; primary result)

Predeclared absolute thresholds (reused from the previous experiment where they
exist), evaluated on pooled seeds 23/24/25:

| # | criterion | threshold |
|---|---|---|
| C1 | S5 false-safe (arm C) | <= 0.50% |
| C2 | IID false-safe (arm C) | <= 0.08% |
| C3 | S5 collision cut (arm C) | >= -6.5 pp (midway between arm A -8.60 and arm B -5.51; i.e., non-degraded and improved) |
| C4 | S5 reach delta (arm C) | >= -8.5 pp |
| C5 | IID reach delta (arm C) | >= -1.5 pp |

D1-OFF SUCCEEDS iff C1-C5 all hold.
D1-OFF additionally must not regress vs D1-ACTIVE on: S5 AUC (>= 0.80, arm A's
0.643 was the predeclared F9 bar), IID AUC (>= 0.85).

Mechanism/process metrics (REPORTED, not gating): S5 collision-step
above-threshold fraction (arm B 17.9%, arm A 7-11%; target: arm C >= arm B +
10 pp), IID episodic activation (arm B 24.2%, arm A 53.5%; target: arm C >=
40%), IID collision rate (arm B 14.45%, arm A 5.10%; target: arm C <= 10%),
head trajectory stats (head_delta, losses, grad norms, probe outputs).

## 14. Failure criteria

- If arm C fails any of C1-C5, the target-source hypothesis is FALSIFIED for
  that criterion; report honestly (this result is the experiment's possible
  outcome, not a bug).
- Infrastructure failures (NaN/Inf in head params, timeouts, hardware): the
  predeclared recovery is used (F3-style rollback from the canonical backup,
  re-run of the affected round from the last verified round checkpoint).
  These do NOT change the protocol. rc=124 from `timeout 420` is benign.
- If the OFF replay source has fewer than 2M tuples, both arms' replay counts
  are capped to the minimum of the two (documented), preserving comparability.

## 15. Anti-leakage rules

- Seeds 23/24/25 NEVER enter: replay sources, tuple construction, target
  construction, checkpoint selection, probe sets, fitting, debugging, or
  hyperparameter choice. Asserted in code (source-file name checks, manifest
  contents, replay manifest listing sources with SHA).
- Probe sets for output-distribution checks come only from
  `diag_iid_s21.pt` / `diag_s5_s21.pt` (unchanged).
- All hyperparameters are fixed by this spec BEFORE any collection/training;
  no result of arm C is inspected before the three training rounds and all
  eval runs complete.
- The analysis script runs last and reads only eval (23/24/25), replay
  manifests, OFF diag (21/22), and checkpoints.

## 16. Implementation gate (before any long training)

1. audit the existing D1 implementation (d1_adapt_run.py, d1_replay_build.py,
   s5_diag_run.py, d1_eval_run.py, d1_common.py) — DONE in preparation of this
   spec: the recovery decision is a single line
   `recovery = (v_pred > -twist_eps).squeeze(-1)`; the minimal change is to
   force `recovery = zeros(...)` there (switch evaluated, execution disabled);
2. minimal changes: (a) s5_diag_run.py: env var RECOVERY_OFF=1 forces recovery
   off; (b) d1_replay_build.py: env-var sources/output for the OFF replay;
   (c) d1_adapt_run.py: env var RECOVERY_OFF=1 forces recovery off in online
   rollouts; manifest records `recovery_off` flag; no other behavior change;
   (d) d1_eval_run.py: NO change (new head loaded via EVAL_RA_OVERRIDE);
3. unit tests (test_d1_units.py, extended): target equation bitwise-unchanged
   (existing T3/T4 rerun); trainable set = 65 params (T1 rerun); recovery-off
   patch applied to the official play() source yields recovery all-False while
   v_pred still computed (new T9); OFF replay has identical schema and a
   materially higher g_hs>0 fraction than the ACTIVE replay (new T10);
   sources asserted s21/s22-only (new T11); frozen artifact SHAs verified
   (T2 rerun);
4. verify frozen artifact SHAs (canonical 4aeb832f..., agile 5cdcc780...,
   recovery ce9aab320504...);
5. tiny non-scientific sanity run: SANITY=1, RECOVERY_OFF=1, 2000 steps,
   tag d1_off_sanity; finite losses, head_delta small, canonical intact;
6. STOP and verify before the full run.

## 17. Data-volume / condition matching

Reported for both conditions: number of trajectories (episodes), number of
tuples (replay total and sampled), goal-distance distribution (mean/std,
quantiles), collision rate, reach rate, timeout rate, episode length, state
distribution (ra_obs feature-block means/stds), RA input distribution
(v_pred mean/std/quantiles). Replay counts are balanced at exactly 2M by
deterministic subsampling (seed 0). The only intended difference is
recovery-active vs recovery-off trajectory generation.

## 18. Monitoring during training

NaN/Inf on head params (F3 rollback), gradient norm (mean/last per round),
head parameter delta from canonical (per round + trajectory), online/replay/L2
losses, target distribution (replay manifest g_hs>0 fraction; training-log
collision/false-safe prints), checkpoint integrity (SHA of every saved ckpt +
canonical after each round). Reported in the results doc.

## 19. Required final report (docs/RECOVERY_OFF_TARGET_ISOLATION_RESULTS.md)

Answer: (1) did D1-OFF outperform D1-ACTIVE? (2) did IID false-safe degradation
disappear? (3) did the decision boundary become safer? (4) did S5 false-safe
improve? (5) did collision/reach behavior improve? (6) did recovery activation
become more appropriate? (7) does the result support target/distribution
mismatch as the causal mechanism? (8) if not, which hypothesis was falsified?
(9) is head capacity still a plausible limitation? (10) strongest next research
direction. Separate FACT / RESULT / CAUSAL INFERENCE / ALTERNATIVE EXPLANATION.
End with the professor-level Problem / Failed intervention / Mechanistic
hypothesis / Causal experiment / Result / Scientific conclusion / Next step
summary. STOP after the report.