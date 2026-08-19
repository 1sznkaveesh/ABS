# ONLINE_RA_EXPERIMENT_SPEC.md — D1 (replay-regularized online RA adaptation) vs D2 (calibration control)

Version 2 (2026-08-14, design stage). Repo commit `9b95329`. All numbers in
this document are PREDECLARED before any implementation. Nothing is
implemented; no training; no new data collection yet.

Evidence base: docs/S5_FAILURE_ANALYSIS.md (verdict C: joint input-distribution
extrapolation with B as mechanism; AUC 0.883→0.640, far-goal band AUC 0.16–0.46,
false-safe 0.04%→0.92%). Frozen artifacts: agile seed-0 C3000 (SHA
`5cdcc780…`), trained RA (SHA `4aeb832f…`), recovery `recover_v4_twist.pt`.
These are IMMUTABLE: never modified, never overwritten, SHA-verified before and
after every run in this experiment.

---

## 1. Formal problem definition

### 1.1 Offline RA training distribution (FACT)

The offline RA was trained by the repo's official procedure (`testbed.py
--trainRA`, log `logs_smoke/ra_train_seed0_c3000.log`): on-policy rollouts of
the frozen agile policy at difficulty=1, friction μ=0.6 fixed, obstacles
resampled every 1000 steps, goal distance `commands.ranges.pos_1` U[6.0, 7.5] m
(body-frame), online TD queue (queue_len=1001), SGD lr=0.002 momentum 0, clip
1.0, update every 20 steps, batch 200, γ=0.999999, hindsight=10, loss
100·MSE on Bellman targets. The RA value net is
`Sequential(Linear(19,64), ReLU, Linear(64,64), ReLU, Linear(64,1), Tanh)`
(5,505 params).

### 1.2 Deployment distribution (FACT)

Eval procedure (`testbed.py --testRA`, protocol of Phase 2F): same env, but
test_ra mode — difficulty=2, obstacle sampling `sample_obstacle_test`, the RA
switch and twist-gradient recovery ACTIVE. Goal distance U[6.0, 7.5] m (IID) or
U[9.0, 11.0] m (S5 shift).

### 1.3 Source of distribution shift (FACT)

`commands.ranges.pos_1` is the goal-distance parameter, sampled per reset by
`_resample_commands` (`legged_robot_pos.py`). S5 sets it to [9.0, 11.0] m. The
RA goal-channel input (obs[:,10:12] body-frame goal vector, norm = distance to
goal) therefore leaves its training input support [0, 7.5] m.

### 1.4 RA input / output (FACT)

- Input: `ra_obs` = cat[base_lin_vel(3), base_ang_vel(3), goal_xy(2), rays(11)]
  (testbed.py:498).
- Output: scalar `v_pred = ra_vf(ra_obs) ∈ (−1, 1)` (Tanh head).
- Decision: `recovery = (v_pred > −0.05)`; recovery executes the twist-search
  + `recover_v4_twist.pt`.

### 1.5 Observed terminal recovery outcome (FACT)

- collision (contact forces near obstacle; `collision` flag, testbed.py:362–371),
- reach (distance_to_goal < 0.65 m),
- timeout (timer_left reaches 0, max_episode_length 450 steps = 9 s).
`gs = collision·2 − 1` (+1 collision, −1 otherwise); `ls = tanh(log2(d/0.65))`
with d = ‖goal_xy‖; done flags from `env.step`.

### 1.6 When the outcome becomes available (FACT)

- The terminal flag (collision/reach/timeout) is observed at the `env.step`
  that ends the episode — same iteration, no delay beyond the sim step.
- The hindsight softening of ζ (`g_hs`, last 10 frames before a collision
  terminal, ramp −1.0…0.8 with the terminal frame kept at 1.0) means the target
  for step t is FULLY determined only when the episode ends (≤ 10 steps later).
- Therefore an online tuple for step t is complete at episode end + 0..10 steps.
  Recorded per-tuple delay = (episode end − t). For replay tuples the delay is 0
  (outcomes known offline).

### 1.7 Valid online training tuple (FACT — all components observed, none invented)

```
(ra_obs[t], ra_obs[t+1], ls[t], gs[t+1], g_hs[t+1], done[t+1])
```
- `ra_obs[t]`, `ra_obs[t+1]`: simulator observations (never future/noisy-in-the-
  deployment-sense beyond the official obs noise).
- `ls[t] = tanh(log2(‖obs[t,10:12]‖/0.65 + 1e-8))` — official formula.
- `gs[t+1] = collision[t+1]·2 − 1`; `g_hs[t+1]` = hindsight-softened ζ (official
  ramp over the 10 frames before a collision terminal, terminal kept at 1.0).
- `done[t+1]` from `env.step`.
- Target (official): with `v_new = ra_vf(ra_obs[t+1])·(~done) + 1.0·done`,
  `V_target = γ·max(g_hs[t+1], min(ls[t], v_new)) + (1−γ)·max(ls[t], g_hs[t+1])`,
  γ = 0.999999; loss = 100·MSE(vs_old − V_target).

### 1.8 Why OOD extrapolation produces the observed failure (HYPOTHESIS — supported by S5_FAILURE_ANALYSIS Addendum 2)

Under S5, goal distance leaves [0, 7.5] m and the robot's state distribution
moves to OOD regions of the joint input (speed × ray × goal); the value net
was trained only on in-support states and its input→value map extrapolates
there: v_pred is inflated (matched-cell Δ up to +0.40), the collision ordering
inverts (AUC 0.16–0.46 where collisions occur), so the fixed switch −0.05
misses dangerous states (false-safe ×23) and over-engages recovery (RA-on@coll
37.1%→23.4%).

### 1.9 Labels: DESIGN ASSUMPTION

The RA target is a TD bootstrap of the RA's own value plus observed terminal
outcomes — NO oracle labels (no privileged future states, no ground-truth
"danger" labels, no test-region information). The hindsight window (10 steps)
is the official mechanism and is the ONLY future information used. The D1
target rule is byte-for-byte the official rule (§1.7); only the parameter
update and data mix change.

---

## 2. D1 — replay-regularized online RA adaptation (exact definition)

### 2.1 Trainable / frozen split

- **Trainable:** the RA HEAD only — the final `Linear(64,1)` (65 params:
  64 weights + 1 bias). `requires_grad = True` only on that layer.
- **Frozen:** RA backbone (`Linear(19,64)`, `Linear(64,64)`; 5,440 params),
  agile policy, recovery policy, switch rule, twist search, env, rewards,
  RA observation construction.
- **Justification (pre-declared, not assumed optimal):** S5_FAILURE_ANALYSIS
  Addendum 2 shows v_pred remains semantically keyed to the right covariates
  (within-bin r(v,speed) up to −0.86, r(v,ray_min) up to −0.87) but with the
  wrong scale/ordering at OOD states. The minimal change consistent with the
  evidence is a re-mapping of the existing 64-dim features to the scalar value
  (head), which is the smallest trainable set (65 params), cheapest to
  regularize toward the offline prior, and structurally unable to corrupt the
  feature semantics that the IID behavior depends on. If the experiment shows
  head-only adaptation cannot recover the ordering (see failure modes F1/F9),
  THAT is a finding of the experiment, not a mid-experiment design change.

### 2.2 Replay buffer contents

- **Source:** IID (source-distribution) deployment rollouts ONLY — the existing
  diagnostic tensors `data_s5_diag/diag_iid_s{21,22}.pt` (per-step ra_obs,
  collision, goal_dist, dones). Seed-23 tensors are NEVER part of any buffer.
- **Targets:** reconstructed offline by the EXACT official rule (§1.7),
  including hindsight g_hs per episode (verified against testbed.py:513–528;
  norms equal: ‖goal_xy‖ ≡ ‖position_targets − root‖ because rotation
  preserves norm).
- **Size:** pre-declared 2,000,000 tuples, subsampled uniformly from the two
  seeds with a fixed RNG seed (deterministic, reproducible).
- **Composition note (FACT, pre-declared):** these rollouts ran with the
  recovery ACTIVE (deployment-like IID), whereas the original training data was
  difficulty-1 agile-only rollouts. The replay buffer is chosen to preserve the
  DEPLOYMENT IID behavior (what the eval measures), not the training-data
  distribution; this is deliberate and stated as a deviation from a literal
  "original offline dataset" replay.
- **Freshness:** buffer is STATIC (never updated online). It is a prior-
  preserving anchor only.

### 2.3 Offline/online data ratio

**1 : 1 per update.** Each update step consumes batch 200 online (official
queue, official cadence) + batch 200 replayed (uniform sample, without
replacement within each 2M-tuple epoch). Pre-declared; not tuned.

### 2.4 Adaptation frequency

Online, at the official cadence: update every 20 env steps after queue warm-up
(i > queue_len = 1001). One adaptation round = 45,000 env steps (≈ one quarter
of the official training horizon). Total schedule: **3 rounds = 135,000 env
steps**, matching the official training horizon exactly. Rounds are evaluated
at their natural midpoints with a checkpoint each (§2.7).

### 2.5 Learning rate and optimization

- SGD lr=0.002, momentum 0.0 (official optimizer values), `clip_grad_norm_(1.0)`
  (official), optimizer touches ONLY head params.
- No LR schedule (official procedure has none).

### 2.6 Regularization toward the offline model

- **L2 trust-region penalty on the head toward the frozen offline head:**
  `L = 100·MSE_online + 100·MSE_replay + λ·‖θ_head − θ_head⁰‖²` with
  **λ = 1e-3 pre-declared** (primary arm).
- Justification: head weights are ~N(0, 1/64) (scale ~0.1); the 100·MSE
  gradients are O(10) per sample; λ=1e-3 makes the regularization gradient
  ~2e-4·‖Δθ‖ — a weak continuous anchor (trust region), not a hard constraint.
  It prevents unbounded head drift while allowing the re-mapping the evidence
  calls for.
- A secondary pre-declared sensitivity arm runs λ = 1e-2 (same protocol,
  reported separately, NOT selected post-hoc; no test feedback).

### 2.7 Checkpointing and rollback

- Checkpoints: after each round, save `exported/RA_adapt/<run>_round{r}_head.pt`
  (head only) + `..._full.pt` (full net) + a JSON manifest (step count, online
  loss, replay loss, standard values init/die/turn, false-safe on the round's
  own queue, λ, SHAs of frozen artifacts). Canonical RA path is NEVER written.
- Rollback: on NaN/Inf loss or divergence (failure modes F3), STOP the run,
  restore the canonical RA (SHA-verify `4aeb832f…`), report failure. Crash
  recovery: re-start the round from the previous round's checkpoint (fresh
  queue warm-up; rounds are deterministic given the seed).
- Every D1/D2 run: canonical RA SHA verified before and after; git clean check.

---

## 3. D2 — calibration-layer control (exact definition)

Purpose: answer "can simple output calibration solve the failure?" The RA
representation (backbone AND head) is FROZEN; only the OUTPUT mapping or switch
threshold may change. No gradient ever touches ra_vf parameters.

- **D2a (threshold-only):** fit switch threshold τ on the internal calibration
  split (seed-21/22 S5 rollouts, §4) to minimize false-safe under the
  pre-declared budget false-recovery ≤ 30% (see §7); inject
  `recovery = (v_pred > τ)` via the source-re-exec wrapper (same technique as
  `scripts_smoke/s5_diag_run.py`; testbed.py untouched).
- **D2b (isotonic calibration, primary D2):** fit a monotone map
  g: v_pred → P̂(collision) by isotonic regression on the same calibration
  split; inject `recovery = (g(v_pred) > p_thr)` with p_thr pre-declared at
  **0.20** (the false-safe target). Monotone by construction — it cannot fix a
  broken ordering, which is exactly the falsifiable prediction from the S5
  diagnosis (AUC 0.16–0.46 far-goal band ⇒ expect D2 to fail there).

Both D2 variants: fitted ONLY on seeds 21/22 (never 23), fitted ONCE before
evaluation, no re-fitting on test.

---

## 4. Distribution-shift experiment (regions and protocol)

### 4.1 Regions (pre-declared)

| region | goal distance | seeds | role |
|---|---|---|---|
| TRAINING SUPPORT | U[6.0, 7.5] m | — | RA trained here; IID behavior to preserve |
| SHIFT / ADAPTATION REGION | U[9.0, 11.0] m | 21, 22 | D1 online rollouts; D2 calibration fit; internal validation (every 10th rollout held out for diagnostics only) |
| HELD-OUT TEST REGION | U[9.0, 11.0] m | 23, 24, 25 | FINAL evaluation only — never touched by adaptation, calibration, checkpoint selection, or any tuning |

IID forgetting test: U[6.0, 7.5] m, seeds 23/24/25 (same held-out streams).

### 4.2 Protocol (identical for every arm)

Same as Phase 2F: `shift_eval_run.py`-style, 1000 envs, headless,
`--load_run=08_12_12-57-10_baseline_agile_seed0 --checkpoint=3000 --testRA`,
`SHIFT=iid|s5_goal_distance`, `EVAL_SEED=21..25`, timeout 420, ≥15k episodes
per run; control arm (constant −1 net) re-run per seed as reference. Frozen
agile + recovery policies throughout. Rewards, ABS controller, env code
UNCHANGED.

---

## 5. Online supervision (exact timing, no invented labels)

| quantity | source | available at |
|---|---|---|
| ra_obs[t] | sim obs (official) | step t |
| done[t+1] | env.step | step t+1 |
| gs[t+1] | collision[t+1]·2−1 | step t+1 (terminal step) |
| ls[t] | ‖goal_xy‖ formula | step t |
| g_hs[t+1] | hindsight ramp over 10 frames | episode end (≤ 10 steps after terminal) |
| V_target | official Bellman (γ=0.999999) | episode end + 0..10 steps |

Per-tuple delay = (episode end − t), RECORDED for every online tuple and
reported in the manifest. No oracle, no future rollout reuse, no privileged
information beyond the official hindsight window. Replay tuples: delay 0,
targets precomputed offline by the same rule.

---

## 6. Comparison arms (everything else identical)

| arm | RA params | change | evaluates |
|---|---|---|---|
| A. Frozen offline RA | frozen | none | current state (baseline; canonical SHA) |
| B. D2 calibration-only | frozen | output map / threshold (D2a, D2b) | "is a scalar fix enough?" (expected: NO per diagnosis) |
| C. D1 replay-regularized adaptation | head only | head SGD + replay 1:1 + L2 prior (λ=1e-3) | "does adapting the mapping work?" |
| C′ (secondary) | head only | same, λ=1e-2 | sensitivity, reported separately |

D3 is NOT defined or implemented. No arm modifies the agile policy, recovery
policy, rewards, env, or the canonical RA file.

---

## 7. Success/failure metrics (PREDECLARED before implementation)

### Primary
1. **false-safe rate** (S5 test, seeds 23/24/25): frozen 0.92%; SUCCESS ≤ 0.20%.
2. **RA outcome discrimination**: AUC(v_pred | collision vs rest) on S5 test
   (per-step, far-goal band ≥9 m): frozen 0.16–0.46; SUCCESS ≥ 0.80.
3. **Reach/failure behavior** (S5 test): reach Δ(RA − control) ≥ −8.5pp
   (frozen −7.90pp); collision cut ≥ 9.5pp (frozen 9.10pp); timeout reported.

### Secondary
4. Collision rate, recovery activation, recovery success (RA arms).
5. Unnecessary recovery (false-recovery: recovery fired AND episode reached;
   report; budget for D2 fit ≤ 30%).
6. Goal progress: mean goal_end distance and mean travel distance on test.
7. Calibration metrics: ECE of P̂(collision|v_pred) (D2b) on test; monotonicity
   of P(collision|v_last decile) (expect restored monotonicity for C, not B).
8. **Catastrophic forgetting (IID test, seeds 23/24/25):** IID false-safe
   ≤ 0.08% (frozen 0.04%); IID AUC ≥ 0.85 (frozen 0.883); IID collision cut
   ≥ 12.0pp (frozen 13.30pp); IID reach Δ ≥ −1.5pp (frozen −0.82pp).

### Arm-level decision rule (pre-declared)
C succeeds iff (1)(2)(3) AND all IID thresholds (8) hold on ALL THREE held-out
seeds. B is declared insufficient if it fails (1) or (2). A is the frozen
reference.

---

## 8. Anti-cheating safeguards

1. Adaptation/calibration data: seeds 21/22 only; TEST seeds 23/24/25 never
   enter any buffer, fit, or checkpoint-selection step.
2. No test feedback: all choices (λ, p_thr, round count, replay ratio) are
   fixed in this document before any run.
3. Fixed held-out seeds 23/24/25 (fresh streams; not used in any prior
   experiment).
4. Baseline immutability: canonical RA + frozen agile + recovery SHA-verified
   before and after every run; git clean check after every run.
5. Predeclared adaptation schedule: 3 rounds × 45k steps, updates every 20
   steps, batch 200/200 — fixed, not adjusted.
6. No checkpoint selection on test: the primary report uses the round-3
   checkpoint (schedule-fixed). The internal 10% validation split is used ONLY
   for failure-mode diagnosis (F7), never for selection.
7. No hyperparameter tuning on the held-out test distribution: none of the
   numbers in this document may be changed using test results.
8. All runs logged with the same harness/format as Phase 2F; artifacts stored
   under `exported/RA_adapt/` and `logs_smoke/d1_*.log`.

---

## 9. Failure criteria (we must be willing to conclude D1 does NOT work)

Pre-declared, quantified in docs/ONLINE_RA_FAILURE_MODES.md (F1–F9). Summary:
- F1: no meaningful false-safe reduction on S5 test (remains > 0.50%).
- F2: S5 improves but IID degrades beyond §7.8 thresholds (forgetting/tradeoff).
- F3: instability (NaN/Inf, divergent standard values, head norm > 10× offline).
- F4: catastrophic forgetting measured directly (IID AUC < 0.80).
- F5: gains fail to replicate across held-out seeds 23/24/25.
- F6: D2 performs equally well on primary metrics ⇒ representation adaptation
  unnecessary.
- F7: improvements attributable entirely to changed state visitation (recovery
  rate up, but P(coll|v_pred) curve and AUC unchanged) ⇒ not RA improvement.
- F8: replay buffer dominates (online contribution negligible); 
- F9: head-only capacity insufficient (AUC still < 0.55 after 3 rounds) ⇒
  pre-declared follow-up, NOT a mid-experiment change.

---

## 10. Files (what will be created/modified at implementation)

- NEW `scripts_smoke/d1_adapt_run.py` — wrapper: freeze backbone, head SGD,
  replay mixing, L2 prior, round checkpoints, SHA guard (source-re-exec
  technique of s5_diag_run.py; testbed.py untouched).
- NEW `scripts_smoke/d2_fit_run.py` — fit D2a threshold / D2b isotonic map on
  seeds 21/22; serialize map + manifest.
- MODIFY `scripts_smoke/shift_eval_run.py` (or new `d1_eval_run.py`) — load
  adapted head / calibrated map for eval runs.
- NEW `scripts_smoke/d1_replay_build.py` — build the 2M-tuple replay buffer
  from diag_iid_s{21,22}.pt with official targets.
- Docs: this file, ONLINE_RA_FAILURE_MODES.md, RESEARCH_LOG.md.
- NO changes to `testbed.py`, envs, configs, rewards, policies, or the
  canonical RA file. Repo stays clean at `9b95329`.

## 11. Readiness

Scientifically ready to implement as specified: evidence base accepted
(S5_FAILURE_ANALYSIS.md), targets/supervision verified against code,
all choices predeclared, anti-cheating and failure criteria fixed.
PENDING APPROVAL — no implementation, no training, no data collection.
