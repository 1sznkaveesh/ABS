# DISTRIBUTION_SHIFT_PLAN.md — Phase 2 (offline-RA degradation study)

Date: 2026-08-14. Repo commit `9b95329`. Frozen agile seed-0 C3000 (`5cdcc780…`) +
frozen RA (`4aeb832f…`) + bundled recovery (recover_v4_twist.pt). IID numbers
(verified from logs `logs_smoke/test_ra_control_c3000_s{21,22,23}.log`,
`logs_smoke/test_ra_trained_c3000_s{21,22,23}.log`):

| arm | reach | collision | timeout |
|---|---|---|---|
| agile only (control, constant−1 RA) | 80.26±0.09% | 18.31±0.13% | 1.43±0.04% |
| ABS+RA (trained) | 79.62±0.30% | 5.00±0.17% | 15.38±0.14% |

## Shift implementation mechanism (common to all)

The RA testbed (`testbed.py play()`) hardcodes many env configs. To shift a
deployment distribution WITHOUT touching repo code, we monkey-patch
`task_registry.make_env` in our wrapper (`scripts_smoke/shift_eval_run.py`):
the patch mutates `env_cfg` in place right before the real env construction,
then calls the original. This survives all testbed overrides and keeps the
trained policy/RA/recovery 100% untouched. Every shifted eval uses the same
seeds (EVAL_SEED 21/22/23), num_envs=1000, difficulty=2, flat 3×3, ≥10k eps.

## Candidate shifts — audit of what the implementation actually supports

| # | Shift | Mechanism (config field) | Supported? | Changes RA obs? | Notes |
|---|---|---|---|---|---|
| S1 | **Friction (grippy/slippery)** | `domain_rand.friction_range` (replaces robot-link friction per env) | YES, clean | No (v,ω change only via dynamics) | RA TRAINED at μ≈0; grippy [1.0,1.25] = RA-OOD but agile-in-distribution |
| S2 | **Base mass** | `randomize_base_mass=True` + `added_mass_range` | YES (testbed forces False; re-enable) | No (mass not in 19-dim RA obs) | Fully unobserved shift; realistic payload |
| S3 | **External pushes** | `max_push_vel_xy` (testbed sets 0) | YES | Partially (v,ω react) | Transient disturbance |
| S4 | **Ray/sensor noise** | `noise.noise_level` (testbed forces 0) | YES | YES (rays are RA's only noisy input) | Sensor degradation |
| S5 | **Goal distance** | `commands.ranges.pos_1` (testbed sets [6,7.5]) | YES | YES (goal in RA obs) | Task harder; l(s) shifts |
| S6 | **Obstacle density ↑** | `asset.object_num` 8→12 | Needs `test_obj_pos` surgery (sliced at testbed.py:153) | YES (rays) | Medium cleanliness |
| S7 | **Obstacle density ↓** | object_num 8→4 | YES, trivial | YES | Easier deployment |
| S8 | **Time budget** | `randomize_timer_minus` (test_ra sets 0) | YES | No | Weak |
| S9 | **Obstacle geometry** | `asset.object_files` → DiningChair/OfficeChair | NO — `circle_ray_query` assumes circular radius | YES | Breaks ray semantics; drop |
| S10 | **Terrain type** | `terrain.terrain_types` (testbed forces flat) | YES mechanically | No | Paper ALWAYS tests obstacles on flat; breaks comparability; drop |

## Ranking (1=best) — weighted: scientific relevance, exposure of RA weakness, isolation, reproducibility, cleanliness, comparability

1. **S1 Friction (grippy [1.0,1.25])** — paper motivates the whole RA/recovery
   system with "model mismatch and unexpected slippage" (paper §II: "these methods
   struggle in the wild due to model mismatch and unexpected slippage"). RA was
   trained ONLY at μ≈0 (trainRA forces friction_range=[−0.2,−0.2]), so grippy is
   out of the RA-estimator's training distribution while remaining inside the
   agile policy's training distribution ([−0.2,1.25]). This isolates RA-estimator
   degradation from policy degradation. One-line config change; perfectly reproducible.
2. **S2 Base mass (+0.5..1.5 kg fixed)** — fully unobserved by RA (no mass in o_RA),
   realistic payload, clean. Slightly weaker exposure than S1 (mass changes are small
   on an 11 kg Go1); RA training also used fixed mass, so any RA failure here is
   purely estimator-side.
3. **S6 Obstacle density ↑ (8→12)** — direct stress on RA's exteroception (rays);
   paper uses obstacle density as its difficulty axis (difficulty=0 → 3 obstacles).
   Requires test_obj_pos surgery but contained in the patch.
4. **S5 Goal distance (6–7.5 m → 9–11 m)** — changes l(s) distribution; RA sees the
   shift (goal in obs), so it is partially observable — good for system-level tests,
   weaker for pure estimator tests.
5. **S4 Ray noise** — RA's only noisy input; clean but sensor-level perturbation,
   affects policy and RA symmetrically (less diagnostic).
6. **S3 Pushes** — transient; RA can react via v,ω (partially observable).
7. **S7 Density ↓** — easy but weak (fewer failures to misjudge).
8. **S8 Timer** — weak.
9. S9/S10 — dropped (implementation-invalid / comparability-breaking).

## Recommended minimal set (Phase 2F: start with ONE)

**S1 — grippy ground, friction_range = [1.0, 1.25].** Rationale: strongest paper
justification, RA-OOD direction, in-policy distribution → isolates estimator
degradation, one-line change, fully reproducible, identical eval harness.

Backup order if S1 shows no degradation: S2 (mass), then S6 (density ↑).
If S1 shows clear degradation → STOP expanding the matrix, report, then the
online-RA hypothesis becomes justified.

## Phase 2C data hygiene

- D_adapt: EMPTY by design (frozen RA receives no adaptation data this phase).
- D_test: EVAL_SEED 21/22/23 (independent of all selection/validation seeds) —
  never influences any model parameter (nothing trains).
- Every run logged with: shift config (friction_range), seed, checkpoint SHAs,
  episode count, dataset identity (D_test-shift-<S1>), log path.

## Phase 2D metrics (operational definitions)

- **FALSE-SAFE** (central safety metric): RA says continuation is safe (no
  recovery triggered) but the episode ends in collision.
  Operational definition: `total_n_collision − total_n_episodic_recovery_fail`
  (testbed prints "Episode that did not activate recovery - collision"), reported
  as rate over total episodes. (RA-estimator error — the paper's ζ-conditioned risk.)
- **False-recovery (conservativeness)**: recovery activated but the agile policy
  alone would have succeeded — proxied by activation rate + recovery-success
  (safe) rate + collision-with-RA-on vs off; exact reach-after-recovery is not
  separable from the printed counters (documented limitation).
- **System behavior**: reach, collision, timeout, recovery activation rate,
  episodic recovery success, RA-on-at-collision, avg velocities (all printed by
  testbed, unchanged harness).
- Calibration/ECE/Brier: NOT computable for V̂ — the RA target is the
  time-discounted Bellman value, not a probability; the mathematically appropriate
  metrics are false-safe/false-recovery rates + decision error at V_thr=−0.05
  (documented in RA_BASELINE_RESULTS.md).

## Phase 2E comparison (for each shift)

1. agile without RA (constant −1 control) under the SAME shift — isolates policy degradation;
2. frozen ABS+RA under the same shift — isolates RA benefit retention;
3. both vs their IID counterparts — separates POLICY vs ESTIMATOR vs SWITCHING effects.
## Phase 2F result — S1 grippy friction [1.0,1.25] — COMPLETE (2026-08-14)

Harness: `scripts_smoke/shift_eval_run.py` (monkey-patches task_registry.make_env;
passes `--seed=21/22/23` so replicates have independent streams; same frozen
agile seed-0 C3000 + frozen RA + bundled recovery; 1000 envs; ~15-22k eps/run).
Control arm = constant −1 net (recovery never triggers). Logs:
`logs_smoke/shift_s1_control_c3000_s{21,22,23}.log`,
`logs_smoke/shift_s1_ra_c3000_s{21,22,23}.log`.

| metric | IID control | S1 control | IID RA | S1 RA |
|---|---|---|---|---|
| reach | 80.26±0.09% | 82.05±0.32% | 79.62±0.30% | 80.44±0.47% |
| collision | 18.31±0.13% | 16.60±0.36% | 5.00±0.17% | 3.84±0.02% |
| timeout | 1.43±0.04% | 1.35±0.06% | 15.38±0.14% | 15.73±0.45% |
| recovery activation | — | — | 53.25±0.51% | 52.44±0.46% |
| recovery success | — | — | 90.75±0.22% | 92.76±0.03% |
| RA-on @ collision | — | — | 36.57±1.04% | 25.47±0.66% |
| false-safe (collision w/o RA) | — | — | 7/16/8 eps | 8/11/7 eps |

Interpretation:
- Policy is NOT degraded by grippy ground — S1 control IMPROVES vs IID control
  (collision −1.71pp, reach +1.79pp): more grip = fewer slips. No policy-side
  confound.
- RA collision reduction is RETAINED: IID 13.31pp (18.31→5.00), S1 12.76pp
  (16.60→3.84); absolute RA collision drops 5.00→3.84.
- False-safe stays ≈0 (≤11 episodes per ~15k in both); recovery success slightly
  UP (92.76 vs 90.75); activation rate unchanged. RA-on@collision lower (25.5 vs
  36.6%) because collisions occur later/rarer under more grip.
- **No measurable RA degradation under S1. Proceeding to S2 (base mass) per
  ranking.**

## Phase 2F result — S2 base mass +[2.0,3.0] kg — COMPLETE (2026-08-14)

Logs: `logs_smoke/shift_s2_control_c3000_s{21,22,23}.log`,
`logs_smoke/shift_s2_ra_c3000_s{21,22,23}.log`.

| metric | IID control | S2 control | IID RA | S2 RA |
|---|---|---|---|---|
| reach | 80.26±0.09% | 82.49±0.45% | 79.62±0.30% | 78.08±0.27% |
| collision | 18.31±0.13% | 15.76±0.52% | 5.00±0.17% | 4.65±0.19% |
| timeout | 1.43±0.04% | 1.75±0.09% | 15.38±0.14% | 17.26±0.32% |
| recovery activation | — | — | 53.25±0.51% | 49.24±0.30% |
| recovery success | — | — | 90.75±0.22% | 90.78±0.40% |
| RA-on @ collision | — | — | 36.57±1.04% | 28.82±1.32% |
| false-safe (collision w/o RA) | — | — | 7/16/8 eps | 23/16/12 eps |

Interpretation: policy NOT degraded (control improves vs IID: coll −2.55pp, reach
+2.23pp). RA safety retained (absolute collision 4.65 vs 5.00; false-safe still
≤0.15% of eps; recovery success unchanged). Mild RA tradeoff change: reach cost
vs own control grows (IID +0.64pp → S2 −4.41pp), activation rate −4pp, RA-on@coll
−7.7pp. No safety failure — NOT clear degradation; proceed to S6 per ranking.

## Phase 2F result — S6 obstacle density 8→12 — COMPLETE (2026-08-14)

Logs: `logs_smoke/shift_s6_control_c3000_s{21,22,23}.log`,
`logs_smoke/shift_s6_ra_c3000_s{21,22,23}.log`.

| metric | IID control | S6 control | IID RA | S6 RA |
|---|---|---|---|---|
| reach | 80.26±0.09% | 61.33±0.04% | 79.62±0.30% | 55.69±0.18% |
| collision | 18.31±0.13% | 34.83±0.07% | 5.00±0.17% | 7.12±0.21% |
| timeout | 1.43±0.04% | 3.81±0.11% | 15.38±0.14% | 37.18±0.29% |
| recovery activation | — | — | 53.25±0.51% | 74.94±0.20% |
| recovery success | — | — | 90.75±0.22% | 90.63±0.28% |
| RA-on @ collision | — | — | 36.57±1.04% | 38.69±4.22% |
| false-safe (collision w/o RA) | — | — | 7/16/8 eps | 14/16/11 eps |

Interpretation: policy strongly degraded by density (collision 18.31→34.83%;
reach 80.26→61.33%) — a genuine policy-degradation shift. RA responds: activation
rate 53→75%, collision cut 34.83→7.12 (−27.7pp, vs −13.3pp IID — relative
reduction 79.6%), false-safe still ~0.1%, recovery success unchanged. **No RA
estimator degradation under S6; RA benefit scales with scene risk.**

## Phase 2F result — S4 ray/sensor noise (noise_level 0→1.0) — COMPLETE (2026-08-14)

Config verified in code before running: `noise.noise_level=1.0` is the repo's
documented default (go1_pos_config.py:175, ray2d noise scale 0.2); testbed forces
0.0. With add_noise+illusion this adds ±0.2 uniform ray noise and ray
hallucination; commands/vel stay clean so the 11-ray block is the RA's only noisy
input (RA_CODE_TRACE verified). Agile policy trained at noise_level=1.0
(in-distribution); RA trained at 0.0 (OOD). Logs:
`logs_smoke/shift_s4_control_c3000_s{21,22,23}.log`,
`logs_smoke/shift_s4_ra_c3000_s{21,22,23}.log`.

| metric | IID control | S4 control | IID RA | S4 RA |
|---|---|---|---|---|
| reach | 80.26±0.09% | 80.63±0.55% | 79.62±0.30% | 79.47±0.39% |
| collision | 18.31±0.13% | 18.61±0.53% | 5.00±0.17% | 5.09±0.33% |
| timeout | 1.43±0.04% | 0.75±0.04% | 15.38±0.14% | 15.44±0.12% |
| recovery activation | — | — | 53.25±0.51% | 54.86±0.44% |
| recovery success | — | — | 90.75±0.22% | 90.86±0.53% |
| RA-on @ collision | — | — | 36.57±1.04% | 39.71±1.38% |
| false-safe (collision w/o RA) | — | — | 7/16/8 eps | 10/11/11 eps |

Interpretation: policy unaffected by noise (trained with it). RA collision
reduction retained (13.52pp vs 13.31pp IID); false-safe still ~0.07%; activation,
recovery success, RA-on@collision all at or above IID. **No RA degradation under
S4.**

## Phase 2F result — S5 goal distance pos_1 [6,7.5]→[9,11] m — COMPLETE (2026-08-14)

Config from plan + code (legged_robot_pos.py `_resample_commands`: pos_1 = goal x
offset in m, drawn per reset). Logs:
`logs_smoke/shift_s5_control_c3000_s{21,22,23}.log`,
`logs_smoke/shift_s5_ra_c3000_s{21,22,23}.log`.

| metric | S5 control | S5 RA |
|---|---|---|
| reach | 58.50±1.44% | 50.60±1.20% |
| collision | 10.99±0.36% | 1.89±0.10% |
| timeout | 30.51±1.34% | 47.52±1.26% |
| recovery activation | — | 60.58±0.67% |
| recovery success | — | 98.41±0.12% |
| RA-on @ collision | — | 23.44±3.80% |
| false-safe (collision w/o RA) | — | 177/137/132 eps (0.92%) |

## Corrected IID (independent seeds 21/22/23, SHIFT=iid no-op) — COMPLETE (2026-08-14)

Logs: `logs_smoke/shift_iid_corr_control_c3000_s{21,22,23}.log`,
`logs_smoke/shift_iid_corr_ra_c3000_s{21,22,23}.log`.

| metric | IID control | IID RA |
|---|---|---|
| reach | 80.06±0.58% | 79.24±0.22% |
| collision | 18.55±0.46% | 5.25±0.24% |
| timeout | 1.39±0.13% | 15.51±0.20% |
| recovery activation | — | 53.29±0.21% |
| recovery success | — | 90.23±0.48% |
| RA-on @ collision | — | 37.14±1.29% |
| false-safe | — | 5/8/7 eps (0.04%) |

Corrected IID confirms the earlier IID numbers (seed-1 truncation caveat did not
materially change results): RA cut 13.30pp, false-safe 0.04%.

## Final cross-shift comparison (all vs corrected IID; RA safety cut in pp)

| condition | control coll | RA coll | RA cut | reach Δ(RA−ctrl) | activation | recovery success | false-safe |
|---|---|---|---|---|---|---|---|
| IID | 18.55% | 5.25% | 13.30pp | −0.82pp | 53.29% | 90.23% | 0.04% |
| S1 friction | 16.60% | 3.84% | 12.76pp | −1.61pp | 52.44% | 92.76% | 0.06% |
| S2 mass | 15.76% | 4.65% | 11.11pp | −4.41pp | 49.24% | 90.78% | 0.11% |
| S4 noise | 18.61% | 5.09% | 13.52pp | −1.16pp | 54.86% | 90.86% | 0.07% |
| S5 goal dist | 10.99% | 1.89% | 9.10pp | −7.90pp | 60.58% | 98.41% | **0.92%** |
| S6 density | 34.83% | 7.12% | 27.71pp | −5.64pp | 74.94% | 90.63% | 0.09% |

**S5 is the only condition with a material estimator-side signal: false-safe
×23 vs IID (0.92% vs 0.04%), RA-on@collision −14pp, reach penalty −7.9pp.
Recovery success does not collapse (rises to 98.4%). RA absolute collision is
still the lowest of any condition (1.89%).**

## Phase 2G — S5 failure-mode analysis (2026-08-14, analysis only)

Per-step diagnostics (3 seeds × IID/S5, `data_s5_diag/diag_{iid,s5}_s{21,22,23}.pt`,
harness `scripts_smoke/s5_diag_run.py`, analysis `scripts_smoke/s5_diag_analyze.py`):
AUC(v_last|collision) 0.883→0.640; far-goal band [7,11) m AUC 0.298 (anti-correlated);
v_pred slope vs goal distance +0.013→+0.070; false-safe 31→418 eps (0.073%→0.960%).
Verdict: input extrapolation (B), not calibration (A). Docs: S5_FAILURE_ANALYSIS.md,
ONLINE_RA_EXPERIMENT_SPEC.md (D1 vs D2 conceptual + falsification design, NOT implemented).
