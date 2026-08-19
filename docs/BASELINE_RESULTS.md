# Baseline Results (work in progress)

Date: 2026-08-12. Fill-in log for all baseline measurements. Every entry: command, seed,
checkpoint, SHA256, raw print block, wall time. Repo commit `9b95329`; GPU RTX 4060 Laptop
(8188 MiB, driver 595.84); conda `abs`; eval per `BASELINE_EVAL_PROTOCOL.md`.

## 1. Agile seed 0 — training log
- Run: `08_12_12-57-10_baseline_agile_seed0`, PID 11254 (started 12:57).
- Command: `python scripts/train.py --task=go1_pos_rough --num_envs=1280 --headless --seed=0 --max_iterations=4000 --run_name=baseline_agile_seed0`
- Log: `logs_smoke/baseline_agile_seed0.log`.
- Iter time ≈ 2.4–2.6 s → 4000 iters ≈ 2.7 h wall. Convergence trend at iter 1150:
  episode length ~400, `rew_velo_dir` ≈ 4.6 (cf. pilot 1.9 @ 197 iters).
- **Gate decision (iter-1000 checkpoint): DO NOT EARLY-STOP** — see eval below (below criterion).

### Agile-only gate eval @ checkpoint=1000 (paper criterion: success ≥ 73.1%, collision ≤ 25.6%)
Command: `python scripts/testbed.py --task=go1_pos_rough --num_envs=1000 --headless --load_run=08_12_12-57-10_baseline_agile_seed0 --checkpoint=1000`
(difficulty=2 hard, 8 obstacles, flat 3×3 override, no RA).

| Eval seed | episodes | success (reach) | collision | timeout | log |
|---|---|---|---|---|---|
| 1 | 11,513 | 70.60% | 28.03% | 1.37% | logs_smoke/gate_seed0_ckpt1000_evals1.log |
| 2 | 13,119 | 70.95% | 27.70% | 1.35% | logs_smoke/gate_seed0_ckpt1000_evals2.log |
| 3 | (aborted: GPU contention crash) | — | — | — | logs_smoke/gate_seed0_ckpt1000_evals3.log |

**Verdict: FAIL (success 70.6–71.0 < 73.1; collision 27.7–28.0 > 25.6). Training continues to 4000.**
Note: evals 1–2 ran concurrently with training paused; eval 3 crashed on CUDA illegal memory
access (3 concurrent evals + paused training overcommitted VRAM) → protocol change: evals run
sequentially, one at a time, after training completes.

## 2. Agile seed 0 — full checkpoint sweep (final)
Training: 4000 iters, 11,312 s wall (2.8 s/iter avg incl. pauses), rew_velo_dir 0.004 → 7.0–7.3
(monotone climb), episode length 45 → ~390 (stable), terrain_level → ~6.0 (stable). Training
metrics are healthy and stable; eval metrics are NOT monotone (see diagnosis @ STR-01).

Agile-only eval (difficulty=2 hard, 8 obstacles x∈[1.5,7] y∈[−2,2], goals x∈[6,7.5] y∈[−1.5,1.5],
flat 3×3 override, no RA; ≥10k episodes per run, 3 eval runs per checkpoint):

| Checkpoint | run | episodes | success (reach) | collision | timeout | v̄ | v_peak |
|---|---|---|---|---|---|---|---|
| 1000 | e1 | 11,513 | 70.60% | 28.03% | 1.37% | — | — |
| 1000 | e2 | 13,119 | 70.95% | 27.70% | 1.35% | — | — |
| 2000 | e1 | 10,705 | 62.52% | 35.65% | — | — | — |
| 2000 | e2 | 11,725 | 63.44% | 35.03% | 1.54% | 0.60 | 2.95 |
| 2000 | e3 | 11,268 | 62.88% | 35.50% | — | — | — |
| 3000 | e1 | 11,674 | 73.68% | 25.11% | 1.22% | 2.12 | 3.30 |
| 3000 | e2 | 10,580 | 73.57% | 25.11% | 1.19% | — | — |
| 3000 | e3 | 9,916 | 72.98% | 25.81% | 1.20% | — | — |
| 4000 | eA | 13,313 | 66.47% | 33.32% | 0.29% | 2.24 | 3.34 |
| 4000 | e1(partial) | 7,584 | 65.95% | 33.79% | 0.25% | 2.24 | 3.34 |

**Best checkpoint: model_3000 → mean success 73.41±0.36%, collision 25.34±0.40%, timeout 1.20%**
(vs paper πAgile 77.3±4.2 / 21.7±3.9, gate ≥73.1% / ≤25.6%). **PASSES the gate** at C3000.

### STR-01: non-monotone eval across checkpoints (diagnosis)
C1000≈70.7/27.9 → C2000≈62.9/35.4 → C3000≈73.4/25.3 → C4000≈66.2/33.5. Training curves are
stable/monotone; the V-shape is a real behavioral trade-off (3 eval runs agree per checkpoint,
so not noise): the policy keeps increasing reward after C3000 by running faster/straighter
(rew_velo_dir still climbing) which reduces obstacle margins in the eval corridor. This is an
agility-vs-safety balance point, NOT a training bug; paper trains to ≥10k iters when needed.
Verdict for Phase A: **criteria met at best checkpoint (C3000), but late-training instability
observed — flag for user decision on whether C3000 is the accepted agile baseline and whether
seeds 1/2 proceed.**

### STR-01 follow-up: FACT / HYPOTHESIS / RESULT (seed-0 trajectory analysis)

FACTS (seed-0 training log + eval logs):
- Training side, iters 3000->4000: rew_velo_dir stable ~7.0-7.2 (no collapse); episode
  length ~385-396; terrain_level ~5.8-6.1 stable; rew_collision -0.15@3000 vs -0.27@4000
  (small at both); rew_dof_vel_limits ~-0.10, rew_torque_limits ~-0.19 bounded.
  -> no training degeneration; training curves remain monotone/healthy to the end.
- Eval-side velocities: C2000 vbar 2.02 (collision 1.89 / reach 2.17, peak 3.14);
  C3000 vbar 2.07-2.12 (collision 1.91 / reach 2.21-2.24, peak 3.30); C4000 vbar 2.24
  (collision 2.00 / reach 2.33, peak 3.34). The C4000 policy runs faster in every phase.
- Outcome composition: timeout stays tiny throughout (0.25-1.6%); success loss/gain is
  concentrated in the collision<->reach swap. Same flat 3x3 eval env for all checkpoints
  -> purely policy-driven, not env-driven. The V-shape occurs within ONE seed-0 trajectory.

HYPOTHESES:
- H1 agility-vs-safety overdrive: later checkpoints trade collision margin for speed.
  Consistent with the velocity facts; leading candidate (hypothesis, not conclusion).
- H2 entropy collapse / mode switch: unverifiable from current logs (no per-checkpoint
  entropy snapshot; action noise std only sparsely logged). Open.
- H3 eval sampling sensitivity: unsupported - 3 independent eval runs agree per checkpoint.

RESULT / verdict:
- NOT a training bug: training metrics healthy/monotone; the V-shape is a real behavioral
  effect within a single trajectory.
- Whether it replicates across seeds is OPEN -> verify with seeds 1/2 at the same
  checkpoints {1000, 2000, 3000, 4000} using CHECKPOINT_SELECTION_PROTOCOL.md validation
  stream (EVAL_SEED 11/12/13), then held-out test stream (21/22/23) once per frozen ckpt.
- Pre-registered selection rule: EARLIEST checkpoint passing the gate (success >=73.1% AND
  collision <=25.6%, validation mean). Seed-0 selection: C3000 (earliest passing).


## 3. RA-level eval (pending — after RA training)

## 4. System-level eval (pending — after RA training)

## 5. Checkpoint manifest (seed 0)
| File | SHA256 | eval |
|---|---|---|
| model_0.pt | 847268e7ee4c293d291ba382a7496352e10a04f81562a441473a387487807655 | — (init) |
| model_200.pt | a58ffffb1f714db2c638c774ff42899847d50b506ce522a6a58dc97a51c60291 | — |
| model_1000.pt | fc312c575e5360c0a59d2930821021b2409ef5ea84f37f9e7ea5853f1346f622 | 70.6–71.0% / 27.7–28.0% (gate FAIL) |
| model_2000.pt | 4b0d765b337c58eebaff387244395f1d891bdda64546b7d9dbd5998ce111b8a4 | 62.5–63.4% / 35.0–35.7% |
| model_3000.pt | 5cdcc780f1204ff79a28f9a988122e68e13411292c7bc849226ebb0064dd658f | **73.4±0.4% / 25.3±0.4% (gate PASS)** |
| model_4000.pt | 3c364c2f1b3e915fbdea09c9a6b7da1ec70f12ca697cc98508bfb0897b75fab8 | 66.0–66.5% / 33.3–33.8% |
| model_2000.pt | (fill) | pending |
| model_3000.pt | (fill) | pending |
| model_4000.pt | (fill) | pending |

## Seed 1 (2026-08-13) — COMPLETE
Run: `08_13_12-55-59_baseline_agile_seed1` (1280 envs, seed=1, 4000 iters, 245,760,000 timesteps).
Validation stream (EVAL_SEED 11/12/13, >=10k eps each, difficulty=2 hard, flat 3x3):

| Checkpoint | reach mean | collision mean | timeout | passes gate (>=73.1% / <=25.6%) |
|---|---|---|---|---|
| 1000 | 65.5% | 25.7% | 8.7% | No |
| **2000** | **75.4%** | **23.8%** | 0.8% | **YES (earliest)** |
| 3000 | 71.4% | 28.1% | 0.5% | No |
| 4000 | 72.3% | 26.4% | 1.2% | No |

Selection per CHECKPOINT_SELECTION_PROTOCOL: **C2000** (earliest passing).
Frozen checkpoint SHA256: `039e88a38c2d8301695ca1b645affcf6722d18917340fa9102966073e20c640c`

Held-out test stream (EVAL_SEED 21/22/23, run once after freezing):
| run | reach | collision | timeout |
|---|---|---|---|
| s21 | 75.16% | 24.01% | 0.83% |
| s22 | 75.42% | 23.80% | 0.78% |
| s23 | 75.50% | 23.73% | 0.77% |
mean: 75.36±0.15% / 23.85±0.12% / 0.79%

NOTE: seed-1 curve peaks at C2000 and then DEGRADES (75.4 -> 71.4 -> 72.3) — a peak-then-degrade
pattern again (like seed 0's V-shape, but peak earlier and no pre-peak dip: 65.5 -> 75.4 monotone
rise to peak, then monotone-ish decay). V-shape/non-monotonicity REPLICATES (different shape).

## Seed 2 (2026-08-13) — COMPLETE
Run: `08_13_17-16-21_baseline_agile_seed2` (1280 envs, seed=2, 4000 iters, 245,760,000 timesteps).
Validation stream (EVAL_SEED 11/12/13, >=10k eps each, difficulty=2 hard, flat 3x3):

| Checkpoint | reach mean | collision mean | timeout | passes gate (>=73.1% / <=25.6%) |
|---|---|---|---|---|
| 1000 | 63.4% | 27.3% | 9.3% | No |
| **2000** | **78.6%** | **18.7%** | 2.7% | **YES (earliest)** |
| 3000 | 73.0% | 25.4% | 1.6% | No (reach 72.9-73.1, borderline) |
| 4000 | 75.8% | 23.2% | 1.0% | Yes |

Selection per CHECKPOINT_SELECTION_PROTOCOL: **C2000** (earliest passing).
Frozen checkpoint SHA256: `ac0a90e3207b43c2986b69f65c7f09584c05a39fcaf07c1a3e5e68a025fa67cb`

Held-out test stream (EVAL_SEED 21/22/23, run once after freezing):
| run | reach | collision | timeout |
|---|---|---|---|
| s21 | 78.77% | 18.78% | 2.44% |
| s22 | 78.76% | 18.53% | 2.71% |
| s23 | 78.82% | 18.43% | 2.75% |
mean: 78.78±0.03% / 18.58±0.15% / 2.63%

## Seed 0 held-out test (added 2026-08-13, protocol-complete)
C3000 (frozen, SHA256 `5cdcc780f1204ff79a28f9a988122e68e13411292c7bc849226ebb0064dd658f`):
| run | reach | collision | timeout |
|---|---|---|---|
| s21 | 74.46% | 24.36% | 1.18% |
| s22 | 74.41% | 24.40% | 1.19% |
| s23 | 74.43% | 24.30% | 1.27% |
mean: 74.43±0.02% / 24.35±0.04% / 1.21%

## MULTI-SEED SUMMARY (all protocol-complete)
| seed | selected ckpt | test reach mean±std | test collision mean±std | timeout |
|---|---|---|---|---|
| 0 | C3000 | 74.43±0.02% | 24.35±0.04% | 1.21% |
| 1 | C2000 | 75.36±0.15% | 23.85±0.12% | 0.79% |
| 2 | C2000 | 78.78±0.03% | 18.58±0.15% | 2.63% |
Across-seed mean: reach 76.19±1.86%, collision 22.26±2.56%

Non-monotonic peak-then-degrade REPLICATES in all 3 seeds (peak at C2000 for seeds 1/2, C3000 for seed 0;
success after peak decays 2.3-7.2pp; collision after peak rises 2.6-4.7pp). Training-side reward/velo/
collision/terrain/noise all healthy and monotone-ish across seeds — no training-side bug found; phenomenon
is policy-level (see STR-01 follow-up hypotheses).
