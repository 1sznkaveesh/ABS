# Baseline Evaluation Protocol (Step 6)

Date: 2026-08-12
Status: PROTOCOL — applies to agile-only gate eval, RA-level eval, and system-level eval.
Source of truth for numbers: paper (arXiv 2401.17583 v3, Sec. VIII) + repo code `scripts/testbed.py`
(commit 9b95329). No thresholds invented: every criterion traces to a paper table or a documented proxy.

## 0. Machine & environment (recorded per run)
- GPU RTX 4060 Laptop 8 GB (8188 MiB), driver 595.84; conda env `abs` (py3.8.20, torch 2.2.2+cu121, Isaac Gym 1.0rc4).
- Repo commit `9b95329`; all eval commands below run from
  `repo/training/legged_gym/legged_gym` with
  `LD_LIBRARY_PATH=/home/kaveesh/miniconda3/envs/abs/lib:$LD_LIBRARY_PATH`.
- Eval output = testbed.py printed blocks: `Total Collision / Reach / Timeout`, rates, and
  velocity stats. Record the full block verbatim in `BASELINE_RESULTS.md` per run.

## 1. Agile-only gate eval (used for seed-0 acceptance + checkpoint selection)
Command (hard difficulty = default `difficulty=2` in testbed.py → 8 obstacles, x∈[1.5,7],
y∈[−2,2] m; matches paper "test obstacles: 8 in 5.5×4 m"):
```
python scripts/testbed.py --task=go1_pos_rough --num_envs=1000 --headless \
  --load_run=<ts>_baseline_agile_seed<N> --checkpoint=model_<K>.pt
```
Settings locked by testbed.py for `not train_ra, not test_ra`: flat 3×3 terrain override,
curriculum off, noise off, friction randomization on, no pushes, commands pos_1∈[6.0,7.5] m,
pos_2∈[−1.5,1.5] m, heading=0, episode timer U(7,9) s → 350–450 steps, goal success
threshold 0.65 m at termination, collision = termination-contact forces > 1 N or frontal foot
horizontal collision, both filtered by "near object / moving" check.

- Run each checkpoint until ≥ **10,000 completed episodes** (paper: 10k random episodes),
  then kill and parse the LAST printed block (cumulative totals).
- 3 independent eval seeds per checkpoint (paper: mean±std over 3) — separate processes with
  distinct run logs; obstacle/command sampling differ per process (no fixed seed in testbed).
- Per-checkpoint output: success (=reach), collision, timeout rates; v_peak of success;
  v̄ of success; collision velocity. Record mean ± std across the 3 eval runs.

### Gate (Step 5 acceptance, agile-only row of paper Table III): success ≥ 73.1% AND collision ≤ 25.6%
(paper πAgile 77.3±4.2 / 21.7±3.9, 1σ slack). Early-stop rule: at checkpoint 1000, if the
3-eval-seed mean meets the gate with margin, stop training seed 0 there (documented decision);
else train to 4000 and gate on the final checkpoint.

## 2. RA-level eval (after RA training; D_test only — never used for selection)
- RA regression fit on D_test trajectories: Bellman-MSE, correlation of V̂ with hindsight-ζ
  (softened ±1), monotonicity vs distance-to-goal.
- Calibration at V_thr=−0.05 (paper value): false-safe rate (V̂≤thr but episode collides),
  false-recovery rate (V̂>thr but episode reaches goal), on D_test episodes.
- **No invented threshold**: report rates; gate = "RA activation rate at collision moments > 0
  AND false-safe rate < agile-only collision rate" (documented semantic proxy: RA must flag at
  least a plurality of the collisions the agile-only policy incurs).

## 3. System-level eval (JB + RA + recovery; after RA training)
Command: `python scripts/testbed.py --task=go1_pos_rough --num_envs=1000 --headless \
  --load_run=<ts>_baseline_agile_seed<N> --testRA` (testRA → difficulty=1, obstacle resample
  every 1000 steps, 8 obstacles; RA + recovery v4 active). Same episode/termination rules.
- Metrics from testbed print block: success/collision/timeout rates, v_peak, v̄, recovery
  activation rate, episodic recovery success rate, RA activation/deactivation rate at
  collision moments.
- Acceptance (paper ABS row): success ≥ 74.7% AND collision ≤ 8.6% (79.1±4.4 / 5.7±2.9, 1σ).

## 4. D_train / D_validation / D_test split (used for RA + checkpoint selection)
- Agile checkpoints: selected via agile-only eval on D_validation episodes (3×10k, different
  draws than D_test); D_test eval runs are a separate fixed log set, run once at the end.
- RA dataset (generated later, per BASELINE_TRAINING_PLAN §4): split by TRAJECTORY, not by
  transition — 80/10/10 (train/val/test), trajectories assigned by deterministic hash of
  (seed, goal) so D_test never appears in training or selection; hashes recorded in
  BASELINE_RESULTS.md for reproducibility.

## 5. Integrity & reproducibility per run
- Record: date, git commit, task/config class, exact command line, seed, GPU/driver,
  LD_LIBRARY_PATH, num_envs, checkpoint file + SHA256, wall time, raw print block.
- Every accepted checkpoint: seed, iteration, config, commit, SHA256, eval metrics
  (file `checkpoints/baseline/agile/MANIFEST.md`). Never overwrite older baselines.