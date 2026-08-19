# Baseline Training Plan (agile + RA)

Date: 2026-08-12
Status: DRAFT — finalized after convergence pilot (Step 4) and acceptance criteria (Step 5).
Companion docs: `BASELINE_CHECKPOINT_AUDIT.md` (assets), `BASELINE_EVAL_PROTOCOL.md`,
`BASELINE_RESULTS.md` (fill-in after runs).

## 1. Acceptance criteria (Step 5 — DRAFT, verified paper numbers)

Paper-reported sim benchmark (Sec. VIII, Table III et al., ABS arXiv v3, verified 2026-08-12 —
**source: paper, not invented**; eval = 3 trained seeds × 10k random episodes, test obstacles
8 in 5.5×4 m field; train field 11×5 m):

| System | Success % | Collision % | Timeout % | v_peak (m/s) | v̄ (m/s) |
|---|---|---|---|---|---|
| ABS (default, soft ζ, V_thr=−0.05) | 79.1±4.4 | 5.7±2.9 | 15.2±2.1 | 3.48±0.06 | 2.08±0.01 |
| π_Agile only | 77.3±4.2 | 21.7±3.9 | 1.0±0.4 | 3.55±0.04 | 2.39±0.04 |
| LAG | 77.4±11.5 | 9.1±1.8 | 13.5±13.0 | 2.45±0.07 | 1.41±0.03 |

V_threshold scan (paper Table VI-analog): −0.001: 78.0/5.0; −0.01: 78.1/5.8; −0.05: 79.1/5.7; −0.1: 75.8/4.3.
Softer-ζ ablation: collision 5.7% (soft) vs 14.7% (raw) vs 21.7% (agile-only).

**Our acceptance criteria** (paper numbers + 1σ slack = defensible proxy, documented here):
1. **Agile policy competence**: agile-only eval success ≥ 77.3−4.2 = **73.1%** AND collision ≤ 21.7+3.9 = **25.6%** (vs paper's agile-only row). Plus convergence sign: rew_velo_dir climbing, mean episode length → ≈terminal cap.
2. **RA core objective**: with RA+recovery active, system collision rate ≤ 5.7+2.9 = **8.6%** AND success ≥ 79.1−4.4 = **74.7%** (vs paper's ABS row) — i.e., RA must reproduce the paper's *safety mechanism effect* (collision ↓ vs agile-only) without destroying goal success. RA-level (no invented threshold): report on D_test — false-safe rate, false-recovery rate, recovery success rate, RA activation/deactivation rates at collision moments; gate only on "RA activation rate at collision moments" ≠ 0 and false-safe < agile-only collision rate (defensible semantics: RA must explain/predict at least a plurality of collisions — documented proxy).
3. **RA-level fit**: Bellman-MSE on D_validation decreases; final checkpoint chosen by best D_validation MSE / false-safe (paper's save logic), not by D_test.
4. **Recovery**: bundled policies, no retraining; must actually execute in system testbed (smoke-verified Phase 1).
5. If any gate is not met after a full paper-scale training + eval: record honestly in
   BASELINE_RESULTS.md (compute/hardware/settings deltas), do NOT patch thresholds to pass.

Seeds & costs (matches paper: 3 seeds): agile 3 seeds ≈ 3 × (800–4000 iters × 2.4 s ≈ 0.5–2.7 h);
RA dataset+train per seed ≈ 1.5–3 h; eval ≈ minutes/seed. Total pipeline ≈ 1 day wall on this GPU.
Pilot (seed 42, 300 iters) = feasibility evidence only; not a baseline seed. Baseline seeds: 0,1,2.

## 2. Hardware & environment (measured, not assumed)

| Item | Value |
|---|---|
| GPU | RTX 4060 Laptop, **8188 MiB** VRAM, driver 595.84 |
| CPU/RAM | (host) — training observed CPU-bound at high env counts |
| Python | conda `abs`, 3.8.20 |
| torch | 2.2.2+cu121 (+ torch CUDA allocator) |
| Isaac Gym | 1.0rc4 (GPU PhysX, GPU pipeline, trimesh) |

### Feasibility probe results (real go1_pos_rough env; 10×12 curriculum terrains; 240 steps each)

| num_envs | env create | steps/s | iter time (48 steps) | peak GPU used (nvidia-smi) | proj. 800 iters |
|---|---|---|---|---|---|
| 128 | 16.2 s | 41 | 1.17 s | 3030 MiB | 15.6 min |
| 256 | 17.7 s | 35 | 1.37 s | 3094 MiB | 18.2 min |
| 512 | 18.3 s | 31 | 1.57 s | 3160 MiB | 21.0 min |
| 1024 | 19.5 s | 24 | 2.04 s | 3290 MiB | 27.2 min |
| 1280 | 18.9 s | 19 | 2.50 s | 3292 MiB | 33.3 min |

**Conclusion: paper-faithful 1280-env training fits on this 8 GB GPU** (≈3.3–4.0 GB used,
incl. PPO buffers), at ~2.5 s/iter vs 1.5 s/iter on the paper's RTX 4090. Full-scale
reproduction is feasible; no downscaling required. (benchmark: `scripts_smoke/probe_scale.py`,
one gym instance per process — Isaac Gym forbids a 2nd instance/process.)

## 3. Agile policy training (paper-faithful)

- Task: `go1_pos_rough` (`envs/go1/go1_pos_config.py`), num_envs=1280, obs 61 / act 12.
- Terrain: trimesh curriculum 10 rows × 12 cols, types `['flat','rough','low_obst']`,
  curriculum=True (base config), max_init_terrain_level=5; commands pos_1∈[1.5,7.5] m,
  pos_2∈[−2,2] m, heading∈[−0.3,0.3] rad; episode 9 s (randomized timer).
- PPO (config): num_learning_epochs=5, max_iterations=4000 (per README; paper tested 10000),
  save_interval=200, γ/λ per config. **Baseline seeds: 0, 1, 2** (paper: 3 seeds; pilot seed 42
  was feasibility-only and is NOT a baseline seed).
- Stopping: paper converges ≈ 800 iters on 4090; train each seed to 4000 iters max, keep
  best checkpoint by agile-only eval on D_validation (reuse eval protocol); agile-only success
  is the Step 5 criterion (≥73.1%, collision ≤25.6%); stop early at 1000 iters only if both
  criteria met with margin on D_validation (documented decision rule).
- Command (final):
  `python scripts/train.py --task=go1_pos_rough --num_envs=1280 --headless --seed=<S> --max_iterations=<M> --run_name=baseline_agile`
  from `repo/training/legged_gym/legged_gym` with `LD_LIBRARY_PATH=/home/kaveesh/miniconda3/envs/abs/lib:$LD_LIBRARY_PATH`.
- Artifacts: `logs/go1_pos_rough/<ts>_baseline_agile/model_<N>.pt` → copy to `checkpoints/baseline/agile/`
  with SHA256 + provenance manifest; never overwrite previous baseline ckpts.

### Convergence pilot (Step 4) — observations
- Run: same command, `--num_envs=1280 --seed=42 --max_iterations=300` (`logs_smoke/pilot_agile_1280.log`).
- 2.5 s/iter confirmed in training loop; mean episode length 44 → ~400 (near terminal cap),
  `rew_velo_dir` 0.006 → ≈1.9 at iter 197 — policy learning to move toward goal. Healthy convergence.

## 4. RA estimator training (`\hat f`: obs 19 → 1)

1. **Trajectory dataset regeneration** (regenerate; nothing usable exists):
   - Sources: JB controller w/ goal commands + agile policy rollouts (testRA loop), plus
     recovery-mode samples if needed for edge coverage. D_train / D_validation / D_test split
     by trajectory (not by transition) — spec in `BASELINE_EVAL_PROTOCOL.md`.
   - Capture `(state s_t, goal, ζ_switch_t, l(s_t))` with ζ (in-expert-band) at t+1 per RA spec,
     target `l(s_t) + 1.0·terminal-bound` for +1 adversarial bound (paper §IV-D).
   - Dataset size: paper uses thousands of trajectories / ~10^5+ transitions; target
     orders-of-magnitude parity with compute allowed; record actual numbers in results doc.
2. **Training**: exact RA code from repo (`scripts/train.py --trainRA`, `ERActor`, Bellman-MSE
   regression, MLP[19→64→64→1]+Tanh, 100×MSE, SGD lr=0.002, mom=0, γ=0.999999, ζ latest
   switch-path usage, obs: d_goal, d_v, θ, l... as in `go1_rec_config` obs=19) — NO architecture
   or loss changes (Phase-2 changes explicitly out of scope).
3. **Validation**: D_validation trajectory MSE + `false-safe` on threshold −ε_twist; save best.

## 5. Evaluation (baseline metrics, both RA-level and system-level)
- Defined in `BASELINE_EVAL_PROTOCOL.md`; testbed runs (JB+RA active) on D_test trajectories:
  goal reached rate, median position error, collision rate, recovery success rate, false-safe
  rate, false-recovery rate, RA activation/deactivation rates at collision moments.
- Eval env: `testbed.py` 3×3 flat override is for smoke only — use **training-style terrains**
  for in-distribution eval (matching paper's flat/simple eval setting per PAPER_SPEC), recorded exactly.

## 6. Reproducibility (Step 8)
- Pin: commit `9b95329` (repo unchanged), env snapshot (conda export), seed for every run,
  full command line, config used (which yaml/class + overrides), checkpoint SHA256,
  elapsed wall time, exact GPU/driver, dataset version & split hash.
- Baseline checkpoints at `checkpoints/baseline/{agile,recovery,ra}/`; never overwrite old.
- All run logs in `logs_smoke/`/`logs/` referenced in this doc + RESULTS.

## 7. Timeline estimate (measured)
- Agile full run to convergence: ≈ 800+ iters × 2.5 s ≈ 35–45 min (incl. 1 trial re-roll for seed).
- RA dataset gen: ~testRA loop ×my 4060 at 2.5 s/iter budgeted ~1–2 h.
- RA training: 135 k-iter inner loop (300×450 eval) — budget 2–4 h; inner eval steps dominate;
  feasible. Total baseline ≈ 1 day wall.
- NOT included: any Phase-2 work (D1/D2/D3, shifting, architecture changes) — out of scope here.