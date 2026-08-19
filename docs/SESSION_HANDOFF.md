# ABS Session Handoff — 2026-08-14 (session end)

## What is complete
- **Agile baseline (frozen, NOT to be modified):** 3 seeds × 4000 iters, 1280 envs, 245,760,000 timesteps each.
  Selection per CHECKPOINT_SELECTION_PROTOCOL (earliest gate-passing, held-out test):
  - Seed 0 → C3000 (SHA `5cdcc780f1204ff79a28f9a988122e68e13411292c7bc849226ebb0064dd658f`) test 74.43±0.02% / 24.35±0.04%
  - Seed 1 → C2000 (SHA `039e88a38c2d8301695ca1b645affcf6722d18917340fa9102966073e20c640c`) test 75.36±0.15% / 23.85±0.12%
  - Seed 2 → C2000 (SHA `ac0a90e3207b43c2986b69f65c7f09584c05a39fcaf07c1a3e5e68a025fa67cb`) test 78.78±0.03% / 18.58±0.15%
  - Multi-seed: reach 76.19±1.86%, collision 22.26±2.56%; peak-then-degrade replicates in all 3 seeds.
- **RA audit:** `docs/RA_READINESS.md` — RA = Reach-Avoid value network (NOT RMA). Paper Sec. V vs testbed.py
  mapped; core mechanisms MATCH (19-dim obs, eq.16 loss, hindsight ζ softening, V_threshold=−0.05, twist-gradient
  recovery); 2 deviations documented (online TD vs offline dataset; difficulty=1 data) — accepted as repo-official.
- **RA pre-flight probe:** `scripts_smoke/ra_probe.py` PASSED — frozen ckpt SHA intact through probe; ra_vf 5505
  params; gradients reach all 6 param tensors; loss finite; ra_obs (n,19); policy obs (n,61); actions (n,12);
  RA output ∈ [−1,1].
- **RA training (official, seed-0 C3000):** COMPLETE — 135,280/135,000 steps, healthy learning:
  loss 0.766→0.307, false-safe 1.00→0.21, false-reach 0.00, standard values init −0.36 / die 1.00 / turn −0.52
  (all save criteria met). 263 auto-saves. Trained net restored to canonical path (see below).

## What was running / stopped
- RA training run: ended naturally (loop finished). PID gone. Log: `logs_smoke/ra_train_seed0_c3000.log`.
- testRA control eval (EVAL_SEED=22): started 02:42 by the s21/s22/s23 loop; was still running when the loop
  was interrupted by the user; allowed to finish naturally via its `timeout 400` (exited ~02:49, 21,383 eps).
  NOT killed with kill -9; no orphan processes remain (verified: 0 testbed/eval processes).

## Evaluation status (test_ra env, RA-disabled control = constant −1 value net)
| seed | reach | collision | timeout | eps |
|---|---|---|---|---|
| s21 | 80.17% | 18.42% | 1.41% | 21,521 |
| s22 | 80.35% | 18.17% | 1.48% | 21,383 |
| s23 | — | — | — | NOT RUN (only crashed attempt from control-on-CPU bug at 02:35) |
- s23 control run MISSING; trained-RA testRA runs (s21/s22/s23) NOT started yet.

## Important: control/trained net swap state
- During control evals, the trained RA was moved to `/tmp/opencode/ra_trained_backup.pt` and the constant−1
  control was placed at the canonical path. After the eval process exited, the trained RA was RESTORED to:
  `logs/go1_pos_rough/exported/RA/08_12_12-57-10_baseline_agile_seed0model_3000_ra.pt`
  (verified SHA `4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6`, output range −0.99..0.72).
  Do NOT re-run control evals without re-doing this swap and restoring afterward.

## Git / integrity
- repo commit `9b95329` unchanged; `git status` clean; frozen baseline model_3000.pt SHA unchanged.

## Errors / warnings observed
- Control net saved on CPU → testbed loads without .cuda() → device mismatch crash (fixed by saving on cuda).
- get_args() is a CLI parser — pass argv, not kwargs (ra_probe.py fixed).
- isaacgym must be imported before torch (fixed in ra_probe.py).

## Files
- `docs/RA_READINESS.md`, `docs/BASELINE_RESULTS.md`, `docs/RESEARCH_LOG.md`
- `scripts_smoke/ra_probe.py` (probe, PASSED), `scripts_smoke/eval_seed_run.py`
- Logs: `logs_smoke/ra_train_seed0_c3000.log`, `logs_smoke/test_ra_control_c3000_s{21,22}.log`
- Checkpoints: frozen baselines (3, above); trained RA net (path above); control net at `/tmp/opencode/ra_disabled_control.pt`; trained backup at `/tmp/opencode/ra_trained_backup.pt`

## Exact next step (tomorrow)
Complete the controlled RA sanity experiment:
1. Run testRA with the TRAINED RA (net already in place): `EVAL_SEED=21|22|23 python
   scripts_smoke/eval_seed_run.py --task=go1_pos_rough --num_envs=1000 --headless
   --load_run=08_12_12-57-10_baseline_agile_seed0 --checkpoint=3000 --testRA` (×3 seeds).
2. Run the missing control s23 (swap in `/tmp/opencode/ra_disabled_control.pt`, run s23, restore trained net).
3. Write `docs/RA_SANITY_RESULTS.md` (exact config, starting ckpt+SHA, trainable params, grad/update
   verification from probe, RA output stats, baseline vs control vs RA tables, abs/rel diffs, anomalies,
   READY/NOT READY verdict). Do NOT start full multi-seed RA training until the sanity report is written.

## Status
STATUS: SAFE TO LEAVE
Current experiment: RA sanity (train phase done; eval phase partially done — see next step)
Latest checkpoint: RA value net `08_12_12-57-10_baseline_agile_seed0model_3000_ra.pt` (SHA 4aeb832f…) + frozen baselines (3)
Processes still running: none (verified 0)
Important files: docs/RA_READINESS.md, docs/BASELINE_RESULTS.md, logs_smoke/ra_train_seed0_c3000.log, scripts_smoke/ra_probe.py
Exact next step: run testRA evals s21/22/23 with trained RA → control s23 → write docs/RA_SANITY_RESULTS.md → verdict