# Checkpoint Selection Protocol (agile baseline)

Date: 2026-08-12. Applies to agile baseline seeds 0/1/2 (and any future trained module).
Goal: select THE baseline checkpoint for each seed with a validation/test separation that is
(a) pre-declared, (b) independent of training, (c) never optimized to cherry-pick.

## 1. Streams (data separation)
The repo's eval (`testbed.py`, difficulty=2 hard override) samples per-episode randomness from
the torch CUDA RNG and numpy RNG (goal commands via `torch_rand_float`, obstacle layouts via
`uniform_` on cuda tensors in `sample_obstacle_test`, timer via uniform). Isaac Gym env
creation terrain/init also consumes randomness. Therefore:

- **VALIDATION stream** — eval runs seeded `EVAL_SEED ∈ {11, 12, 13}`.
  Used ONLY for checkpoint selection.
- **TEST stream** — eval runs seeded `EVAL_SEED ∈ {21, 22, 23}`.
  Used ONLY once, after the checkpoint is frozen, to measure final held-out metrics.
- The two streams use disjoint, pre-registered seeds; the test stream is never run before
  selection and its seeds are never used during selection.
- Implemented WITHOUT modifying repo code: `scripts_smoke/eval_seed_run.py` sets
  `torch.manual_seed / torch.cuda.manual_seed_all / np.random.seed(EVAL_SEED)` then invokes
  the unmodified `testbed.play()` in a fresh process (one env per process as required by Isaac
  Gym). Repro check: two runs with the same seed must produce identical totals (validated).

## 2. Selection procedure (per seed)
1. Train one seed: `train.py --task=go1_pos_rough --num_envs=1280 --headless --seed=<S>
   --max_iterations=4000 --run_name=baseline_agile_seed<S>`; checkpoints every 200 iters.
2. Evaluate candidate checkpoints {1000, 2000, 3000, 4000} (same points for all seeds) on the
   VALIDATION stream: 3 eval-seed runs × ≥10,000 episodes each (paper: 10k episodes).
3. Selection criterion (paper Table III πAgile row, 1σ slack, pre-declared in
   BASELINE_TRAINING_PLAN.md §1): a checkpoint "passes" iff validation-mean
   success ≥ 73.1% AND validation-mean collision ≤ 25.6%.
4. **Select the EARLIEST checkpoint that passes** (ties broken deterministically by iteration
   count, lower wins). Rationale: earlier = closer to paper's ~800-iter convergence, more
   sim-to-real margin, and avoids reward-seeking drift; pre-declared, no cherry-picking.
5. If NO candidate passes → seed fails the gate; report and do NOT backfill by picking a
   non-passing checkpoint. (Do not tune training to force a pass.)
6. Freeze the selected checkpoint. Run the TEST stream (3 × ≥10k episodes) — reported
   separately as held-out test metrics. Selection is final at that point.

## 3. Data/apopulation defined
- Selection input: validation stream only.
- Held out: test stream only.
- Same env/eval configuration for both streams (identical command except EVAL_SEED).
- The training data (on-policy rollouts) is separate from both.

## 4. Gate (paper-derived, not invented)
- agile-only: success ≥ 73.1% (paper 77.3±4.2, −1σ) AND collision ≤ 25.6% (paper 21.7±3.9, +1σ).
- ABS system gate (used later, after RA): success ≥ 74.7% AND collision ≤ 8.6% (paper 79.1±4.4 /
  5.7±2.9). RA-level gates defined in BASELINE_EVAL_PROTOCOL.md §2.

## 5. Cross-seed consistency & reporting
- Report per seed: selected checkpoint (or FAIL), validation metrics (mean±std over 3 eval
  seeds), test metrics (mean±std over 3 eval seeds).
- Cross-seed: compare success, collision, best-checkpoint index, reward, episode length,
  terrain level (same-iteration aligned values); do NOT average across different checkpoints.
- Aggregate test metrics as mean±std over the 3 seeds IF checkpoints are comparable, else
  report individually with justification.

## 6. Integrity
- All eval runs: record EVAL_SEED, checkpoint SHA256, episodes, full print block, command.
- Never overwrite baseline checkpoints; never use test-stream numbers during selection.