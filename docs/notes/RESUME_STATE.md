# RESUME STATE — Target-Formulation Experiment (H cell, mid-round-3 abort)

Created 2026-08-17 (workstation handoff). H Round 3 was ABORTED mid-loop by the
user; everything completed before it is preserved and verified. No code changes
were made during the abort. Design authority: `docs/TARGET_FORMULATION_REVIEW.md`
+ `docs/TARGET_FORMULATION_IMPLEMENTATION.md`.

## 1. Current state (verified)

- **H Round 1: COMPLETE** — `d1_th_round1_full.pt` + `_head.pt` + `_manifest.json`
- **H Round 2: COMPLETE, VALID** (verified: loadable, 65 trainable, finite)
  - checkpoint: `/home/kaveesh/New/experiments/ABS/repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th/d1_th_round2_full.pt`
  - manifest:   `/home/kaveesh/New/experiments/ABS/repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d1_th/d1_th_round2_full_manifest.json`
  - manifest fields: round=2, target_mode=H, seed=21, round_steps=45000,
    updates=2199, sanity=0, recovery_off=true, replay_sha=844a57a721035fbf,
    canonical frozen sha=4aeb832f9ae0d484 (all four frozen SHAs recorded in `frozen`)
- **H Round 3: ABORTED mid-loop** — only partial `d1_th_round3_latest*.pt`,
  `d1_th_round3_latest_manifest.json`, `d1_th_round3_stats.json` exist
  (stats json may be truncated). NO `d1_th_round3_full*` artifacts. Do NOT
  delete these partial files; they are overwritten by the resume run.
- **Canonical RA SHA:** `4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6` — intact
- **Agile SHA:** `5cdcc780f1204ff79a28f9a988122e68e13411292c7bc849226ebb0064dd658f` — intact
- **Recovery SHA:** `ce9aab3205045948d22880f5f7039d8919ba0a3d99ba9eb8c6cfa2877fd7e0a4` — intact
- **OFF replay SHA:** `844a57a721035fbf7cc09f67160366618e656c357057a7f40ff0dafde2233ff4` — intact
- **Git:** repo `repo/training/legged_gym` clean (no modified files), HEAD
  `9b95329` ("Updated required numpy version")
- **testbed.py:** unmodified (sha `8d12872a…`), canonical never overwritten

## 2. Safety monitoring — H rounds 1–2 (no instability)

| metric | round 1 | round 2 |
|---|---|---|
| online loss mean | 0.202 | 0.194 |
| replay loss mean | 0.228 | 0.235 |
| l2 loss mean | 2.97e-4 | 6.15e-4 |
| grad norm mean | 4.57 | 4.63 |
| head delta final | 0.692 | 0.864 |
| probe mean (after) | −0.297 | −0.283 |
| probe std (after) | 0.526 | 0.540 |
| NaN/Inf | none | none |

Probe mean moved −0.554 → −0.297 (round 1) → −0.283 (round 2); expected
clamp effect (over-activation risk remains the declared monitoring item for
round 3; gate G3 actE ≤ 65% decides at eval).

## 3. EXACT RESUME COMMAND — H ROUND 3 (do NOT restart from round 1)

From `/home/kaveesh/New/experiments/ABS/scripts_smoke`, in the `abs` conda env
with `LD_LIBRARY_PATH=/home/kaveesh/miniconda3/envs/abs/lib`:

```bash
source /home/kaveesh/miniconda3/etc/profile.d/conda.sh && conda activate abs && \
export LD_LIBRARY_PATH=/home/kaveesh/miniconda3/envs/abs/lib && \
ADAPT_SEED=21 ROUND=3 ROUND_STEPS=45000 LAMBDA=1e-3 RUN_TAG=d1_th SANITY=0 \
RECOVERY_OFF=1 \
REPLAY_PATH=/home/kaveesh/New/experiments/ABS/data_s5_diag/replay_iid_2m_off.pt \
TARGET_MODE=H \
python d1_adapt_run.py --task=go1_pos_rough --num_envs=1000 --headless \
  --load_run=08_12_12-57-10_baseline_agile_seed0 --checkpoint=3000 \
  --trainRA --testRA --seed=21
```

Behavior on resume (by design, no code change): the script initializes round 3
from `d1_th_round2_full.pt` (`ROUND-1` chaining), runs the full 45,000-step
round, and writes `d1_th_round3_full.pt` + manifest. Round 3 is NOT
resumable mid-loop; a full round-3 run is the correct resume. The partial
`d1_th_round3_latest*` files are overwritten during the run.

## 4. Remaining plan after H round 3 (NOT started; unchanged from protocol)

1. H round 3 → verify manifest (round=3, updates≈2200, no NaN/Inf, SHA intact).
2. Run A cell: same command with `RUN_TAG=d1_ta TARGET_MODE=A`, rounds 1–3.
3. Held-out evals (seeds 23/24/25, IID + S5 goal-distance, num_envs=1000,
   420 s SIGTERM-save, 12 artifacts) for both round-3 heads.
4. Validate artifacts; compute gates G1–G4 (G1: IID fs ≤ 0.20%; G2: S5 fs
   ≤ 0.10%; G3 stability; G4 mechanism mean ≥ −0.75 / activation ≥ 6%).
5. Write `docs/TARGET_FORMULATION_RESULTS.md`; STOP (no auto-launch of any
   next experiment).