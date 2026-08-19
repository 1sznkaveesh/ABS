# RESUME STATE — SEED-1 SECOND-INSTANCE REPLICATION

**Updated:** 2026-08-19 15:41 (Phase 6 complete: Rounds 2 and 3 verified; awaiting τ fit — user-phase 5)
**Spec:** docs/SECOND_INSTANCE_REPLICATION_SPEC.md (frozen)
**Runner:** scripts_smoke/d1_repl_run.sh (phases 1-9; user phase numbering differs, see below)

---

## 1. WHAT IS ALREADY COMPLETE (verified, do NOT repeat)

| Item | State | Artifact / value |
|---|---|---|
| Seed-1 RA training (Phase 1) | **DONE** | `…/exported/RA/08_13_12-55-59_baseline_agile_seed1model_2000_ra.pt` — SHA-256 `3a08e96909c471dae82e993a0e6ef5e6b89e9792488cfeb81cf6fd7903d97364` (135,280 steps, seed 1) |
| OFF IID diag pools (user-phase 2) | **DONE** | `data_s1_diag/diag_iid_s21_off.pt` n_steps=77,935 SHA `9c81b7d8…097515`; `data_s1_diag/diag_iid_s22_off.pt` n_steps=112,497 SHA `f73a0bc8…3c157` |
| Calibration diags (ACTIVE; runner-phase 3) | **DONE** | `data_s1_diag/diag_s5_s21.pt` (9,483) SHA `b3adc002…`; `diag_s5_s22.pt` (9,513) SHA `fbe181c6…`; `diag_iid_s21.pt` (8,276) SHA `5fb3be42…` |
| 2M OFF replay build (user-phase 3) | **DONE** | `data_s1_diag/replay_iid_2m_off.pt` — **SHA-256 `c71a9cf2ab61ffec2f56fbc50f5048de84f9f9c37c4ec49837432e465665962b`** (2,000,000 tuples; manifest `replay_iid_2m_off_manifest.json`) |
| Sanity adaptation (runner-phase 5) | **DONE** | `…/RA_adapt/d1_off_sanity_s1/d1_off_sanity_s1_round1_full.pt` + manifest (2,000 steps; probe_before mean −0.6643 → probe_after mean −0.7986; replay_sha matches above) |
| **O/O adaptation Round 1 of 3 (user-phase 4)** | **DONE** | `…/RA_adapt/d1_off_l1e-3_s21_s1/d1_off_l1e-3_s21_s1_round1_full.pt` + head + manifest + stats — 45,000 steps, seed 21, 65 params, finite; online_loss_mean 0.3010, replay_loss_mean 0.2721, grad_norm_mean 2.172, head_delta_final 1.1547 |
| **O/O adaptation Round 2 of 3** | **DONE (accepted)** | `…d1_off_l1e-3_s21_s1_round2_full.pt` + head + manifest + stats — 45,000 steps (2,199 updates, cadence 20, 1020→44,980), seed 21, 65 params finite; loaded from round1_full (log-confirmed); head L2 delta r1→r2 0.387349; head_delta_final 1.3796; online 0.2929 / replay 0.2672 / grad_norm 2.0954; probe −0.7597→−0.7700; replay_sha `c71a9cf2…` match; canonical RA SHA re-verified after round |
| **O/O adaptation Round 3 of 3** | **DONE (accepted)** | `…d1_off_l1e-3_s21_s1_round3_full.pt` + head + manifest + stats — 45,000 steps (2,199 updates, cadence 20, 1020→44,980), seed 21, 65 params finite; loaded from round2_full (log-confirmed); head L2 delta r2→r3 0.262582; head_delta_final 1.5442; online 0.2933 / replay 0.2661 / grad_norm 2.0931; probe −0.7700→−0.7760; replay_sha `c71a9cf2…` match; canonical RA SHA re-verified after round |

## 2. WHAT IS CURRENTLY INCOMPLETE

- **O/O adaptation (3×45,000 steps): COMPLETE** (Rounds 1-3 verified; see table above).
- τ fit (D2a, user-phase 5): NOT STARTED.
- 18 held-out evals (user-phases 6-8): NOT STARTED.
- Gate computation + final report (user-phase 9): NOT STARTED.

## 3. ROUND 1 RESTART? — NO. ROUND 2 RESUME? — RESTART ROUND 2 FROM ROUND-1 FULL

- **Rounds 1-3 are complete and validated — do NOT re-run any round** (each `_full.pt` + manifest + stats verified; `roundN_latest.pt` are intermediate saves, not run artifacts).

## 4. EXACT NEXT COMMANDS (τ fit — user-phase 5)

Rounds 2-3 are complete (see Section 1). Next: τ fit via the runner:

```bash
cd /home/kaveesh/New/experiments/ABS
bash scripts_smoke/d1_repl_run.sh 7
```

(Phase 7 = τ fit D2a using `diag_s5_s21.pt` / `diag_iid_s21.pt` + the round-3 head; then runner phase 8 = evals, phase 9 = gates/report. **Do NOT launch these before the user's go.**)

## 5. VERIFIED INTEGRITY (as of this stop)

- Seed-1 RA SHA `3a08e969…` — unchanged.
- Replay SHA `c71a9cf2…` — unchanged (matches round-1 manifest `replay_sha`).
- Seed-0 corpus untouched (canonical RA `4aeb832f…`, OFF replay `844a57a7…`, model3000 `5cdcc780…`).
- `legged_gym` git tree clean; testbed.py `8d12872a…`.
- Round-1/2/3 full + intermediate latest: all load, 65 params, all finite.
- No processes running; nothing else was launched since Round 3 completed.

## 6. PROCESS / PHASE MAPPING (avoid confusion on the new workstation)

| User phase | Runner phase (`d1_repl_run.sh`) |
|---|---|
| 1 RA training | 1 |
| 2 OFF diags | 2 |
| 3 replay build | 4 |
| 4 adaptation (sanity + 3×45k) | 5 (sanity) + 6 (rounds) |
| 5 τ fit | 7 |
| 6-8 evals | 8 |
| 9 gates/report | 9 |
| (calibration diags) | 3 |