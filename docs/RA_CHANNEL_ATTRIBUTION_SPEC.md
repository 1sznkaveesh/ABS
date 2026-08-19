# RA_CHANNEL_ATTRIBUTION_SPEC.md

2x2 channel-attribution study. PREDECLARED on 2026-08-15, after the accepted
RECOVERY-OFF target-isolation study (docs/RECOVERY_OFF_TARGET_ISOLATION_RESULTS.md)
and BEFORE any collection or training for the new cells. This document locks
every quantity; no new held-out result is inspected before the spec is frozen.

Status of prior experiments (FINAL):
- D1/D2: docs/ONLINE_RA_RESULTS.md
- Postmortem: docs/D1_FAILURE_POSTMORTEM.md
- Target isolation (A/A = B, O/O = C): docs/RECOVERY_OFF_TARGET_ISOLATION_SPEC.md,
  docs/RECOVERY_OFF_TARGET_ISOLATION_RESULTS.md

---

## 1. Hypotheses

The residual IID false-safe degradation of D1-OFF (0.405% vs frozen 0.060%) is
not yet causally localized because the isolation study changed BOTH adaptation
channels together (replay source AND online rollout source). This study
separates the two channels.

- H_replay: the replay-target distribution dominates the residual IID
  degradation. Prediction: cells with OFF replay (O/x) have low IID fs; cells
  with ACTIVE replay (A/x) have high IID fs, regardless of the online channel.
- H_online: the online TD channel (S5-region rollouts, state distribution /
  feedback loop) dominates. Prediction: cells with OFF online (x/O) have low
  IID fs; cells with ACTIVE online (x/A) have high IID fs, regardless of replay.
- H_interaction: both channels are required to be OFF to obtain low IID fs
  (only cell O/O achieves it).
- H_null: no cell isolates the residual IID degradation; the target-
  distribution explanation is incomplete and another mechanism is at play.

## 2. Four cells

| cell | replay source | online rollout source | existing reference |
|---|---|---|---|
| A/A | recovery-ACTIVE | recovery-ACTIVE | EXISTING D1-ACTIVE (arm B; tag d1_l1e-3_s21, eval files eval/C_*.pt) |
| A/O | recovery-ACTIVE | recovery-OFF | NEW |
| O/A | recovery-OFF | recovery-ACTIVE | NEW |
| O/O | recovery-OFF | recovery-OFF | EXISTING D1-OFF (arm C; tag d1_off_l1e-3_s21, eval files eval/Coff_*.pt) |

A/A and O/O are reused from the accepted isolation study (identical protocol,
identical checkpoints, identical eval files). No compute is spent repeating
them. The new causal information comes from A/O and O/A.

## 3. Fixed variables (all four cells, identical)

- RA architecture: nn.Sequential(Linear(19,64), Tanh, Linear(64,64), Tanh,
  Linear(64,1), Tanh), loaded from the canonical offline checkpoint
  (sha 4aeb832f9ae0d484...);
- trainable set: head (layer 4) only, exactly 65 parameters; layers 0/2 frozen
  and asserted bitwise equal to canonical;
- optimizer: SGD lr 0.002, momentum 0; grad clip 1.0;
- lambda = 1e-3 (L2 toward canonical head weights on the replay loss);
- gamma = 0.999999; hindsight = 10; weight_end = 0.0; batch 200;
- update cadence: every 20 env steps after queue warm-up (i > queue_len);
  ratio online/replay = 1:1 (one 200-tuple online batch + one 200-tuple replay
  batch per update);
- schedule: 3 rounds x 45,000 env steps; round r resumes from round r-1 final
  checkpoint; process seed 21 for every round of every cell;
- rollout configuration: difficulty 2, friction [-0.2, 1.25], obstacle
  sampling per reset, S5 goal range U[9,11] for online rollouts;
- switch threshold v_pred > -0.05; recovery policy, agile policy, rewards,
  environment, target equation, hindsight construction: unchanged
  (SHA-guarded);
- evaluation harness: d1_eval_run.py, per-step diag logging, 420 s wall cap,
  recovery ACTIVE at eval (deployment semantics), held-out seeds 23/24/25.

## 4. Changing variables (the two factors only)

- replay source: ACTIVE = data_s5_diag/replay_iid_2m.pt
  (sha 30026371b88bf701..., recovery-active IID rollouts seeds 21/22);
  OFF = data_s5_diag/replay_iid_2m_off.pt
  (sha 844a57a721035fbf..., recovery-OFF IID rollouts seeds 21/22).
- online rollout source: recovery ACTIVE (switch executes) vs recovery OFF
  (switch evaluated every step, never acts), applied to the S5-region online
  rollouts of seed 21.

No other variable differs between cells. Source selection is via the existing
env vars: REPLAY_PATH (replay file) and RECOVERY_OFF (online rollouts). The
manifest records replay_path + recovery_off for every round (source labels).

## 5. Adaptation seeds

21 only (as in both accepted experiments). The replay data for both replay
sources comes from diagnostic rollouts of seeds 21/22 (fixed, existing).

## 6. Held-out test seeds

23/24/25, SEALED. They never enter replay sources, tuple construction, target
construction, checkpoint selection, probe sets, fitting, debugging, or
hyperparameter choice (asserted in code; both replay manifests list sources
with SHA and are 21/22-only).

## 7. Exact replay datasets

- ACTIVE: existing replay_iid_2m.pt (2,000,000 tuples; sources
  diag_iid_s21.pt + diag_iid_s22.pt; recovery-active; g_hs>0 fraction 0.053%).
- OFF: existing replay_iid_2m_off.pt (2,000,000 tuples; sources
  diag_iid_s21_off.pt + diag_iid_s22_off.pt; recovery-OFF; g_hs>0 fraction
  0.223%). Both built with the identical deterministic procedure (seed-0
  subset, cyclic walk), verified bitwise (T4/T10).

## 8. Exact online rollout datasets

Online rollouts are generated at training time by the official testbed.play()
under the D1 patches (difficulty 2, friction range, S5 goal range, no obstacle
resampling, no model-selection metric). The ONLY difference between online
conditions is whether the recovery switch executes (ACTIVE) or is evaluated
but inert (OFF) — a single-line patch
`recovery = zeros_like(v_pred).bool()` replacing
`recovery = (v_pred > -twist_eps).squeeze(-1)`, already unit-tested (T9).

## 9. Training schedule

Per new cell (A/O, O/A): 3 rounds x 45,000 env steps, one process per round,
resuming from the previous round's final checkpoint; canonical SHA verified
before/after every round; NaN/Inf in head params triggers the predeclared
F3-style rollback from the canonical backup and re-run of the affected round
(infrastructure only; protocol unchanged). Run tags:
- A/O: d1_ao_l1e-3_s21 (REPLAY_PATH=replay_iid_2m.pt, RECOVERY_OFF=1)
- O/A: d1_oa_l1e-3_s21 (REPLAY_PATH=replay_iid_2m_off.pt, RECOVERY_OFF=0)

## 10. Metrics (all per-seed AND pooled, mean +/- std across seeds 23/24/25)

For each cell x shift (iid, s5_goal_distance), identical to the accepted
isolation study:
- episodic outcome rates: collision %, reach %, timeout %;
- false-safe (episodic: collision without recovery activation) — IID fs is the
  primary endpoint;
- AUC(v_last | collision vs rest); decision-boundary AUC restricted to
  v_last in [-0.20, +0.10];
- collision cut vs CTRL (pp); reach delta vs CTRL (pp);
- recovery activation (episodic % and per-step %);
- failed-recovery (collision with activation); recovery ending in reach;
- per-step decision-boundary metrics: fraction of collision STEPS with
  v_pred <= -0.05 (per-step miss rate at the switch); fraction of collision
  steps above threshold; P(collision | v_pred bin) on the fixed bins
  [-1,-0.3), [-0.3,-0.15), [-0.15,-0.10), [-0.10,-0.07), [-0.07,-0.05),
  [-0.05,-0.03), [-0.03,-0.01), [-0.01,0.01), [0.01,0.05), [0.05,0.10),
  [0.10,0.30), [0.30,1.0);
- mechanistic trajectory per round: value mean/std (probe), fraction below
  threshold (probe), activation rate, head delta, online loss, replay loss,
  target distribution (replay manifest g_hs>0 fraction), collision-hindsight
  frequency, grad norms, NaN/Inf count.

## 11. Causal interpretation rules (predeclared; applied to the FULL pattern
    across IID + S5 + decision-boundary, not to a single metric)

Let fs_cell denote pooled IID false-safe (primary), with the same pattern
checked on collision, activation, boundary AUC, and above-threshold fraction.

- If OFF replay fixes most of the IID degradation regardless of online source
  (O/A ~ O/O << A/A ~ A/O): replay-target distribution is the dominant cause.
- If OFF online fixes most of the IID degradation regardless of replay source
  (A/O ~ O/O << A/A ~ O/A): online TD state distribution / feedback is dominant.
- If only O/O is low (O/O << A/O, O/A, A/A): both channels are required
  (interaction).
- If no cell separates (all new cells near A/A or near O/O without a channel
  pattern): the target-distribution explanation is incomplete for the residual
  IID degradation; another mechanism must be investigated.

Secondary rules:
- S5 safety (fs, AUC, above-threshold fraction) must remain strong in the
  winning cell (S5 fs <= 0.50% bar from the accepted study, as a sanity
  reference, not a gate).
- Overall tradeoff: the best cell minimizes IID fs while keeping S5 fs low,
  IID AUC >= 0.85 and S5 AUC >= 0.80 (guards from the accepted study).

## 12. Failure criteria

- If a new cell fails on infrastructure (NaN/Inf, crash): resume from the last
  verified round checkpoint; the protocol is unchanged. rc=124 from
  `timeout 420` is benign.
- If a new cell's manifests show source labels inconsistent with the cell
  definition (replay_path / recovery_off mismatch), the cell is re-run from
  round 1.
- Scientific failure of a cell (metric outcome) is a RESULT, not an error, and
  is reported honestly.

## 13. Anti-leakage rules

- Seeds 23/24/25 never enter replay sources, tuple construction, targets,
  checkpoint selection, probes, fitting, debugging, or hyperparameter choice.
  Asserted in code (source checks, manifest contents; both replay manifests
  list 21/22-only sources with SHA).
- All hyperparameters are fixed by this spec BEFORE any collection/training;
  no A/O or O/A training result or eval is inspected before both new cells
  complete all three training rounds AND all 12 eval runs.
- The analysis script runs last and reads only eval files (23/24/25), replay
  manifests, and round manifests/checkpoints.

## 14. Implementation gate (before any long training)

1. audit the existing D1 implementation — DONE (accepted study): the two
   factors are already independently controlled by existing env vars
   REPLAY_PATH (replay file selection) and RECOVERY_OFF (online rollouts);
   NO code change to d1_adapt_run.py is required for the new cells;
2. unit tests (test_d1_units.py, extended): new T12 asserts the cell control
   matrix maps (REPLAY_PATH, RECOVERY_OFF) -> (replay sha, recovery setting)
   exactly as defined in Section 4; existing T1-T11 re-run unchanged
   (target equation, hindsight, 65-param head bitwise-unchanged; T9 recovery
   patch; T10 OFF replay schema/positivity; T11 seed isolation);
3. verify frozen artifact SHAs (canonical 4aeb832f..., agile 5cdcc780...,
   recovery ce9aab32..., testbed.py 8d12872a...);
4. verify adaptation/test seed isolation (both replay manifests 21/22-only;
   eval seeds 23/24/25 never referenced by any training script);
5. tiny non-scientific sanity runs: SANITY=1 for cell A/O (tag d1_ao_sanity)
   and cell O/A (tag d1_oa_sanity), 2000 steps each; finite losses, canonical
   intact, manifest labels correct;
6. STOP and verify before the full runs.

## 15. Required final report (docs/RA_CHANNEL_ATTRIBUTION_RESULTS.md)

Answer: (1) is the residual IID degradation caused mainly by replay source?
(2) mainly by online-rollout source? (3) is there an interaction? (4) does S5
safety remain strong in the winning cell? (5) which cell gives the best overall
tradeoff? (6) does the target/distribution-mismatch explanation survive?
(7) which mechanism is now supported most strongly? (8) what remains
unresolved? Include the full 2x2 table and per-seed results; report mean +/-
std across held-out seeds. Separate FACT / RESULT / CAUSAL INFERENCE /
ALTERNATIVE EXPLANATION. End with the professor-level: Original problem / D1
failure / Target-isolation result / Channel attribution / Final mechanism /
Remaining limitation / Next research direction (declared, NOT started).
STOP after the report.