# RESEARCH_LOG.md — ABS project

## 2026-08-12 — Phase 1A/1B/1C/1D (this session)

### Environment / workspace
- Confirmed real host: Linux Mint 21.3, RTX 4060 Laptop 8 GB, driver 595.84.
- Persistent workspace = `/home/kaveesh/New/experiments/ABS/`. The earlier
  `/tmp/ABS_PROJECT` was an ephemeral sandbox layer that was WIPED; all Phase-0 docs
  recreated here persistently.
- Discovered the official repo moved: `TairanHe/ABS` → **404**; canonical is
  **`LeCAR-Lab/ABS`** (cloned, HEAD `9b95329`, branch main, clean).
- Created `abs` conda env (clone of working `gated_rma`): Isaac Gym 1.0rc4 + torch
  2.2.2+cu121 + numpy 1.23.5; installed `rsl_rl` + `legged_gym` with `-e --no-deps`.
  Verified isaacgym imports (needs LD_LIBRARY_PATH + isaac-before-torch).

### Paper verification (Phase 1B)
- Extracted full arXiv 2401.17583v3 text to `paper_text.txt`; captured exact RA math,
  rewards, obs/action spaces, DR, RL hyperparameters, training costs.
- Corrected two Phase-0 errors: RA is a Bellman-MSE value regression (not a classifier);
  switching direction is V̂<V_thr→agile, V̂≥V_thr→recovery.

### Code trace (Phase 1C)
- Traced RA end-to-end in `testbed.py` + configs; documented architecture
  (MLP[19,64,64,1]+Tanh), SGD lr=0.002, threshold −0.05, twist search, bundled
  recovery policy, checkpoint I/O, grad flow. See `RA_CODE_TRACE.md`.

### Paper vs code (Phase 1B/1C)
- Built `PAPER_CODE_DISCREPANCIES.md` (35 rows). Decision: reproduce **(B) released
  implementation**; log A/B differences.

### Reproduction plan (Phase 1D)
- `REPRODUCTION.md`: README commands verbatim; PAPER-SCALE vs SMOKE-SCALE; recovery
  uses bundled checkpoint; ray-prediction skipped for sim RA baseline.

### Key facts
- No agile/RA checkpoints bundled → must train. Recovery bundled (recover_v4_twist.pt).
- Control dt=0.02 s (50 Hz), agile obs 61-d, recovery obs 49-d, RA obs 19-d.

## Next (Phase 1E/1F)
- Run SMOKE-SCALE pipeline end-to-end on 8 GB; integrity checks incl. deterministic
  threshold test; then STOP and produce Phase-1 report.

## 2026-08-12 — Phase 1E/1F smoke execution (takeover session)

### Stage 1 — agile smoke training (10 iters, 64 envs, ~10 s) — DONE, exit=0
- `train.py --task=go1_pos_rough --num_envs=64 --max_iterations=10 --seed=42`
- Policy at `logs/go1_pos_rough/08_11_22-29-53_/model_10.pt` (sha256 90a43f0d…).
- Expected: garbage policy (Mean reward −48, ep_len ~124/450). Logs in `logs_smoke/stage1_agile_train.log`.

### Stage 2 — RA training smoke (64 envs, bounded 300 s) — PARTIAL, killed by timeout exit=124
- `testbed.py --task=go1_pos_rough --num_envs=64 --headless --trainRA --seed=42`
- RA Bellman-MSE loss converged 0.3024 → 0.0007 per batch as expected (final logged
  value at step 14460). Pipeline (data stream, hindsight ζ softening, Bellman target,
  SGD lr=0.002, save gate) executes.
- Save gate requires `die_v>0.2 AND start_v<−0.1 AND turn_v<−0.1 AND i>3000`;
  the smoke RA never satisfies it (garbage rollouts) → no checkpoint produced by the
  training loop itself. That is expected at smoke scale.

### Stage 3 — deterministic switching test — DONE, ALL PASS
- `scripts_smoke/test_switching.py`: real `testbed.twist_eps=0.05`, real V_thr=−0.05,
  real comparison `recovery=(v_pred>−twist_eps)`, real `recover_v4_twist.pt` (obs 49 → act 12).
- Confirmed: V≥−0.05 → recovery; V<−0.05 → agile. RA output finite+bounded.

### Stage 4 — testRA full-loop smoke — DONE (bounded, per-episode metrics)
- CONTEXT: the previous session's testRA run "hung" after `Loaded policy from:` (log
  ended there, exit=124). On takeover, `logs/go1_pos_rough/exported/` did not exist at
  all — the previous checkpoint artifact was gone. The exact previous-session state is
  not reconstructible; what matters is what was verified live on this machine today:
- Defect 1 (verified): a CPU-saved RA checkpoint makes --testRA crash at
  `testbed.py:319` (`v_pred = ra_vf(ra_obs)`) with
  `RuntimeError: cpu and cuda:0 device mismatch`. Production saves happen after
  `ra_vf.to('cuda')` (testbed.py:206); `torch.load` (testbed.py:220) has no
  map_location, so a CPU-saved module breaks the loop.
- FIX: `scripts_smoke/create_ra_ckpt.py` now `.to("cuda")` before `torch.save`,
  and recreates the checkpoint at the exact path testbed.py derives from the policy
  name (policy_name[:-3]+'_ra.pt').
- With the fix, the FULL --testRA loop runs: RA load → v_pred → threshold → twist
  search (10 iters, backward through ra_vf) → recovery/agile switch → env.step →
  per-episode metrics (collision/reach/timeout rates, recovery activation/success
  rates, RA on/off collision attribution). 379+ episodes logged.
  The full loop is 300×450=135,000 iterations (paper eval scale, ~1 h at 4 envs on
  this GPU); the smoke run is bounded and per-episode blocks are the metrics output.

### Stage 5 — baseline integrity verification — ALL PASS
- `scripts_smoke/verify_baseline.py`: 14 checks — agile ckpt loads (61→12), RA arch
  MLP[19,64,64,1]+Tanh on cuda, outputs finite/bounded/no-NaN, threshold −0.05,
  recovery policy 49→12 finite, RA weights unchanged by twist-search backward pass.

### Verified doc corrections (Phase 1B/1C round 2)
- RA obs: velocities raw ground-truth (legged_robot.py:122-124, never noise-injected),
  goal x,y noise-free, only rays block carries obs noise.
- Episode length: timer_left=U(7,9) s ⇒ 350–450 steps; max_episode_length=450 ceiling.
- Hindsight ζ ramp: code overwrites 10 pre-terminal frames with −1.0…0.8 (terminal 1.0)
  ⇒ 11-frame ramp −1.0→1.0; paper says "−0.8,…,1.0 for last 10 timesteps". Same slope.
- ζ indexed at t+1 in code (g_hs_queue[t+1]) vs Eq.17 ζ(s_t) — already recorded row 4.

### Key facts / blockers
- RA checkpoint is NOT produced by smoke trainRA (the save gate
  `die_v>0.2 AND start_v<−0.1 AND turn_v<−0.1 AND i>3000` never fires when rollouts
  come from a garbage agile policy) → smoke testRA requires the synthetic ckpt from
  `create_ra_ckpt.py`; nothing is learned, so NO safety numbers are meaningful.
  Paper-scale agile+RA training is the only path to real ABS eval, and the eval loop
  (135k steps) is ~1 h even at 4 envs on this GPU.
- Everything ran with the repo untouched (git clean at 9b95329); all smoke scripts kept
  OUTSIDE the repo in `scripts_smoke/`; artifacts in gitignored `logs/`.

## Phase 0 summary (earlier session)
- Identified ABS as the target; read full paper; initial docs drafted (since wiped and
  recreated). Hypothesis: offline RA may miscalibrate under deployment distribution
  shift. Proposed D1 (replay-regularized head adaptation) as primary, D2 (calibration
  layer) as baseline/ablation. These remain DESIGN HYPOTHESES, not conclusions.

## 2026-08-13: Seed-1 4096-env run marked INVALID
- During a system-cleanup detour, seed 1 was accidentally launched with `--num_envs=4096`
  (run dir `08_12_17-15-27_baseline_agile_seed1`, model_0..400, log `logs_smoke/baseline_agile_seed1.log`).
- Verified baseline = **1280 envs** (BASELINE_TRAINING_PLAN.md §1; seed-0 total timesteps
  245,760,000 = 4000 iters × 48 steps × 1280 envs confirms seed 0 used 1280).
- Status of the 4096 run: **INVALID / NON-BASELINE**. Its checkpoints/logs are preserved for
  diagnostics only and MUST NOT be used in baseline metrics or checkpoint selection.
- Launch env activation fix documented: `source /home/kaveesh/miniconda3/etc/profile.d/conda.sh
  && conda activate abs` (bare `bash -c` does not activate conda). Verified working.
- Next: relaunch valid seed 1: 1280 envs, seed=1, 4000 iters, same config as seed 0.

## 2026-08-13: Valid seed-1 launch attempt #1 aborted — GPU power throttle
- Launched valid seed 1 (1280 envs, seed=1, run 08_13_12-02-36_baseline_agile_seed1).
- Iter time 77.46 s (seed 0: 2.5 s). Diagnosis: clocks_event_reasons.active=0x4 (SwPowerCap),
  SM clock pinned 210 MHz, Current Power Limit 80 W (max 140 W). GPU 100% util but throttled.
- Status: **INVALID / NON-BASELINE (hardware throttle)**. Run killed at iter ~12. Not usable.
- Action: reboot laptop to reset driver/EC power state; after reboot, verify clocks under load
  BEFORE relaunching (short pilot: expect ~2.5 s/iter and SM clock > 1000 MHz).

## 2026-08-15: D1/D2 online RA adaptation experiment — COMPLETE
- Implementation: `scripts_smoke/d1_common.py`, `d1_replay_build.py`, `d1_adapt_run.py`,
  `d2_fit_run.py`, `d1_eval_run.py`, `d1_analyze.py`, `test_d1_units.py` (73/73 checks).
  Source re-exec of testbed.play (repo untouched, commit 9b95329; canonical RA SHA
  4aeb832f9ae0d484 verified before/after every round).
- Replay buffer: 2M tuples from diag_iid_s{21,22}.pt only (sha 30026371b88bf701).
- D2 fits (seeds 21/22 only): D2a tau=-0.184 (false-safe 0.703, unnecessary 0.297<=0.30);
  D2b p_thr=0.20 (false-safe 0.998, map monotone).
- D1 training: 3 rounds x 45,000 steps, seed 21, head-only SGD lr 0.002, clip 1.0,
  online 200 + replay 200; lambdas 1e-3 (tag d1_l1e-3_s21) and 1e-2 (d1_l1e-2_s21).
  No NaN/Inf; canonical intact after every round. Round 3 (lambda 1e-3) restarted once
  after a user abort (per spec section 2.7, from round-2 final checkpoint).
- Sanity run (SANITY=1, tag d1_sanity): 49 updates, finite losses, head moved small
  (head_delta 0.137); labeled non-scientific, not used as results.
- Held-out evals (seeds 23/24/25, 420s protocol, 36 runs): A (frozen), CTRL (RA off),
  B2a, B2b, C (lambda 1e-3), Cp (lambda 1e-2) x {iid, s5_goal_distance}.
  Frozen baseline reproduces Phase 2F (S5: fs 0.974% vs 0.92%, AUC 0.643 vs 0.640,
  cut -8.60pp vs -9.10pp; IID: fs 0.060% vs 0.04%, AUC 0.883, cut -13.44pp vs -13.30pp).
- RESULTS (pooled 23/24/25, spec section 6 thresholds):
  * D1 C (lambda 1e-3) S5: fs 0.825% (FAIL, thr 0.20), AUC 0.801 (PASS, thr 0.80),
    reach_delta -1.23pp (PASS, thr -8.5), cut -5.51pp (FAIL, thr +9.5).
  * D1 Cp (lambda 1e-2) S5: fs 1.113% (FAIL), AUC 0.808 (PASS), reach -0.59pp (PASS),
    cut -5.03pp (FAIL).
  * IID: C/Cp fs 2.511%/2.594% (FAIL, thr 0.08), AUC 0.974 (PASS, thr 0.85),
    reach +0.59/+0.40 (PASS), cut -4.10/-3.76 (FAIL, thr +12.0).
  * F1 FAIL (fs not reduced <=0.50%), F2 FAIL (IID fs > 0.08%), F4 PASS (IID AUC 0.974),
    F6 PASS (D2 insufficient: B2a S5 fs 0.904% > 0.50%), F9 PASS (S5 AUC 0.808 >= 0.55),
    F5: cross-seed fs std 0.088pp (S5) / 0.056pp (IID), F3: no instability.
- CONCLUSION: D1 with the predeclared protocol does NOT meet the collision-reduction
  (F1/F2) goals; it substantially improves ranking (AUC 0.643 -> 0.801 S5, 0.883 -> 0.974
  IID) and preserves reach (reach_delta -1.23pp vs frozen -7.98pp) at the cost of
  collision cut (-5.51pp vs frozen -8.60pp). Mechanism: head pushes v_pred more negative
  (v_far -0.540 -> -0.651), fewer activations (act 60.4% -> 53.7%), reduced but positive
  safety; not the targeted far-goal discrimination. Details: docs/ONLINE_RA_RESULTS.md.
- EXPERIMENT COMPLETE. No further runs, tuning, or design changes per protocol.

## 2026-08-15: D1/D2 postmortem (read-only) — mechanism identified
- Postmortem analysis of the completed D1/D2 experiment using ONLY existing
  artifacts (eval diag seeds 23/24/25, replay buffer, D1 round-3 ckpts, D2 fits,
  manifests, runlogs); script scripts_smoke/d1_postmortem.py; no new data.
- Verified net loads and step pairing (recovery[t] == (v_pred[t+1] > -0.05);
  v_pred[0] is a pre-loop leftover; C_iid_s24 has v_pred with T rows, aligned).
- Key findings:
  * IID: D1 collapsed the value scale (v mean -0.646 -> -0.848; 98.7% steps below
    -0.05 vs 92.4%); same-state delta-v -0.165; activation 53.5% -> 24.2% episodic,
    7.6% -> 1.3% per-step; collisions 5.10 -> 14.45%; fs 0.060% -> 2.511% (28 ->
    1266 episodes). Collision-state values barely moved (-0.46 -> -0.48).
  * S5: D1 raised collision-state values (dv +0.26; v -0.49 -> -0.23; AUC 0.643 ->
    0.801) but 82% of collision steps still below -0.05; recovery re-timed (fires at
    episode start, 42 vs 65 steps) -> failed-recovery 1.0% -> 4.2%, collisions
    1.98% -> 5.07%.
  * Root cause: hindsight targets from recovery-active rollouts (replay 99.94%
    "safe" targets, mean g_hs -0.9988) + feedback loop (training per-step fs never
    improves: 0.83 -> 0.82) => target/distribution mismatch (primary), operative
    mechanism = value-scale collapse below the fixed switch threshold; AUC
    improvement is a metric artifact (ranking vs boundary utility); representation
    failure NOT supported (same-state corr 0.90 IID / 0.78 S5).
  * D2: best threshold (-0.184) still misses 70.3% of S5 collision steps; calibrated
    P(coll|v) never exceeds 0.20 -> the S5 mapping is non-discriminative in the
    decision region (ordering/scale wrong, not threshold).
- Verdict: D1 under the predeclared protocol is insufficient (S5 and IID targets
  pull oppositely through one 65-param head; both lambdas converge to the same
  failure). Strongest next step (not executed): same protocol with targets from
  recovery-OFF rollouts to isolate target bias from capacity.
- Full writeup: docs/D1_FAILURE_POSTMORTEM.md. No implementation/training done.

## 2026-08-15: RECOVERY-OFF target isolation study — causal test (COMPLETE)
- Predeclared spec docs/RECOVERY_OFF_TARGET_ISOLATION_SPEC.md written BEFORE any
  collection/training. Test: is D1's failure caused by adaptation targets being
  generated from recovery-ACTIVE trajectories (target/distribution mismatch)?
- D1-OFF: identical algorithm/head/optimizer/lambda/schedule/threshold, but
  recovery execution disabled (switch still evaluated, v_pred computed) in the
  target generator: new OFF replay (2M tuples, sha 844a57a721035fbf; g_hs>0
  0.223% vs ACTIVE 0.053%, 4.2x) from recovery-OFF IID rollouts seeds 21/22 +
  recovery-OFF S5 online rollouts seed 21. New memory-safe gather replay build
  verified bitwise against the legacy ACTIVE artifact (sha 30026371b88bf701).
- Implementation gate: 96/96 unit tests (T1-T11; target equation, hindsight,
  65-param head bitwise-unchanged; frozen SHAs verified); sanity run
  d1_off_sanity passed; canonical intact after every round.
- Training: d1_off_l1e-3_s21, 3x45k steps, no NaN/Inf, head_delta 1.41,
  replay loss rises (1.78->1.87) as head moves toward OFF collision-hindsight
  content; online loss falls (0.27->0.26).
- Result (pooled seeds 23/24/25, recovery active at eval):
  * S5: fs 0.010% (B 0.825%, A 0.974%); coll 1.35% (B 5.07%, A 1.98%); reach
    62.0% (B 57.7%); AUC 0.815 (B 0.801); above-threshold collision steps 40.1%
    (B 17.9%); activation 80.4%.
  * IID: fs 0.405% (B 2.511%, A 0.060%); coll 7.18% (B 14.45%); reach 82.7%;
    AUC 0.938 (B 0.974); activation 48.2% (B 24.2%, A 53.4%).
  * Criteria: C1/C4/C5/G1/G2 PASS; C2 FAIL (IID fs 0.405% > 0.08%); C3 FAIL by
    letter (cut -9.23pp < -6.5pp) but arm C cuts MORE collisions than arm A
    (intent PASS). Mechanism metrics: S5 above-thr +22.3pp over B (target +10pp),
    IID activation >= 40%, IID coll <= 10% all met.
  * Diagnostic control 11a: frozen RA on recovery-OFF data is NOT better at
    baseline (IID coll-steps below threshold 95.1% vs 91.8% ACTIVE) -> the arm-C
    outcome is an adaptation effect, not data easiness.
- Verdict: target/distribution mismatch supported as the PRIMARY causal mechanism
  (same head fixed the primary S5 failure when only the target source changed;
  capacity limitation falsified for the S5 failure). Residual IID fs 0.405%
  (6.7x frozen) bounds the conclusion -> next step: 2x2 channel attribution
  (OFF replay x ACTIVE/OFF online rollouts), no hyperparameter tuning.
- Full writeup: docs/RECOVERY_OFF_TARGET_ISOLATION_RESULTS.md.

## 2026-08-16: 2x2 channel-attribution study — which channel causes the
## residual IID degradation (COMPLETE)
- Predeclared docs/RA_CHANNEL_ATTRIBUTION_SPEC.md before any collection.
  Factors: replay source (ACTIVE/OFF) x online rollout source (ACTIVE/OFF).
- Implementation gate: T12 cell-control matrix test added; 105/105 unit
  tests; frozen SHAs verified; sanity runs d1_ao_sanity/d1_oa_sanity passed;
  seed isolation asserted.
- Incident (disclosed in report): first eval attempt used --trainRA -> play
  saved its online-adapted net over the canonical RA (sha 2c285707c4a8) and
  contaminated the run. Restored canonical bitwise from pinned backup
  (4aeb832f9ae0d484), deleted the bad eval, re-ran all 12 evals with the
  accepted protocol (--testRA only; canonical verified before and after).
- New training: d1_ao_l1e-3_s21 (A/O) and d1_oa_l1e-3_s21 (O/A), 3x45k steps
  seed 21, labels+SHAs verified every round. A/A (d1_l1e-3_s21) and O/O
  (d1_off_l1e-3_s21) reused unchanged.
- IID fs (pooled 23/24/25): A/A 2.5109, A/O 1.6779, O/A 0.0618, O/O 0.4037,
  frozen 0.0603. S5 fs: A/A 0.825, A/O 0.126, O/A 0.000 (vacuous), O/O 0.010.
- Causal verdict: replay channel DOMINANT for the IID fs degradation (4-40x
  main effect); online channel alone neither causes nor removes it; INTERACTION
  confirmed - O/A (OFF replay + ACTIVE online) destabilizes into an over-
  activating regime (actE 94-100%, IID reach 36.4%, S5 coll 23.7% > no-RA
  control 10.6%, AUC ~0.5, probe-mean oscillation across rounds), so only
  O/O is viable. Winning cell O/O: IID fs 0.404 (6.7x frozen residual), S5 fs
  0.010, S5 coll 1.35, reach 62.0/82.7.
- Target/distribution-mismatch explanation survives, localized to replay;
  residual 0.40% IID fs remains unexplained -> next (declared, not started):
  3-factor OFF-replay content attribution (collision-hindsight ratio, done/
  timeout inclusion, IID-vs-S5 region), no tuning, no new algorithms.
- Full writeup: docs/RA_CHANNEL_ATTRIBUTION_RESULTS.md.

## 2026-08-16 - OFF-replay content attribution (mechanism-resolution stage)
- Goal: explain WHY OFF replay works (O/O low fs) and what causes the residual
  IID fs (0.404 vs frozen 0.060). Predeclared spec
  docs/OFF_REPLAY_CONTENT_ATTRIBUTION_SPEC.md; analytic-first (probes on
  existing tensors), then exactly TWO trained ablations (E/O, M/O), both
  OFF-online, 3x45k seed 21 lambda 1e-3.
- Replay-content measurement (frozen head): ACTIVE g_hs>0 0.0530%, coll-term
  0.0107% (213); OFF 0.2227%, 0.0453% (907) -> 4.2x collision content. OFF
  bulk target mean -0.754 vs ACTIVE -0.677.
- Pre-training finding: the OFF pool CANNOT express ACTIVE's near-goal mass
  (bin 0 [0,0.388] m = 43.4% of ACTIVE replay; 9 rows in the 174.5M OFF pool)
  -> M/O amended to ACTIVE-conditional goal-norm match (predeclared).
- Gate: 128/128 tests (T13 enriched, T14 goalmatch added); replays built
  (enriched sha bc974bed..., goalmatch sha e4ccbda2...); sanity runs
  d1_eo_sanity/d1_mo_sanity; canonical 4aeb832f9ae0d484 verified throughout.
- Results (pooled 23/24/25): E/O IID fs 0.4657%, S5 0.1326%; M/O IID 0.3786%,
  S5 0.2221%; vs O/O 0.4037/0.0103, A/O 1.6779/0.1264. No over-activation
  (actE 43-45% IID).
- Verdict: H1 - collision content is the dominant factor (E/O and M/O both
  <= 2xO/O); state distribution (H2) and online S5 stream (H4, A2: online
  values flat across rounds) rejected; residual is content-driven. A1: frozen
  head catches 170/188 (90.4%) of O/O fs episodes -> residual = small
  over-confident drift on collision-adjacent states, not an uncatchable class.
- Infra: 420 s SIGTERM-save eval depth documented as the accepted corpus
  depth (spec sec 8b; natural 540k-step bound infeasible on 15 GB RAM,
  DIAG ~45 KB/step -> OOM at ~245k steps). One short eval (EO_iid_s23,
  8,522 episodes) re-collected at full depth; backup preserved.
- Full writeup: docs/OFF_REPLAY_CONTENT_ATTRIBUTION_RESULTS.md. STOP per
  protocol (next experiments recorded in the report, not started).

## SPCER study (2026-08-17)

- Question: can ACTIVE support preservation + per-stratum density-matched
  OFF collision enrichment (SPCER) retain O/O's S5 safety (~0.01% fs) while
  moving IID false-safe toward frozen (0.06%)?
- Spec predeclared: docs/SPCER_EXPERIMENT_SPEC.md (decision rules frozen
  before any build). Build gate: d1_spcer_build.py; T15/T16 added; suite
  154/154; git clean 9b95329; canonical 4aeb832f9ae0d484 intact throughout.
- Replays (N=2M, seed 0, sources 21/22 only): D spcer sha
  7ebfa0c7adb54e95251190cb7c53e37a2b640c3f1e1002a16638f40361040f8e
  (support hist == ACTIVE replay, max bin diff 0.0001 pp; achieved ==
  target per bin in all 20; g_hs>0 0.3122%, coll-term 0.065%); E noenrich
  sha 31ea3e97eb3264d88555d761dd2face76baddad5e5fa3a7ea310e4a3c6da7bb2
  (ACTIVE per-bin densities; g_hs>0 0.0552%).
- Empirical fact recorded at build gate: OFF bin 0 IS expressible
  (90,357,715 rows / 8,714 positives, density 0.0096% ~ ACTIVE 0.0100%) —
  the goalmatch-era "OFF has no goal-reached states" assumption was too
  strong; fallback never triggered; the M/O bin-0 exclusion stands as
  executed (recorded pre-training).
- Build bug found by T15/T16 determinism probe (ACTIVE rows selected with
  local ids, no per-file offsets) -> fixed, rebuilt, re-verified
  (154/154). Also fixed: manifest full-path vs basename, per-bin
  density = within-bin (not global), bin-0 expectation.
- Training: d1_spcer_l1e-3_s21 (head delta 1.02/1.29/1.48; replay loss
  0.228->0.197), d1_spcer_ne_l1e-3_s21 (1.07/1.35/1.52; 0.069->0.048).
- Evals: 12 artifacts (SP_*/SN_* x iid/s5 x 23/24/25), accepted 420 s
  SIGTERM-save depth (6,891-7,386 steps, 15,377-16,939 dones), all valid.
  SP_iid_s25 short artifact (5,865 steps) re-collected under the same
  protocol; backup SP_iid_s25_short_backup.pt preserved. One orphaned SN
  eval process from an interrupted batch completed normally; artifact
  valid. rc=124 = designed completion, not failure.
- RESULT (pooled 23/24/25): IID fs D 0.5109% +/- 0.023 vs O/O 0.4037,
  A/A 2.5109, frozen 0.0603; S5 fs D 0.0587% vs O/O 0.0103, frozen
  0.9743; ablation E: IID 2.1116, S5 0.9581 (A/A-class). All stability
  gates pass. SUCCESS gate 1 FAILED (IID fs <= 0.20); gate 2 PASSED
  (S5 <= 0.10); FAILURE rule (IID >= O/O) technically triggered
  (difference within per-seed variance).
- VERDICT: SPCER is a coherent NEGATIVE result. Enrichment is necessary
  AND sufficient for the S5 safety gain (E == A/A on both shifts); support
  preservation is causally inert (E/O 0.466%, D 0.511%, O/O 0.404% across
  three supports/layouts -> residual IID penalty is a property of the
  collision/hindsight target content, not support). H2 (support) rejected
  at high fidelity. No replay construction under the fixed target equation
  can close the IID gap.
- Full writeup: docs/SPCER_RESULTS.md. STOP per protocol; recommended next
  step (not executed): target-formulation study or conclude the line.

## 2026-08-17/18 — Target-Formulation Study: Candidate H vs sensitivity arm A (held-out)

### Provenance
- Independent review (Qwen role): docs/TARGET_FORMULATION_REVIEW.md — candidate
  H = one-sided clamp T_H = max(T_can, V_frozen(s_t)); arm A = 0.5·T_can + 0.5·V_frozen(s_t);
  fixed protocol (OFF replay 844a57a721035fbf, RECOVERY_OFF, seed 21, 3x45k,
  65-param head, SGD 0.002/mom0/clip1.0, lambda 1e-3, threshold -0.05);
  gates G1-G5; STOP-after-sanity protocol. User approved full experiment after
  180/180 unit tests (T17/T18 added; toy cases) + analytic probe
  (H binds 71.4% of OFF tuples; window signal preserved monotonically;
  +0.31pp above-threshold repopulation) + 2k sanity runs.
- Implementation: d1_common.py (ra_target_can/h/a, ra_batch_loss_h/a),
  d1_adapt_run.py (TARGET_MODE=canonical|H|A; FROZEN_RA SHA-pinned, never
  trainable; online patch inside re-exec'd play; manifest records target_mode).
  testbed.py untouched (8d12872a). Doc: TARGET_FORMULATION_IMPLEMENTATION.md.
- H cell (d1_th, TARGET_MODE=H): rounds 1-3 complete (head delta
  0.692/0.864/0.982; probe mean -0.297/-0.283/-0.281; no NaN/Inf; canonical
  SHA intact after every round). Round-3 sha 591be02fbe908b69.
- A cell (d1_ta, TARGET_MODE=A): rounds 1-3 complete (head delta
  0.197/0.246/0.273; probe mean -0.562/-0.562/-0.561; no NaN/Inf).
  Round-3 sha 164a1d0cb2f01c55.
- Eval: 12 new artifacts Ch_*/Ca_* x {iid, s5_goal_distance} x seeds 23/24/25,
  ARM=C, num_envs=1000, 420 s SIGTERM-save, depth 6,839-7,440 steps; all
  validated (schema, finite). Analysis: d1_compare_analyze.py (metrics
  identical to d1_off_analyze.py). JSON: /tmp/opencode/d1_compare_analyze.json.

### RESULT (pooled 23/24/25)
- H (Ch): IID fs 0.0000% VACUOUS (actE 92.2%, actS 24.6%), reach 62.9% (-17.3pp
  vs CTRL), coll 7.08%, AUC 0.793 (BELOW frozen 0.883). S5: fs 0.0000% vacuous
  (actE 99.6%, actS 79.4%), reach 1.34% (CTRL 58.9%), coll 6.60%, timeout 92.1%,
  AUC 0.326. G1/G2 pass vacuously; G3 FAIL (actE, reach IID, reach S5, AUC IID,
  AUC S5 all breach); G4 PASS (OFF-replay IID mean -0.617 >= -0.75; act 10.2%
  >= 6%). Decision rule: FAILURE via G3 breach -> H falsified.
- A (Ca): behaviorally near-inert vs frozen (IID fs 0.086 vs 0.060; S5 fs 0.922
  vs 0.974; reach within 0.25pp; AUC within 0.023). G5 PASS (strictly between).
- Mechanism: clamp prevented depopulation (G4) but the required operating point
  sits inside the activation band -> decision region non-discriminative,
  recovery always-on, reach collapse, MORE collisions than frozen (+1.9pp IID,
  +4.6pp S5), O/O S5 gain destroyed (reach 1.34% vs O/O 62.0%).

### VERDICT
- Target-formulation lever is FALSIFIED for this problem (predeclared dead-end
  criterion: H fails G3; A-curve cannot buy S5 <= 0.10% + IID <= 0.20% at any
  alpha — the IID/S5 trade-off is switch-boundary tension, not target level).
- Next supported lever (per review section 9, NOT launched): decision mechanism
  (episode-level/hysteresis activation), then capacity.
- Full writeup: docs/TARGET_FORMULATION_RESULTS.md. STOP per protocol.

## 2026-08-18 — Decision-Mechanism Matrix (final decisive experiment; roadmap section 6)

### Provenance
- Predeclared in docs/PROJECT_ENDGAME_ROADMAP.md section 6: ONE matrix, 3 arms x
  2 shifts x 3 held-out seeds = 18 evals, eval-only, no training. No hysteresis
  variants, no additional thresholds, no retraining, no capacity experiment.
- Arms: Ctau = O/O head + D2a fitted threshold (tau fit ONLY on seeds 21/22,
  30% unnecessary budget, O/O values recomputed over the same stored
  ra_obs/collision tuples -> tau = -0.1384, 13.47M pairs);
  Clatch = O/O head + episode-level latch (threshold -0.05, latch clears on
  episode reset); Alatch = frozen head + episode-level latch (diagnostic).
- Heads fixed: frozen canonical (4aeb832f9ae0d484) and O/O round-3 full
  (d1_off_l1e-3_s21_round3_full.pt, sha 8f9ccfb26530ff34; backbone verified
  bitwise == canonical at every eval). No model trained; testbed.py untouched.
- New scripts: d1_decision_fit.py (reuses d2_fit_run.fit_d2a/load_pairs
  verbatim), d1_decision_eval_run.py (eval wrapper, DIAG schema identical to
  d1_eval_run.py, 420s SIGTERM-save; latch = eval-time play patches only),
  d1_decision_analyze.py (metrics identical to d1_off_analyze.py; reuses
  d1_compare_analyze.load_arm_ext). Fit manifest + tau:
  exported/RA_adapt/d2_fit_oo/. JSON: /tmp/opencode/d1_decision_analyze.json.
- 18/18 evals complete and validated (schema complete, finite, depth
  6,844-7,416). New corpus: Ctau_*, Clatch_*, Alatch_* x {iid, s5_goal_distance}
  x seeds 23/24/25 in data_s5_diag/eval/.

### RESULT (pooled 23/24/25; fs = false-safe %)
- Ctau: IID fs 0.2507 (Coff 0.4037), S5 fs 0.0020; reach IID 82.31, S5 56.27;
  actS 5.77% IID; miss@switch 77.2% IID. Gate: IID fs FAIL (best admissible
  threshold at the 30% budget; floor 25% above gate).
- Clatch: IID fs 0.4057 (~Coff 0.4037; latch adds NOTHING on IID - actE 48.6%
  vs 48.2%, too few activations to latch), S5 fs 0.0124, reach IID 82.43,
  S5 62.10 (within noise of Coff 62.02). Gate: IID fs FAIL.
- Alatch: IID fs 0.0611 (=frozen), S5 fs 1.0503 (WORSE than frozen 0.9743),
  reach S5 50.67 (below 55 gate). Gate: S5 fs + S5 reach FAIL.
- References: A (frozen): IID 0.0603 / S5 0.9743; Coff (O/O): IID 0.4037 /
  S5 0.0103; reach IID 79.31/82.71, S5 50.93/62.02.
- Gates: no arm passes all four (any_success = False).

### VERDICT
- FAIL - the decisive question is answered NO: an eval-time decision rule on the
  existing S5-safe O/O head cannot remove the residual IID false-safe; the
  bottleneck is map ordering (74-77% of IID collision steps rank above EVERY
  admissible threshold; the D2a optimum already spends the full unnecessary
  budget). Episode-level persistence is neutral on IID and within noise on S5;
  the frozen head is unrescuable (latch makes S5 fs worse).
- Per the predeclared stopping rule: METHOD SEARCH STOPS PERMANENTLY. No
  hysteresis variants, no more threshold fitting, no retraining, no capacity
  experiment. Project outcome = Story B (negative/mechanistic).
- Full writeup: docs/DECISION_MECHANISM_RESULTS.md. STOP per protocol.

## 2026-08-19 — Seed-1 second-instance replication (phases 5-9; spec: docs/SECOND_INSTANCE_REPLICATION_SPEC.md)

### Provenance
- O/O adaptation (user-phase 4) complete: 3 x 45,000 steps, seed 21, head-only
  65 params, lambda 1e-3, RECOVERY_OFF=1; round1/2/3 full checkpoints verified
  (2,199 updates each, cadence 20, 1020..44980; head L2 deltas r1->r2 0.387,
  r2->r3 0.263; head_delta_final 1.1547/1.3796/1.5442; replay_sha c71a9cf2...;
  canonical RA 3a08e96909c471da re-verified after every round).
- Phase 5 (runner 7): D2a fit on calibration seeds 21/22 ONLY (diag_s5_s21.pt +
  diag_s5_s22.pt, 18,996,000 pairs, collision rate 0.037%), 30% unnecessary
  budget, tie -> largest; v_pred recomputed with seed-1 round-3 head (SHA
  920962307a459574); FRESH tau = -0.5751953125 (seed-0 tau -0.1384 NOT reused);
  false_safe_at_tau 0.3441, unnecessary_rate_at_tau 0.2999. Manifest +
  d2a_tau_oo.json in exported/RA_adapt/d2_fit_oo_s1/. Seeds 23/24/25 asserted
  absent from the fit.
- Phases 6-8 (runner 8): 18/18 held-out evals (A x6, Coff x6, Ctau x6; iid +
  s5_goal_distance x seeds 23/24/25), num_envs=1000, 420 s SIGTERM-save, depths
  6,188-7,599 steps, all schema-complete + finite; C evals backbone verified
  bitwise == canonical; Ctau bound to fresh tau -0.5752. Artifacts in
  data_s1_diag/eval/. Canonical RA SHA verified at every eval start; corpus
  untouched afterwards.

### RESULT (pooled 23/24/25; fs = false-safe %)
- A (frozen seed-1 RA): IID fs 0.1023 (0.0958/0.1118/0.0992), S5 fs 0.0480;
  coll IID 10.30% / S5 2.37%; reach IID 77.41 / S5 71.41.
- Coff (O/O per-step -0.05): IID fs 0.6192 (0.6369/0.5955/0.6244), S5 fs 0.0884
  (0.0864/0.0554/0.1234); coll IID 15.14% / S5 5.14%; reach IID 79.70 / S5
  77.84; actS IID 3.30% / S5 7.69%; miss@switch IID 93.4% / S5 80.8%.
- Ctau (O/O + fitted tau -0.5752): IID fs 0.0322 (0.0255/0.0324/0.0388), S5 fs
  0.0000; coll IID 9.27% / S5 9.61%; reach IID 76.64 / S5 12.15; timeout IID
  14.09% / S5 78.24%; actS IID 11.97% / S5 81.58% (robot stalls under S5).
- Gates: G1 O/O S5 fs 0.0884% <= 0.10 PASS; G2 O/O IID fs 0.6192% >= 0.20 PASS;
  G3 Ctau IID fs 0.0322% >= 0.20 FAIL (robust across seeds).

### VERDICT
- REPLICATION NOT CONFIRMED -> project closes as a single-instance case study
  (spec section 11). The per-step trade-off reproduced on seed-1 (G1/G2 PASS),
  but the fitted-threshold IID floor did NOT: the fresh seed-1 tau (-0.5752)
  drove IID false-safe to 0.0322% — 6x below the seed-0 floor (0.2507%) and far
  below the 0.20% gate — while collapsing S5 reach to 12.15% (timeout 78.24%).
  The "irreducible decision-rule floor" is instance-bound, not a mechanism-level
  property. NO third instance, NO second attempt, NO method hunt (predeclared
  stopping rule).
- Full writeup: docs/SECOND_INSTANCE_REPLICATION_RESULTS.md. STOP per protocol.
