# RA_CHANNEL_ATTRIBUTION_RESULTS.md

2x2 channel-attribution study — FINAL REPORT (spec: docs/RA_CHANNEL_ATTRIBUTION_SPEC.md).

## 0. Protocol integrity record

- Spec frozen (docs/RA_CHANNEL_ATTRIBUTION_SPEC.md) before any collection or
  training for the new cells.
- Implementation gate: 105/105 unit tests (T1-T12; T12 = cell control matrix
  mapping (REPLAY_PATH, RECOVERY_OFF) -> (replay sha, recovery setting),
  replay source shas 30026371b88bf701 / 844a57a721035fbf, sources 21/22-only,
  eval seeds 23/24/25 absent from all training scripts, eval harness untouched).
- Sanity runs d1_ao_sanity / d1_oa_sanity (2000 steps) passed with correct cell
  labels; frozen SHAs verified (canonical 4aeb832f9ae0d484, agile 5cdcc780f120,
  recovery ce9aab320504, testbed.py 8d12872ace5ecf2b).
- INCIDENT (transparently disclosed): the first eval attempt used --trainRA
  (online RA training ON during eval, with play's save-on-improvement at
  i>3000), which (a) contaminated the eval run and (b) OVERWROTE the canonical
  RA file. Detection: SHA guard fired on the second run. Resolution: canonical
  restored bitwise from the pinned backup (sha re-verified 4aeb832f9ae0d484),
  the contaminated eval file was deleted, and ALL 12 eval runs were re-executed
  with the correct accepted-protocol flags (--testRA only, train RA: False,
  canonical SHA verified before and after the full batch). All numbers below
  come exclusively from the corrected runs; the canonical file remained intact
  through the entire corrected batch.
- Training: cell A/O (d1_ao_l1e-3_s21) and cell O/A (d1_oa_l1e-3_s21), 3 rounds
  x 45,000 steps, seed 21, manifest labels (replay_path + recovery_off) verified
  for every round; no NaN/Inf; canonical SHA verified after every round.
- A/A (D1-ACTIVE) and O/O (D1-OFF) cells REUSED from the accepted isolation
  study (identical protocol, identical artifacts) per spec section 2.

## 1. FACT — what was run

| cell | replay source | online source | run tag | artifacts |
|---|---|---|---|---|
| A/A | ACTIVE (replay_iid_2m.pt) | ACTIVE | d1_l1e-3_s21 | reused (eval/C_*.pt) |
| A/O | ACTIVE (replay_iid_2m.pt) | OFF | d1_ao_l1e-3_s21 | NEW (eval/AO_*.pt) |
| O/A | OFF (replay_iid_2m_off.pt) | ACTIVE | d1_oa_l1e-3_s21 | NEW (eval/OA_*.pt) |
| O/O | OFF (replay_iid_2m_off.pt) | OFF | d1_off_l1e-3_s21 | reused (eval/Coff_*.pt) |
| A | frozen canonical (no adaptation) | — | — | reused (eval/A_*.pt) |
| CTRL | no recovery reference | — | — | reused (eval/CTRL_*.pt) |

All cells: identical head (65 params), frozen backbone (bitwise-verified at
eval), SGD lr 0.002, momentum 0, clip 1.0, lambda 1e-3, 1:1 online/replay,
batch 200, 3x45k schedule, seed 21, switch threshold -0.05, held-out eval seeds
23/24/25, recovery ACTIVE at eval (deployment semantics).

## 2. RESULT — full 2x2 table (pooled seeds 23/24/25; per-seed mean +/- std)

### IID shift

| cell | fs % | coll % | reach % | time % | AUC | AUC(bnd) | cut pp | reachD pp | actE % | actS % | miss@sw % | above % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A/A | 2.5109 | 14.45 | 80.76 | 4.80 | 0.974 | 0.578 | -4.10 | +0.59 | 24.20 | 1.31 | 89.46 | 10.54 |
| A/O | 1.6779 | 13.03 | 81.20 | 5.77 | 0.970 | 0.527 | -5.52 | +1.03 | 30.31 | 1.74 | 81.09 | 18.91 |
| O/A | 0.0618 | 12.80 | 36.44 | 50.75 | 0.599 | 0.405 | -5.74 | -43.72 | 94.01 | 53.22 | 37.32 | 62.68 |
| O/O | 0.4037 | 7.18 | 82.71 | 10.11 | 0.938 | 0.419 | -11.37 | +2.54 | 48.19 | 4.41 | 74.71 | 25.29 |
| A | 0.0603 | 5.10 | 79.31 | 15.59 | 0.883 | 0.388 | -13.44 | -0.85 | 53.45 | 7.56 | 92.28 | 7.72 |

Per-seed fs mean +/- std: A/A 2.5107+/-0.0556 (2.567/2.435/2.530), A/O
1.6780+/-0.0331 (1.702/1.631/1.701), O/A 0.0618+/-0.0101 (0.072/0.048/0.066),
O/O 0.4049+/-0.0354 (0.368/0.453/0.395), A 0.0604+/-0.0111 (0.045/0.065/0.071).
Per-seed coll: A/A 14.83/14.25/14.26, A/O 13.49/12.79/12.80, O/A 12.55/12.84/
13.01, O/O 7.46/7.18/6.89.

### S5 far-goal shift (goal range U[9,11])

| cell | fs % | coll % | reach % | time % | AUC | AUC(bnd) | cut pp | reachD pp | actE % | actS % | miss@sw % | above % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A/A | 0.8250 | 5.07 | 57.68 | 37.25 | 0.801 | 0.491 | -5.51 | -1.23 | 53.67 | 7.92 | 82.15 | 17.85 |
| A/O | 0.1264 | 4.21 | 62.74 | 33.04 | 0.827 | 0.453 | -6.37 | +3.83 | 66.66 | 9.33 | 66.49 | 33.51 |
| O/A | 0.0000 | 23.73 | 4.13 | 72.14 | 0.499 | 0.365 | +13.15 | -54.78 | 100.00 | 88.57 | 4.11 | 95.89 |
| O/O | 0.0103 | 1.35 | 62.02 | 36.62 | 0.815 | 0.461 | -9.23 | +3.11 | 80.38 | 15.99 | 59.89 | 40.11 |
| A | 0.9743 | 1.98 | 50.93 | 47.08 | 0.643 | 0.520 | -8.60 | -7.98 | 60.43 | 10.24 | 92.91 | 7.09 |

Per-seed fs mean +/- std: A/A 0.8248+/-0.0881, A/O 0.1264+/-0.0278, O/A
0.0000+/-0.0000, O/O 0.0104+/-0.0029, A 0.9743+/-0.0438. Per-seed coll: A/A
4.95/5.00/5.26, A/O 4.20/4.18/4.25, O/A 23.72/23.85/23.64, O/O 1.33/1.25/1.48.

### Mechanistic trajectory (seed 21; probe = frozen-RA state probing)

| cell | R1 online/rep/delta | R2 | R3 | probe mean/std (R1->R3) |
|---|---|---|---|---|
| A/A | 0.2770/2.5647/1.202 | 0.2858/2.5069/1.475 | 0.2751/2.4764/1.612 | -0.7263/0.2612 -> -0.6723/0.3210 |
| A/O | 0.2460/2.5595/1.102 | 0.2433/2.6184/1.391 | 0.2319/2.5927/1.570 | -0.6763/0.3130 -> -0.6732/0.3361 |
| O/A | 0.6758/1.9455/1.301 | 0.2568/2.0602/1.494 | 0.4585/2.0317/1.770 | -0.2954/0.6622 -> -0.3118/0.6465 (R2: -0.6446/0.3380) |
| O/O | 0.2697/1.7785/1.039 | 0.2624/1.8353/1.255 | 0.2605/1.8666/1.406 | -0.6113/0.3729 -> -0.6141/0.3856 |

Replay-target distribution (fixed inputs): ACTIVE g_hs>0 = 0.053%, collision-
step frac 0.012%, done frac 0.221%; OFF g_hs>0 = 0.223%, collision-step frac
0.047%, done frac 0.251%.

## 3. CAUSAL INFERENCE (predeclared rules, spec 11, applied to the full pattern)

The 2x2 pattern on the PRIMARY endpoint (IID false-safe, pooled):

    IID fs:   A/A 2.511   A/O 1.678   O/A 0.062   O/O 0.404   (frozen 0.060)

- Main effect of REPLAY source: OFF replay (0.062-0.404) vs ACTIVE replay
  (1.678-2.511) — a 4-40x reduction independent of the online channel.
  REPLAY-TARGET DISTRIBUTION IS THE DOMINANT CAUSE of the IID false-safe
  degradation (rule 1 largely holds: O/A ~ O/O << A/A ~ A/O on fs magnitude).
- Main effect of ONLINE source: within ACTIVE replay, OFF online gives 1.678
  vs 2.511 (1.5x, still 28x above frozen); within OFF replay, OFF online gives
  0.404 vs O/A 0.062 (O/A is HIGHER? no — lower, but VACUOUSLY, see below).
  Online source alone does NOT remove the IID degradation (rule 2 rejected).
- INTERACTION: cell O/A (OFF replay + ACTIVE online) is not a valid fix: it
  achieves fs 0.062 only by firing recovery on ~everything (actE 94% IID, 100%
  S5; per-step activation 53%/89%; AUC collapses to 0.599/0.499; IID reach
  36.4% vs 79-83% elsewhere; S5 collisions 23.7% vs 10.6% no-RA control and
  reach 4.1%). The O/A head oscillates between regimes across rounds (probe
  mean -0.295/-0.645/-0.312) — an unstable positive-feedback loop in which
  ACTIVE online rollouts feed TD targets from a head that fires recovery, which
  trains the head to fire recovery even more. Only O/O is behaviorally normal
  AND low-fs (rule 3: interaction confirmed — both channels OFF required).

So the causal answer to the research question:
1. Is the residual IID degradation caused mainly by replay source? — YES.
   Replay is the dominant channel (4-40x main effect; A/O shows the online
   channel alone leaves fs ~28x above frozen).
2. Mainly by online-rollout source? — NO, not alone. But the online channel
   acts as the stability gate: ACTIVE online + OFF replay degenerates.
3. Is there an interaction? — YES. Only the O/O combination is viable; the
   O/A combination produces a degenerate over-activation regime.
4. Does S5 safety remain strong in the winning cell? — YES. O/O: S5 fs 0.010%,
   coll 1.35% (deepest cut, below the frozen cell's 1.98%), reach 62.0%,
   AUC 0.815, collision-step above-threshold 40.1%. (A/O also decent: S5 fs
   0.126%, coll 4.21%, AUC 0.827, reach +3.83pp.)
5. Which cell gives the best overall tradeoff? — O/O, on every axis except
   the vacuous fs of O/A: best IID coll (7.18), best IID reach (82.71),
   best IID cut (-11.37), best S5 coll (1.35), best S5 cut (-9.23), best S5
   reach (62.02), highest S5 AUC (0.815), 2nd-best IID AUC (0.938).
6. Does the target/distribution-mismatch explanation survive? — YES, and it is
   now localized to the REPLAY channel: the mechanism (recovery-ACTIVE replay
   targets, 99.95% safe, empty the head's mass around the -0.05 switch region)
   is the causal agent for the IID fs degradation. The online channel is the
   stability constraint, not the primary driver.
7. What mechanism is now supported most strongly? — Replay-target
   distribution mismatch (hindsight-collision poverty + activation feedback in
   the offline channel), with an online-channel interaction: the OFF replay
   content only helps when the online TD loop is also OFF, otherwise the head
   destabilizes into an over-activating regime.
8. What remains unresolved? — (a) the residual IID fs of O/O: 0.404% is 6.7x
   the frozen cell's 0.060% and ~6.5x above the (vacuous) O/A 0.062%; the
   target-distribution explanation reduces but does not eliminate it. (b) The
   exact learning-dynamics reason O/A destabilizes (rounds 2/3 oscillation).
   (c) The per-cell decomposition of where the residual 0.40% comes from
   (near-threshold steps, long-horizon edge cases).

## 4. ALTERNATIVE EXPLANATION (considered, not supported)

- ONLINE state-distribution mismatch alone (rule 2): rejected — A/O leaves
  IID fs at 1.68, i.e., the online channel is not sufficient to produce the
  degradation or remove it.
- Capacity/optimization failure of the 65-param head: rejected — the same
  head under O/O reached fs 0.010% (S5) and the O/A head reached 0.062% (IID);
  capacity is not the binding constraint.
- Eval artifact / seed leakage: excluded — sealed seeds 23/24/25; both new
  cells' training manifests list 21-only seeds; replay sources 21/22-only
  (T11/T12); 105/105 tests; the corrected eval protocol ran train RA: False
  with canonical intact before and after.
- O/A vacuous-zero confound: O/A fs 0.062 is NOT a genuine fix; it is the
  degenerate over-activation regime (evidence above), so it is not cited as
  evidence for the replay-only hypothesis beyond the magnitude pattern.

## 5. PROFESSOR-LEVEL END PRODUCT

- Original problem: the frozen offline RA falsely classifies ~0.06% of IID
  episodes and 0.97% of S5 far-goal episodes as "safe" (collision without
  recovery), because the frozen value is drawn from an offline prior.
- D1 failure: the naive 65-parameter head adaptation (ACTIVE online +
  ACTIVE replay) made everything worse (IID fs 2.51%, S5 fs 0.83%, IID coll
  14.4%): the hindsight-heavy supervision with 99.95%-safe replay targets
  emptied the head's response around the -0.05 switch threshold.
- Target-isolation result: switching BOTH channels to recovery-OFF reversed
  the primary S5 failure (fs 0.83% -> 0.010%, 80x) with the same head,
  proving capacity/timing were not the cause; residual IID fs 0.40% (6.7x
  frozen) remained unlocalized.
- Channel attribution: the IID degradation is caused by the REPLAY channel
  (4-40x main effect; the online channel alone neither causes nor removes
  it). The online channel is the stability gate: OFF replay + ACTIVE online
  degenerates into an over-activating regime (actE 94-100%, reach collapse,
  chance-level AUC) via positive TD feedback; OFF replay + OFF online is the
  only viable low-fs configuration.
- Final mechanism: replay-target distribution mismatch — hindsight-collision-
  poverty and safe-target flooding in the offline channel — is the strongest
  supported causal explanation of the false-safe degradation, conditioned on
  an OFF online loop for stability.
- Remaining limitation: the O/O residual IID fs of 0.40% (6.7x frozen) is
  not explained by the target-distribution mechanism alone; its source
  (near-threshold decision steps vs long-horizon edge cases) is unknown.
- Next research direction (DECLARED, NOT STARTED): a 3-factor attribution on
  the OFF replay content — (i) collision-hindsight mixing ratio, (ii) done/
  timeout target inclusion, (iii) IID vs S5 region in the replay — to locate
  the residual 0.40%, with hyperparameters, architecture, and evaluation
  protocol held fixed. No tuning, no new algorithms.

## 6. Data and reproducibility

- Eval files: data_s5_diag/eval/{A,C,AO,OA,Coff,CTRL}_{iid,s5_goal_distance}_s{23,24,25}.pt
- Checkpoints/manifests: repo/.../exported/RA_adapt/{d1_ao_l1e-3_s21,d1_oa_l1e-3_s21}/
  round{1,2,3}_full.pt + _manifest.json (recovery_off, replay_path, replay_sha
  recorded per round); A/A and O/O reused (d1_l1e-3_s21, d1_off_l1e-3_s21).
- Analysis: scripts_smoke/d1_attr_analyze.py -> /tmp/opencode/d1_attr_analyze.{txt,json}.
- Tests: scripts_smoke/test_d1_units.py 105/105 PASS, 0 deferred.