# ONLINE_RA_FAILURE_MODES.md — pre-declared failure criteria for D1 vs D2

Companion to docs/ONLINE_RA_EXPERIMENT_SPEC.md (§9). Every failure mode below
is defined BEFORE implementation, with a quantitative detection rule and a
pre-declared action. If any F-mode triggers on the held-out test region
(seeds 23/24/25, S5 goal-distance U[9.0, 11.0] m), the corresponding arm is
declared failed and the finding is written up as such — we are willing to
conclude that D1 does NOT work.

Reference baselines (frozen arm A, canonical RA SHA `4aeb832f…`):
- IID (seeds 21–23): false-safe 0.04%, AUC 0.883, collision cut 13.30pp,
  reach Δ −0.82pp, reach 79.24%.
- S5 (seeds 21–23): false-safe 0.92%, AUC 0.640 (0.16–0.46 in ≥9 m band),
  collision cut 9.10pp, reach Δ −7.90pp.

Data hygiene (applies to every F-rule): adaptation/calibration = seeds 21/22
only; test = seeds 23/24/25 only; the internal 10% validation split of the
adaptation rollouts is used ONLY for diagnosis (F7), never for selection.

---

## F1 — No meaningful false-safe reduction (primary failure)

- Rule: S5 held-out test false-safe rate stays > 0.50% for arm C (target
  ≤ 0.20%). Also triggered if the reduction is within run-to-run noise of arm A
  (no overlap of the 3-seed ranges).
- Meaning: the adapted head did not restore the safety decision; D1 fails.

## F2 — Shift fixed, original distribution broken (trade-off failure)

- Rule: S5 primary metrics improve (F1 passes) but ANY IID threshold of
  spec §7.8 fails: IID false-safe > 0.08%, IID AUC < 0.85, IID collision cut
  < 12.0pp, IID reach Δ < −1.5pp.
- Meaning: replay+regularization did not preserve the offline prior; D1 is
  unacceptable as a deployment update.

## F3 — Instability / divergence

- Rule: NaN or Inf in loss, gradients, or head parameters; standard values
  (init/die/turn checks) diverge; ‖θ_head‖ > 10 × ‖θ_head⁰‖ at any checkpoint.
- Action: STOP the run immediately, restore canonical RA (SHA-verify), report.
- Meaning: D1 training procedure unusable as specified.

## F4 — Catastrophic forgetting (direct)

- Rule: IID held-out AUC < 0.80 after round 3 (vs 0.883 frozen), or IID
  false-safe > 0.20% even when S5 metrics are fine.
- Distinct from F2: F4 is about the value mapping itself; F2 about deployment
  behavior.

## F5 — Non-replication across held-out seeds

- Rule: the arm-C S5 primary result (false-safe, AUC) fails on ANY of the three
  held-out seeds (23, 24, 25) while passing on the others; or 3-seed spread
  > 0.30pp false-safe.
- Meaning: the adaptation is seed-fragile; D1 not robust.

## F6 — D2 equally good (representation adaptation unnecessary)

- Rule: arm B (D2b isotonic; D2a threshold-only) meets the S5 primary targets
  (false-safe ≤ 0.20%, AUC ≥ 0.80, reach Δ ≥ −8.5pp) on all three held-out
  seeds with the pre-declared p_thr = 0.20 / budget ≤ 30% false-recovery.
- Meaning: a frozen-RA scalar fix suffices; head adaptation (D1) is unnecessary
  complexity. (Predicted NOT to happen: AUC 0.16–0.46 ordering inversion in the
  ≥9 m band is not fixable by a monotone map — this prediction is itself a
  testable claim.)

## F7 — Improvement from changed visitation, not RA quality

- Rule: S5 metrics improve BUT: (a) P(collision | v_pred decile) curve and AUC
  on test are unchanged vs arm A; (b) recovery activation rate rises by
  > 10pp; (c) the improvement vanishes when comparing RA-on/RA-off state
  distributions (control re-run with adapted head but constant −1 net).
- Meaning: gains come from touching more states, not better value ordering;
  D1's mechanism is not validated.

## F8 — Replay dominates / online contribution negligible

- Rule: ablating online tuples (replay-only training) reproduces ≥ 90% of
  arm-C gains; or ablating replay (online-only) crosses F1/F2.
- Meaning: the "online adaptation" mechanism is empty; the result is just
  batch retraining on static data. Reported as a mechanistic finding.

## F9 — Head-only capacity insufficient

- Rule: after 3 rounds, S5 AUC still < 0.55 (or far-goal band AUC < 0.55)
  while all training-side signals were healthy (losses finite, replay losses
  decreasing, no F3/F8).
- Meaning: the evidence-driven minimal change (head only) cannot capture the
  required re-mapping; the diagnosis implied backbone-level involvement.
  Action: declare D1-as-specified failed; backbone-adjacent adaptation is a
  PREDECLARED follow-up (new spec round), not a mid-experiment change.

---

## Decision summary

| outcome | conclusion |
|---|---|
| F1/F2/F3/F4/F5/F9 | D1 fails as specified — report, no deployment |
| F6 | D1 unnecessary — calibration suffices (surprising vs diagnosis) |
| F7/F8 | D1 gains are not mechanism-validated — mechanistic report |
| none | D1 succeeds: deploy candidate = round-3 head under canonical guardrails |

All thresholds above are fixed; they may not be re-tuned using test results.