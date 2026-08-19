# Target-Formulation Experiment: H vs A — Results (held-out)

Design authority: `docs/TARGET_FORMULATION_REVIEW.md` (gates G1–G5, decision
rules, falsification logic). Implementation: `docs/TARGET_FORMULATION_IMPLEMENTATION.md`.
Predeclared cells: H = `max(T_can, V_frozen(s_t))` (d1_th), A = `0.5·T_can + 0.5·V_frozen(s_t)`
(d1_ta); seed 21, RECOVERY_OFF=1, OFF replay (`844a57a721035fbf…`), 3×45,000 steps,
65-param head, frozen backbone, SGD 0.002/mom0/clip1.0, λ=1e-3, threshold −0.05.

## Provenance (all verified during the run)

| item | value |
|---|---|
| H cell | `d1_th`, round-3 full: sha `591be02fbe908b69…` |
| A cell | `d1_ta`, round-3 full: sha `164a1d0cb2f01c55…` |
| canonical RA | `4aeb832f9ae0d484…` (unchanged before/after every round; eval-script assert) |
| agile / recovery / replay | `5cdcc780…` / `ce9aab32…` / `844a57a721035fbf…` (unchanged) |
| testbed.py / git | `8d12872a…` (untouched) / clean at `9b95329` |
| evals | ARM=C, num_envs=1000, seeds 23/24/25, shifts {iid, s5_goal_distance}, 420 s SIGTERM-save; 12 new artifacts `Ch_*` (6) + `Ca_*` (6); all validated (schema complete, finite, depth 6,839–7,440 steps = accepted corpus depth); frozen `A_*`, `Coff_*` (O/O), `Cp_*` (SPCER), `CTRL_*` reused, unmodified |
| analysis | `scripts_smoke/d1_compare_analyze.py` (metric functions reused verbatim from `d1_off_analyze.py`); JSON at `/tmp/opencode/d1_compare_analyze.json` |

## FACT — held-out per-seed results (fs = false-safe %, collision with no recovery activation)

### shift = iid
| arm | fs s23/s24/s25 | fs mean±std | coll% | reach% | time% | AUC | actE% | actS% |
|---|---|---|---|---|---|---|---|---|
| A (frozen) | 0.045/0.065/0.071 | 0.060±0.011 | 5.10 | 79.31 | 15.59 | 0.883 | 53.45 | 7.56 |
| Ca (A cell) | 0.096/0.078/0.085 | 0.086±0.008 | 5.18 | 79.56 | 15.26 | 0.880 | 53.25 | 7.33 |
| Ch (H cell) | 0.000/0.000/0.000 | 0.000±0.000 | 7.08 | 62.92 | 30.00 | 0.793 | 92.16 | 24.55 |
| Coff (O/O) | 0.368/0.453/0.395 | 0.405±0.035 | 7.18 | 82.71 | 10.11 | 0.938 | 48.19 | 4.41 |
| Cp (SPCER) | 2.721/2.431/2.629 | 2.594±0.121 | 14.79 | 80.56 | 4.65 | 0.974 | 23.86 | 1.24 |
| CTRL (no RA) | — | — | 18.55 | 80.17 | — | — | — | — |

### shift = s5_goal_distance ([9.0, 11.0])
| arm | fs s23/s24/s25 | fs mean±std | coll% | reach% | time% | AUC | actE% | actS% |
|---|---|---|---|---|---|---|---|---|
| A (frozen) | 0.937/1.036/0.951 | 0.974±0.044 | 1.98 | 50.93 | 47.08 | 0.643 | 60.43 | 10.24 |
| Ca (A cell) | 0.772/0.854/1.139 | 0.922±0.157 | 1.99 | 50.78 | 47.23 | 0.666 | 63.76 | 11.17 |
| Ch (H cell) | 0.000/0.000/0.000 | 0.000±0.000 | 6.60 | 1.34 | 92.06 | 0.326 | 99.58 | 79.38 |
| Coff (O/O) | 0.012/0.013/0.006 | 0.010±0.003 | 1.35 | 62.02 | 36.62 | 0.815 | 80.38 | 15.99 |
| Cp (SPCER) | 1.156/0.981/1.202 | 1.113±0.095 | 5.55 | 58.33 | 36.12 | 0.808 | 44.43 | 4.97 |
| CTRL (no RA) | — | — | 10.58 | 58.91 | — | — | — | — |

### effect sizes vs frozen (A) and vs A-cell (Ca), pooled
| | Ch−A (IID) | Ch−A (S5) | Ch−frozen (IID) | Ch−frozen (S5) |
|---|---|---|---|---|
| coll | +1.90pp | +4.61pp | +1.98pp | +4.62pp |
| reach | −16.64pp | −49.44pp | −16.39pp | −49.59pp |
| timeout | +14.74pp | +44.83pp | +14.41pp | +44.98pp |
| AUC | −0.087 | −0.340 | −0.090 | −0.317 |

Ca−frozen is negligible on every axis (fs +0.026pp IID, −0.056pp S5; reach
+0.25/−0.15pp; AUC −0.003/+0.023; actE ±0.2–3.3pp).

## RESULT — training-side per round (seed 21; verified after every round)

| cell/round | online loss | replay loss | grad mean | head delta | probe mean (after) |
|---|---|---|---|---|---|
| H r1 | 0.202 | 0.228 | 4.57 | 0.692 | −0.297 |
| H r2 | 0.194 | 0.235 | 4.63 | 0.864 | −0.283 |
| H r3 | 0.191 | 0.239 | 4.69 | 0.982 | −0.281 |
| A r1 | 0.093 | 0.094 | 10.22 | 0.197 | −0.562 |
| A r2 | 0.092 | 0.090 | 10.22 | 0.246 | −0.562 |
| A r3 | 0.092 | 0.089 | 10.17 | 0.273 | −0.561 |

No NaN/Inf in any round or eval artifact; no grad explosion (max pre-clip 24.2,
clip 1.0 in-loop); canonical SHA verified after every round.

## GATES (predeclared; pooled held-out seeds 23/24/25)

| gate | criterion | H result | verdict |
|---|---|---|---|
| G1 (primary) | IID fs ≤ 0.20% | 0.0000% | PASS (vacuous, see below) |
| G2 | S5 fs ≤ 0.10% | 0.0000% | PASS (vacuous) |
| G3 (stability) | IID actE ≤ 65%, IID reach ≥ 77%, S5 reach ≥ 55%, IID AUC ≥ 0.90, S5 AUC ≥ 0.80, no NaN/Inf, SHA intact | actE 92.16%, reach 62.92%, reach 1.34%, AUC 0.793, AUC 0.326 | **FAIL** |
| G4 (mechanism) | OFF-replay IID mean ≥ −0.75; per-step IID activation ≥ 6% | mean −0.6168; act 10.17% | PASS |
| G5 (model) | A strictly between: IID fs ∈ (0.06, 0.40); S5 fs ∈ (O/O, frozen) | 0.0864 ∈ (0.06, 0.40); 0.9186 ∈ (0.0103, 0.9743) | PASS |

Success (G1∧G2∧G3): **FALSE** → per the predeclared decision rule, the H cell is
**FAILURE** (G3 breach). H's fs=0 is vacuous: recovery fires on 92.2% (IID) and
99.6% (S5) of episodes — the same degenerate over-activation previously recorded
for the O/A cell and explicitly warned against in the review (actE gate).
Falsification rule: H fails ⇔ (IID fs ≥ 0.40% with S5 ≤ 0.10%) OR any G3 breach —
G3 breach applies, so **H is falsified as a target formulation**.

## CAUSAL INFERENCE

1. The clamp did exactly what the mechanism predicted (G4): the bulk map was
   pinned at/above the frozen prior — OFF-replay IID mean −0.617 (frozen −0.72,
   O/O −0.84), per-step activation 10.2% (frozen 7.6%, O/O 4.4%). Depopulation
   did not occur.
2. But it overshot the switch boundary by a wide margin: mean value −0.62 sits
   well above the −0.05 threshold, and the head's highest-density region lies
   inside the activation band (actS 24.6% IID / 79.4% S5). The decision region
   became non-discriminative (AUC fell below frozen: 0.793/0.326 vs 0.883/0.643),
   matching the review's predicted "bulk early activation" failure mode.
3. With recovery effectively always-on, collisions did not decrease — they
   increased (+1.9pp IID, +4.6pp S5 vs A) because the robot is frequently
   stopped in unsafe poses (recovery-failure collisions), and reach collapsed
   (S5: 1.34% vs 58.91% CTRL; IID: 62.92% vs 80.17% CTRL) while timeouts
   exploded (92.1% S5). The S5 safety gain of O/O (fs 0.010%, reach 62.0%) was
   destroyed: H's S5 reach is 60.7pp below O/O's.
4. The A arm (α=0.5) is behaviorally near-inert (all metrics within noise of
   frozen; head delta 0.27 vs H's 0.98) and lies strictly between frozen and
   O/O on the S5 fs axis — the trade-off curve behaves as the review's model
   predicted, but α=0.5 is far from any point achieving S5 fs ≤ 0.10% while
   keeping IID fs ≤ 0.20%. The A-curve cannot buy both gates at any α (the
   IID-vs-S5 trade-off is governed by the same switch-boundary tension).
5. Therefore the target-formulation lever (raising the bulk target level) is
   dead for this problem: G4 shows the mechanism works, but the operating point
   the clamp requires to suppress the IID drift is already inside the activation
   band. This is exactly the review's predeclared dead-end criterion (Section 9,
   points 1 and 2).

## LIMITATION

- Seeds 23/24/25 are the accepted held-out triple; per-seed agreement is strong
  (H fs 0.000/0.000/0.000; reach S5 1.3–1.9% across seeds), but the 420 s corpus
  depth (~7k steps/seed) is a finite-horizon sample, not the infeasible 540k-step
  natural end.
- The vacuous-fs reading is only unambiguous because G3 was predeclared; without
  the stability gates, H's 0.0000% would be misleadingly "perfect".
- A was run at exactly one α (0.5) as predeclared; the "A-curve" conclusion
  follows from the single point plus the frozen and O/O anchors, not from a fit.
- No multiple seeds per cell (predeclared: seed 21 only); head-init variance is
  not sampled.

## SCIENTIFIC VERDICT

**H does not improve robustness under held-out distribution shift.** It achieves
zero false-safe only by saturating recovery activation (vacuous), collapses S5
reach to 1.3% and IID reach to 62.9%, raises collisions above the frozen baseline
(+1.9/+4.6pp), destroys AUC (0.79/0.33 vs frozen 0.88/0.64), and deletes the O/O
S5 safety gain. The mechanism claim is confirmed (G4) but at an operating point
that is already inside the activation band — the clamp direction overshoots the
decision boundary. A (α=0.5) is safe but inert, confirming the trade-off shape
without offering a viable operating point. Per the predeclared rules, the
target-formulation direction is falsified; the next supported lever is the
decision mechanism (episode-level/hysteresis activation), then capacity —
**not launched automatically**.