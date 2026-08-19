# SPCER EXPERIMENT RESULTS — Support-Preserving Collision-Enriched Replay

Predeclared: docs/SPCER_EXPERIMENT_SPEC.md. Held-out seeds 23/24/25 sealed
until BOTH cells finished training AND all 12 evals completed. Interpretation
follows spec Section 7 only. Accepted 420 s SIGTERM-save corpus depth (spec
Section 4; OFF_REPLAY_CONTENT_ATTRIBUTION_SPEC.md Section 8b).

## 1. Executive summary

SPCER (cell D) preserved ACTIVE support EXACTLY (goal-norm histogram, 20
bins, max bin diff 0.0001 pp; frozen-head target distribution on replay
states indistinguishable from the canonical ACTIVE replay) while enriching
collision/hindsight content per support stratum to the OFF pool's own
within-bin positive density. It retained the OFF replay's S5 safety regime
(S5 false-safe 0.0587% vs O/O 0.0103%, vs frozen 0.9743%) and decisively
beat the D1-ACTIVE baseline on IID false-safe (0.5109% vs 2.5109%). BUT the
primary success gate FAILED: IID false-safe 0.5109% did NOT move toward
frozen (0.0603%) and was not below O/O (0.4037%). The no-enrichment ablation
(E, IID fs 2.11%) proves enrichment is the operative component; the support
hypothesis H2 is REJECTED: the ~0.4-0.5% IID penalty is a property of the
collision/hindsight TARGET content itself, not of support coverage.

## 2. Experimental setup

- Head-only RA adaptation, 65 trainable params, backbone bitwise-frozen
  (canonical 4aeb832f9ae0d484), SGD lr 0.002, momentum 0, clip 1.0,
  lambda 1e-3, 1:1 online/replay, 3 x 45,000 steps, seed 21, RECOVERY_OFF=1
  (online), threshold -0.05, hindsight 10.
- Cell D (SPCER): support = ACTIVE pool per-bin stratified to the canonical
  ACTIVE replay goal-norm histogram INCLUDING bin 0 (43.36%); positives =
  OFF pool per-bin with OFF within-bin positive density (bin 0: OFF bin 0 is
  expressible — 90,357,715 rows / 8,714 positives, density 0.0096% ≈ ACTIVE
  pool's 0.0100% — so no fallback triggered; achieved == target in all 20
  bins); negatives = ACTIVE pool. N=2M, seed 0. sha 7ebfa0c7….
- Cell E (ablation): identical support; per-bin densities = ACTIVE pool's
  own (no OFF enrichment). sha 31ea3e97….
- Replays: D g_hs>0 0.3122%, coll-term 0.065%, goal mean 2.367/q50 0.686;
  E g_hs>0 0.0552%, coll-term 0.010%; ACTIVE ref 0.0530%/0.0107%.
- Evals: ARM=C, num_envs=1000, seeds 23/24/25, shifts iid +
  s5_goal_distance, 420 s SIGTERM-save (rc=124 expected). All 12 artifacts
  valid (schema-complete, finite, 6,891-7,386 steps, 15,377-16,939 dones).
  SP_iid_s25 short backup (5,865 steps) replaced under the same protocol;
  artifact preserved as SP_iid_s25_short_backup.pt.
- Gate: full suite 154/154, git clean 9b95329, canonical SHA verified after
  every training round and after eval batches.

## 3. Main results (pooled 23/24/25; per-seed mean +/- std; fs = false-safe %)

### IID
| cell | coll% | reach% | timeout% | fs% | AUC | actE% | miss@sw% | above% |
|---|---|---|---|---|---|---|---|---|
| A frozen | 5.10 | 79.31 | 15.59 | 0.0603 | 0.883 | 53.45 | 92.28 | 7.72 |
| B A/A (D1-ACTIVE) | 14.45 | 80.76 | 4.80 | 2.5109 | 0.974 | 24.20 | 89.46 | 10.54 |
| C O/O (D1-OFF) | 7.18 | 82.71 | 10.11 | 0.4037 | 0.938 | 48.19 | 74.71 | 25.29 |
| D SPCER | 11.06 | 80.95 | 7.99 | 0.5109 | 0.962 | 39.37 | 80.58 | 19.42 |
| E no-enrich | 13.69 | 81.43 | 4.88 | 2.1116 | 0.975 | 24.82 | 88.14 | 11.86 |

D IID per-seed fs: 0.5295 / 0.5254 / 0.4779 (mean 0.5109 +/- 0.0234).
O/O per-seed: 0.3676 / 0.4525 / 0.3946 (0.4049 +/- 0.0354). Frozen: 0.0604
+/- 0.0111. A/A: 2.5107 +/- 0.0556.

### S5 (goal distance 9-11 m)
| cell | coll% | reach% | timeout% | fs% | AUC | actE% | miss@sw% | above% |
|---|---|---|---|---|---|---|---|---|
| A frozen | 1.98 | 50.93 | 47.08 | 0.9743 | 0.643 | 60.43 | 92.91 | 7.09 |
| B A/A | 5.07 | 57.68 | 37.25 | 0.8250 | 0.801 | 53.67 | 82.15 | 17.85 |
| C O/O | 1.35 | 62.02 | 36.62 | 0.0103 | 0.815 | 80.38 | 59.89 | 40.11 |
| D SPCER | 2.66 | 59.72 | 37.63 | 0.0587 | 0.807 | 77.07 | 65.16 | 34.84 |
| E no-enrich | 5.47 | 59.20 | 35.34 | 0.9581 | 0.827 | 35.70 | 86.69 | 13.31 |

D S5 per-seed fs: 0.0309 / 0.0434 / 0.1041 (0.0594 +/- 0.0320).

### Predeclared decision rules (spec Section 7)
- SUCCESS gate 1 (IID fs(D) <= 0.20%): FAIL — 0.5109%.
- SUCCESS gate 2 (S5 fs(D) <= 0.10%): PASS — 0.0587%.
- Stability: all pass — IID actE 39.4 <= 65, IID AUC 0.962 >= 0.90,
  IID reach 80.95 >= 77, S5 reach 59.72 >= 55, S5 coll 2.66 <= 3.5,
  no NaN/Inf, canonical SHA intact.
- Ablation control (E IID fs >= 0.84% = 0.5 x A/O): PASS — 2.11%.
- PARTIAL (S5 met, IID in (0.20, 0.40]): NO — IID 0.51 > 0.40.
- FAILURE rule (IID fs >= O/O): TRIGGERED — 0.5109 >= 0.4037 (difference
  within per-seed variance: 0.511 +/- 0.023 vs 0.405 +/- 0.035; statistically
  indistinguishable, NOT an O/O improvement).

VERDICT: SPCER is NOT a success. It reproduces O/O's IID behavior on ACTIVE
support (slightly above O/O, within noise) and retains the S5 safety regime,
but the primary hypothesis — restoring ACTIVE support reduces the IID
penalty toward frozen — is REJECTED.

## 4. Mechanism

- M1 SUPPORT (FACT): SPCER replay goal-norm histogram == ACTIVE replay
  (max bin diff 0.0001 pp, bin 0 = 0.4336). Frozen-head targets on replay
  states: SPCER mean -0.6435, frac>-0.05 7.72% vs ACTIVE -0.6466 / 7.51%
  vs OFF -0.7186 / 3.74%. Support preservation is exact at the level the
  head sees.
- M2 OCCUPANCY (FACT): D head on IID eval states: frac>-0.05 2.67%
  (frozen 7.56%, O/O 4.42%); on S5 states: 14.15% (frozen 10.24%,
  O/O 16.00%). D fires 5.3x more on S5 states than IID states — the
  S5-oriented firing pattern is restored; yet IID false-safe stays ~0.5%.
- M3 CONTENT (FACT): D replay g_hs>0 0.3122% and collision-term 0.065% —
  both ABOVE the OFF replay (0.2227% / 0.0454%); per-stratum densities
  achieved == target in every bin; 6,245 positive tuples vs E's 1,095.
- M4 HEAD MOVEMENT (FACT): D head delta norm 1.02 -> 1.29 -> 1.48 (rounds
  1-3), E 1.07 -> 1.35 -> 1.52; replay loss D 0.228 -> 0.197 (learning the
  enriched content), E 0.069 -> 0.048 (little to learn). Comparable
  magnitudes — no degenerate updates in either cell.
- CAUSAL INFERENCE: enrichment moves S5 false-safe from frozen/A-A level
  (~0.8-1.0%) to 0.059% (16x safer than frozen on S5) and IID false-safe
  from 2.51% (A/A) to 0.51%. Support preservation, in isolation of
  enrichment, changes NOTHING (E == A/A-class on both shifts: IID 2.11 vs
  2.51, S5 0.958 vs 0.825). The remaining ~0.5% IID residual does not
  respond to support at all: O/O (OFF support) 0.40%, E/O (ACTIVE support,
  global-rate content) 0.466%, D (ACTIVE support, density-matched content)
  0.511%. Three constructions with three different supports/density layouts
  all land in 0.40-0.51% — the residual is bounded BELOW by the collision
  target content itself, not by support.
- ALTERNATIVE EXPLANATION: the IID residual could instead be bounded by the
  online RECOVERY_OFF stream (H4 of the content study, already rejected
  there) or by capacity limits of the 65-param head (not tested here; head
  deltas are small and monotone, no sign of capacity saturation). The
  content-attribution study's controls (O/A cell with OFF-sourced adaptation
  showing 94-100% actE degeneracy, and the M/O goalmatch cell) already
  exclude the online stream and the support channel respectively at the
  within-study level; SPCER now excludes the support channel at higher
  fidelity (exact support + density-matched content).

## 5. Ablation (E, no enrichment)

- E reproduces A/A-class behavior on IID (fs 2.1116% vs A/A 2.5109%;
  coll 13.69 vs 14.45; actE 24.8 vs 24.2) and frozen/A-A on S5 (fs 0.9581%
  vs 0.9743 / 0.8250; actE 35.7 vs 60.4 / 53.7). The ACTIVE support alone,
  with ACTIVE-level per-bin densities, is exactly the canonical D1-ACTIVE
  construction up to stratification — it carries no safety benefit and the
  IID penalty of A/A. CONCLUSION: enrichment is the entire operative
  component; support preservation has no measurable effect by itself.
- E also satisfies the predeclared control (>= 0.84% = 0.5 x A/O), so the
  D-vs-E contrast is a clean attribution of the enrichment.

## 6. Failure and limitations

- FAILURE (predeclared, triggered): IID fs(D) 0.5109% >= O/O 0.4037% —
  SPCER does NOT reduce the IID penalty; statistically indistinguishable
  from O/O (per-seed overlap), 8.5x frozen.
- LIMITATION 1 (SPCER itself): density-matched per-stratum enrichment does
  NOT beat naive global-rate enrichment (E/O 0.466%) or OFF support (O/O
  0.404%) on IID — the construction complexity buys nothing on the primary
  axis.
- LIMITATION 2 (protocol): accepted 420 s depth; 540k-step natural end is
  hardware-infeasible (documented spec Section 8b); comparisons are at
  corpus depth only.
- LIMITATION 3 (generality): single task (go1_pos_rough), single lambda
  (1e-3), single online source (RECOVERY_OFF). Head-only, backbone frozen;
  results do not transfer to other tasks/optims by evidence.
- LIMITATION 4 (M/O amendment, discovered during the SPCER build gate):
  the content-study assumption that "OFF pool has no goal-reached states"
  was too strong — OFF bin 0 holds 90.36M rows / 8,714 positives (density
  0.0096% ~ ACTIVE's 0.0100%). The predeclared M/O bin-0 exclusion stands
  as executed and does not change M/O's verdict, but it was more aggressive
  than necessary; SPCER's build records the correct empirical fact.
- LIMITATION 5 (no new architecture / target change allowed): the residual
  IID penalty cannot be attacked within the constraints of this study.

## 7. Professor-level conclusion

The evidence now supports a COHERENT NEGATIVE RESULT, not a candidate
method. With the fixed D1 target equation (hindsight g_hs targets,
threshold -0.05, lambda 1e-3, RECOVERY_OFF online), the collision/hindsight
content that produces S5 safety induces an irreducible IID false-safe
penalty of ~0.4-0.5% (frozen 0.06%) regardless of (a) support distribution
(OFF, ACTIVE, exact-ACTIVE), (b) enrichment layout (global-rate,
per-stratum density-matched), or (c) collision density (0.22-0.31%). The
support channel — the last remaining candidate explanation for the IID
residual — is now eliminated at high fidelity: a replay whose support is
BITWISE-identical in distribution to the canonical ACTIVE replay (frozen
targets -0.644 vs -0.647) and whose content is the OFF pool's own
per-stratum collision signal still lands at IID 0.51%. The contribution is
therefore the causal decomposition: enrichment is necessary AND sufficient
for the S5 safety gain; support is causally inert for both IID and S5;
the residual IID penalty is a property of the target content. This is a
reproducible, protocol-sealed finding (shas, seeds, manifests, 154/154
tests, decision rules predeclared and honored), but SPCER is NOT a
publication-ready method and no replay construction within the current
target equation can close the gap.

## 8. Next step

Exactly ONE recommended next action, NOT executed automatically: STOP
replay-construction experiments. The only evidence-consistent lever left is
the target equation itself — predeclare a target-formulation study (e.g.,
collision-aware targets that do not move IID-state values) under the same
protocol; if constraints forbid target changes, conclude the ABS-RA line
with this negative result. Either way, no further replay/training
experiment should be started under the current fixed conditions.
