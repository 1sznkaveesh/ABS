# D1_FAILURE_POSTMORTEM.md

READ-ONLY mechanistic postmortem of the completed D1/D2 online-adaptation experiment
(spec `docs/ONLINE_RA_EXPERIMENT_SPEC.md`, results `docs/ONLINE_RA_RESULTS.md`).
No new data was collected; everything below uses the existing eval diag files
(`data_s5_diag/eval/*`, seeds 23/24/25, pooled), the replay buffer, the D1 round-3
checkpoints, the D2 fit outputs, the training manifests, and the runlogs.
Analysis script: `scripts_smoke/d1_postmortem.py` (net loads validated: MAE ~1e-4
vs recorded `v_pred`; step pairing verified: `recovery[t] == (v_pred[t+1] > -0.05)`).

---

## 0. Headline finding

> D1 improves the global ranking statistic (AUC) by re-ordering and re-scaling
> `v_pred`, but the recovery switch operates on a per-step threshold at
> `v > -0.05`, and in that boundary region D1 barely changes anything on S5 and
> destroys the protective intervention rate on IID. The root cause is a
> **target/distribution mismatch created by the feedback loop**: the hindsight
> targets D1 was trained on came from rollouts in which the RA was already
> intervening, so ~99.94% of the replay says "no collision, value -1". D1
> correctly learned that IID is "safe", stopped intervening (activation -4.5x),
> and the collisions that the frozen RA used to prevent with bulk early
> activation now happen — including 40x more missed-without-recovery (fs)
> episodes. The AUC "improvement" is largely a metric artifact.

---

## 1. VALUE SCALE / THRESHOLD

**FACT** (step-level `v_pred`, pooled seeds 23/24/25):

| arm | shift | v mean | frac v > -0.05 | v at collision steps (mean) | coll steps with v > -0.05 |
|---|---|---|---|---|---|
| A (frozen) | iid | -0.646 | 7.56% | -0.491 | 7.72% |
| C (D1 1e-3) | iid | **-0.848** | **1.31%** | -0.482 | 10.56% |
| A (frozen) | s5 | -0.461 | 10.24% | -0.519 | 7.09% |
| C (D1 1e-3) | s5 | -0.540 | 7.92% | **-0.232** | **17.85%** |

**EVIDENCE**
- On IID, D1 collapsed the whole value scale: q10/q50/q90 = -0.970 / -0.952 / -0.635
  vs frozen -0.896 / -0.780 / -0.044. 98.7% of D1 IID steps now sit below the fixed
  switch threshold -0.05 (frozen: 92.4%). The head learned "IID is safe":
  `delta-v = v_D1 - v_frozen` mean **-0.165** on identical states, and D1 *suppresses
  firing on 5.5% of all steps while adding firing on 0.00% of steps*.
- On S5, D1 moved values in the *opposite* direction at danger: collision-state
  `delta-v = +0.26` (mean v -0.493 -> -0.232), and `corr(delta-v, goal distance) =
  +0.35` — the head raised far-goal values. But -0.232 is still 4.6x below the
  threshold; 82% of S5 collision steps remain below -0.05.
- Same-state correlation `corr(v_frozen, v_D1) = 0.90` (IID) / `0.78` (S5): the
  ordering is heavily preserved; the change is mostly a scale/mapping change, not a
  representation change.

**HYPOTHESIS** The threshold/scale mismatch is the *operative* mechanism of the IID
failure: the same ranking information is there, but the boundary sits in a region
that D1 has emptied of mass.

**ALTERNATIVE** The scale collapse is itself the *outcome* of the target
distribution (Section 6), not an independent failure.

---

## 2. CONDITIONAL RISK P(collision | v_pred)

**FACT** (step-level, pooled; "recovery-OFF" rows = the true agile-policy risk):

- Frozen S5: P(coll|v) is essentially **flat**: 0.0006–0.0057% over v in [-1, 0.10),
  0.0099% in [0.10, 0.30), 0.0553% in [0.30, 1.0). The risk signal in v_pred is
  ~0.01% at the top — three orders of magnitude below what a switch needs.
- Frozen IID: 0.0018–0.0180% below 0.10, 0.0972% in [0.30, 1.0). Slightly stronger
  but still negligible at the boundary.
- D1 S5: 0.016–0.031% across the boundary bins — D1 *inverted the slope* in the
  right direction (higher v -> higher risk: P(coll|v in (-0.03,0.01]) = 0.0200% vs
  frozen 0.0020%) but the absolute magnitude remains tiny, and the population near
  the boundary shrank (476k vs 799k steps).
- Recovery-OFF check (self-consistency): essentially 100% of steps with v > -0.05
  are recovery-ON in all arms (residual mismatch < 0.001%), confirming the pairing
  and that the "true agile risk" curve is only observable below the threshold —
  where it is flat.

**HYPOTHESIS** The value map is not merely miscalibrated; it is **non-discriminative
in the decision region**. Frozen per-step collision risk is ~uniform over v, so no
threshold can separate danger from safety (this is exactly what D2 proved, Section 9).

**ALTERNATIVE** Step-level P(coll|v) mixes the pre-collision dynamics (values drop
as the robot approaches the obstacle) with the collision outcome of the *same step*;
a lead-time analysis (value N steps before collision) might show stronger signal.
Not testable with the recorded artifacts alone.

---

## 3. RECOVERY ACTIVATION

**FACT** (episodic, pooled):

| arm | shift | act (episodic) | coll | fs | failed-rec (coll&rec) | saved (reach&rec)/act | act gd@1st | act pos-in-ep | rec run (steps) |
|---|---|---|---|---|---|---|---|---|---|
| A | iid | 53.45% | 5.10% | 0.060% | 5.04% | 62.1% | 4.89 m | 0.17 | 78 |
| C | iid | **24.20%** | 14.45% | 2.511% | 11.94% | 33.6% | 3.52 m | 0.33 | 104 |
| A | s5 | 60.43% | 1.98% | 0.974% | 1.01% | 48.5% | 9.38 m | 0.12 | 65 |
| C | s5 | 53.67% | 5.07% | 0.825% | **4.25%** | 41.1% | 10.18 m | **0.04** | **42** |

**EVIDENCE**
- IID: D1 fires in ~1/4 of episodes (vs 1/2 frozen) and per-step activation drops
  7.56% -> 1.31%. The drop in *volume* of intervention, not a change in *precision*,
  drives the IID outcome: collisions +9.35pp, of which fs +2.45pp and failed-recovery
  +6.90pp — the episodes the frozen RA used to save now collide.
- S5: D1 fires at essentially **episode start** (median 4% into the episode, 10.2 m,
  vs frozen 12% / 9.4 m) and runs **shorter** (42 vs 65 steps). Recovery then stops
  mid-episode (value drops), falls back to agile, and the episode later collides:
  failed-recovery episodes 1.01% -> 4.25%. So D1's change is *too much recovery at
  the wrong time* on S5.

**HYPOTHESIS** The protective mechanism of the canonical RA is **bulk early
activation**, not boundary discrimination. Its per-step miss rate is terrible
(93% of S5 collision steps have v <= -0.05) but its episodic activation is high
(53–60%), which is what actually prevents collisions. D1 optimized the *statistic*
(AUC) and thereby broke the *volume*.

---

## 4. FALSE-SAFE / FALSE-RECOVERY DECOMPOSITION

**FACT** (episodic, % of all episodes):

| arm | shift | fs (coll, no rec) | failed-rec (coll, rec) | unnecessary (reach, rec) |
|---|---|---|---|---|
| A | iid | 0.060% (28 eps) | 5.04% | 33.19% |
| C | iid | 2.511% (1266 eps) | 11.94% | 8.14% |
| A | s5 | 0.974% (474 eps) | 1.01% | 29.32% |
| C | s5 | 0.825% (405 eps) | 4.25% | 22.03% |

**EVIDENCE**
- On S5, D1 slightly *reduces* fs (0.974 -> 0.825) and unnecessary (29.3 -> 22.0),
  but the total collision count rises 2.6x because failed-recovery quadruples —
  the fs win is a fraction of a larger pool of collisions.
- On IID the fs pool itself exploded 40x (28 -> 1266 episodes) while unnecessary
  collapsed (33.2 -> 8.1): the switch became *rarely used* and *badly timed*.
  "Too little recovery" (IID) and "recovery at the wrong time" (S5) are the two
  sides of the D1 activation change.

---

## 5. IID CATASTROPHIC FORGETTING — representation vs mapping

**FACT** (same-state head-swap on D1-visited states, pooled):
- `corr(v_frozen, v_D1) = 0.90` (IID), 0.78 (S5) — the backbone is frozen and the
  ordering is largely intact.
- Collision-step values on IID barely move: v -0.460 -> -0.482 (`delta-v = -0.022`)
  while the overall map drops by -0.165. The separation *around the collision mass*
  improved (this is the 0.883 -> 0.974 AUC), but the collision mass itself was never
  lifted toward the threshold: 89.5% of IID collision steps remain <= -0.05
  (frozen 92.3%).
- Feature-space test: `corr(delta-v, goal distance) = -0.16` (IID) vs +0.35 (S5) —
  the same head re-weights features *oppositely* in the two domains, consistent with
  the two domains' targets pulling in opposite directions (Section 6).

**CONCLUSION** Representation failure (**D**) is **not supported**: the features
encode the needed information (D1 *can* raise values where it wants); the scalar
mapping is what collapsed. The IID fs jump is a **value-scale/mapping** failure:
the head learned "IID is safe" and moved the decision boundary mass below the
switch threshold.

---

## 6. TARGET / DISTRIBUTION MISMATCH

**FACT**:
- Replay buffer (2M tuples from recovery-active IID rollouts, seeds 21/22):
  `g_hs > 0` (collision-type targets): **0.053%**; `g_hs < 0`: 99.94%; mean g_hs
  = **-0.9988**. Only 213 of 2M tuples are both done and collision targets.
- The D1 online data has the same property: during training (S5 seed 21), the
  training-loop print `false safe rate` (fraction of collision *steps* with v <=
  -0.05) is 0.75–0.83 across all rounds — i.e., the rollouts the head trained on
  were themselves recovery-active, so collision hindsight targets are rare and the
  dominant target is "no collision, value -1".
- For reference, the true agile risk (CTRL, no RA): per-step collision rate 0.0477%
  (iid) / 0.0251% (s5) — i.e. even *without* recovery the per-step collision rate is
  ~0.03–0.05%, and *with* recovery-active targets the replay contains only ~0.05%
  positive targets.
- Distribution shift of visited states (section 5 / 6): A-iid visits gd mean 2.38 m,
  speed 0.90 m/s; CTRL-iid (no RA): 2.01 m, 0.97 m/s. The RA changes where the robot
  spends its time; the D1 head trained on its own (RA-active) visits further
  entrenches the "safe" targets.

**HYPOTHESIS (B)** The hindsight targets are **intervention-biased**: they describe
the outcome of the policy *with* the RA active, not the risk of the agile policy the
RA is supposed to guard. For IID, where the frozen RA was highly active (53% of
episodes), the targets are ~100% "safe" — so D1 correctly concluded that IID
requires no intervention and removed the protective behavior.

**ALTERNATIVE** The original canonical RA was itself trained on collision-rich
agile-only data (the failure trajectories of the offline training run). The D1
experiment replaced that signal with recovery-active hindsight — a protocol-level
choice (spec section 2), not an implementation bug.

---

## 7. FEEDBACK LOOP

**FACT**:
- Round 1 makes the big move (head delta 1.20; probe init -0.29 -> -0.66), rounds
  2–3 oscillate around -0.59…-0.66 (λ=1e-3) — i.e., the head converges to a
  self-consistent point and then *stops improving the decision*: training-loop
  per-step fs is 0.83 -> 0.82 over round 1 and 0.76–0.81 thereafter.
- Eval cross-check: the converged per-step miss rates (82.15% of S5 collision steps
  below threshold for C) match the training-loop rates (0.75–0.83) — the loop
  converged to its own target distribution.
- The S5 outcome contradicts the own-rollout sweep (Section 8): on its *own*
  rollouts D1's fs/act trade-off is strictly better than frozen, yet actual S5
  collisions rose 1.98 -> 5.07%. The behavioral change (early, short recovery runs)
  altered the visited states; the improved "on-rollout" curve does not transfer to
  the environment.

**HYPOTHESIS (C)** Activation change -> visited states change -> targets change ->
the head is trained on the outcome of its own interventions. The loop closes on a
fixed point that maximizes agreement with hindsight (low loss: online/replay loss
converge ~0.29/0.25) without improving the true agile-policy risk. This explains
how AUC can improve while the controller-level safety outcome worsens.

---

## 8. METRIC ALIGNMENT (AUC vs decision utility)

**FACT** (episodic threshold sweeps, `fs(tau)` / `act(tau)`, pooled):

- IID — D1 is **strictly worse at every operating point**: at the same activation,
  e.g. act ~53%: frozen fs = 0.060% (tau=-0.05); D1 needs tau=-0.5 for act ~70.9%
  and even then fs = 0.192%. At D1's own operating point: fs 2.511% / act 24.2%.
- S5 — D1 is genuinely better on its own rollouts at every tau (tau=-0.05:
  fs 0.825% act 53.7% vs frozen 0.974% / 60.4%; tau=-0.20: fs 0.031% act 84.1% vs
  0.890% / 79.0%), yet the real S5 collision rate rose 2.6x (Section 3).
- Global AUC vs boundary utility: frozen S5 per-step miss rate at tau=-0.05 is
  92.9% while episodic AUC-based metrics look reasonable (AUC 0.643, episodic fs
  0.974%) — the switch's actual protection comes from early bulk activation, not
  from boundary discrimination. AUC(vlast) ranks *terminal-frame* values; the
  decision uses *per-step pre-decision* values; the two disagree materially.

**HYPOTHESIS (E)** Global AUC is **not aligned** with the recovery-switch
objective. The decision lives in a thin boundary region (|v + 0.05| < 0.05 ~ 2.7–5.8%
of steps) whose risk content is ~0.002–0.02%; AUC integrates over the entire value
range and rewards scale shifts that relocate mass far from the boundary (the IID
collapse to -0.95 is scored as an AUC win).

---

## 9. D2 INTERPRETATION

**FACT**:
- D2a (threshold-only, fit seeds 21/22): optimal tau under the 30% unnecessary
  budget is **-0.184**; at that tau, **70.3% of S5 collision steps are still below
  the threshold** (per-step fs definition used in the fit; verified against the
  frozen S5 collision-step value distribution, q25/q50/q75 = -0.86/-0.76/-0.61).
- D2b (isotonic calibration, p_thr=0.20): calibrated P(collision|v) exceeds 0.20
  for essentially no v — per-step fs 99.8%, unnecessary ~0.
- Frozen S5 P(coll|v) is flat at 0.0006–0.006% for v in [-1, 0.10) and 0.0101% even
  for v > 0.05; the fitted D1 map only lifts the boundary bins to ~0.02–0.03%.
- D2 eval arms confirm: B2a (tau=-0.184) S5 fs 0.904% / reach_delta -13.67pp;
  B2b (p_thr 0.20) S5 fs 9.592%.

**INTERPRETATION** The D2 failure supports the hypothesis that the **value mapping
itself (the ordering and its scale in the decision region) is wrong for S5**, not
just the threshold: no threshold on the frozen map can catch more than ~30% of
collision steps without activating on ~everything (the map's high-v states are safe
at 99.99%). D1 partially repaired the ordering (S5 collision-state values lifted by
+0.26, P(coll|v) slope inverted toward correct) — the only arm that moved the S5
decision boundary at all — but the head-only change is insufficient to cross the
boundary, and it is bought at the price of the IID collapse.

---

## 10. PRIMARY FAILURE MECHANISM — ranking by evidence

| rank | mechanism | verdict | key evidence |
|---|---|---|---|
| 1 | **B. Target/distribution mismatch** | **primary** | replay 99.94% "safe" targets (mean -0.9988); D1 IID learns "safe everywhere" (v -> -0.85..-0.95, activation -4.5x); S5 vs IID targets pull oppositely (corr(dv,gd) = +0.35 / -0.16) |
| 2 | **C. Feedback/intervention coupling** | **co-primary (the dynamics of B)** | training-loop per-step fs never improves (0.83->0.82); converged head reproduces its own target distribution; own-rollout sweeps improve while environment collisions rise 1.98->5.07% |
| 3 | **A. Threshold/scale mismatch** | operative mechanism of IID fs | 98.7% of D1 IID steps below -0.05; collision-step values unchanged (-0.46 -> -0.48); 89.5% of IID collision steps still missed; at every IID operating point D1 is worse |
| 4 | **E. Metric mismatch** | explains the misleading "improvement" | AUC (vlast, global) 0.883->0.974 and 0.643->0.801 while boundary-relevant change is tiny (IID coll steps > -0.05: 10.0 -> 10.6%) and the safety outcome worsens; per-step miss 92.9% coexists with episodic fs 0.974% |
| 5 | **D. Representation failure** | **not supported** | backbone frozen; same-state corr 0.90/0.78; the head demonstrably *can* raise specific states (S5 +0.26) — the limitation is targets/scale, not features |

**Summary**: the primary failure is the **intervention-biased hindsight target
distribution (B) produced by the feedback loop (C)**. The observed symptoms —
value-scale collapse and boundary-region emptying (A), and the AUC-vs-utility
illusion (E) — follow from it. Representation (D) is exonerated by the same-state
analysis.

---

## Answers

**1. Why did D1 improve AUC but fail the actual safety objective?**
AUC ranks terminal-frame values over the whole distribution; the switch is a
per-step decision at v > -0.05. D1's head re-ordered S5 values (collision-state
v -0.49 -> -0.23, dv +0.26; AUC 0.643 -> 0.801) and on IID collapsed the mass to a
-0.95 band below a barely-moved collision signal (AUC 0.883 -> 0.974) — both score
as AUC wins. At the decision boundary the changes are marginal (S5 collision steps
above threshold 10.7% -> 17.9%; IID 10.0% -> 10.6%), and the collateral behavioral
change (S5: fires at episode start, runs 42 vs 65 steps -> failed-recovery 1.0 ->
4.2%, collisions 1.98 -> 5.07%; IID: activation -4.5x -> collisions 5.10 ->
14.45%) made the actual safety/recovery decision worse. AUC and the decision
objective are not aligned (metric mismatch), and the safety of the canonical RA
itself comes from bulk early activation, not boundary precision.

**2. Why did IID false-safe become catastrophically worse (0.06% -> 2.51%)?**
The D1 hindsight targets (replay + online) were generated under *recovery-active*
rollouts: 99.94% of the 2M replay tuples say "no collision, value -1" (mean
-0.9988), because the canonical RA's own interventions prevented most collisions
from ever appearing in the targets. D1 correctly learned "IID is safe": the whole
value scale dropped to v ~ -0.85/-0.95 (98.7% of steps below -0.05), per-step
activation fell 7.56% -> 1.31%, episodic activation 53.5% -> 24.2%. With 4-5x
fewer interventions, episodes the frozen RA used to save now collide (+9.35pp),
and the fraction with no recovery at all (fs) grew 28 -> 1266 episodes. The
collision-state values themselves barely moved (-0.46 -> -0.48, same-state
delta -0.02): the scale moved, the signal didn't. The 40x fs increase is the
removal of protective activation, not a worsening of discrimination.

**3. What did D2's failure teach us?**
That the S5 problem is a **value-mapping failure in the decision region, not a
threshold failure**. D2a's best threshold under the unnecessary budget (-0.184)
still misses 70.3% of S5 collision steps; D2b's calibrated P(coll|v) never reaches
0.20 anywhere (fs 99.8%). Frozen S5 collision-step values sit at v ~ -0.7±0.2,
an order of magnitude below the switch threshold, while safe states receive the
same low values — P(collision|v) is flat at 0.0006–0.006% over [-1, 0.10) and only
0.01% for v > 0.05. No threshold or calibration of the existing map can fix it;
and D1 shows a head-only map can only partially lift the collision states (to
-0.23, 17.9% above threshold) while wrecking IID. The original far-goal
discrimination diagnosis is confirmed and sharpened: the ordering/scale in the
boundary region is wrong.

**4. Is head-only online adaptation fundamentally insufficient?**
Under the predeclared protocol: yes, and mechanistically so — a single 65-param
linear head on the frozen backbone cannot satisfy the S5 and IID target sets
simultaneously, because the two domains' hindsight targets pull in opposite
directions (S5: raise far-goal collision values; IID: "everything is safe"),
and the intervention-biased targets lock the loop into a fixed point (training
per-step fs unchanged 0.83 -> 0.82 across rounds; both lambdas converge to the
same failure signature). But the experiment **cannot exonerate the capacity
itself**: it confounds capacity with target bias (B/C). With unbiased,
collision-rich targets, a head-only map might succeed — that remains an open
question. Representation-level adaptation is neither needed nor falsified by
this experiment.

**5. Strongest scientifically justified next research direction (no new method
invented):**
Break the feedback loop's target bias. The D1 experiment cannot separate "the
mapping is insufficient" from "the targets describe the policy's own
interventions". The controlled next step is to re-run the *identical* predeclared
protocol (same head-only SGD, same rounds, same lambdas, same switch) but with
hindsight targets computed from **recovery-OFF (agile-only) rollouts** on the
adaptation seeds — i.e., targets that describe the true risk the switch is meant
to guard — and to evaluate with boundary-region decision metrics (per-step miss
rate at tau=-0.05, fs/act operating curves at matched activation) in addition to
AUC. This isolates B (target bias) from C (capacity/timing) and directly tests
whether the far-goal S5 ordering can be repaired at head scale once the signal is
present. No method changes, no threshold changes, no unfreezing: only the
target-generation distribution, which is exactly the variable this postmortem
identifies as the primary failure mechanism.

---

*Generated 2026-08-15. Analysis: `scripts_smoke/d1_postmortem.py` on existing
artifacts (eval diag, replay, D1 ckpts, D2 fits, manifests, runlogs). No new data
was collected.*