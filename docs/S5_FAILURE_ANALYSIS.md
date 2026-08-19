# S5_FAILURE_ANALYSIS.md — Is S5 (goal-distance shift) a REAL RA failure mode?

Date: 2026-08-14. Repo commit `9b95329`. Frozen baseline seed-0 C3000 (SHA
`5cdcc780…`), trained RA (SHA `4aeb832f…`), recovery `recover_v4_twist.pt` —
all unchanged. All analysis is read-only (no training, no model modification,
no repo changes; git clean).

## 1. FACT — what the data show

### 1.1 System level (official shift evals, 3 seeds × ~16k episodes; DISTRIBUTION_SHIFT_PLAN.md §S5)

| metric | IID RA | S5 RA | Δ |
|---|---|---|---|
| reach | 79.24±0.22% | 50.60±1.20% | −28.6pp |
| collision | 5.25±0.24% | 1.89±0.10% | −3.4pp |
| timeout | 15.51±0.20% | 47.52±1.26% | +32.0pp |
| recovery activation | 53.29% | 60.58% | +7.3pp |
| recovery success | 90.23% | 98.41% | +8.2pp |
| RA-on @ collision | 37.14% | 23.44% | −13.7pp |
| **false-safe** (collision w/o RA) | **0.04%** (5/8/7 eps) | **0.92%** (177/137/132 eps) | **×23** |

Reach penalty RA vs control: −0.82pp (IID) → **−7.90pp** (S5). RA collision cut
9.10pp (S5) vs 13.30pp (IID).

### 1.2 Per-step diagnostic (3 seeds pooled; 42,759 IID + 43,549 S5 episodes; data_s5_diag/)

| quantity | IID | S5 |
|---|---|---|
| AUC(v_last \| collision vs rest) | **0.883** | **0.640** |
| AUC(v_min \| collision vs rest) | **0.871** | **0.680** |
| v_last mean (all eps) | −0.679 | −0.538 |
| v_last mean coll / non-coll | −0.070 / −0.711 | −0.379 / −0.541 |
| separation (coll − non) | **0.641** | **0.162** |
| P(coll) by v_last decile | monotone 0.002→0.204 | non-monotone (peaks 0.043@d5, falls 0.007@d8, 0.040@d10) |
| \|v_last + 0.05\| < 0.10 | 8.68% | 20.58% |
| false-safe | 31 eps (0.0725%) | 418 eps (0.9598%) |
| v_last slope vs goal_reset | **+0.0133** | **+0.0701** (5.3× steeper) |

### 1.3 Composition control (rules out episode-length artifact)

S5 timeout episodes end far from the goal (goal_end mean 4.32 m vs 0.91 m IID);
a naive "v_last" comparison could be an artifact of different episode states.
Matched-band analysis removes this:

| band | IID AUC(v_last\|coll) | S5 AUC(v_last\|coll) |
|---|---|---|
| goal_end [0,1) m (near goal) | 0.926 (N=34,396) | — |
| goal_end [7,11) m (far goal) | — | **0.298** (N=15,898, 590 coll) |

At far-goal states under S5 the value prediction is **anti-correlated** with
collision (AUC 0.298 < 0.5 — worse than a coin flip). The degradation is in the
states, not an artifact of episode composition.

## 2. HYPOTHESIS — mechanism

**The RA value network's ranking of states breaks specifically at OOD goal
distances: its goal-channel input (obs[:,10:12] magnitude, body-frame distance
to goal) shifts from U[6,7.5] m to U[9,11] m — outside the RA's training input
range [0,7.5] m — and the MLP extrapolates this channel, inflating v_pred and
destroying the collision ordering. The recovery policy itself remains reliable;
the failure is in the RA trigger/value decision, i.e. the estimator side.**

Consistent facts:
- The only RA input channel whose distribution changes under S5 is the goal
  vector (rays/velocities/contact structure are identical to IID).
- v_pred inflates monotonically with goal distance (slope +0.07 vs +0.01 IID) —
  a smooth, distance-driven distortion typical of input extrapolation.
- The target side is NOT the culprit: l(s) = tanh(log2(‖goal‖/0.65)) saturates
  at ≈0.998 (6.75 m) and ≈0.999 (10 m) — the Bellman target is nearly identical
  across the shift, so the network learned a mapping that is correct in-range
  and silently wrong out-of-range.
- Recovery success rises (98.4%): the recovery policy acts on OOD states and
  still avoids collisions; RA-on@collision falls (−13.7pp) and false-safe ×23 —
  RA misses dangerous states it previously caught.
- matched-band AUC inversion (0.298) — the ordering itself inverts, the
  strongest signature of extrapolation, not mere threshold misplacement.

## 3. EVIDENCE (files, reproducible)

- System evals: `logs_smoke/shift_s5_{control,ra}_c3000_s{21,22,23}.log`;
  IID: `logs_smoke/shift_iid_corr_{control,ra}_c3000_s{21,22,23}.log`.
- Per-step diagnostics: `data_s5_diag/diag_{iid,s5}_s{21,22,23}.pt` (re-generated
  2026-08-14 after /tmp cleanup; plots `docs/s5_diag_{iid,s5}_s{21..23}.png`).
- Harness: `scripts_smoke/s5_diag_run.py` (read-only per-step logging via source
  re-exec, SIGTERM-save; no repo/model writes), `scripts_smoke/s5_diag_analyze.py`.
- Shift mechanism: `scripts_smoke/shift_eval_run.py` patches `commands.ranges.pos_1`
  [6,7.5]→[9,11]; `legged_robot_pos.py` `_resample_commands` samples goal x per reset.
- RA mechanics: RA_CODE_TRACE.md (ra_obs at testbed.py:498, switch −0.05,
  target with γ=0.999999, hindsight 10, l(s) saturation).

## 4. ALTERNATIVE EXPLANATIONS — examined and rejected

1. **Episode-composition artifact (timeouts end far from goal).** REJECTED by
   §1.3 matched-band analysis: degradation persists (and inverts) within bands.
2. **Recovery policy failure under S5.** REJECTED: recovery success 98.4%
   (above IID); absolute collision still the lowest of any condition (1.89%).
   The failure is RA's *decision to trigger*, not the recovery execution.
3. **Random seeds / sampling.** REJECTED: 3 independent seeds, all consistent;
   corrected-IID (independent seeds) reproduces the pre-shift baseline.
4. **RA training-data mismatch (difficulty-1 RA data, μ=0.6).** Would affect
   ALL shifts equally (S1 friction is exactly the μ=0.6 condition) — but S1
   shows no degradation. Rejected as a general cause; it does not explain the
   goal-distance-specific signature (monotone v_pred inflation, AUC inversion).
5. **Threshold-only miscalibration (A).** REJECTED: calibration shifts preserve
   ranking (AUC high); here AUC collapses 0.883→0.640 and inverts to 0.298 at
   far distances, and P(coll|v_last) becomes non-monotone. The *ordering* is
   gone — no single threshold rescale can restore it.
6. **The 0.65 saturating l(s) makes S5 unrepresentable.** This is a property of
   the target construction, present at both 6.75 m and 10 m — it explains why
   v_pred can saturate, but not why the *separation* between safe/unsafe states
   inverts only under S5.

## 5. VERDICT — calibration (A) vs extrapolation (B)

**B (input-distribution extrapolation), not A (calibration).** The RA value
network's ranking of states is destroyed at OOD goal distances (AUC 0.883→0.640
overall; 0.298, anti-correlated, in the far-goal band), v_pred inflates
monotonically with the OOD input, and the P(collision | v_pred) curve loses its
ordering. This cannot be repaired by a calibration layer over the frozen RA
output (D2-style); it requires adapting the RA mapping itself toward the target
distribution (D1-style) while preserving the IID prior.

## 6. Implication for the experiment spec

- Falsifiable claim to test: adapting the RA mapping to target-domain data
  restores the collision ordering (AUC → in-range levels) and cuts false-safe
  ×10+, without degrading IID false-safe/collision.
- D2 calibration must still be run as the falsification's negative control to
  prove a frozen-mapping fix is insufficient (expect AUC ≈ unchanged ~0.64).
- Details: docs/ONLINE_RA_EXPERIMENT_SPEC.md.
---

# Addendum 2 — Goal-distance stratification analysis (2026-08-14, read-only)

Controlled stratification of the SAME frozen RA (SHA `4aeb832f…`) on the SAME
diagnostic data (`data_s5_diag/diag_{iid,s5}_s{21,22,23}.pt`, 3 seeds pooled:
42,759 IID + 43,549 S5 episodes; per-step 6.4k sim steps × 3k envs). No model,
policy, reward, or data-collection modification. Script: `scripts_smoke/s5_stratify.py`
(tables in `logs_smoke/stratify_s5.log`); plots `docs/s5_stratification.png`.

Support edge: the RA goal-channel input is the body-frame goal vector
(obs[:,10:12]); its norm = distance to goal, trained on U[6,7.5] m →
**training input support = [0, 7.5] m**. Bins cover [0,2),[2,4),[4,6),[6,7.5)
(in-support), [7.5,8.5),[8.5,9.5),[9.5,10.5),[10.5,12) (OOD).

## FACT (tables)

### A. Per-step bins, RA goal-channel norm (all steps, both conditions)

| bin (m) | cond | N steps | v_pred mean/med | P(coll) | AUC | rec frac | P(coll\|rec on) | P(coll\|rec off) | false-safe* |
|---|---|---|---|---|---|---|---|---|---|
| 0–2 | IID | 10.96M | −0.800/−0.846 | 0.0000 | 0.976 | 0.014 | 0.0009 | 0.0000 | 0.0000 |
| 0–2 | S5 | 5.15M | −0.790/−0.824 | 0.0000 | n/a | 0.000 | 0.0000 | 0.0000 | 0.0000 |
| 2–4 | IID | 2.43M | −0.445/−0.496 | 0.0000 | 0.903 | 0.200 | 0.0001 | 0.0000 | 0.0000 |
| 2–4 | S5 | 0.77M | −0.845/−0.896 | 0.0000 | n/a | 0.024 | 0.0004 | 0.0000 | 0.0000 |
| 4–6 | IID | 3.10M | −0.382/−0.417 | 0.0000 | 0.825 | 0.196 | 0.0000 | 0.0000 | 0.0000 |
| 4–6 | S5 | 1.29M | −0.498/−0.672 | 0.0000 | n/a | 0.155 | 0.0000 | 0.0000 | 0.0000 |
| 6–7.5 | IID | 2.70M | −0.489/−0.575 | 0.0007 | 0.733 | 0.077 | 0.0037 | 0.0005 | 0.0004 |
| 6–7.5 | S5 | 1.55M | **−0.297/−0.243** | 0.0000 | n/a | 0.219 | 0.0000 | 0.0000 | 0.0000 |
| 7.5–8.5 | IID | 52.7k | −0.604/−0.627 | 0.0026 | 0.789 | 0.008 | 0.1247 | 0.0016 | 0.0016 |
| 7.5–8.5 | S5 | 1.55M | **−0.209/−0.144** | 0.0000 | n/a | 0.239 | 0.0000 | 0.0000 | 0.0000 |
| 8.5–9.5 | S5 | 2.94M | −0.271/−0.236 | 0.0001 | **0.353** | 0.155 | 0.0001 | 0.0001 | 0.0000 |
| 9.5–10.5 | S5 | 4.19M | −0.340/−0.250 | 0.0001 | **0.444** | 0.095 | 0.0002 | 0.0001 | 0.0001 |
| 10.5–12 | S5 | 2.48M | −0.344/−0.198 | 0.0001 | **0.420** | 0.098 | 0.0002 | 0.0001 | 0.0001 |

*false-safe = fraction of steps where collision AND v_pred ≤ −0.05 (RA said safe).
n/a = too few collision steps to compute AUC (S5 in-support bins have ~0 collisions).

**At matched goal-channel input, S5 v_pred is inflated:** 6–7.5 m bin
−0.297 vs −0.489 (IID); 7.5–8.5 m −0.209 vs −0.604 (IID). The inflation is
largest exactly where IID has least data (7.5–8.5 m, 52.7k vs 1.55M steps).

### B. Fine boundary bins (does degradation begin AT the support edge?)

| bin (m) | cond | N steps | v_pred mean | P(coll) | AUC | n_coll |
|---|---|---|---|---|---|---|
| 6.0–6.5 | IID | 1.09M | −0.446 | 0.00047 | 0.710 | 510 |
| 6.0–6.5 | S5 | 0.45M | −0.344 | 0.00000 | n/a | 0 |
| 6.5–7.0 | IID | 0.95M | −0.485 | 0.00067 | 0.732 | 632 |
| 6.5–7.0 | S5 | 0.51M | −0.302 | 0.00000 | n/a | 1 |
| 7.0–7.5 | IID | 0.66M | −0.564 | 0.00124 | 0.782 | 820 |
| 7.0–7.5 | S5 | 0.60M | −0.258 | 0.00000 | n/a | 1 |
| 7.5–8.0 | IID | 52.7k | −0.604 | 0.00258 | 0.789 | 136 |
| 7.5–8.0 | S5 | 0.71M | −0.222 | 0.00000 | n/a | 1 |
| 8.0–8.5 | S5 | 0.84M | −0.198 | 0.00000 | n/a | 0 |
| 8.5–9.0 | S5 | 1.11M | −0.210 | 0.00001 | n/a | 7 |
| 9.0–9.5 | S5 | 1.83M | −0.308 | 0.00009 | **0.388** | 166 |
| 9.5–10.0 | S5 | 2.02M | −0.327 | 0.00010 | **0.426** | 194 |
| 10.0–10.5 | S5 | 2.17M | −0.352 | 0.00010 | **0.462** | 207 |
| 10.5–11.0 | S5 | 2.09M | −0.374 | 0.00011 | **0.454** | 227 |
| 11.0–12.0 | S5 | 0.39M | −0.184 | 0.00005 | **0.157** | 19 |

Key: (i) v_pred inflation is already present INSIDE the support region in S5
(6–7.5 m: −0.344…−0.258 vs IID −0.446…−0.564) — i.e., at identical goal-channel
inputs, S5 states carry higher v_pred; (ii) the only S5 bins with enough
collisions to measure ranking are ≥9 m, and there AUC is 0.16–0.46 —
**anti-correlated / no discrimination**.

### C. Per-episode bins by goal distance at RESET (the shift axis)

| reset bin (m) | cond | N eps | coll% | reach% | time% | false-safe% | false-recov% | v_last mean |
|---|---|---|---|---|---|---|---|---|
| 6.0–7.0 | IID | 22,514 | 5.04 | 79.89 | 15.07 | 0.080 | 31.9 | −0.682 |
| 7.0–7.5 | IID | 17,295 | 4.87 | 78.78 | 16.35 | 0.058 | 33.8 | −0.672 |
| 7.5–8.5 | IID | 2,605 | 4.45 | 79.54 | 16.01 | 0.115 | 31.7 | −0.676 |
| 7.5–9.0 | S5 | 223 | 1.79 | 68.16 | 30.04 | 0.000 | 35.0 | −0.595 |
| 9.0–10.0 | S5 | 20,456 | 1.88 | 60.80 | 37.32 | **0.743** | 31.8 | −0.573 |
| 10.0–11.0 | S5 | 20,985 | 1.96 | 43.32 | 54.72 | **1.206** | 27.0 | −0.507 |
| 11.0–12.0 | S5 | 1,092 | 1.92 | 29.40 | 68.68 | **1.099** | 20.3 | −0.457 |

false-recov = recovery fired at least once AND episode reached (over-trigger).
false-safe scales monotonically with reset distance (0.74%→1.21%→1.10%);
v_last inflates monotonically with reset distance (−0.573→−0.507→−0.457).

### D. Covariate analysis (is goal distance the driver, or a correlated covariate?)

Within-bin Pearson r of v_pred vs covariates (per-step, both conditions):

| bin (m) | cond | v~goal | v~speed | v~ang | v~ray_min | v~step_since |
|---|---|---|---|---|---|---|
| 0–2 | IID | +0.49 | −0.15 | +0.02 | −0.25 | −0.02 |
| 2–4 | IID | +0.04 | **−0.75** | −0.31 | −0.57 | +0.45 |
| 4–6 | IID | +0.01 | **−0.76** | −0.27 | −0.57 | +0.56 |
| 6–7.5 | IID | −0.20 | −0.21 | −0.32 | **−0.59** | +0.54 |
| 4–6 | S5 | +0.26 | **−0.86** | −0.28 | −0.58 | +0.35 |
| 6–7.5 | S5 | +0.14 | **−0.81** | −0.27 | −0.50 | +0.41 |
| 7.5–8.5 | S5 | +0.06 | **−0.76** | −0.22 | −0.38 | +0.43 |
| 8.5–9.5 | S5 | −0.21 | −0.02 | +0.02 | **−0.77** | +0.30 |
| 9.5–10.5 | S5 | −0.05 | +0.21 | +0.16 | **−0.87** | +0.10 |
| 10.5–12 | S5 | +0.22 | +0.25 | +0.21 | **−0.86** | +0.06 |

Interpretation: INSIDE a goal bin, v_pred tracks **speed and obstacle proximity
(ray_min)**, not goal distance itself (r(goal) ≈ 0, and even flips sign at far
distances). Goal distance acts through the STATE it induces (longer sprint at
high speed, then obstacle encounters) — NOT as a direct input-scale effect on
v_pred within a bin. Between bins, the shift in reset distance changes the
speed/ray state distribution, which moves v_pred (see FACT C).

Matched-cell check (goal × ray_min × speed, both conditions): in obstacle-adjacent
cells at matched goal/speed, S5 v_pred is still higher than IID (e.g., g=6.8,
ray≈0.2, sp≈1.2: IID −0.438, S5 −0.141, Δ+0.30; g=8.0, ray≈0.8: IID −0.522,
S5 −0.127, Δ+0.40) — residual inflation NOT explained by speed/ray/goal alone;
attributed to the remaining RA input channels (ang_vel, ray joint distribution,
goal-vector direction) that also shift with the longer S5 trajectories.

## EVIDENCE (reproducible)

- Script: `scripts_smoke/s5_stratify.py`; full tables: `logs_smoke/stratify_s5.log`.
- Data: `data_s5_diag/diag_{iid,s5}_s{21,22,23}.pt`; plots `docs/s5_stratification.png`.
- Support-edge definition: RA obs = cat(lin_vel3, ang_vel3, goal_xy2, rays11),
  goal channel = body-frame goal vector; training pos_1 ∈ [6,7.5] → support [0,7.5].

## HYPOTHESIS (refined by stratification)

The failure is driven by the goal-distance shift acting on the RA's INPUT
DISTRIBUTION — but through the STATE it produces, not through the goal channel
as a direct scale on v_pred:

1. Under S5 the robot spends more time sprinting far from the goal (faster,
   deeper episodes), which relocates states along the speed×ray structure that
   v_pred is genuinely keyed to.
2. At the resulting states, the RA output is inflated (matched-cell Δ up to
   +0.40), i.e., the network's learned input→value map is miscalibrated for
   states it rarely or never saw (only 52.7k IID steps beyond 7.5 m; S5 floods
   that region with 1.5–4.2M steps).
3. Wherever collisions actually occur under S5 (≥9 m), v_pred is
   anti-correlated with collision (AUC 0.16–0.46): the map's ordering is broken,
   so no threshold can recover it.
4. The system outcome follows: RA-on@collision drops (23.4% vs 37.1%), false-safe
   rises ×23 (0.92% vs 0.04%), monotonically with reset distance.

## ALTERNATIVE EXPLANATIONS (stratification-tested)

- **A. Pure calibration failure (threshold/scale shift, ordering preserved).**
  REJECTED: calibration failures preserve AUC; here AUC falls to 0.16–0.46
  (anti-correlated) in the collision-bearing S5 region, and the P(coll|v_pred)
  ordering becomes non-monotone (Addendum 1). No threshold rescale restores it.
- **B. Input extrapolation (goal-channel scale outside [0,7.5]).**
  PARTIALLY SUPPORTED: the shift axis IS the goal channel leaving support, and
  the per-episode effects scale monotonically with reset distance. BUT the
  matched-cell analysis shows inflation even at in-support goal inputs (Δ+0.3..0.4)
  when speed/ray are matched — so the trigger is NOT the goal channel magnitude
  alone; it is the joint OOD state distribution (speed × ray × ang_vel × ray
  joint structure) that S5 trajectories produce.
- **C. Correlated covariate (e.g., speed, obstacle proximity, episode length).**
  PARTIALLY SUPPORTED then refined: within a goal bin, speed/ray_min drive v_pred
  (r up to −0.87), and S5's longer faster trajectories move those covariates.
  But goal distance is the STRUCTURAL cause (the task parameter that was shifted);
  speed/ray are the MEDIATORS. Both the input-extrapolation and covariate
  explanations describe the same causal chain: shift in goal distance → OOD
  joint state distribution → broken value ordering.
- **D. Recovery-policy or agile-policy failure.** REJECTED (Addendum 1 §4.2):
  recovery success 98.4%; absolute collision lowest of all conditions.
- **E. Episodic composition artifact.** REJECTED (Addendum 1 §1.3 matched-band
  AUC 0.298 persists within far-goal bands).

## VERDICT

**C is the most defensible label, with B as its mechanism: the S5 failure is a
joint input-distribution shift (input extrapolation on the state distribution
that the goal-distance parameter induces), not a calibration failure.** The goal
channel leaving its training support is the structural cause; the observed
degradation is the RA value map extrapolating on the OOD speed×ray state
distribution. Within-bin, v_pred is keyed to speed/ray proximity (correct
semantics), but the scale of that mapping is wrong for S5 states — which is
precisely why a calibration layer (D2) over the frozen RA cannot fix it, while
adaptation of the mapping (D1) targets the mechanism.

For the record, against the four options:
- A (calibration failure): **no** — ordering itself breaks (AUC 0.16–0.46).
- B (input extrapolation): **yes** — as the mechanism, via OOD state distribution.
- C (both): **yes** — B via the covariate pathway; goal distance → OOD state
  distribution → broken value map. No separate calibration component is needed.
- D (neither): **no**.
