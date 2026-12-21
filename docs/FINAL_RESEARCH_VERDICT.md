# FINAL_RESEARCH_VERDICT.md

> **Note added December 2026.** On the seed-1 policy the *frozen* value already had a far-goal
> false-safe rate of 0.048%, lower than the adapted head's 0.088%
> (`results/tables/seed1_final_false_safe.csv`). The seed-1 run therefore reproduces the
> everyday penalty (0.102% → 0.619%), and the adapted head passes the absolute far-goal gate,
> but it does not show a far-goal *improvement*. Read any statement below that "the far-goal
> safety gain reproduces" with this in mind.

Date: 2026-08-19. Basis: the complete predeclared corpus (seed-0 experiments + seed-1 second-instance replication), as documented in the results docs and verified artifacts.

---

## WHAT IS ESTABLISHED (FACT, replicated)

- On the released ABS pipeline at smoke scale, the **frozen** safety value fails under far-goal shift (0.97% of episodes collide with no recovery; reach drops ~8 pp vs control) — reproducing the paper's own stated weakness.
- **Online adaptation from recovery-OFF ordinary rollouts** fixes far-goal safety almost perfectly (false-safe 0.010% on instance #1, 0.088% on instance #2) while raising everyday false-safe several-fold (0.060% → 0.404%; 0.102% → 0.619%).
- **The everyday↔far-goal trade-off reproduces on a second, independently trained base policy** (fresh safety value, data buffer, adaptation, threshold fit, held-out evaluation) — it is a property of the procedure, not of one checkpoint.
- The everyday penalty is **not irreducible**: a freshly fitted switch threshold (instance #2) reduced everyday false-safe to 0.032% and far-goal false-safe to 0.000%.

## WHAT IS STRONGLY SUPPORTED (mechanism)

- The mechanism is a **value-map ordering failure**, not a calibration/switch failure: with near-unit discounting, ~0.2% grounded collision labels are smeared through a 65-parameter linear head, the bulk map drifts below the switch threshold (−0.72 → −0.84), the decision region depopulates (activation 7.6% → 4.4%), and 74–77% of everyday collision steps occur with the switch off.
- The mechanism is confirmed by its own prediction: pinning the map back (target clamp) removed the depopulation exactly as predicted — and then overshot into over-activation (92–99.6% episodic activation, far-goal reach 1.3%, vacuous zero false-safe).
- The three repair families — data content, training target, decision rule — each fail at least one predeclared gate on the first (and only) test.

## WHAT IS SUGGESTIVE

- The two-instance pattern suggests the **safety–utility operating-point structure** is general within this method class (depopulation on one side, over-activation on the other); the fitted-threshold outcome on seed-1 (safety bought at 12% reach / 78% timeouts) and the target-clamp outcome on seed-0 (safety bought at 1.3% reach) are two manifestations of the same over-activation trap.
- The per-seed consistency (all gates move the same way across seeds 23/24/25) suggests the trade-off is a stable distribution-level property, not seed noise.

## WHAT IS NOT ESTABLISHED

- **No practically useful method**: no tested configuration achieves far-goal safety + everyday safety + intact reach simultaneously (all gates defined predeclaredly).
- Generalization to other tasks, other shift types, other simulators/hardware, or paper-scale training budgets (never run).
- Whether capacity (wider/unfrozen head) changes the picture — explicitly named as the untested alternative.
- Whether the trade-off's magnitudes survive paper-scale evaluation depth.

## WHAT FAILED (predeclared, each tested once)

1. **Data repair** (collision-enriched replay; support-matched replay): everyday penalty unchanged (0.47–0.51% vs 0.40%; within noise, gates fail).
2. **Target repair** (clamp to frozen prior): mechanism confirmed, method failed — over-activation, reach collapse (1.3% far-goal), vacuous safety (stability gate breached).
3. **Target soft-blend** (α = 0.5 anchor): inert — no operating point buys both gates.
4. **Decision-rule repair on the frozen map** (fitted threshold / calibrated switch): far-goal false-safe 0.90%+ — fails the far-goal safety goal.
5. **Decision-rule repair on the adapted map** (fitted threshold / episode latch, seed-0): threshold floor 0.25% (> 0.20% gate); latch neutral.
6. **The "irreducible floor" hypothesis itself**: rejected by the seed-1 fitted threshold (0.032%).

## WHAT IS STILL OPEN

- A method-level question: is there *any* operating point in this method class that preserves far-goal safety without excessive conservatism and everyday degradation? (Answer: not found; capacity is the only named untested lever.)
- The scale question: does the trade-off persist at the paper's training/evaluation scale?
- The generality question: does the signature appear on other tasks, shifts, and robots?
- The literature question: how the community rates this as a negative/mechanistic result.

---

## Research contribution

A complete, predeclared, mechanism-attributed characterization of a safety–utility trade-off in online adaptation of a recovery-switching value function, with a falsification chain across the three intuitive repair levers and reproduction on two independently selected base policies. Negative/mechanistic — **not** a method.

## Novelty

**Moderate-low.** The failure class (bootstrap drift under function approximation, the paper's own admitted shift weakness, the deadly triad) is known. The novel parts: the specific instantiation for a safety-critical switching value (γ≈1 + 0.2% hindsight labels + 65-parameter head → decision-region depopulation), the demonstrated depopulation/over-activation flanking of the method class, and the explicit rejection of the "irreducible floor" reading in favor of an operating-point characterization.

## Scientific value

**Genuine but bounded.** High process value (exemplary predeclared, gated, artifact-pinned protocol); real characterization value for practitioners who adapt safety values online; bounded by one task, one shift type, smoke scale, and no method outcome.

## Professor interest

**Moderate.** A safety/learning-robotics professor will find the mechanism story and the operating-point trap interesting, and the two-instance replication is the right kind of evidence; the absence of a method and the smoke scale will cap enthusiasm. Expected questions are covered in `summary/QA.md`.

## Current publishability

**Low as a standalone paper; plausible as a workshop/short paper** (mechanistic negative result with n=2 instance replication), provided the limitations are stated on the first page. Not a journal/conf-full-length submission at current evidence level.

---

## Most defensible one-sentence contribution

**Online adaptation of a recovery-switching safety value induces a reproducible safety–utility operating-point trade-off — far-goal safety is bought at the price of everyday safety or of task-usefulness — reproduced on two independently selected base policies, with the mechanism traced to decision-region depopulation under near-unit discounting and sparse labels, and the three intuitive repair levers experimentally falsified.**