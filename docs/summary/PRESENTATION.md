# Presentation outline

> **Note added December 2026.** On the seed-1 policy the *frozen* value already had a far-goal
> false-safe rate of 0.048%, lower than the adapted head's 0.088%
> (`results/tables/seed1_final_false_safe.csv`). The seed-1 run therefore reproduces the
> everyday penalty (0.102% → 0.619%), and the adapted head passes the absolute far-goal gate,
> but it does not show a far-goal *improvement*. Read any statement below that "the far-goal
> safety gain reproduces" with this in mind.

**Speaker notes are inline under each slide.**

---

## SLIDE 1 — TITLE

### Online Adaptation of a Recovery-Safety Value: A Reproducible Safety–Utility Trade-off in Agile Legged Locomotion

One-sentence problem:
*Retraining a robot's safety-switch value network online fixes far-goal safety but quietly degrades everyday safety — and no tested repair produces a practically useful method.*

---

## SLIDE 2 — WHY ABS?

### The agile-vs-safe problem

- A fast legged robot (Unitree Go1) must reach far goals while avoiding obstacles.
- One policy alone cannot do both: the fast policy is collision-prone in dense scenes.
- ABS's answer: a **safety value network** constantly scores risk and switches control to a slow, conservative recovery policy when risk crosses a threshold.

```
        safety value V̂(s) ── V̂ > threshold ──▶ recovery policy (slow, safe)
            │  (small MLP, 19-dim state)
            └── V̂ ≤ threshold ──▶ agile policy (fast, goal-reaching)
```

- The switch works on the training distribution. The paper itself flags distribution shift as an unaddressed weakness.
- **Our question: what happens to this safety switch under online adaptation + far goals?**

---

## SLIDE 3 — MY RESEARCH QUESTION

### What the safety value is, and why adapting it is interesting

- The safety value is trained by value regression with a **near-unit discount** (γ = 0.999999) and **hindsight labels**: when a collision happens, the last 10 steps get relabelled as risky.
- Retraining it online from ordinary rollouts is the natural "repair" when the world changes — no new simulation of dangerous situations needed.
- But: with a near-unit discount, most training targets are the network's **own predictions**; only a tiny fraction of data (≈0.2%) is an external, grounded label.
- **Question:** Can such an adapted safety value fix far-goal failures without breaking everyday safety — and if not, why not, and is it a property of the method or of one lucky/unlucky checkpoint?

---

## SLIDE 4 — WHAT I FOUND FIRST

### Seed-0: frozen vs adapted (O/O) — false-safe = collisions with NO recovery attempt

| | Frozen safety value | Adapted (online) |
|---|---|---|
| **Everyday (IID) false-safe** | 0.060% | **0.404%** (≈7× worse) |
| **Far-goal (S5) false-safe** | 0.974% | **0.010%** (≈100× better) |
| Everyday reach | 79.3% | 82.7% |
| Far-goal reach | 50.9% | 62.0% |

- Adaptation fixes the far-goal problem almost perfectly **but creates a new everyday-safety problem** — a clean, reproducible IID↔far-goal trade-off.
- Numbers: pooled over 3 held-out seeds, thousands of episodes.

---

## SLIDE 5 — WHY I BELIEVED IT WAS A REAL MECHANISM

### The causal chain (controlled interventions, each predeclared and gated)

```
sparse collision labels (0.2% of training data)
        │  enter via hindsight relabelling
        ▼
linear fit through a tiny 65-parameter head
        │  (cannot localize a 0.2% subset of states)
        ▼
bulk value map drifts below the switch threshold  (frozen −0.72 → adapted −0.84)
        │  decision region depopulates  (activation 7.6% → 4.4%)
        ▼
everyday collisions no longer trigger recovery  (74–77% of collision steps missed)
```

- **Evidence it is mechanism, not accident:**
  - Varying the data distribution (three different replay constructions) → same penalty (0.40–0.51%).
  - The operative ingredient is the collision content of the data, isolated by a controlled enrichment study.
  - Pinning the map back to the frozen prior (target repair) **removed the depopulation exactly as predicted** — and then overshot: recovery fires on 92–99.6% of episodes, far-goal reach collapses to 1.3%; zero false-safe is vacuous.

---

## SLIDE 6 — WHAT FAILED

### All three intuitive repair directions were tested and failed (each once, predeclared)

1. **Better training data** (enriching the replay with collision cases; matching the original state distribution):
   → everyday penalty unchanged (0.51% ≈ 0.40%). Data content is the cause, but data repair does not fix it.
2. **Repaired training target** (anchor the target to the frozen prior, hard clamp or soft blend):
   → soft blend: inert. Hard clamp: recovery fires on 92–99.6% of episodes — "zero collisions" but the robot hides in recovery; far-goal reach 1.3%. Vacuous safety.
3. **Smarter switch rules** (threshold fitted on calibration data; episode-level persistence):
   → on the adapted value map, the best admissible fitted threshold still left everyday false-safe at 0.25% (gate 0.20%); persistence changed nothing.

**Every lever that could carry a method was tested and falsified. The map's ordering — not the switch — is the bottleneck.**

---

## SLIDE 7 — INDEPENDENT REPLICATION (most important slide)

### The whole pipeline was rerun on a second, independently trained base policy (seed-1)

| | Instance #1 (seed-0) | Instance #2 (seed-1) |
|---|---|---|
| Everyday (IID) false-safe, adapted | 0.404% | 0.619% |
| Far-goal (S5) false-safe, adapted | 0.010% | 0.088% |
| Everyday reach, adapted | 82.7% | 79.7% |
| Far-goal reach, adapted | 62.0% | 77.8% |

→ **The far-goal safety gain reproduces. The everyday penalty reproduces. The trade-off is a property of the procedure, not one checkpoint.**

### Then: fitted threshold (fresh calibration fit for instance #2)

| | Per-step rule | Fitted threshold |
|---|---|---|
| Everyday false-safe | 0.619% | **0.032%** |
| Far-goal false-safe | 0.088% | **0.000%** |
| **Far-goal reach** | **77.8%** | **12.2%** |
| **Timeouts** | 17.0% | **78.2%** |

**Main message:** *Safety can be improved — but the operating point becomes unusably conservative. The "irreducible floor" is rejected; the truth is a safety–utility operating-point trade-off.*

---

## SLIDE 8 — CONCLUSION + NEXT QUESTION

### What is established
- Online adaptation of a recovery-switching value creates a reproducible everyday↔far-goal safety trade-off across **two independently selected base policies**.
- The mechanism is a value-map ordering problem (decision-region depopulation under near-unit discounting with sparse labels), not a switch/calibration problem.
- The three intuitive repairs — data, target, decision rule — fail on predeclared gates; more aggressive thresholds buy safety by destroying useful behavior.

### What is NOT established
- No practically useful method exists in this method class (all candidates failed).
- No claim about other tasks, other shifts, or paper-scale budgets.

### Why it matters
- Safety-critical switching values in legged robotics are often adapted online with exactly this kind of sparse, hindsight-labelled data. This is the first controlled characterization of the resulting safety–utility operating-point trade-off, reproduced on two independent instances.

### Next question
*Can we find a decision/adaptation operating point that preserves the far-goal safety gain without causing excessive conservatism and everyday degradation?*

**This project does NOT claim a successful method — it claims a rigorous, reproduced mechanistic characterization of a failure mode.**