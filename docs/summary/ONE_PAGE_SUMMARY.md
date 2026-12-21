# One-page summary

## TITLE
**The Safety–Utility Trade-off of Online Adaptation of a Recovery-Switching Value Function in Agile Legged Locomotion**

## THE PROBLEM
"Agile But Safe" (ABS, RSS 2024) equips a fast goal-reaching legged robot with a small **safety value network** that continuously scores how risky the current situation is and switches the robot to a slow, conservative recovery policy whenever the score crosses a threshold. This switching value works on the conditions it was trained on. The open question is what happens to that safety switch when the value network is **adapted online** — retrained from ordinary robot rollouts — and when the robot is asked to operate **far outside its training distribution** (much farther goals than it ever saw).

## MY QUESTION
When you retrain a recovery-switching value function online, can you fix its known failure under far-goal distribution shift **without breaking** everyday ("in-distribution") safety — and if not, **why**?

## WHAT I DID
1. Reproduced the released ABS system end-to-end on the official code, and confirmed its published safety effect (recovery cuts collisions ~5% vs ~18% without it).
2. Measured the frozen safety value under distribution shift: **0.97% of far-goal episodes collide with no recovery attempt** — a safety failure.
3. Retrained the value network online from ordinary rollouts (recovery disabled during data collection): far-goal safety became near-perfect (0.010%), **but everyday false-safe rose ~7×** (0.06% → 0.40%).
4. Diagnosed the mechanism: near-unit discounting makes the value map self-referential; only ~0.2% of training data (collision labels) anchors it; a tiny 65-parameter linear head smears those labels across the whole map; the decision region around the switch threshold empties, so the switch starts missing everyday unsafe situations.
5. Tested the three intuitive repairs — better training data (collision-enriched), a pinned training target, and smarter switch rules (fitted threshold, episode-level latch) — each in a predeclared, gated experiment. All failed on at least one predeclared gate.
6. **Replicated the entire pipeline on a second, independently trained base policy** (different run, selected by the same predeclared rule).
7. Reached the final verdict and packaged the result for discussion.

## KEY RESULT
Adaptation raises everyday false-safe several-fold on **both** independent base policies. The far-goal improvement is seen on the first policy only, because the second policy's frozen value never had the far-goal failure:

| | Far-goal false-safe (frozen → adapted) | Everyday (IID) false-safe (frozen → adapted) |
|---|---|---|
| Policy instance #1 (seed-0) | 0.974% → 0.010% | 0.060% → 0.404% |
| Policy instance #2 (seed-1) | 0.048% → 0.088% | 0.102% → 0.619% |

**The everyday-safety penalty of online adaptation reproduces across two independently selected base policies.** The far-goal gain, and the full pre-declared hypothesis, rest on the first policy only (see `docs/SECOND_INSTANCE_REPLICATION_RESULTS.md`).

## CRITICAL RESULT
I then fitted a fresh switch threshold (on calibration data only) for instance #2. The fitted threshold **did** dramatically reduce everyday false-safe (0.619% → 0.032%) and far-goal false-safe (→ 0.000%) — **but the robot became unusably conservative**: recovery fired on 81.6% of steps, far-goal reach collapsed from ~78% to 12.2%, and 78% of episodes ended in timeouts. The same pattern holds on instance #1 (fitted threshold: 0.25% everyday false-safe at its calibration optimum — above the predeclared 0.20% gate, while reach was also degraded). **The "irreducible floor" hypothesis is rejected**: safety can be purchased with a more aggressive threshold, but the operating point that buys it destroys useful behavior. The correct characterization is a **safety–utility operating-point trade-off**, not an irreducible failure.

## WHAT FAILED
All tested repair directions failed as methods: (a) enriching the training data with collision cases — everyday penalty unchanged; (b) pinning the training target to the frozen prior — recovery fires on 92–99.6% of episodes, far-goal reach collapses to ~1%, "zero collisions" is vacuous; (c) smarter switch rules (fitted threshold / episode persistence) — either cannot reach both safety gates or achieve them only by making the robot stand still. **No tested change produced a practically useful improved method.**

## WHAT WE LEARNED
A safety-critical switching value is only as good as the labels that pin it. With near-unit discounting and self-generated targets, the value of ordinary states is set almost entirely by its own future values; a tiny set of correct labels then gets spread through a small linear head across the whole map, quietly moving the bulk of the map away from the switch boundary. The failure looks like a calibration problem but is not: the value map's ordering — not the switch rule — is what breaks, and the method class is flanked by two failure modes: **depopulation** (switch misses unsafe states) on one side and **over-activation** (robot hides in recovery) on the other. The gap between them is the usable operating region — narrow, and not found.

## LIMITATION
- One task (point-goal locomotion with obstacles), one shift type (goal distance), two independently selected base policies.
- Smoke-scale evaluation depth (~1,000 environments; ~7,000 steps per held-out seed; 420-second runs) — not the paper's full-length evaluation.
- Not tested: other tasks, other shifts, other simulators/hardware, paper-scale training budgets, unfrozen/wider capacity.

## CURRENT STATUS
- **Method development: unsuccessful.**
- **Mechanistic characterization: successful / promising.**
- **Professor discussion: READY.**

## NEXT RESEARCH QUESTION
Can we find a decision/adaptation operating point that preserves the far-goal safety gain without causing excessive conservatism and everyday (IID) degradation?