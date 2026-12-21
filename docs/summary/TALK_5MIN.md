# Five-minute talk

> **Note added December 2026.** On the seed-1 policy the *frozen* value already had a far-goal
> false-safe rate of 0.048%, lower than the adapted head's 0.088%
> (`results/tables/seed1_final_false_safe.csv`). The seed-1 run therefore reproduces the
> everyday penalty (0.102% → 0.619%), and the adapted head passes the absolute far-goal gate,
> but it does not show a far-goal *improvement*. Read any statement below that "the far-goal
> safety gain reproduces" with this in mind.

*Exactly what to say in a ~5-minute professor meeting. Each section is a beat; keep each to 15–45 seconds. Do not skip the limitation beat.*

---

## 1. PROBLEM (30 s)
"Fast legged robots that reach far goals in obstacle fields have a safety problem: one policy can't be both fast and safe. The published ABS system solves it with a safety value network — a small network that continuously scores risk and switches control to a slow, conservative recovery policy when the risk crosses a threshold. The system works, but the authors themselves note it breaks under distribution shift — when the robot faces situations it wasn't trained on, like much farther goals."

## 2. QUESTION (20 s)
"My question: the natural repair is to retrain that safety value online from the robot's own ordinary rollouts. Does that repair actually work — and if not, why, and is it a property of the method or of one specific model?"

## 3. APPROACH (30 s)
"I reproduced the released system end-to-end on the official code — verified the training math bitwise, pinned every artifact, confirmed the published safety effect. Then I measured the frozen safety value under far-goal shift, retrained it online, and evaluated on held-out seeds that were never touched by any training decision. Everything was predeclared: hypotheses, gates, stopping rules."

## 4. OBSERVATION (30 s)
"Frozen safety value under far-goal shift: about one percent of episodes collide with no protection. After online adaptation: near zero — a hundredfold improvement. But everyday safety inverts: collisions-without-protection rise about sevenfold, from 0.06% to 0.40%. Adaptation fixes far goals and quietly breaks normal life."

## 5. MECHANISM (45 s)
"Why? The value network is trained with a near-unit discount — so its training targets are almost entirely its own predictions. Only about 0.2% of the data is a real grounded label: the collision cases, relabelled by hindsight. That tiny signal is pushed through a 65-parameter linear head, which can't localize it to the states where it matters — so it smears the whole value map downward. The region around the switch threshold empties, and the switch starts missing ordinary dangerous situations. I verified this is a map-ordering problem, not a calibration problem: 74–77% of everyday collision steps happen with the switch off, and every threshold choice respects that ordering."

## 6. EXPERIMENTS (60 s)
"I then tested the three intuitive repairs, each once, each with predeclared gates. One: better training data — enrich the buffer with collision cases, match the old state distribution. Everyday penalty unchanged. Two: repair the training target — pin it to the frozen prior. This worked mechanistically — the map came back — but overshot: the recovery policy fires on 92 to 99.6% of episodes, far-goal reach collapses to 1%, and the zero collisions are vacuous, because the robot just hides in recovery. Three: smarter switch rules — a threshold fitted on calibration data, and episode-level persistence. The best admissible threshold still left everyday false-safe at 0.25%, above the 0.20% gate; persistence changed nothing. All three repair families falsified."

## 7. INDEPENDENT REPLICATION (60 s)
"Here's the decisive part. Everything so far could have been one unlucky model. So I ran the entire pipeline on a second, independently trained base policy — fresh safety value, fresh data buffer, fresh adaptation, fresh threshold fit, same held-out seeds. The far-goal safety gain reproduces: 0.088% false-safe. The everyday penalty reproduces: 0.619%. The trade-off is a property of the procedure, not of one checkpoint. And then the surprise: the freshly fitted threshold on the second instance reduced everyday false-safe dramatically — to 0.032% — and far-goal to zero. The 'irreducible floor' hypothesis is dead. But look at the cost: recovery fires on 82% of steps, far-goal reach collapses from 78% to 12%, and 78% of episodes end in timeout. Safety can be bought — but only by making the robot unusably conservative."

## 8. FINAL RESULT (30 s)
"So the correct characterization is: online adaptation of a recovery-switching value creates a safety–utility operating-point trade-off, reproduced across two independently selected base policies. The method class is flanked by two failure modes — a switch that misses unsafe states on one side, a robot that hides in recovery on the other — and the usable region between them was not found by any tested repair."

## 9. LIMITATION (30 s)
"Honest boundaries: one task, one shift type, two base policies, smoke-scale evaluation depth — about seven thousand steps per held-out seed, not the paper's full-length runs. Paper-scale adaptation was never run. Capacity — a wider or unfrozen head — was explicitly not tested. And no third instance was run: the stopping rule was predeclared."

## 10. NEXT QUESTION (15 s)
"The open question I'd love your guidance on: can we find a decision or adaptation operating point that preserves the far-goal safety gain without excessive conservatism and without the everyday penalty? My current answer is: not within what we tested — and the characterization is the contribution, not a method."

---

*End with a pause and let the professor speak. Do not rush the last slide; the replication beat is the one to land.*