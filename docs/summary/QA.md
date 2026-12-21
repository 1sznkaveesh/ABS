# Anticipated questions and answers

> **Note added December 2026.** On the seed-1 policy the *frozen* value already had a far-goal
> false-safe rate of 0.048%, lower than the adapted head's 0.088%
> (`results/tables/seed1_final_false_safe.csv`). The seed-1 run therefore reproduces the
> everyday penalty (0.102% → 0.619%), and the adapted head passes the absolute far-goal gate,
> but it does not show a far-goal *improvement*. Read any statement below that "the far-goal
> safety gain reproduces" with this in mind.

Format per question: **Question** / **Strong answer** / **What supports it** / **What remains uncertain**.

---

## Q1. What is actually new here?

**Strong answer:** Not the fact that distribution shift breaks a frozen safety value — the ABS authors already stated that as a known limitation. What is new is the *characterization*: (1) online adaptation from ordinary rollouts fixes far-goal safety almost perfectly while creating a several-fold everyday safety penalty; (2) the mechanism is a value-map ordering problem (the decision region empties under near-unit discounting with sparse labels); (3) the three obvious repair directions fail on predeclared gates; (4) a fitted threshold *can* buy safety but only by making the robot unusably conservative — so the correct description is an operating-point trade-off, not an irreducible failure; (5) all of this reproduces on a second, independently trained base policy.

**Supports it:** Full experimental chain: frozen/adapted measurements, controlled data-content ablations, target-pinning experiment, decision-rule matrix, and the two-instance replication, all predeclared and SHA-pinned.

**Uncertain:** Whether a third instance, another task, or paper-scale training would change the picture.

## Q2. Why is this different from the paper's stated distribution-shift limitation?

**Strong answer:** The paper says the *frozen* safety value may fail under shift (its own words: the switch can make inputs out-of-distribution). We reproduce that, then go further: we show the *adaptive repair* — the thing a practitioner would naturally do — exchanges the far-goal failure for an everyday-safety failure, and that this exchange is structural: not fixable by the data, the target, or the switch rule within the tested class.

**Supports it:** Frozen value measured at 0.97% far-goal false-safe (paper's own weakness); adapted value at 0.010% far-goal but 0.404–0.619% everyday; three repair families falsified; replication on seed-1.

**Uncertain:** Whether the authors' own pipeline at paper scale exhibits the same exchange — we never ran paper-scale adaptation.

## Q3. Is the result specific to one checkpoint?

**Strong answer:** No — that was the explicit design. We ran the complete pipeline (training a fresh safety value, building the data buffer, adapting, fitting a threshold, evaluating on held-out seeds) on **two independently trained base policies** selected by the same predeclared rule. The far-goal gain (0.010% / 0.088%) and the everyday penalty (0.404% / 0.619%) both reproduce.

**Supports it:** The second-instance replication with fresh artifacts on all five stages.

**Uncertain:** Two instances bound the claim to "procedure-level"; a third instance would tighten it further (not run — predeclared stopping rule).

## Q4. Why did the second policy matter?

**Strong answer:** Without it, the whole story could be a debugging record of one unlucky checkpoint ("is this about the algorithm or about your model?"). The second instance is what upgrades the finding from a case study to a candidate phenomenon: the trade-off is a property of the *procedure as specified* — including its checkpoint-selection rule.

**Supports it:** Instance #2 (different run, different selected checkpoint) reproduces both directions of the trade-off on the identical protocol.

**Uncertain:** The two instances are still one task, one simulator, one lab protocol.

## Q5. Why does online adaptation improve far-goal safety?

**Strong answer:** The training data (rollouts without recovery) contains the far-goal collision cases the frozen value never learned well; hindsight relabelling turns each collision into grounded "this is dangerous" labels (value 1.0) for the preceding 10 steps; the adapted value then places far-goal collision-adjacent states above the switch threshold, so recovery fires early and cheaply in exactly the situations that previously killed the frozen value's performance.

**Supports it:** Controlled enrichment study: raising only the collision content of the data reproduces the far-goal gain; removing it removes the gain. Collision-terminal targets are exactly 1.0 in every buffer.

**Uncertain:** The precise contribution of the hindsight ramp window (10 steps) vs the labels themselves at other horizons.

## Q6. Why does everyday (IID) safety get worse?

**Strong answer:** Because the same adaptation smears those sparse collision labels across the whole value map. The map's bulk drifts downward (frozen −0.72 → adapted −0.84), the region of values just above the switch threshold empties, and everyday near-miss situations — which used to sit just above the threshold — now sit below it, so the switch no longer fires for them. 74–77% of everyday collision steps happen with recovery off. It is a map-ordering failure, not a calibration failure.

**Supports it:** Value-distribution measurements, per-step activation drop (7.6% → 4.4%), miss-at-switch statistics, and the target-pinning experiment that removed the depopulation and changed the outcome exactly as predicted.

**Uncertain:** How much of the drift is unavoidable given the fixed 65-parameter head (capacity was explicitly not the tested fix).

## Q7. Why does threshold fitting reduce false-safe?

**Strong answer:** Because "false-safe" counts collisions where recovery never activated. Fitting a threshold picks the value level that separates collision outcomes from safe outcomes as well as possible under a predeclared budget on unnecessary activations. On instance #2 the fitted threshold (a more aggressive level) catches almost all everyday collision states (0.619% → 0.032%) — directly demonstrating the everyday penalty is *not* irreducible.

**Supports it:** Calibration fit on 19M state–outcome pairs from seeds 21/22 only; held-out evaluation on seeds 23/24/25; per-seed agreement.

**Uncertain:** The fit is a point estimate on one calibration set; a different budget rule would give a different operating point (by design, budgets were predeclared and not tuned).

## Q8. Why does reach collapse at the fitted threshold?

**Strong answer:** The fitted threshold fires recovery much more often (81.6% of steps vs 7.7% before). The recovery policy is deliberately slow and conservative — it is a braking/maneuvering policy, not a goal-reaching policy. Under far goals (9–11 m) the robot needs sustained fast travel; with recovery on almost constantly, episodes end in timeouts (78.2%) instead of reaching the goal (reach 77.8% → 12.2%). Safety is bought by refusing to do the task.

**Supports it:** Per-step activation 81.6%, timeout 78.2%, reach 12.2% in the fitted-threshold arm on seed-1; the same mechanism (over-activation → reach collapse) in the target-pinning experiment on seed-0 (reach 1.3%).

**Uncertain:** None about the measurement; the mapping from activation rate to reach loss for intermediate thresholds is not characterized (we ran the predeclared operating points only).

## Q9. Why aren't you claiming a successful method?

**Strong answer:** Because every candidate fails at least one predeclared gate, and the one configuration that achieves the safety numbers (aggressive fitted threshold) destroys useful behavior (reach 12%, 78% timeouts). A method must be safe *and* useful; nothing we tested is both. Claiming success would require either hiding the reach collapse (vacuous safety) or redefining the gates after the fact — both explicitly rejected.

**Supports it:** The full falsification chain, all gates predeclared before data collection.

**Uncertain:** Nothing — this is a deliberate claim boundary, not a measurement uncertainty.

## Q10. Why is this scientifically interesting if nothing works?

**Strong answer:** Three reasons. (1) Safety-critical switching values are deployed and adapted with exactly this kind of sparse, hindsight-labelled data; a practitioner needs to know that the adaptive repair has a *hidden price* and that the price lives in the value map, not the switch. (2) The result corrects a plausible intuition: the everyday penalty looks like a calibration problem (fix the threshold) — it is not; and it is not irreducible either — the truth is an operating-point trade-off flanked by depopulation and over-activation. (3) It is a complete, honest negative result with a mechanism, reproduced on a second instance — the kind of characterization that prevents other groups from re-deriving the failure at their own cost.

**Supports it:** The mechanism chain, the three falsified repairs, the two-instance reproduction.

**Uncertain:** Whether the community rates this as a publishable negative result; that is a judgment call.

## Q11. Is this just the deadly triad?

**Strong answer:** It is an instance of it — bootstrapping plus function approximation plus off-policy data is textbook. But the deadly triad is a generic instability warning; we contribute the specific, quantified instantiation for a *safety-critical switching value*: near-unit discounting (γ = 0.999999) makes the bootstrap essentially identity on the safe subspace, the only grounded pins are ~0.2% collision labels, and the specific failure signature is a depopulated decision region with a false-safe floor that *looks* fixable by a threshold but is not without destroying utility. The phenomenon class is known; the instance is new and was not predicted by the generic warning.

**Supports it:** The whole mechanistic chain plus the operating-point demonstration.

**Uncertain:** Whether the same signature appears in other safety-value instantiations (e.g., with different label rates or different discounts).

## Q12. What is the role of the 65-parameter head?

**Strong answer:** The adaptation keeps the feature backbone frozen and only trains the last linear layer (65 parameters). A linear head cannot localize a change to a 0.2% subset of states — the least-squares compromise spreads the label signal across the whole map, which is exactly what produces the bulk drift. But the head is *not* the whole story: when we pinned the map back (target repair), the outcome was over-activation, not a good operating point — so even a "correct" map-level fix lands in the conservative failure mode. Capacity was explicitly not tested as a repair.

**Supports it:** 65 trainable parameters verified per round; the target-pinning experiment; the content attribution.

**Uncertain:** Whether a wider or unfrozen head would actually find a useful operating point — an explicit, named open alternative (not run, by predeclared rule).

## Q13. How faithful is the reproduction?

**Strong answer:** The released official code was used; the value target equation was verified bitwise against the code, every frozen artifact was SHA-pinned, and the paper's own safety effect was reproduced (recovery cuts collisions ~5.0% vs ~18.3% without it). The evaluation is at **smoke scale**: ~1,000 environments, 420-second runs, ~7,000 steps per held-out seed, versus the paper's 10,000-episode/full-length evaluation. So: faithful in code and protocol, shallower in depth, and paper-scale adaptation was never run.

**Supports it:** 180 unit tests, bitwise target checks, SHA-pinned artifacts, reproduced RA effect.

**Uncertain:** Whether the trade-off's *magnitudes* hold at paper scale — honestly unquantified.

## Q14. What would you do next?

**Strong answer:** The scientific next step is not a method hunt — the predeclared rule stops the search. The most valuable directions: (1) test whether the same trade-off and the depopulation/over-activation signature appear on another task or shift type; (2) a paper-scale budget check of the two base policies; (3) characterize the full operating curve between the per-step rule and the fitted threshold (activation rate vs reach vs false-safe) to map the usable region precisely; (4) if the professor wants a method attempt: capacity (wider/unfrozen head) under the identical protocol.

**Supports it:** Open limitations and named alternatives in the corpus.

**Uncertain:** Everything about a method hunt — it was deliberately not run.

## Q15. What would falsify your current interpretation?

**Strong answer:** Three concrete results: (1) a third independent instance showing no trade-off (no everyday penalty with far-goal gain) would falsify the procedure-level claim; (2) a decision/adaptation configuration within the tested class achieving far-goal safety with intact everyday safety *and* reach would falsify the "no practically useful operating point found" claim; (3) a paper-scale run showing the everyday penalty vanishes would falsify its practical significance. Each is a clean, runnable falsifier — that is the point of the predeclared design.

**Supports it:** The claim is stated as a falsifiable conjunction; the stopping rule guarantees no post-hoc reinterpretation.

**Uncertain:** None about the falsifiers themselves — they are deliberately explicit.