# PI-LEVEL PROJECT AUDIT — "Does this work contain a genuine research contribution?"

Auditor stance: skeptical PI. Read: PROJECT_ENDGAME_ROADMAP, RESEARCH_LOG,
ONLINE_RA_RESULTS, D1_FAILURE_POSTMORTEM, RECOVERY_OFF_TARGET_ISOLATION_RESULTS,
RA_CHANNEL_ATTRIBUTION_RESULTS, OFF_REPLAY_CONTENT_ATTRIBUTION_RESULTS,
SPCER_RESULTS, TARGET_FORMULATION_REVIEW/IMPLEMENTATION/RESULTS,
DECISION_MECHANISM_RESULTS, RA_BASELINE_RESULTS, BASELINE_RESULTS,
BASELINE_TRAINING_PLAN, PAPER_SPEC, LITERATURE_GAP.
Date: 2026-08-18. Read-only; no code, no training, no experiments.

---

## 1. Evaluate the actual contribution

Four candidate categories, judged separately. "Interesting" ≠ "novel" ≠
"publishable" ≠ "good undergraduate research" — each verdict is labeled.

### A. Methodological contribution — MODERATE as practice, LOW as novelty

What is genuinely good: every study in this corpus was predeclared (specs written
before data), gated (unit-test suites 73→180, bitwise target verification, SHA
pinning of every frozen artifact), seeded-sealed (23/24/25 never touched by any
fit), single-factor (one intervention per experiment), and stopped by predeclared
binary rules that the authors honored even when they lost (the H-cell G3 breach
is reported as FAILURE with the vacuous-fs trap explicitly named, not as
"partial success"; the SPCER letter-fail C3 is reported by letter). That is
genuinely exemplary discipline for a single-investigator study, and it is the
strongest asset in the corpus.

But as a *methodological contribution* for the literature: none of the
techniques (head-only adaptation, hindsight relabeling, OFF-replay construction,
threshold calibration, prior clamping, evaluation-depth conventions) is new, and
the attribution protocol (one-factor-at-a-time ablation with predeclared
decision rules) is standard experimental design applied carefully. Verdict:
**interesting and good practice, NOT novel, NOT publishable as a methodology.**

### B. Mechanistic/scientific contribution — REAL but single-instance

The project has produced a specific, quantified, causally-attributed mechanism:
under the ABS recovery-value adaptation procedure, the γ≈1 bootstrap makes the
value operator on the "safe" state subspace nearly the identity; the only
external pins are the sparse collision/hindsight labels (0.22% of tuples); the
65-parameter linear head cannot localize a raise to a 0.2% subset, so the
least-squares compromise drifts the bulk map (frozen −0.72 → adapted −0.84 on
IID), the decision region around the switch threshold depopulates (per-step
activation 7.6% → 4.4%), and the IID false-safe floor rises to 0.40%
(miss@switch 74–77% — the map, not the switch, is broken). The mechanism was
confirmed by its own prediction (the H-cell clamp removed the depopulation, G4
PASS, and then failed G3 exactly as predicted: over-activation, reach collapse —
the "vacuous safety" mirror trap).

Honest caveats on the mechanism's scientific status:
- The *phenomenon class* (semi-gradient value fitting with self-generated
  targets drifts/diverges; off-policy + bootstrapping + function approximation
  is the deadly triad) is textbook RL knowledge. The specific instantiation —
  a recovery-switch value, hindsight labels, a 65-param linear head on a frozen
  backbone, the "depopulation → false-safe floor → vacuous-activation mirror
  failure" pair — is a real and non-obvious concrete case, but it is an
  *instance* of a known phenomenon, not a new phenomenon.
- The mechanism is established **within one instance**: one base policy (seed-0
  C3000), one RA value net, one replay, one adaptation seed (21). Every lever
  experiment (2x2, content, SPCER, H/A, matrix) varies channels inside that one
  instance. Nothing in the corpus tests the base-policy dimension.
- The ABS paper itself (arXiv 2401.17583, Sec IX-E) flags distribution shift as
  a known, unaddressed weakness, and BAS 2025 exists to mitigate it. So the
  *finding "the frozen RA fails under shift" is NOT new* — it is the paper's own
  stated caveat, reproduced. What could be new is the *characterization*: the
  trade-off structure, the mechanism, and the failure of the obvious repairs.

Verdict: **interesting and partially novel (mechanistic instance), not yet
publishable at its current evidence level (n=1 instance).**

### C. Reproducibility/benchmark contribution — PARTIAL

The project recreated the ABS pipeline end-to-end at smoke scale, reproduced the
paper's RA effect (collision 5.0% with RA vs 18.3% control; reach 79.6% vs
80.3%) on the released code, traced code-vs-paper discrepancies (35 rows), and
SHA-pinned an evaluation corpus of ~80 validated artifacts with a fully recorded
protocol. As an audit artifact this is high quality. As a benchmark: it is
explicitly smoke-scale (1000 envs, 420 s SIGTERM-save depth, ~7k steps/seed,
not the paper's 540k-step natural end), so it cannot claim paper-scale
reproducibility, and it has no independent comparison set. Verdict:
**interesting as an artifact, NOT a benchmark, NOT publishable as-is.**

### D. Negative-result contribution — REAL, conditionally

The falsification chain is complete and predeclared: content lever (SPCER:
enrichment necessary and sufficient for S5, support inert), target lever
(H vacuous-over-activation G3 fail; A inert; trade-off curve cannot buy both
gates), decision lever on frozen (D2a S5 fs 0.904%, D2b 9.592%), decision lever
on the adapted head (fitted-threshold floor IID fs 0.2507% at the predeclared
budget; episode latch neutral on IID). No lever achieves IID fs ≤ 0.20% ∧ S5
fs ≤ 0.10% ∧ reach intact. That is a coherent, internally consistent negative.

Its scientific value depends on exactly two things: (i) whether the pattern is
an instance-specific artifact (testable — see Section 5), and (ii) whether it
*corrects* anything the community believes. On (ii), the most defensible
correction claim is not "the method fails" (the authors knew shift is a
weakness) but "the obvious repairs fail in a specific, mechanistic way, and
here is the operating-point trap: the fix that removes the depopulation lands
inside the activation band (H), and the fix that respects the band leaves the
depopulation (A); no switch-side rule recovers map ordering." If that holds on
a second instance, it is a genuinely publishable negative/mechanistic result
for the safety-critic/recovery-switch community. Verdict: **interesting now,
potentially publishable as a negative result after instance replication.**

### E. None of the above

Not applicable — the corpus is clearly more than nothing. The risk is the
opposite one: that it is *only* "a very elaborate debugging exercise" of one
checkpoint's failure mode, which is a real possibility until the instance-
generality question is answered.

---

## 2. Distill the best scientific claim

### Strongest claim the evidence genuinely supports (plain language)

> On the released ABS recovery system, the shipped frozen safety-value fails
> hard when goals move far away (0.97% of episodes collide without any recovery
> — 16× the everyday rate; far-goal reach drops 8 pp). Retraining the safety
> value online from ordinary rollouts without recovery fixes the far-goal
> problem (0.010% — essentially zero) but quietly creates a new everyday-safety
> problem: 7× more IID episodes collide without recovery (0.40% vs 0.06%). We
> showed this everyday penalty is not caused by the data's state distribution
> (three different replay constructions land at 0.40–0.51%), not caused by
> support coverage (exact-support preservation changes nothing), and not
> caused by the switch rule: the best threshold that respects a predeclared
> 30% over-activation budget still leaves 0.25% IID false-safe, and an
> episode-level activation latch is neutral. The cause is the value map
> itself: a self-referential target with near-unit discount (γ≈1) lets the
> bulk of the map drift below the switch threshold, emptying the decision
> region; the repair that pins the map back (clamp to the frozen prior) pushes
> it too far — recovery fires on 92–99.6% of episodes, far-goal reach collapses
> to 1.3%, and the zero false-safe is vacuous. The IID↔far-goal tension is
> structural for this method class: it lives in the map's ordering, not in the
> switch.

This is supportable with the existing numbers and was, in fact, predicted
predeclaredly at every step.

### Strongest claim we CANNOT support

> "This failure is a property of the ABS rapid-adaptation procedure in general"
> — and therefore any paper-level statement that the *method* carries this
> trade-off. Every number above is one base policy (one seed-0 checkpoint), one
> value net, one task, one shift type, one adaptation seed, smoke scale.

### The claim you will be tempted to make but must not make

> "We improved / corrected the ABS system." Nothing we produced beats the frozen
> baseline on IID while holding S5; no variant was accepted as a method; the
> ABS paper does not claim the property we attacked (it flags shift as a
> weakness), so there is no published error being corrected — there is an
> uncharacterized trade-off being characterized. Saying "the published method
> has a hidden failure" without first answering the n=1 question would be
> overclaiming against a paper we have not retrained at paper scale.

---

## 3. The central scientific insight

Strip away the internal names, and one thing was actually learned:

A safety-critical switching value — a scalar that decides "now abandon the
agile policy and use the backup" — is only as good as the labels that pin it.
Under near-unit discounting and self-referential targets, the value of ordinary
states is determined almost entirely by its own future values; the operator has
no anchor there, so a tiny set of correct labels (0.2% of training data) gets
spread through a linear fit across the whole state space, quietly moving the
bulk map away from the switch boundary. The result is a failure that looks like
a calibration problem but is not: no threshold, no latch, no smarter switch can
recover an ordering the map no longer contains. And the mirror-image trap is
equally instructive: if you repair the drift by pinning the bulk to a prior,
you do not land on a better operating point — you overshoot into the activation
band, where recovery fires constantly, "safety" becomes vacuous, and reach
collapses. The usable operating region of this method class is flanked by two
failure modes — depopulation on one side, over-activation on the other — and
the gap between them is the false-safe floor.

Causal chain (plain language):

```
sparse collision labels (0.2% of replay)
        │  enter through hindsight relabeling (correctly localized in time)
        ▼
linear fit on a 65-parameter head (cannot localize a 0.2% subset)
        │  least-squares compromise with a drifting bootstrap at γ≈1
        ▼
bulk value map drifts below the switch threshold (decision region empties)
        │
        ▼
everyday collisions no longer trigger recovery (false-safe floor ~0.4%)
        │
        ├── pin the bulk back (clamp) → over-activation → vacuous fs=0,
        │     reach collapse (1.3% far-goal)          [target repair falsified]
        ├── change what the head sees (content/support) → floor stays
        │     0.40–0.51%                               [data repair falsified]
        └── change the switch rule (threshold/latch) → floor stays ≥ 0.25%
                                                       [decision repair falsified]
```

---

## 4. Find the gap

Putting this in front of a robotics professor, the first question will be:

> **"Is this a property of the ABS adaptation procedure, or of your single
> checkpoint?"**

This is the exposed joint, and the evidence forces the answer to be NO/PARTIAL:
the entire causal chain — failure, mechanism, falsified repairs — was executed
on one base policy (seed-0, C3000), one value net trained on its rollouts, one
replay, one adaptation seed. The 2x2, the content ablations, SPCER, H/A, and
the decision matrix all vary *levers within the instance*; none varies the
instance. If the trade-off is a quirk of seed-0's checkpoint, the whole
"mechanism" collapses to a case study of one model — precisely the "elaborate
debugging" fear.

Two secondary gaps, in order of likelihood:

1. **"What does the ABS paper itself report on IID safety after adaptation,
   and did you reproduce its protocol?"** — Partially answerable already: the
   paper flags distribution shift as a known weakness (Sec IX-E), and the
   reproduction is faithful at smoke scale (RA effect reproduced: 5.0% vs
   18.3% collision). What is NOT in the corpus: the original paper's own
   post-adaptation IID numbers (the paper does not run this adaptation at
   all), so "the paper missed this" cannot yet be claimed. This is a
   literature-anchor task, not an experiment.
2. **"Is a 6.7× increase in a 0.06% event (≈3.4 per 1,000 episodes) a
   meaningful safety claim?"** — The delta is real and consistent across seeds,
   but its engineering significance at paper scale is unquantified; the corpus
   is explicitly smoke-scale (420 s depth).

The single most important gap is therefore **instance generality (n=1)**.

---

## 5. Is one more experiment warranted?

**OPTION 2 — YES. One experiment is warranted.**

Rationale: the current corpus is a complete, rigorous, single-instance negative
result. Its claim to be a *scientific* finding (rather than an elaborate
debugging exercise) rests entirely on whether the pattern reproduces on an
independent instance of the same procedure. That question is now cheap: **a
second, fully-trained independent base policy already exists in the workspace
(agile seed-1, 4000 iters, 1280 envs, complete)** — the exact same procedure
was never run on it. One replication converts "case study of checkpoint X" into
"reproducible phenomenon," which is the difference between a professor
discussion and a defensible negative-result paper. The experiment:

- addresses the most important remaining scientific gap (instance generality)
  directly;
- does NOT reopen the method search (same winning cell, same protocol, no new
  levers, no tuning, no variants — it is a second subject for the *existing*
  claim);
- has a clear falsifiable hypothesis (below);
- fits in ≤ 1 day on the existing GPU (estimate in Section 6);
- has a predeclared binary stopping rule;
- if it fails, the project definitively closes (the current story is declared a
  single-instance artifact and packaged honestly).

OPTION 1 is rejected: packaging now would present a professor with a
negative-result claim whose strongest joint (generality) is untested, when the
test costs one day and the second base policy already exists.

---

## 6. The one experiment

**Title.** Second-instance replication of the ABS OFF-replay adaptation outcome
and its decision-rule floor (base policy: agile seed-1 C3000).

**Exact hypothesis.** The IID↔far-goal trade-off and its decision-rule
irreducibility are properties of the ABS adaptation procedure, not of the
seed-0 checkpoint: on the seed-1 base policy, the identical protocol reproduces
(i) the far-goal safety gain under OFF-replay adaptation (S5 false-safe ≤
0.10%, pooled seeds 23/24/25), and (ii) the IID false-safe floor (IID false-safe
≥ 0.20% both under the per-step rule and at the best admissible fitted
threshold with the 30% unnecessary-recovery budget).

**Why current evidence points to it.** The mechanism (γ≈1 floating bootstrap,
sparse-label drift through a linear head, decision-region depopulation) is
stated structurally about the *procedure* — it predicts the same outcome for
any instance. The A1 fact (the frozen map would fire on 90.4% of the residual
episodes) and the content attribution (the operative ingredient is a 0.22% label
rate, which any OFF replay produces) are instance-agnostic. The seed-0 cell is
behaviorally well-behaved (no NaN/Inf, canonical SHA intact every round, no
degenerate regimes), so the outcome is not a pathology signature.

**Exact intervention.** Run the identical O/O pipeline on agile seed-1 C3000:
(1) train the seed-1 RA value net with the official loop (same config as the
seed-0 RA); (2) collect recovery-OFF IID rollouts on seeds 21/22 and build the
2M-tuple OFF replay with the identical deterministic build; (3) adapt head-only
3×45,000 steps, seed 21, λ=1e-3, RECOVERY_OFF=1 (identical manifest checks,
SHA gates, sanity run); (4) fit the D2a threshold τ on seeds 21/22 ONLY (same
procedure, 30% budget, tie→largest — a *re-fit*, not the seed-0 value); (5)
evaluate on held-out seeds 23/24/25 × {IID, far-goal} with the identical eval
protocol.

**Exact control.** The seed-0 results ARE the control in the scientific sense
(the claim is that seed-1 matches the seed-0 pattern). The frozen seed-1 RA
(no adaptation) is the within-instance reference, evaluated on the same seeds.

**What remains fixed.** Everything: the agile checkpoint-selection rule (C3000),
replay construction (sources 21/22 only, deterministic subset), adaptation
(65-param head, SGD 0.002/mom0/clip1.0, λ=1e-3, 1:1 online/replay, 3×45k, seed
21), threshold semantics (−0.05), eval (ARM=C, num_envs=1000, 420 s
SIGTERM-save, seeds 23/24/25), all metric code, all SHA gates. Only the base
policy (and the objects derived from it) changes.

**Primary metric.** Pooled held-out false-safe, three quantities:
- S5 fs under O/O per-step rule (pattern: ≤ 0.10%);
- IID fs under O/O per-step rule (pattern: ≥ 0.20%);
- IID fs at the fitted-threshold optimum under the 30% budget (pattern: ≥ 0.20%).

**Success criterion (replication confirmed).** S5 fs(O/O) ≤ 0.10% AND
IID fs(O/O) ≥ 0.20% AND IID fs(Ctau) ≥ 0.20%. (If IID lands in 0.20–0.55% with
S5 ≤ 0.10%, the trade-off and its floor reproduce; the mechanism claim is
upgraded to n=2.)

**Failure criterion (pattern breaks).** Any of: S5 fs(O/O) > 0.10% (the gain
does not reproduce); or IID fs(Ctau) < 0.20% (some rule crosses the gate the
seed-0 map could not); or IID fs(O/O) < 0.20% with S5 ≤ 0.10% (no trade-off at
all). Either way the current general claim is falsified.

**Predeclared stopping rule.** One replication. No second seed (seed-2
checkpoint exists but is NOT run), no τ refinement, no arm additions, no
post-hoc metric changes. After the gate: stop and package.

**Compute estimate.** RA training ~2–4 h; OFF-rollout collection ~3 h; replay
build ~0.5 h; adaptation 3×45k ~2 h; τ fit ~0.5 h; 12 evals (6 O/O + 6 Ctau)
~1.5–2 h. Total ≈ 9–11 h of continuous GPU — one working day on this machine.

**Why it changes the scientific story.**
- Reproduces: the contribution becomes "we characterized a reproducible
  failure mode of the ABS recovery-adaptation procedure — the IID/far-goal
  trade-off, its mechanism, and the falsification of the three obvious repair
  levers — across two independent base policies." That is a defensible
  negative/mechanistic result a robotics professor can support.
- Fails: the project closes as "a rigorous single-instance case study of one
  checkpoint's adaptation" — an honest, well-documented debugging record, and
  the professor package explicitly says so.

**If it fails, how to package the negative.** Declare the current chain
instance-bound; keep the corpus as the record; the deliverable becomes the
case-study write-up (what seed-0's adaptation does, mechanism, why the obvious
fixes fail for THIS policy) with the generality caveat stated as the first
limitation, and no claim beyond it. No third instance, no method hunt.

---

## 7. Professor test — 10 questions and current answers

1. **"What is new here that the ABS paper does not already say?"** — PARTIAL.
   The paper flags distribution shift as a known weakness; we characterize the
   trade-off structure, the depopulation mechanism, and why the obvious repairs
   fail — but within one instance.
2. **"Is this a property of the algorithm or of your checkpoint?"** — NO.
   Untested; n=1 base policy. (This is the proposed experiment.)
3. **"Why should I care about a 0.40% vs 0.06% difference?"** — PARTIAL. 6.7×,
   consistent across seeds, but the deployment-scale significance is
   unquantified at paper scale; the corpus is smoke-scale.
4. **"How do you know the adaptation target content, not something else, is the
   cause?"** — YES. Single-factor chain: 2x2 channel attribution (replay
   dominant, 4–40×), content ablation (enriched replay reproduces O/O),
   support ablation (exact-support preservation changes nothing), with
   predeclared decision rules throughout.
5. **"What about capacity — is your 65-parameter head the real limit?"** — NO
   (for the residual IID floor, explicitly so). Capacity was excluded for the
   S5 direction (same head fixed it when the target source changed) but NEVER
   excluded for the IID residual; the corpus admits this limitation in every
   study. This is a real, named open alternative.
6. **"Does any of this transfer to other shifts, tasks, or scale?"** — NO.
   One task (go1_pos_rough), one shift type (goal distance), smoke scale, one
   base policy. Zero transfer evidence.
7. **"Why did your 'obvious fixes' fail — did you tune them fairly?"** — YES
   (within protocol). Every fix ran its predeclared gates once; the H clamp
   worked mechanically (G4) and failed exactly as predicted (G3 over-
   activation); the fitted threshold was at its calibration optimum under the
   predeclared budget; the latch was neutral by construction of the mechanism.
   No second iterations, no post-hoc tuning.
8. **"Is your evaluation protocol faithful to the original paper?"** — PARTIAL.
   Reproduction of the released code is faithful (paper's RA effect reproduced:
   5.0% vs 18.3% collision; 35 documented code-vs-paper discrepancies), but the
   corpus is smoke-scale (420 s depth, ~7k steps/seed) versus the paper's
   540k-step natural end; the 420 s depth is hardware-bound and documented.
9. **"What is the final contribution — method, mechanism, or audit?"** —
   PARTIAL. Declared: mechanistic negative result. Currently supportable only
   as a single-instance mechanism; the method claims were explicitly
   falsified, and the audit is an artifact, not a paper.
10. **"Would you bet this reproduces on a second seed?"** — NO (untested).
    The mechanism's structural logic says yes; the evidence says "unknown";
    the answer to this question is the proposed experiment.

---

## 8. Final verdict

| dimension | score | basis |
|---|---|---|
| CURRENT RESEARCH VALUE | **5/10** | A complete, internally consistent, rigorously gated causal chain with a real mechanism and a predeclared falsification of three repair levers — inside one instance. |
| CURRENT NOVELTY | **3/10** | The failure is the paper's own stated weakness; the phenomenon class (bootstrap drift at γ≈1, linear-fit smearing) is textbook RL; the specific instantiation and the depopulation/vacuous-activation mirror pair are the genuinely new parts. |
| PROFESSOR-INTEREST | **4/10** | A safety-critic/recovery-switch person will find the operating-point trap and the falsification chain interesting; the n=1 wall and the missing literature anchor cap the enthusiasm. |
| PUBLISHABILITY | **3/10** | Standalone: no (single instance, smoke scale, no anchor against the original paper's own numbers). After the replication, if it reproduces: a plausible workshop/short-paper negative result. |

**I would NOT take this to a professor today as a completed contribution.**

I would take it to a professor today *only* as a work-in-progress diagnosis
with two explicit items on the agenda: (a) the n=1 caveat stated on the first
slide, and (b) the one-day replication proposal (Section 6) as the condition
for upgrading the claim. The corpus is excellent evidence of disciplined,
honest negative science — which is necessary but not sufficient for a research
contribution. What it currently cannot answer ("is this about the algorithm or
about one checkpoint?") is exactly the question a professor will ask first, and
the answer is one day of compute away because the second base policy already
exists.

---

## 9. The most important judgment

The objective is the strongest scientifically defensible contribution from the
evidence already collected — not a positive result.

**The correct outcome is NOT "stop here and present as-is," and NOT "run a
method hunt."** It is:

> Run exactly ONE experiment — the second-instance replication on the existing
> seed-1 base policy — then close the project either way.

- **If the pattern reproduces** (far-goal gain + IID floor ≥ 0.20% under the
  per-step rule and at the fitted-threshold optimum): the negative/mechanistic
  result becomes a genuinely defensible scientific contribution — "the ABS
  recovery-adaptation procedure induces an IID/far-goal trade-off with an
  irreducible false-safe floor; we characterize the mechanism and falsify the
  content, target, and decision repair levers; reproduced on two independent
  base policies." That is the strongest contribution this evidence can
  support, and it is worth taking to the professor.
- **If the pattern fails to reproduce**: the current story is a single-instance
  artifact. The project then definitively closes with an honest case-study
  package — and that is also a valid outcome, because it was predeclared.

- **Prerequisite action in either case, before the professor meeting (zero
  compute):** anchor the narrative against the original paper — pull the ABS
  paper's own reported numbers on switching safety and its stated limitations,
  and write the two-sentence answer to "what did the authors already know?"
  into the package. The corpus currently lacks this anchor, and its absence is
  the second-most-dangerous vulnerability in the story.

No implementation and no training happen until you approve the replication.
This document is the audit; the experiment spec would be the next artifact.