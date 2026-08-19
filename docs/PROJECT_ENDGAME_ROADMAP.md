# PROJECT_ENDGAME_ROADMAP.md — from current state to a professor-ready result

Status: planning document. No code changes, no training, no new data collected.
Source of truth: the existing docs listed in section 2 and the verified artifacts
in `data_s5_diag/eval/`, `repo/.../exported/RA/`, `repo/.../exported/RA_adapt/`.

---

## 1. What is this project actually about?

We study the **recovery-adaptation (RA) module** of the ABS agile-locomotion
system (LeCAR-Lab, arXiv 2401.17583): a small value net (MLP[19,64,64,1]+Tanh,
65 trainable parameters on top of a frozen feature backbone) that decides when
the robot should abandon its agile policy and switch to a bundled safety
(recovery) policy. The switch rule is a per-step threshold on the value
(`v > −0.05` → recovery). The module is trained by Bellman-MSE regression with
hindsight labels from rollouts, exactly as the released implementation does.

The published system works at scale; at our smoke scale (1,000 environments,
3×45,000 steps, seed 21) we reproduced a **reproducible safety failure of the
adaptation process**: the standard training protocol produces a head that is
excellent under the S5 far-goal shift (false-safe 0.010% vs 0.974% frozen) but
roughly 7× worse than the frozen canonical head under the ordinary IID regime
(false-safe 0.404% vs 0.060%). IID is the regime that matters most for
everyday use, so the adaptation itself is the problem.

Our diagnosis, built from a controlled decomposition (replay vs online,
content vs support, target vs fit), is that the **Bellman bootstrap at
γ ≈ 1 lets the bulk of the value map drift downward without any anchoring
signal** ("identity-floating safe subspace"), while a sparse collision/hindsight
bias (0.22% of replay tuples) pushes the fit downward through a linear head;
the decision region around the −0.05 threshold becomes depopulated, so the
switch misses ordinary unsafe situations. The drift is a *fit-level*
phenomenon, not a data-coverage artifact: three different replay constructions
land at 0.40–0.51% IID false-safe.

We then tested the most intuitive repair at the **target level** (candidates
H and A from an independent review): pin the training target to a frozen prior.
The A (α=0.5 anchor) arm is near-inert; the H (one-sided clamp) arm removes
the depopulation (mechanism confirmed) but **overshoots into over-activation**:
recovery fires on 92–99.6% of episodes, S5 reach collapses to 1.3%, and the
zero false-safe is vacuous — the predeclared stability gate G3 fails. The
target-formulation lever is therefore **falsified**, not rescued.

What remains unknown: whether the residual IID penalty can be removed at the
**decision level** (the switch rule) instead of the target level, on the
S5-safe O/O head — and if not, whether it is a capacity/fit limitation. The
decision-level question is the single most promising and cheapest remaining
step; the capacity question is the last alternative.

---

## 2. What have we actually accomplished?

### A. Reproduction / baseline
- Reproduced the ABS pipeline end-to-end at smoke scale: exact target equation,
  hindsight ramp window of 10, threshold −0.05, bundled recovery policy, frozen
  feature backbone. → `docs/RA_CODE_TRACE.md`, `docs/PAPER_CODE_DISCREPANCIES.md`,
  `docs/BASELINE_RESULTS.md`, `docs/RA_BASELINE_RESULTS.md`.
- Frozen canonical RA (the published artifact) benchmarked on the accepted
  held-out protocol: **IID fs 0.060%, S5 fs 0.974%**; 12 artifacts, seeds
  23/24/25, 420 s SIGTERM-save corpus depth. → `docs/BASELINE_EVAL_PROTOCOL.md`,
  `docs/BASELINE_CHECKPOINT_AUDIT.md`, `data_s5_diag/eval/A_*`.
- All checkpoints SHA-pinned (canonical `4aeb832f9ae0d484…`, agile
  `5cdcc780…`, recovery `ce9aab32…`); git clean at `9b95329`.

### B. Failure discovery
- The O/O cell (OFF replay + recovery-off rollouts — the strongest regime)
  reproduced the paper's S5 safety gain (S5 fs **0.010%**) at the cost of IID
  (fs **0.404%**). The IID penalty is robust across the ACTIVE/OFF matrix
  (A/A 2.511, A/O 1.678, O/A 0.062 vacuous, O/O 0.404) and across three replay
  constructions (O/O 0.404%, E/O 0.466%, D 0.511%). → `docs/ONLINE_RA_RESULTS.md`,
  `docs/RECOVERY_OFF_TARGET_ISOLATION_RESULTS.md`, `docs/SPCER_RESULTS.md`.

### C. Mechanistic diagnosis
- Replay content (not support/coverage) drives the IID degradation; the
  collision/hindsight bias acts through the fit. Depopulation quantified:
  OFF-replay IID value mean drifts −0.72 → −0.84, per-step IID activation
  7.56% → 4.41%. → `docs/OFF_REPLAY_CONTENT_ATTRIBUTION_RESULTS.md`,
  `docs/D1_FAILURE_POSTMORTEM.md`, `docs/RA_CHANNEL_ATTRIBUTION_RESULTS.md`.
- Decision-only repairs on the *frozen* head were already tested and failed
  the S5 goal: D2a (threshold-only, τ=−0.184) S5 fs 0.904% at reach −13.7pp;
  D2b (isotonic calibration) S5 fs 9.592%. → `docs/ONLINE_RA_RESULTS.md`
  (F6), `docs/D1_FAILURE_POSTMORTEM.md`.

### D. Interventions tested
- **Target-level (the H/A study).** H = one-sided clamp of the Bellman target
  to the frozen prior `max(T_can, V_frozen(s_t))`; A = 0.5 convex anchor.
  Implementation verified (180/180 unit tests, bitwise canonical target,
  SHA gates), analytic probe consistent, 3×45,000 steps each, held-out
  evaluation on the accepted protocol. → `docs/TARGET_FORMULATION_REVIEW.md`,
  `docs/TARGET_FORMULATION_IMPLEMENTATION.md`, `docs/TARGET_FORMULATION_RESULTS.md`.
- **Content-level (SPCER).** Enrichment is necessary *and sufficient* for the
  S5 gain; support preservation is causally inert; H2 rejected. → `docs/SPCER_RESULTS.md`.

### E. Negative results
- SPCER enrichment cannot close the IID gap under the fixed target (0.511%).
- The target-formulation lever is falsified: H fails G3 (over-activation,
  reach collapse 1.34% S5, AUC collapse), G1/G2 pass only vacuously; A is
  inert and its curve cannot buy S5 ≤ 0.10% with IID ≤ 0.20%.
- D2 (decision-only, frozen head) fails the S5 gate.

### F. Remaining open question
- Can the decision rule (not the target, not the content) convert the S5-safe
  O/O map into an IID-safe map without destroying S5 or reach?
- If not: is the residual a capacity/fit limitation (the 65-parameter linear
  head cannot represent the needed decision surface)?

---

## 3. What is the current scientific conclusion?

**Brutally honest verdict:**

- **Dead hypothesis:** the *target-formulation* lever. Candidate H was
  implemented, mechanistically confirmed (G4: depopulation prevented, mean
  −0.62, activation 10.2%), and still failed the predeclared stability gate
  (G3: actE 92.2% IID / 99.6% S5, S5 reach 1.34%, AUC 0.79/0.33). Its zero
  false-safe is vacuous. Per the predeclared rules this is FAILURE, not
  partial success. SPCER (content lever) is also dead for IID.
- **Supported hypothesis:** the *depopulation mechanism* — drift of the bulk
  map under the γ≈1 bootstrap driven by sparse collision bias through the fit.
  Supported by four independent cells (O/O, E/O, D, SPCER: 0.40–0.51% IID),
  by the content attribution, and by G4. The IID↔S5 trade-off is governed by
  switch-boundary tension, not target level.
- **Uncertain:** (a) whether an eval-time decision rule (episode-level latch,
  or a fitted threshold on the O/O map) can fix IID while keeping S5 ≤ 0.10% —
  the D2 negative was on the *frozen* head only; (b) if not, whether capacity
  (wider/unfrozen head under the O/O protocol) changes the outcome; (c) whether
  any of this transfers to paper-scale training (we never ran it; smoke scale
  is the honest claim).
- **Scientifically irresponsible to claim:** (1) "H is a successful method" —
  G3 failed; fs=0 is vacuous by construction. (2) "We improved rapid
  adaptation" — nothing we tested improves the frozen baseline on IID while
  keeping S5 safety; O/O still trades IID for S5. (3) "We explained the paper's
  failure" — we characterized a failure at our scale and protocol; we did not
  show the same mechanism at paper scale.

**Contradiction check (flagged, not resolved):** the review (§9) lists the
"decision mechanism (episode-level/hysteresis activation)" as the next lever,
which is consistent with, but must be read together with, the D2 negative
(F6) — decision-only changes on the *frozen* head failed S5. The next
experiment therefore uses the *O/O head*, whose S5 discrimination is the
whole point.

---

## 4. THE ENDGAME

```
CURRENT STATE
  - Corpus complete: frozen baseline, O/O, SPCER, H, A — all evaluated,
    SHA-pinned, documented (docs/).
  - Target-formulation lever falsified (G3). S5-safe map exists (O/O).
  - D2 decision-only on FROZEN head failed (F6). Never tested on O/O head.

  ↓

STEP 1 — consolidate the final baseline evidence (no training, ~1-2 h)
  - Reproduce every headline number from the stored artifacts into one
    experiment table (arms × shifts × seeds × fs/reach/coll/AUC/act).
  - Confirm artifact SHAs; freeze the table as the canonical record.

  ↓

STEP 2 — identify the single strongest remaining hypothesis (half day)
  - The S5-safe O/O map exists; the IID penalty is a boundary/depopulation
    phenomenon; D2 never touched the O/O map.
  - Single hypothesis: "the residual IID false-safe is caused by the per-step
    decision rule on the adapted map, not by the map itself."

  ↓

STEP 3 — design ONE minimal decisive experiment (section 6)
  - Eval-only decision-rule matrix on EXISTING heads. No training.
  - Predeclared gates, max runs, exact stopping rule.

  ↓

DECISION GATE (after the matrix)
  ├── if a rule achieves IID fs ≤ 0.20% AND S5 fs ≤ 0.10% AND reach intact:
  │     → Story A candidate: validate across held-out seeds/conditions
  │       (already seeds 23/24/25; extend to the S5-adjacent shifts if cheap),
  │       robustness/agility comparison, final method = adapted map +
  │       decision rule, paper/report.
  │
  └── if NO rule achieves both gates:
        → stop method search (decision lever dead; capacity is NOT run
          automatically — it becomes a professor-discussion option).
        → consolidate the negative/mechanistic result (Story B, section 8).
        → professor discussion: is the negative result itself sufficient?
          (Our judgment: yes — a complete falsification chain at fixed
          protocol is a legitimate result; capacity is the only listed
          follow-up, and only if the professor wants a method hunt.)
```

No endless tree. After the decision gate there are exactly two exits: Story A
write-up or Story B write-up. The capacity question is explicitly NOT part of
the decisive matrix (see section 10).

---

## 5. Define the SINGLE next scientific question

> **"Is the residual IID false-safe (0.40% on O/O) caused by the per-step
> decision rule (threshold switch on a depopulated, non-discriminative
> boundary), rather than by the value map itself?"**

This is a discriminating question: target-level (H/A) and content-level (SPCER)
interventions already failed; D2 changed only the decision on the *frozen*
head and failed S5. What has never been tested is the decision rule applied to
the *S5-safe adapted map*. The answer separates two mechanisms:
- X = decision rule (switch logic): fixable at eval time, zero training cost.
- Y = map quality/fit capacity: would require training changes (wider head,
  unfreezing — with the O/A degeneracy as a warning).

The experiment is deliberately **not** "can we tune the model until the numbers
improve" — it is one predeclared matrix comparing decision rules on fixed
heads, with a predeclared pass/fail.

---

## 6. Define the next experiment BEFORE implementing it

- **Hypothesis:** On the O/O head, an eval-time decision rule (episode-level
  activation latch and/or a threshold fitted on calibration seeds) achieves
  IID fs ≤ 0.20% while keeping S5 fs ≤ 0.10% and reach within 8 pp of the
  O/O baseline. (Predicted by the depopulation diagnosis: the map retains
  S5 discrimination; the per-step boundary misses IID states.)
- **Control:** existing per-step rule (v > −0.05) on the same heads — the
  existing `A_*` (frozen) and `Coff_*` (O/O) artifacts ARE the controls; no
  new control runs needed except the new decision arms.
- **Intervention (eval-only, no training):** decision-rule arms applied to
  existing round-3 heads:
  1. O/O + fitted threshold (D2a protocol, τ fit on seeds 21/22 calibration,
     30% unnecessary-recovery budget — same procedure that produced τ=−0.184
     for frozen, re-fitted on O/O values).
  2. O/O + episode-level latch (first activation persists until episode
     reset; τ = −0.05).
  3. Frozen + latch (diagnostic: does latching alone help the frozen map —
     anchors the "decision rule vs map" split).
- **Variables held fixed:** heads (frozen canonical `4aeb832f9ae0d484…`,
  O/O `d1_off_l1e-3_s21` round-3), environment, rewards, rollout protocol,
  ARM=C, num_envs=1000, 420 s SIGTERM-save depth, threshold semantics of the
  base rule, all SHAs.
- **Train seeds:** none — no training. (Calibration seeds 21/22 only for the
  τ fit, as in D2a.)
- **Held-out seeds:** 23/24/25 (untouched by anything in this study).
- **Primary metric:** IID fs ≤ 0.20% AND S5 fs ≤ 0.10%, pooled held-out seeds.
- **Secondary metrics:** IID/S5 reach, collision, timeout, AUC, actE/actS,
  unnecessary-recovery rate, per-step miss rate at the switch.
- **Success threshold:** some arm in the matrix achieves IID fs ≤ 0.20% AND
  S5 fs ≤ 0.10% AND IID reach ≥ 77% AND S5 reach ≥ 55%.
- **Failure threshold:** no arm achieves both fs gates (or the achieving arm
  collapses reach below the thresholds above).
- **Maximum number of runs:** exactly the 3-arm matrix: 3 arms × 2 shifts ×
  3 seeds = 18 evals (~2.5–3 h GPU). No second iteration of the matrix.
- **Exact stopping rule:** run the matrix once; if it fails, STOP method
  search — no new decision-rule variants, no retraining, no alpha/tau
  refinement. Proceed to consolidation (Story B) and professor discussion.

---

## 7. Define the professor-ready deliverable

1. **1-page research summary** — question, method, headline numbers, verdict
   (one page, figures referenced).
2. **5–10 slide presentation** — motivation → reproduced failure → diagnosis →
   intervention chain (O/O, SPCER, H, A, decision matrix) → operating curves
   → verdict → honest limitations.
3. **Technical report** — `TARGET_FORMULATION_RESULTS.md` + the decision-
   matrix results + the consolidated experiment table; full per-seed/per-arm
   data, all gate evaluations, all SHAs.
4. **Figures** — P(collision | v-bin) curves per arm (S5), fs/activation
   operating curves at matched activation, value-distribution plots
   (frozen vs O/O vs H vs A), reach/fs trade-off scatter.
5. **Experiment table** — every arm × shift × seed with fs, coll, reach,
   timeout, AUC, actE/actS, depth; frozen/O/O/SPCER/H/A/decision-rule
   rows; generated from the artifacts, not from memory.
6. **Reproducibility instructions** — exact commands, env vars, seeds,
   checkpoint SHAs, eval protocol, analysis scripts (all already recorded;
   assembled into one section).
7. **Limitations / failure analysis** — smoke scale, 420 s depth, single
   train seed, no transfer to paper scale, vacuous-fs trap in H, D2 scope.
8. **Future-work proposal** — the capacity question (wider/unfrozen head
   under O/O), episode-level rules at paper scale, and — only if the
   professor asks — a method hunt.

---

## 8. Define the paper-level story

**STORY A — SUCCESSFUL METHOD** ("we developed an improved rapid-adaptation
mechanism"). Required evidence: the decision-rule matrix passes both fs gates
with reach intact (IID fs ≤ 0.20%, S5 fs ≤ 0.10%, IID reach ≥ 77%, S5 reach
≥ 55%), robustly across all three held-out seeds, with the improvement
attributable to the mechanism (the O/O map keeps S5 discrimination; the rule
fixes the boundary). The claim would then be: "adapted value map + episode-
level/calibrated decision rule recovers the frozen-level IID safety without
losing the S5 gain."

**STORY B — NEGATIVE / MECHANISTIC RESULT** ("we identified and
experimentally characterized a failure mechanism in rapid adaptation and
showed why the intuitive target-level correction fails"). Required evidence:
the matrix fails (no rule achieves both gates). We then have a complete,
predeclared falsification chain at fixed protocol: content (SPCER) can't fix
IID; target (H) overshoots into vacuous activation (G4 passes, G3 fails);
decision rules on the frozen head fail S5 (F6); decision rules on the
S5-safe head fail IID (matrix). That is a publishable negative result with a
mechanistic core (depopulation, γ≈1 floating subspace, switch-boundary
tension) — if the professor agrees it is sufficient.

**Which story is currently better supported?** **Story B.** Four independent
interventions have now failed or been inert (O/O trade-off, SPCER, H, A), the
mechanism is confirmed (G4), and the one lever with a genuine opening (decision
rules on the O/O map) is untested — so Story A is possible but unearned. The
roadmap's next experiment is exactly the test that decides between them.

---

## 9. Timeline

- **1–2 hours (immediate, no GPU):** consolidate the experiment table and
  artifact SHAs from existing files (STEP 1). This can be done right now.
- **Half day:** write the decision-matrix spec (section 6) and implement the
  eval-only rule changes (eval patches only; no training); run the 18 evals
  (~3 h GPU, can be stopped early per-rundown).
- **1 day:** analysis, gates, operating curves, decide the gate. Write the
  decision-matrix section of the results doc.
- **Several days (only if the matrix succeeds):** Story A write-up — extend
  robustness checks if cheap, assemble report/slides/figures. If the matrix
  fails, the same several days are spent consolidating Story B; no training
  is required in either case.
- **Optional (not on the critical path):** the capacity experiment (would
  require 1–2 days GPU), only after professor discussion.
- **Absolutely necessary:** the experiment table consolidation (STEP 1) and
  the decision matrix (STEP 3) — everything else is conditional.

---

## 10. What NOT to do

- **No blind hyperparameter tuning** (alpha, lambda, lr, batch).
- **No repeated failed target variants** (no H', H'', new clamps, windows,
  or gamma changes — the lever is falsified).
- **No cherry-picking checkpoints** (round-3 final, predeclared — as before).
- **No adding seeds after seeing favorable results** (23/24/25 sealed; no
  new train seeds; calibration only on 21/22).
- **No changing the baseline** (canonical `4aeb832f9ae0d484…` and the frozen
  agile/recovery artifacts stay untouched).
- **No changing evaluation rules** (420 s SIGTERM-save depth, ARM=C,
  num_envs=1000; no 540k-step natural end).
- **No adding complexity for a positive result** (no ensembling, no auxiliary
  losses, no reward changes, no architecture experiments as part of the
  decisive matrix).
- **No reinterpretation of failed G3 as success** — vacuous zero fs is a
  failure signature, not a result.
- **No second iteration of the decision matrix** if it fails — the stopping
  rule is binding.
- **No unfreezing/capacity training** without explicit professor approval.

---

## 11. Final "finish line"

**"THE PROJECT IS DONE" is declared when BOTH hold:**

1. The decision matrix (section 6) has been run once, and either:
   - **STORY A:** it passed — the method section is written with full
     held-out validation and reproducibility instructions; or
   - **STORY B:** it failed — the negative/mechanistic write-up is complete
     (falsification chain: content → target → decision-on-frozen →
     decision-on-adapted), and the professor has confirmed the negative
     result is sufficient (our position: it is).
2. The consolidated experiment table, figures, report, and reproducibility
   instructions exist and every number traces to a SHA-pinned artifact.

Priority: **scientific validity > novelty > performance > complexity.** The
finish line can be reached with a positive or a negative result — a failure
is only a failure if it is not documented.

---

## The very simple version

**Here is where you are:** you reproduced a real failure of the adaptation
process (adaptation fixes far-goal safety but breaks everyday IID safety),
you identified the mechanism (the value map's decision region depopulates
because the bootstrap drifts and nothing anchors it), and you proved that
fixing it at the *target level* doesn't work — the clamp (H) either does
nothing (A) or makes the robot hide in recovery permanently (H, G3 failed).

**The one thing we need to find out:** is the remaining failure caused by the
*switch rule*, not the map? The O/O map is S5-safe but misses IID situations —
maybe a smarter switch (stay in recovery once started, or a calibrated
threshold on THIS map) fixes it without touching the map.

**If YES** (a smarter switch gives IID fs ≤ 0.20% while keeping S5 fs
≤ 0.10% and reach intact) → **we do X:** write the method paper (adapted map
+ decision rule), with the validation we already have. **If NO** (no switch
fixes both) → **we do Y:** we stop the method hunt, write the negative
mechanistic result (a complete, honest falsification chain with a confirmed
mechanism), and bring it to the professor.

**The final professor presentation will say:** "We reproduced a
rapid-adaptation safety failure, isolated its mechanism to the value-map
decision boundary under a floating bootstrap, and falsified the intuitive
target-level correction — [if YES:] we then showed the decision-rule fix
recovers IID safety without losing the far-goal gain; [if NO:] and showed
the failure is structural under the fixed protocol, with the decision and
capacity levers explicitly bounded."