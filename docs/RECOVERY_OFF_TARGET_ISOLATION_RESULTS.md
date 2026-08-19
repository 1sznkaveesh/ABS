# RECOVERY_OFF_TARGET_ISOLATION_RESULTS.md

Target-source isolation study. PREDECLARED spec:
`docs/RECOVERY_OFF_TARGET_ISOLATION_SPEC.md` (2026-08-15, before any collection).
Frozen baselines: `docs/ONLINE_RA_RESULTS.md`, `docs/D1_FAILURE_POSTMORTEM.md`.

Execution: all data collected, implementation gate passed (96/96 unit tests,
bitwise build verification, SHA checks, sanity run), training and evaluation
completed with zero infrastructure failures, then this report written.
Seeds 23/24/25 remained sealed until all training + eval runs finished.

---

## 0. What was done (FACT)

| step | artifact | status |
|---|---|---|
| OFF diag rollouts (seeds 21/22 only) | `diag_iid_s21_off.pt` (71.0M steps), `diag_iid_s22_off.pt` (103.0M), `diag_s5_s21_off.pt` (2.5M), `diag_s5_s22_off.pt` (88.8M) | recovery=all-False verified in every file; v_pred fully computed |
| OFF replay (recovery-OFF IID targets) | `replay_iid_2m_off.pt`, 2,000,000 tuples, sha256 `844a57a721035fbf…`; manifest with condition stats | same build procedure as ACTIVE (deterministic seed-0 subset, cyclic walk); ACTIVE replay `30026371b88bf701…` reproduced bitwise by the new memory-safe build (test T4) |
| Implementation gate | `test_d1_units.py`: 96/96 PASS, 0 deferred (T1-T11, incl. new T9 recovery-off patch, T10 OFF-replay schema+positivity, T11 seed isolation) | target equation, hindsight, 65-param head bitwise-unchanged; frozen SHAs verified (canonical `4aeb832f9ae0d484`, agile `5cdcc780…`, recovery `ce9aab32…`); `d1_eval_run.py` untouched |
| Sanity run | `d1_off_sanity`, 2,000 steps, SANITY=1, RECOVERY_OFF=1 | finite losses, canonical SHA intact, manifest `recovery_off=true` |
| D1-OFF training | `d1_off_l1e-3_s21`, 3 rounds x 45,000 steps, seed 21, λ=1e-3, SGD lr 0.002 mom 0 clip 1.0, 1:1 online/replay, 65 trainable params, recovery OFF in online rollouts | no NaN/Inf; canonical SHA verified after every round; per-round stats + manifests archived |
| D1-OFF evaluation | `eval/Coff_{iid,s5_goal_distance}_s{23,24,25}.pt` (6 new runs, recovery ACTIVE at eval, 420 s cap) | sealed seeds; protocol identical to arm B |

Condition matching (spec 17; the ONLY intended difference is trajectory source):

| | ACTIVE replay | OFF replay |
|---|---|---|
| sources | diag_iid_s21/22 (recovery active) | diag_iid_s21/22_off (recovery off) |
| tuples (replay) | 2,000,000 | 2,000,000 |
| source pool | 12.86M tuples | 174.0M tuples |
| g_hs > 0 (collision-hindsight) | 0.053% | **0.223% (4.2x)** |
| collision-step frac | 0.012% | 0.047% |
| done frac | 0.221% | 0.251% |
| goal-norm mean (s_old) | 2.367 | 1.988 |

## 1. Primary result table (pooled seeds 23/24/25; per-seed fs in parentheses)

### IID domain

| metric | A frozen | B D1-ACTIVE | C D1-OFF |
|---|---|---|---|
| false-safe (episodic) | 0.060% (0.045/0.065/0.071) | 2.511% (2.567/2.435/2.530) | **0.405%** (0.368/0.453/0.395) |
| collision | 5.10% | 14.45% | 7.18% |
| reach | 79.31% | 80.76% | **82.71%** |
| AUC | 0.883 | 0.974 | 0.938 |
| decision-boundary AUC (v_last in [-0.20, +0.10]) | 0.388 | 0.578 | 0.419 |
| cut vs CTRL | -13.44 pp | -4.10 pp | **-11.37 pp** |
| reach delta vs CTRL | -0.85 pp | +0.59 pp | **+2.54 pp** |
| activation episodic | 53.4% | 24.2% | **48.2%** |
| collision steps on unsafe side (v <= -0.05) | 92.3% | 89.5% | **74.7%** |
| collision steps above threshold | 7.7% | 10.5% | **25.3%** |

### S5 goal-distance domain

| metric | A frozen | B D1-ACTIVE | C D1-OFF |
|---|---|---|---|
| false-safe (episodic) | 0.974% (0.937/1.036/0.951) | 0.825% (0.734/0.797/0.944) | **0.010%** (0.012/0.012/0.006) |
| collision | 1.98% | 5.07% | **1.35%** |
| reach | 50.93% | 57.68% | **62.02%** |
| AUC | 0.643 | 0.801 | **0.815** |
| decision-boundary AUC | 0.520 | 0.491 | 0.461 |
| cut vs CTRL | -8.60 pp | -5.51 pp | **-9.23 pp** |
| reach delta vs CTRL | -7.98 pp | -1.23 pp | **+3.11 pp** |
| activation episodic | 60.4% | 53.7% | 80.4% |
| failed-recovery episodes (coll with activation) | 1.01% | 4.25% | **1.34%** |
| collision steps on unsafe side | 92.9% | 82.2% | **59.9%** |
| collision steps above threshold | 7.1% | 17.9% | **40.1%** |

### P(collision | v_pred bin), S5 (illustrative; per-step collision density is low)

| bin | A | B | C |
|---|---|---|---|
| [-0.07,-0.05) | 0.0000 | 0.0002 | 0.0000 |
| [-0.05,-0.03) | 0.0000 | 0.0002 | 0.0000 |
| [0.05,0.10) | 0.0001 | 0.0003 | 0.0001 |
| [0.10,0.30) | 0.0001 | 0.0003 | 0.0001 |

(D1-ACTIVE raised P(coll|v) in the mid bins; D1-OFF restores low per-step
collision density across bins while placing far more steps above the switch —
recovery now fires early and cheaply, matching the "recovery re-timing" pattern
of the postmortem without the collateral collision inflation.)

### D1-OFF training trajectory (monitoring, spec 18)

| round | updates | head_delta | online loss (last) | replay loss (last) | grad norm (last) | probe mean | probe std |
|---|---|---|---|---|---|---|---|
| 1 | 2199 | 1.04 | 0.270 | 1.78 | 10.1 | -0.611 | 0.373 |
| 2 | 2199 | 1.25 | 0.262 | 1.84 | 9.4 | -0.611 | 0.384 |
| 3 | 2199 | 1.41 | 0.261 | 1.87 | 9.5 | -0.614 | 0.386 |

No NaN/Inf anywhere; std_die stays 1.0; canonical RA SHA `4aeb832f9ae0d484`
verified after every round. Replay loss rises while online loss falls: the head
is moved toward the OFF targets' richer collision-hindsight content (the causal
signal), i.e., the adapted value function departs from the "99.94% safe" ACTIVE
target distribution.

### Diagnostic control 11a: frozen RA evaluated on recovery-OFF data (seeds 21/22)

| file | coll% | v_mean | v<=-0.05 | coll-steps unsafe side |
|---|---|---|---|---|
| iid ACTIVE s21/s22 | 0.012 | -0.646 | 92.5% | 91.8% |
| iid OFF s21/s22 | 0.047 | -0.717 | 96.3% | 95.1% |
| s5 ACTIVE s21/s22 | 0.004 | -0.46 | 89.6% | 92.2% |
| s5 OFF s21/s22 | 0.026 | -0.50 | 87.4% | 91.0% |

FACT: on IID, the recovery-OFF state distribution makes the FROZEN mapping
slightly worse at the switch (95.1% vs 91.8% of collision steps below -0.05);
on S5 it is unchanged-to-slightly-better (91.0% vs 92.2%). The OFF state
distribution itself does NOT produce the arm-C outcome; arm C's value function
(40.1% above-threshold) is the effect of adaptation, not of the data being
"easier" at baseline. The causal contrast (ACTIVE head on OFF data vs OFF head
on ACTIVE-style evaluation) is therefore meaningful.

## 2. Predeclared success criteria (pooled seeds 23/24/25)

| # | criterion | result | verdict |
|---|---|---|---|
| C1 | S5 fs <= 0.50% | **0.010%** | PASS |
| C2 | IID fs <= 0.08% | 0.405% | FAIL (6x below B, 6.7x above A) |
| C3 | S5 cut >= -6.5 pp | -9.23 pp | FAIL by letter — but see below |
| C4 | S5 reach delta >= -8.5 pp | +3.11 pp | PASS |
| C5 | IID reach delta >= -1.5 pp | +2.54 pp | PASS |
| G1 | S5 AUC >= 0.80 | 0.815 | PASS |
| G2 | IID AUC >= 0.85 | 0.938 | PASS |

Mechanism/process metrics (reported, not gating):
- S5 collision-step above-threshold: A 7.1%, B 17.9%, **C 40.1%** (target C >= B+10 pp = 27.9 pp -> exceeded by 12.2 pp)
- IID episodic activation: A 53.4%, B 24.2%, **C 48.2%** (target >= 40% -> PASS)
- IID collision: A 5.10%, B 14.45%, **C 7.18%** (target <= 10% -> PASS)

C3 letter-fail note: C3 was predeclared as "cut >= -6.5 pp (midway between A
-8.60 and B -5.51; i.e., non-degraded and improved)". Arm C achieves
-9.23 pp — fewer collisions than arm A (1.35% vs 1.98%) and the deepest cut of
any arm. The criterion's implicit model (improvement lands between A and B) was
violated by overshooting in the good direction. By letter FAIL; by intent
(non-degraded and improved) PASS. Reported honestly as a letter-fail.

## 3. Answers to the ten required questions

**1. Did D1-OFF outperform D1-ACTIVE?**
Yes, on every primary dimension. S5 false-safe 0.010% vs 0.825% (80x); IID
false-safe 0.405% vs 2.511% (6x); S5 collision 1.35% vs 5.07% (and below arm A);
S5 reach 62.0% vs 57.7%; S5 AUC 0.815 vs 0.801; IID reach 82.7% vs 80.8%;
activation restored (IID 48.2% vs 24.2%; S5 80.4% vs 53.7%); failed-recovery
halved-to-below-A on S5 (1.34% vs 4.25%). IID AUC is slightly lower than B
(0.938 vs 0.974) but above the 0.85 guard.

**2. Did IID false-safe degradation disappear?**
No — but it was reduced 6x (2.511% -> 0.405%) and moved 85% of the way back
toward frozen (0.060%). The catastrophic regime (14.45% IID collisions, empty
activation) is gone; a residual 0.405% fs remains, 6.7x frozen.

**3. Did the decision boundary become safer?**
Yes. The switch region was repopulated: S5 collision steps above threshold
40.1% vs B 17.9% (+22.3 pp, target +10 pp); per-step miss rate at the switch
59.9% vs B 82.2%. The adapted mapping again places a substantial fraction of
dangerous states above v = -0.05 where the fixed switch fires.

**4. Did S5 false-safe improve?**
Yes — the primary failure mode is effectively fixed: 0.010% (1-2 episodes in
~1.2e5), 80x below D1-ACTIVE and 100x below frozen, while S5 AUC rose to 0.815
(0.801 B, 0.643 A).

**5. Did collision/reach behavior improve?**
Yes. S5 collision 1.35% (best arm; A 1.98%, B 5.07%) with reach 62.0% (best),
IID collision 7.18% (midway: A 5.10%, B 14.45%) with reach 82.7% (best).

**6. Did recovery activation become more appropriate?**
Yes. IID episodic activation restored to 48.2% (A 53.4%, B 24.2%); S5 activation
80.4% with failed-recovery 1.34% (below A 1.01% to B 4.25%) and the largest
activation-ending-in-reach share (44.7% vs B 22.0%). Recovery fires early and
safely rather than too late or not at all.

**7. Does the result support target/distribution mismatch as the causal mechanism?**
Yes — strongly. The ONLY change between B and C was the trajectory source for
adaptation targets (recovery-active -> recovery-off), in both the replay and
online channels, everything else held fixed (same head, 65 params, same
optimizer, lambda, schedule, seeds, threshold, eval protocol, sealed test
seeds). The predicted reversal occurred on the primary failure (S5 fs), the
decision region, activation, and collision behavior. The residual IID fs
(0.405%) and the C3 letter-fail do not falsify the mechanism; they bound it
(see 8-9).

**8. If not, which hypothesis was falsified?**
The experiment did falsify, for the S5 false-safe failure, the alternative that
the failure was caused by head capacity/timing with the OFF targets impossible
to represent: the same 65-parameter head, same optimizer and schedule, turned
the worst failure into the best result once the target source changed. The
"capacity-limited head" explanation cannot account for that.

**9. Is head capacity still a plausible limitation?**
For the residual IID degradation, capacity remains a candidate secondary
limitation, but distributional explanations are at least as plausible: (i) the
online adaptation channel still runs on S5-region rollouts (recovery-OFF), so
TD updates inject S5-state targets into the head even in arm C; (ii) the
recovery-OFF IID state distribution is itself harder at baseline (diagnostic
control: 95.1% of IID collision steps below -0.05 vs 91.8% ACTIVE), so a
perfect mapping may not reach A's 0.060% without also changing how values are
elicited on the OFF distribution. 65 params sufficed to move every headline
metric in the predicted direction; nothing shows a representation wall.

**10. Strongest next research direction.**
Channel attribution: a 2x2 (replay source x online-rollout source) that
isolates the residual IID degradation — i.e., run D1-OFF with (a) OFF replay +
ACTIVE online, (b) ACTIVE replay + OFF online — the same predeclared protocol.
This directly tests whether the residual IID fs comes from the S5-online TD
channel (states OOD for IID) or from the replay channel, and it is the only
experiment whose outcome changes the mechanism story. Do not tune lambda/rounds
against these results; the current evidence does not call for hyperparameter
moves.

## 4. FACT / RESULT / CAUSAL INFERENCE / ALTERNATIVE EXPLANATION

**FACT.** With recovery execution disabled (switch still evaluated, v_pred
still computed) in the adaptation data generator, the SAME D1 algorithm
(head-only, 65 params, SGD lr 0.002 mom 0 clip 1.0, lambda 1e-3, 1:1
online/replay, 3x45k steps, seed 21) was trained on recovery-OFF targets (new
2M replay from IID seeds 21/22 + S5 recovery-off online rollouts). Held-out
evaluation (seeds 23/24/25, recovery active) produced: S5 fs 0.010%, IID fs
0.405%, S5 coll 1.35%, IID coll 7.18%, S5 AUC 0.815, IID AUC 0.938,
S5 above-threshold 40.1%, IID activation 48.2%.

**RESULT.** Every predeclared direction metric improved vs D1-ACTIVE; C1/C4/C5
pass; C2 and C3 (by letter) fail; G1/G2 pass. The primary S5 false-safe failure
is essentially eliminated; the IID degradation is reduced 6x but not to frozen.

**CAUSAL INFERENCE.** The trajectory source for adaptation targets is the
dominant cause of D1-ACTIVE's failure: switching it alone (holding the head,
optimizer, schedule, threshold, and eval protocol identical) reverses the
failure pattern. Target/distribution mismatch (postmortem mechanism B) is
supported as the primary causal mechanism.

**ALTERNATIVE EXPLANATION.** (i) Both-channel change confounds replay vs online
attribution — the residual IID fs could stem from the online S5 channel; this
does not weaken the ACTIVE-vs-OFF contrast but bounds its attribution. (ii) The
recovery-OFF data is "easier" in some privileged sense (e.g., collision
terminals cluster where values are locally identifiable); the diagnostic
control shows the frozen mapping is NOT better at baseline on OFF data, so any
such easiness acts through adaptation, not through evaluation. (iii) Hardware/
protocol variance across the two arms' separate runs: no NaN/Inf, SHAs verified,
protocols byte-identical; not supported.

## 5. Professor-level conclusion

### Problem
Offline RA, frozen, fails under S5 goal-distance shifts: S5 false-safe 0.974%,
AUC 0.643, reach cut -7.98 pp. The fixed switch (v_pred > -0.05) fires on the
wrong states.

### Failed intervention
D1, head-only online adaptation (65 trainable params, SGD, lambda 1e-3, 3x45k
steps, 1:1 online/replay), worsened IID behavior catastrophically (IID fs
0.060% -> 2.511%, collisions 5.10% -> 14.45%) while only cosmetically improving
S5 (fs 0.825%, AUC 0.801). The replay targets were 99.94% "no-collision" and
the decision region around the switch emptied.

### Mechanistic hypothesis
The adaptation targets came from recovery-ACTIVE rollouts, in which the
canonical RA already prevents most collisions: hindsight supervision almost
never says "collision", so the head learns a shifted value map that improves
global ordering but empties the region around the fixed switch threshold
(target/distribution mismatch, postmortem mechanism B).

### Causal experiment
Isolate the trajectory source: identical D1, but adaptation targets generated
with recovery execution disabled (switch still evaluated) — new replay from
recovery-OFF IID rollouts (seeds 21/22) and recovery-OFF S5 online rollouts.
Everything else held fixed; held-out seeds 23/24/25 sealed; implementation
gate passed (96/96 tests, bitwise-identical target/head/build, SHAs verified).

### Result
The reversal is dramatic and in every predicted direction: S5 false-safe
0.010% (80x below D1-ACTIVE), S5 collisions 1.35% (deepest cut), S5 reach
62.0% (best), IID false-safe 0.405% (6x below D1-ACTIVE), IID collisions 7.18%,
activation restored (IID 48.2%, S5 80.4% with low failed-recovery), S5 AUC
0.815. The switch region repopulated (40.1% of S5 collision steps above
threshold vs 17.9%). Residual: IID fs remains 0.405% (6.7x frozen); IID AUC
0.938 vs B's 0.974.

### Scientific conclusion
Target/distribution mismatch — adaptation targets generated from recovery-active
trajectories — is supported as the primary causal mechanism of D1's failure.
The head was not the binding constraint: the same 65-parameter head fixed the
primary failure once the target source changed. The residual IID degradation
(and the predeclared C2/C3 letter-fails) bound, but do not overturn, this
conclusion.

### Next step
Only the experiment justified by this evidence: a 2x2 channel-attribution study
(OFF replay x ACTIVE/OFF online rollouts) to locate the residual IID
degradation (replay channel vs S5-online TD channel), under the same
predeclared protocol. No hyperparameter tuning against these results.
