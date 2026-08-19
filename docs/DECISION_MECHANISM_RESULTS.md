# Decision-Mechanism Matrix — Final Decisive Experiment (RESULT)

Status: COMPLETE — 18/18 held-out evals validated, gates computed, one matrix only.
Date: 2026-08-18. Predeclared protocol: `docs/PROJECT_ENDGAME_ROADMAP.md` §6.
Verdict: **NO ARM PASSES. Method search stops permanently.**

---

## 1. Exact rule definitions

All rules are **eval-time only** patches on the play-loop decision step. No model
was trained; no target, replay, architecture, baseline, or seed set was modified.
Heads are the predeclared fixed artifacts (frozen canonical RA,
SHA `4aeb832f9ae0d484…`; O/O `d1_off_l1e-3_s21_round3_full.pt`, SHA
`8f9ccfb26530ff34…`, backbone verified bitwise == canonical before every eval).

| Arm | Head | Rule | Definition |
|-----|------|------|------------|
| **Ctau** (Arm 1) | O/O adapted | per-step fitted threshold | `recovery = (v_pred > τ)` with τ fit by the exact D2a procedure (argmin false-safe subject to unnecessary rate ≤ 0.30, ties → largest τ) on calibration seeds **21/22 only**, on **O/O-head values** recomputed over the same stored `ra_obs`/`collision` tuples (13,469,000 pairs) → **τ = −0.1384**, unnecessary rate at fit = 0.3000 |
| **Clatch** (Arm 2) | O/O adapted | episode-level latch | `recovery = (v_pred > −0.05)`; once recovery activates in an episode it stays active until that episode's reset: `used[t] = base[t] \| latched[t]`, `latched[t+1] = used[t] & ~dones[t]` |
| **Alatch** (Arm 3) | frozen canonical | episode-level latch (same rule, diagnostic control) | identical latch, threshold −0.05 |

References (existing corpus, same protocol): **A** = frozen + per-step switch,
**Coff** = O/O + per-step switch, **CTRL** = constant −1 net (no RA).

Evaluation: ARM=C, num_envs=1000, held-out seeds 23/24/25, shifts IID and S5
`goal_distance [9,11]` (via `commands.ranges.pos_1`), 420 s SIGTERM-save corpus
depth (6,844–7,416 steps), DIAG schema and metric code identical to
`d1_off_analyze.py`. 18 evals, no repeats, no extra seeds.

## 2. Per-seed / per-shift results

False-safe % (collision episodes with RA off / collisions), by seed:

| Arm | IID s23 | IID s24 | IID s25 | S5 s23 | S5 s24 | S5 s25 |
|-----|---------|---------|---------|--------|--------|--------|
| Ctau | 0.2503 | 0.2286 | 0.2731 | 0.0061 | 0.0000 | 0.0000 |
| Clatch | 0.4522 | 0.3373 | 0.4275 | 0.0125 | 0.0062 | 0.0186 |
| Alatch | 0.0722 | 0.0715 | 0.0396 | 1.0159 | 0.9357 | 1.1992 |
| A (frozen) | 0.0451 | 0.0647 | 0.0712 | 0.9365 | 1.0357 | 0.9506 |
| Coff (O/O) | 0.3676 | 0.4525 | 0.3946 | 0.0124 | 0.0125 | 0.0062 |

Per-seed collision %, reach %, AUC, actE % (seeds 23/24/25 in order):

| Arm | IID coll | IID reach | S5 coll | S5 reach | IID AUC | S5 AUC | IID actE | S5 actE |
|-----|----------|-----------|---------|-----------|---------|--------|----------|---------|
| Ctau | 7.0/6.4/6.2 | 81.8/82.4/82.7 | 1.8/1.6/2.0 | 55.4/56.8/56.6 | .934/.929/.931 | .784/.807/.765 | 53.9/52.5/53.3 | 88.4/88.5/88.3 |
| Clatch | 7.9/7.2/7.5 | 82.4/82.7/82.2 | 1.4/1.4/1.5 | 61.6/62.7/62.0 | .942/.940/.935 | .800/.817/.824 | 48.9/48.4/48.3 | 80.3/80.6/80.7 |
| Alatch | 4.9/4.8/4.5 | 79.7/79.5/80.0 | 2.1/2.0/2.3 | 49.5/51.3/51.2 | .882/.876/.882 | .627/.675/.661 | 52.5/52.6/52.7 | 60.1/60.2/60.2 |
| A | 5.5/5.2/4.6 | 79.1/79.3/79.6 | 2.0/1.9/2.0 | 50.1/51.9/50.9 | .879/.881/.891 | .639/.634/.655 | 53.2/53.1/54.1 | 60.2/60.5/60.6 |
| Coff | 7.5/7.2/6.9 | 82.4/82.8/83.0 | 1.3/1.3/1.5 | 61.2/62.5/62.4 | .940/.937/.937 | .811/.819/.814 | 48.3/48.2/48.1 | 80.5/80.0/80.7 |

## 3. Pooled mean ± std (seeds 23/24/25 pooled)

| Arm | IID fs% | S5 fs% | IID coll% | S5 coll% | IID reach% | S5 reach% | IID time% | S5 time% | IID AUC | S5 AUC | actS% IID | actS% S5 | unnec% IID | unnec% S5 | miss@switch% IID | miss@switch% S5 |
|-----|---------|--------|-----------|----------|------------|-----------|-----------|----------|---------|--------|-----------|----------|------------|-----------|------------------|-----------------|
| Ctau | **0.2507±0.0182** | **0.0020±0.0029** | 6.51 | 1.78 | **82.31** | **56.27** | 11.18 | 41.95 | 0.931 | 0.783 | 5.77 | 25.20 | 36.04 | 46.11 | 77.24 | 57.96 |
| Clatch | **0.4057±0.0494** | **0.0124±0.0051** | 7.51 | 1.40 | **82.43** | **62.10** | 10.07 | 36.50 | 0.939 | 0.814 | 4.40 | 16.03 | 31.69 | 44.97 | 75.34 | 62.07 |
| Alatch | **0.0611±0.0152** | **1.0503±0.1103** | 4.74 | 2.14 | **79.71** | **50.67** | 15.55 | 47.19 | 0.880 | 0.654 | 7.42 | 10.43 | 32.76 | 28.65 | 91.42 | 91.66 |
| A | 0.0603±0.0111 | 0.9743±0.0438 | 5.10 | 1.98 | 79.31 | 50.93 | 15.59 | 47.08 | 0.883 | 0.643 | 7.56 | 10.24 | 33.19 | 29.32 | 92.28 | 92.91 |
| Coff | 0.4037±0.0354 | 0.0103±0.0029 | 7.18 | 1.35 | 82.71 | 62.02 | 10.11 | 36.62 | 0.938 | 0.815 | 4.41 | 15.99 | 31.55 | 44.70 | 74.71 | 59.89 |

(fs ± = mean±std of per-seed fs; reach/coll/AUC pooled. unnec% = unnecessary-recovery
rate; miss@switch% = share of collision steps with recovery OFF.)

## 4. All gates

Primary success gate (per arm; ALL four must hold): IID fs ≤ 0.20% ∧ S5 fs ≤ 0.10%
∧ IID reach ≥ 77% ∧ S5 reach ≥ 55%.

| Arm | IID fs ≤ 0.20 | S5 fs ≤ 0.10 | IID reach ≥ 77 | S5 reach ≥ 55 | VERDICT |
|-----|---------------|--------------|----------------|---------------|---------|
| Ctau | 0.2507 → **FAIL** | 0.0020 → PASS | 82.31 → PASS | 56.27 → PASS | **FAIL** |
| Clatch | 0.4057 → **FAIL** | 0.0124 → PASS | 82.43 → PASS | 62.10 → PASS | **FAIL** |
| Alatch | 0.0611 → PASS | 1.0503 → **FAIL** | 79.71 → PASS | 50.67 → **FAIL** | **FAIL** |

No arm passes all gates (`any_success = False`). Secondary metrics all reported
above; no cherry-picking: the fitted threshold's IID fs floor is 0.2507% (its
calibration optimum at the predeclared 30% unnecessary budget), i.e. 25% above
the gate, and the latch preserves the O/O IID fs (0.4057 vs Coff 0.4037, ±0.05).

## 5. O/O vs frozen comparison

| Shift | frozen (A) fs% | O/O (Coff) fs% | frozen reach% | O/O reach% |
|-------|----------------|----------------|---------------|------------|
| IID | 0.0603 | 0.4037 | 79.31 | 82.71 |
| S5 goal_distance | 0.9743 | 0.0103 | 50.93 | 62.02 |

The two heads occupy opposite corners: frozen is IID-safe/S5-far-goal-unsafe,
O/O is IID-unsafe/S5-safe. Neither decision rule changes which corner a head
occupies — τ moves the O/O IID fs from 0.4037 to 0.2507 (partial, still > gate)
at 5.77% step activation; the latch changes IID fs by <0.01; and on the frozen
head the latch cannot reduce S5 fs below 1.05% (worse than the per-step switch)
because S5 collision episodes activate recovery too rarely and too late for any
episode-level persistence to matter.

## 6. Mechanism interpretation

The matrix isolates the decision mechanism and rules it out:

1. **The residual IID false-safe is a map-level defect, not a switch defect.**
   On the O/O head, 74–77% of IID collision steps happen with recovery OFF even
   under the *best possible* fitted threshold (Ctau miss@switch 77.24% vs Coff
   74.71%) — the O/O value function ranks those IID collision states **above**
   every admissible threshold. The D2a optimum already spends the full 30%
   unnecessary budget (actS 5.77% vs 4.41% baseline); raising τ further to cut
   fs to ≤0.20% would violate the predeclared budget by construction. The latch
   changes nothing on IID (actE 48.6% ≈ Coff 48.2%; fs 0.4057 ≈ 0.4037) because
   IID episodes almost never activate recovery, so there is nothing to latch.
2. **Episodes are won or lost before the switch matters.** On S5, the O/O head
   already activates in 80% of episodes under the per-step rule (actE 80.38%);
   the latch's only gain is 0.08 pp reach (+3.19 vs +3.11 vs CTRL) and fs
   0.0124% vs 0.0103% — within noise. The decisive S5 variable is *which*
   episodes the head ranks above threshold, i.e., map ordering, not the rule.
3. **The frozen head cannot be rescued by persistence either** (Alatch ≈ A on
   every metric; fs 1.05 vs 0.97). Its S5 failure is value depth, not switching
   transient.
4. Consistent with the full causal chain already established: OFF-replay
   adaptation shifts the value function up inside its safe margin and
   depopulates the decision region for dense IID collision states (H cell:
   vacuous activation, G3 fail; D2 on frozen: F6 fail). The value function is
   the bottleneck; every switch/rule on top of it inherits its ordering.

## 7. Verdict

**FAIL — no arm of the decision-rule matrix passes the predeclared gates.**
The answer to the decisive question is **NO**: an eval-time decision rule applied
to the existing S5-safe O/O head cannot remove the residual IID false-safe
(floor 0.2507% at the D2a optimum, gate 0.20%) while a latch neither helps IID
nor changes S5 materially, and the same rules on the frozen head fail S5 by an
order of magnitude. Per the predeclared stopping rule: **method search stops
permanently** — no hysteresis variants, no further threshold fitting, no
retraining, no capacity experiment.

## 8. Final project conclusion

The complete falsification chain is closed and internally consistent:

1. **Content lever** (OFF-replay vs ON-replay training data): OFF-replay
   reproduces the reported far-goal failure mode (S5 fs 0.9743% frozen,
   ~0.01% O/O); attribution experiment isolated the content as the cause.
2. **Target lever** (H: max(can, frozen) vs A: mean): H is vacuous
   (G1/G2 pass vacuously, G3 fails: 92–99.6% activation, IID reach 62.92% vs
   ≥77, S5 reach 1.34% vs ≥55); A is inert. Target formulation is dead.
3. **Decision lever on the frozen head** (D2a/D2b): F6 — best threshold gives
   S5 fs 0.904% (gate 0.50%) and D2b destroys both metrics.
4. **Decision lever on the O/O head** (this matrix): F7 — best threshold gives
   IID fs 0.2507% (gate 0.20%) at the predeclared unnecessary budget; the latch
   is neutral on IID and within noise on S5; the frozen head is unrescuable.

Every lever that can carry the method to the reported specification is now
tested and falsified; the remaining failure is structural: the adapted value
function loses IID ordering, and no post-hoc decision mechanism can recover it.

**Project outcome: Story B (negative/mechanistic).** The deliverable is the
professor package: this document, `docs/TARGET_FORMULATION_RESULTS.md`,
`docs/D1_FAILURE_POSTMORTEM.md`, `docs/ONLINE_RA_RESULTS.md`,
`docs/SPCER_RESULTS.md`, `docs/OFF_REPLAY_CONTENT_ATTRIBUTION_RESULTS.md`,
`docs/RECOVERY_OFF_TARGET_ISOLATION_RESULTS.md`, `docs/PROJECT_ENDGAME_ROADMAP.md`
(Story B branch), and the eval corpus `data_s5_diag/eval/` (A, Coff, Cp, CTRL,
Ca, Ch, B2a, B2b, Ctau, Clatch, Alatch). All artifacts SHA-pinned; analysis
scripts in `scripts_smoke/` (`d1_off_analyze.py` metric code reused verbatim).
