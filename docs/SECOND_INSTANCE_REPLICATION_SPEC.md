# SECOND_INSTANCE_REPLICATION_SPEC — Independent base-policy replication of the ABS O/O adaptation outcome

Status: SPEC ONLY — no code modified, no training, no data collection.
Date: 2026-08-18. Design authority: `docs/notes/PI_LEVEL_PROJECT_AUDIT.md`.
Approved by user: 2026-08-18 (single final replication study; scope fixed; do not expand).

## Framing

This is an **independent base-policy replication using the checkpoint selected
by the same predeclared selection protocol** — not a fixed-iteration
C3000-vs-C3000 comparison.

The purpose is NOT to improve the method. The purpose is to test whether the
observed ABS adaptation failure (the IID↔far-goal trade-off and its
decision-rule irreducibility) is reproducible on an independent base-policy
instance. If it reproduces, the mechanism becomes an n=2 reproducible
phenomenon. If not, the general claim is falsified and the project closes as a
single-instance case study.

---

## 0. Instance definitions and the checkpoint-selection rule

The base-policy selection rule (CHECKPOINT_SELECTION_PROTOCOL) is applied
identically to each instance: earliest checkpoint on the validation stream
(EVAL_SEED 11/12/13, ≥10k episodes each, difficulty=2 hard, flat 3×3) that
passes reach ≥ 73.1% AND collision ≤ 25.6%; frozen; held-out test stream
(EVAL_SEED 21/22/23) run ONCE after freezing.

| Instance | Run | Rule output | Gate status | Frozen SHA256 | Held-out test (21/22/23) |
|---|---|---|---|---|---|
| **Reference (control)** | seed-0: `08_12_12-57-10_baseline_agile_seed0` | **C3000** | PASS (seed-0's earliest gate-passing checkpoint) | `5cdcc780f1204ff79a28f9a988122e68e13411292c7bc849226ebb0064dd658f` | reach 74.43±0.02%, coll 24.35±0.04% (protocol env) |
| **Replication** | seed-1: `08_13_12-55-59_baseline_agile_seed1` | **C2000** | PASS (75.4% / 23.8%) | `039e88a38c2d8301695ca1b645affcf6722d18917340fa9102966073e20c640c` | reach 75.36±0.15%, coll 23.85±0.12%, timeout 0.79% |

**Why C2000 is the replication base (explicit):**
- Seed-1's validation curve: C1000 65.5%/25.7% (fail), **C2000 75.4%/23.8% (PASS, earliest)**, C3000 71.4%/28.1% (fail), C4000 72.3%/26.4% (fail).
- Seed-1 **C3000 FAILED the gate**: 28.1% collision > 25.6% limit; it is post-peak degraded (peak-then-degrade pattern, like seed-0's V-shape but peaking earlier).
- The rule selects C2000. Using C3000 would break the procedure (identical rule applied to the instance) and would confound any NO result with base-policy quality.
- C3000 is NOT used merely to match the seed-0 iteration number.

**Verified prerequisites (2026-08-18, read-only):**
- `model_2000.pt` SHA256 = `039e88a3…c640c` — matches the frozen record exactly.
- Checkpoint loads (torch.load, weights_only=False, CPU), 17 state keys, all finite. Actor MLP 512/256/128. INTACT.

**Declared limitation (procedure-level reproducibility, not iteration-matched):**
- The two instances' selected checkpoints occur at DIFFERENT training iterations
  (seed-0 at C3000, seed-1 at C2000). The replication therefore tests
  procedure-level reproducibility **under the same checkpoint-selection rule**,
  not iteration-matched equivalence. A YES means "the O/O outcome pattern is a
  property of the procedure as specified (including its selection rule)"; it
  does NOT claim iteration-position invariance.
- The selection rule is fixed NOW and will NOT be modified after seeing results.

---

## 1. Hypothesis

The IID↔far-goal trade-off and its decision-rule irreducibility are properties
of the ABS OFF-replay adaptation procedure, not of the seed-0 checkpoint: on
the seed-1 base policy (C2000, selected by the same rule), the identical O/O
procedure reproduces (i) the far-goal safety gain (S5 false-safe ≤ 0.10%),
(ii) the IID false-safe floor (IID false-safe ≥ 0.20% under the per-step rule),
and (iii) the fitted-threshold floor (IID false-safe ≥ 0.20% at the best
admissible fitted threshold under the 30% unnecessary-recovery budget).

## 2. Exact controls

- **Seed-0 results ARE the scientific control**: the claim is that seed-1
  matches the seed-0 pattern (reference values from the seed-0 corpus:
  O/O IID fs 0.4037%, O/O S5 fs 0.0103%, Ctau IID fs 0.2507%, Ctau S5 fs
  0.0020%; frozen IID fs 0.0603%, frozen S5 fs 0.9743%).
- **Within-instance reference**: the frozen seed-1 RA (no adaptation),
  evaluated on the same held-out seeds 23/24/25 × {IID, S5}, as the
  seed-1 counterpart of the seed-0 frozen baseline.
- Evaluation conditions identical between instances: ARM=C deployment
  semantics, num_envs=1000, 420 s SIGTERM-save accepted corpus depth, held-out
  seeds 23/24/25, shifts IID and S5 goal_distance U[9.0, 11.0] m.

## 3. Exact intervention

Run the identical O/O pipeline on the seed-1 instance (all steps mirrored from
the seed-0 validated procedure):

1. **Seed-1 RA training**: official loop (`testbed.py --trainRA`, frozen
   seed-1 C2000 base), 135,280 steps, config: difficulty=1, μ=0.6 fixed
   (friction_range [−0.2,−0.2]), obstacle resample every 1000 steps,
   queue_len=1001, gamma=0.999999, hindsight=10, V_thr=−0.05, twist search
   10 iters lr=0.5 clip 1.0, twist constraint margin −0.10. Net: MLP
   19→64→64→1 + Tanh (5,505 params), SGD lr=0.002, clip 1.0.
2. **OFF replay build**: recovery-OFF IID rollouts on seeds 21/22 ONLY;
   deterministic replay construction; 2M tuples; identical target generation
   (hindsight relabeling, RECOVERY_OFF=1).
3. **O/O adaptation**: head-only (last linear layer, 65 trainable params),
   frozen backbone; SGD lr=0.002, momentum=0, clip=1.0; λ=1e-3; 1:1
   online/replay; 3 × 45,000 steps; adaptation seed=21; RECOVERY_OFF=1;
   switch threshold −0.05; manifest checks and SHA gates as on seed-0;
   sanity run before full adaptation.
4. **Fitted threshold**: D2a-style fit on calibration seeds 21/22 ONLY (O/O
   S5 diag rollouts), 30% unnecessary-recovery budget, same fitting
   procedure, same tie-breaking rule (tie → largest). **A fresh fit — the
   seed-0 τ = −0.1384 is NOT reused.**
5. **Evaluation**: held-out seeds 23/24/25 × {IID, S5} × {per-step O/O,
   fitted-threshold O/O} = 12 evals, identical eval wrapper and metric code.

Script parameterization (load_run, checkpoint, output paths, artifact root)
is plumbing only; no metric code, protocol constant, or gate changes.

## 4. Fixed variables

Base policy instance (seed-1 C2000) is the ONLY changed element. Everything
else is identical to seed-0's O/O procedure: recovery-OFF target generation;
replay sources 21/22 only; 2M tuples; head-only adaptation; 65 trainable
parameters; frozen backbone; SGD lr=0.002, momentum=0, clip=1.0; λ=1e-3; 1:1
online/replay; 3×45,000 steps; adaptation seed=21; RECOVERY_OFF=1; switch
threshold −0.05; checkpoint-selection rule (applied per instance, Section 0);
eval wrapper; 420 s accepted corpus depth; held-out seeds 23/24/25; shifts
IID and S5 goal_distance [9,11]; all metric code; all SHA gates.

DO NOT change any of these. There are NO new arms (no latch arm on seed-1),
NO second attempt, NO third instance, NO tuning after seeing results.

## 5. Primary metrics

Pooled held-out false-safe (seeds 23/24/25), false-safe = collision episodes
with no recovery activation, % of episodes. Three quantities:

- **G1**: S5 false-safe under O/O per-step rule (seed-0 pattern: 0.0103%).
- **G2**: IID false-safe under O/O per-step rule (seed-0 pattern: 0.4037%).
- **G3**: IID false-safe at the fitted-threshold optimum under the 30%
  budget (seed-0 pattern: 0.2507%).

Supporting (recorded, not gated): IID and S5 reach, actS/actE activation
rates, miss@switch, τ value, per-seed agreement across 23/24/25.

## 6. Replication gates

Replication CONFIRMED (YES) only if ALL hold:

1. O/O S5 false-safe ≤ 0.10%
2. O/O IID false-safe ≥ 0.20%
3. fitted-threshold IID false-safe ≥ 0.20%

Interpretation: all three → the trade-off and its floor reproduce; mechanism
upgraded from n=1 to n=2. Any breach of (1)–(3) → NO: the current general
claim does not reproduce; the project stops as a single-instance case study.

## 7. Stopping rule

ONE replication. No third instance. No second attempt. No new arms. No
post-hoc metric changes. No τ refinement. After the gates are computed,
STOP and package the outcome (YES → n=2 mechanistic negative result; NO →
single-instance case study). If the seed-1 RA training or any protocol step
fails health checks (NaN/Inf, gate-failing manifests, corrupted artifacts),
report the failure — do not repair by changing the procedure.

## 8. Compute estimate

| Step | Estimate |
|---|---|
| Seed-1 RA training (official loop, 135k steps) | 2–4 h |
| Recovery-OFF IID rollout collection (seeds 21/22) | ~3 h |
| Replay build (2M tuples, deterministic) | ~0.5 h |
| O/O adaptation 3×45k (sanity run included) | ~2 h |
| D2a-style τ fit (seeds 21/22 only) | ~0.5 h |
| 12 evals (6 per-step O/O + 6 fitted-threshold, 420 s each) | ~1.5–2 h |
| **Total GPU** | **≈ 9–11 h (one working day)** |

## 9. Exact artifact/provenance requirements

All of the following are recorded at the time of creation, before any result
is inspected:

- **Agile checkpoint SHA**: seed-1 C2000 = `039e88a38c2d8301695ca1b645affcf6722d18917340fa9102966073e20c640c` (verified 2026-08-18); seed-0 C3000 = `5cdcc780f1204ff79a28f9a988122e68e13411292c7bc849226ebb0064dd658f` (reference, untouched).
- **Canonical RA SHA**: seed-1 RA (to be trained) recorded at save; seed-0 canonical RA `4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6` (reference, untouched).
- **Recovery policy SHA**: bundled `resources/policy/recover_v4_twist.pt` (frozen, official) recorded.
- **Replay SHA**: seed-1 2M-tuple replay artifact hash recorded at build.
- **Adaptation checkpoint SHAs**: each round (3×45k) recorded.
- **Git SHA**: `repo/training/legged_gym` commit at study start; workspace clean.
- **All configs**: copies of the exact commands/configs for every step.
- **Calibration threshold**: seed-1 τ value recorded at fit (before evals).
- **All evaluation artifacts**: diag + eval `.pt` files with manifests, in a
  NEW artifact root (e.g. `data_s1_diag/`) — **the seed-0 corpus is NEVER
  modified, moved, or overwritten.**

**Anti-leakage (sealed):** seeds 23/24/25 remain completely held out; no
held-out result is inspected before all gates are precomputed and frozen in
this spec; the fit touches seeds 21/22 only; the seed-1 fit does not read the
seed-0 τ.

## 10. What a YES result means

The trade-off reproduces on an independent base policy under the same
selection rule. The mechanism (γ≈1 floating bootstrap → sparse-collision
linear-fit drift → decision-region depopulation → irreducible IID false-safe
floor) is upgraded from n=1 to n=2 and the negative/mechanistic result becomes
a defensible scientific contribution: "the ABS recovery-adaptation procedure
induces an IID↔far-goal trade-off with an irreducible false-safe floor; the
content, target, and decision repair levers are falsified; reproduced on two
independent base policies." Package per the PI audit's YES branch. The
iteration-position limitation (Section 0) is stated in the package.

## 11. What a NO result means

The current general claim does not reproduce. The project definitively closes
as a single-instance case study: the O/O outcome pattern is an instance-bound
finding about the seed-0 checkpoint. Package per the PI audit's NO branch —
the honest case-study write-up with the generality caveat as the first
limitation, no claim beyond it, no third instance, no method hunt.

---

## Status

- [x] Spec written (this document)
- [ ] Spec frozen by user
- [ ] Script parameterization review (plumbing only)
- [ ] Seed-1 RA training
- [ ] OFF replay build
- [ ] O/O adaptation 3×45k
- [ ] τ fit (seeds 21/22)
- [ ] 12 held-out evals (23/24/25)
- [ ] Gates computed → YES/NO → project closes either way

No code has been modified, no training started, no data collected.