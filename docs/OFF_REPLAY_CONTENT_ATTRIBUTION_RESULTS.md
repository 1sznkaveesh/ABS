# OFF-REPLAY CONTENT ATTRIBUTION - RESULTS

Study governed by docs/OFF_REPLAY_CONTENT_ATTRIBUTION_SPEC.md (frozen before any
new replay construction, training, or eval inspection; two amendments recorded
in the spec: M/O build amendment (sec 7) and accepted-evaluation-depth
amendment (sec 8b)). Date: 2026-08-16. Status: COMPLETE - STOP after this report.

## 0. FACT - protocol integrity

- Implementation gate: 128/128 unit/integration tests pass (105 existing + T13
  enriched + T14 goalmatch, 0 deferred). Frozen SHAs verified: canonical
  4aeb832f9ae0d484, git clean 9b95329. Canonical RA SHA re-verified before and
  after every training round and every eval batch.
- Replay artifacts (sources 21/22 only; eval seeds 23/24/25 sealed):
  - replay_iid_2m_enriched.pt (E/O) sha bc974bedef73e5c3... - ACTIVE sources,
    g_hs>0 = 0.2227% (exact OFF level; 4,454 positive-hindsight rows selected
    deterministically, seed 0).
  - replay_iid_2m_goalmatch.pt (M/O) sha e4ccbda2eb3c84bd... - OFF sources,
    goal-norm histogram = ACTIVE conditional (see sec 3); max bin diff 0.0004 pp,
    |mean diff| 0.0004 m vs ACTIVE-conditional target.
- Training: E/O d1_eo_l1e-3_s21, M/O d1_mo_l1e-3_s21; 3x45,000 steps, seed 21,
  lambda 1e-3, RECOVERY_OFF=1, explicit REPLAY_PATH; SANITY=1 label runs
  (d1_eo_sanity, d1_mo_sanity, 2,000 steps) verified manifests: recovery_off
  True, replay sha match, canonical intact. Training-time fs: E/O 0.28->0.35%,
  M/O 0.28->0.26%; no NaN/Inf; head deltas finite.
- Evals: 12 artifacts (6 EO + 6 MO; ARM=C, recovery ACTIVE at eval, num_envs
  1000, seeds 23/24/25 x {iid, s5_goal_distance}), all produced with the
  accepted 420 s SIGTERM-save protocol. All 12 verified: schema complete, no
  NaN/Inf, depth consistent with the accepted corpus (6,713-7,340 steps;
  14,768-16,202 episodes). One short artifact (EO_iid_s23, 8,522 episodes, slow
  window) was re-collected at full depth (15,707 episodes); the short artifact
  preserved as EO_iid_s23_short_backup.pt.
- Anti-leakage: no held-out seed result was inspected before both cells
  completed training and all 12 evals. Decision rules applied mechanically per
  spec sec 3.

## 1. FACT - replay content (frozen canonical head)

| replay | g_hs>0 | coll-term | done | goal-norm mean (q50) | speed | v_new@coll-term | target mean | target frac>-0.05 |
|---|---|---|---|---|---|---|---|---|
| ACTIVE (2M) | 0.0530% | 0.0107% (213) | 0.2211% | 2.367 (0.69) | 0.902 | -0.5375 | -0.6771 | 7.51% |
| OFF (2M) | 0.2227% | 0.0453% (907) | 0.2514% | 1.988 (0.36) | 0.959 | -0.5592 | -0.7538 | 3.80% |
| ENRICHED (E/O) | 0.2227% | 0.0434% (868) | 0.2548% | 2.367 (0.70) | - | -0.5525 | -0.6744 | 7.73% |
| GOALMATCH (M/O) | 0.5501% | 0.1079% (2,159) | 0.1421% | 4.019 (4.29) | - | -0.5585 | -0.5704 | 9.11% |

- E/O reproduces the OFF collision-content level (4.08x ACTIVE collision
  terminals) while keeping the ACTIVE state distribution and bulk target
  profile (target mean -0.674 ~ ACTIVE -0.677).
- M/O reweights OFF states to the ACTIVE-conditional goal-norm distribution;
  per-tuple content unchanged. Its emergent collision-terminal rate (0.108%)
  exceeds OFF's because the ACTIVE-conditional target over-represents far
  states (collisions occur there); content preservation holds per tuple.
- Collision-terminal targets are exactly 1.0 in every replay (hindsight rule);
  safe-terminal targets -0.84/-0.88/-0.84/-0.60.

## 2. FACT - held-out results (seeds 23/24/25, pooled; per-seed mean +/- std)

### IID (CTRL: coll 18.55%, reach 80.17%)

| cell | coll% | reach% | time% | fs% | AUC | actE% | actS% |
|---|---|---|---|---|---|---|---|
| E/O | 9.53 | 80.35 | 10.12 | **0.4657** | 0.951 | 43.47 | 4.32 |
| M/O | 6.22 | 82.73 | 11.05 | **0.3786** | 0.927 | 44.81 | 4.83 |
| O/O (ref) | 7.18 | 82.71 | 10.11 | 0.4037 | 0.938 | 48.19 | 4.41 |
| A/O (ref) | 13.03 | 81.20 | 5.77 | 1.6779 | 0.970 | 30.31 | 1.74 |
| A/A (ref) | 14.45 | 80.76 | 4.80 | 2.5109 | 0.974 | 24.20 | 1.31 |
| frozen A | 5.10 | 79.31 | 15.59 | 0.0603 | 0.883 | 53.45 | 7.56 |

fs per-seed: E/O [0.414, 0.528, 0.454] (0.465 +/- 0.047); M/O [0.398, 0.379,
0.359] (0.378 +/- 0.016); O/O [0.368, 0.453, 0.395] (0.405 +/- 0.035); A/O
[1.702, 1.631, 1.701] (1.678 +/- 0.033).

### S5 goal distance (CTRL: coll 10.58%, reach 58.91%)

| cell | coll% | reach% | fs% | AUC | actE% |
|---|---|---|---|---|---|
| E/O | 2.31 | 59.50 | **0.1326** | 0.808 | 70.60 |
| M/O | 2.28 | 57.85 | **0.2221** | 0.789 | 77.25 |
| O/O (ref) | 1.35 | 62.02 | 0.0103 | 0.815 | 80.38 |
| A/O (ref) | 4.21 | 62.74 | 0.1264 | 0.827 | 66.66 |
| A/A (ref) | 5.07 | 57.68 | 0.8250 | 0.801 | 53.67 |
| frozen A | 1.98 | 50.93 | 0.9743 | 0.643 | 60.43 |

## 3. FACT - pre-training feasibility finding (M/O build)

The exact ACTIVE goal-norm histogram is INFEASIBLE with OFF-sourced tuples:
ACTIVE bin 0 ([0.000, 0.388] m) holds 43.36% of ACTIVE replay mass (goal-reached
frames); the OFF pool (174,455,000 tuples) contains 9 tuples in that bin -
recovery-OFF deployment never produces goal-reached states. OFF pool histogram:
bin 0 0.00%, bin 1 [0.388, 0.776] m 51.91%, bins 2-19 1.66-4.05%. M/O therefore
matches ACTIVE's conditional goal-norm distribution (given > 0.388 m), declared
as a pre-training amendment (sec 7); the bin-0 factor is resolved jointly by E/O
vs M/O (E/O contains bin-0 mass; M/O cannot). The bin-0 gap itself is evidence
that the OFF and ACTIVE state distributions differ fundamentally.

## 4. RESULT - decision rules (spec sec 3; pooled IID fs)

- E/O fs 0.4657% <= 2xO/O (0.8074%) -> **H1 supported**; E/O < 0.5xA/O (0.8389%)
  -> **H1 NOT falsified**.
- M/O fs 0.3786% <= 2xO/O -> **H1 supported** (states over the feasible support
  do not raise fs); H2 not supported.
- Secondary checks: E/O S5 fs 0.1326% <= 0.50% (passes the predeclared S5 gate);
  M/O S5 fs 0.2221% <= 0.50% (passes). No over-activation in either cell
  (actE 43-45% IID, 71-77% S5; vs the degenerate O/A cell 94-100%). AUC
  healthy (0.93-0.95 IID). Reach preserved (80.4/82.7 vs CTRL 80.2).
- **Verdict: H1 - the OFF replay's collision content (the 4.2x higher
  collision-terminal / positive-hindsight rate) is the dominant factor.**
  Neither the state distribution (H2; M/O) nor the bulk target shift alone
  (A/O = 1.68% with ACTIVE states+content at ACTIVE collision level) explains
  the OFF behavior; raising ONLY the collision content on ACTIVE states (E/O)
  reproduces O/O behavior.
- Residual question (0.404 vs 0.060): E/O ~ O/O with ACTIVE states + enriched
  content -> the residual IID degradation is reproduced with ACTIVE states and
  OFF-level collision content, i.e. it is content-driven (H4 - online S5
  stream - rejected, consistent with the A2 analysis below).

## 5. CAUSAL INFERENCE

1. Why does OFF replay work (H1): the OFF replay's 4.2x higher
   collision-terminal rate (0.0453% vs 0.0107%) changes what the adapted head
   learns about collision states: targets on collision-terminals are 1.0
   (hindsight), so the head must place HIGH value on collision-adjacent states;
   the frozen head's v at collision-terminals is -0.54 to -0.56 in all replays,
   i.e. 0.6-1.0 below the target - the collision content is exactly the
   mismatch that adaptation corrects. Raising this factor alone on ACTIVE
   states (E/O) reproduces O/O behavior (0.466 vs 0.404), while removing it
   (A/O: ACTIVE states/content at 0.053% collision rate) leaves fs 3-4x higher
   (1.678).
2. Why the state distribution does not matter (H2 rejected): M/O - OFF content
   reweighted to ACTIVE's conditional goal-norm distribution - stays O/O-like
   (0.379). The bulk target mean (-0.570 vs OFF -0.754) and frac>(-0.05) (9.1%
   vs 3.8%) differ substantially, yet fs does not move. The mechanism is
   therefore not the bulk value drift; it is the collision-adjacent targets.
3. Why the residual is content-driven (H4 rejected): the A2 analysis shows the
   O/O heads' per-round drift on OFF-replay IID states (v mean -0.831/-0.839/
   -0.842, frac>-0.05 2.79/2.52/2.45%) while the S5-online stream stays flat
   (-0.480, frac 21.7/23.4/24.8% across rounds; frozen head on the same states:
   -0.499, 12.7%). The IID drift is replay-driven; E/O confirms it is the
   collision content that drives it.
4. Mechanistic consistency (A1): of the O/O IID fs episodes, the frozen head
   would have fired on 170/188 (90.4%); both heads miss only 18. The residual
   fs is therefore NOT an uncatchable state class but a small over-confident
   value drift on collision-adjacent states, matching a content-driven
   mechanism. A3: fs episodes occur at higher speed (1.94 vs 1.30 m/s) with
   larger clearance (ray-min 1.856 vs 1.542) - the same collision class in
   which both heads assign values above threshold.

## 6. ALTERNATIVE EXPLANATIONS

- E/O fs (0.466) is nominally 15% above O/O (0.404); per-seed ranges overlap
  (O/O 0.368-0.453, E/O 0.414-0.528) and the difference is not significant
  (pooled, 3 seeds). Not over-claimed: the enriched construction reproduces
  O/O behavior within noise.
- M/O's S5 fs (0.222%) exceeds E/O's (0.133%) and O/O's (0.010%); both pass the
  predeclared S5 gate (<= 0.50%). Possible secondary role of the state
  distribution under S5 shift (M/O over-represents far states where collisions
  occur under S5: coll-term 0.108%). Unresolved; small in absolute terms.
- The bin-0 (goal-reached) factor could not be isolated in M/O (feasibility
  finding). E/O carried bin-0 mass and still landed O/O-like, so bin-0 states
  do not, by themselves, raise fs above the O/O level.
- Alternative channel for "collision content": the g_hs>=0.99 fraction (0.050%
  enriched vs 0.047% OFF) and the done fraction (0.255% vs 0.251%) also match;
  the collision-terminal rate is the cleanest single descriptor, but the
  complete positive-hindsight distribution (g_hs ramp over the last 10 frames
  before a terminal) is the actual signal - the study isolates the factor as a
  whole (A), not the ramp shape within it.
- Interaction with the online stream (O/A degeneracy) is not revisited: all
  cells here are OFF-online; the O/A degeneracy (actE 94-100%, AUC ~0.5) is
  reproduced only when the ACTIVE online stream is present, out of scope for
  the replay-content question.

## 7. Remaining limitation

- The residual fs is reduced but not zero (0.40% vs frozen 0.06%): 18/188 fs
  episodes are missed by BOTH heads (A1), i.e. states where even the frozen
  head's value is above threshold; the collision types at high speed (A3) with
  wide clearance remain the hardest class. The mechanism study does not remove
  this tail; it attributes it.
- The near-goal (bin-0) factor was not independently isolable in M/O (OFF pool
  cannot supply goal-reached states); its contribution is bracketed by E/O
  (bin-0 present, fs still O/O-like).
- Single lambda/seed per cell (3x45k, seed 21) matches the accepted corpus
  convention; no tuning was performed (by constraint).
- 420 s SIGTERM-save evaluation depth is the accepted corpus depth; the
  natural 540,000-step bound is infeasible on this hardware (15 GB RAM; DIAG
  ~45 KB/step -> ~24 GB at the natural bound, OOM at ~245k steps) - documented
  in spec sec 8b. All comparative numbers in this study share the same depth,
  so the attribution is unaffected.

## 8. End-of-study verdict (required structure)

### Original ABS limitation
The shipped ABS recovery controller (frozen canonical RA, threshold -0.05)
collects 2.51% false-safe collisions at deployment: it fires recovery too
rarely on collision-adjacent states and lets collisions happen.

### Observed failure
IID fs 2.5109% (A/A cell), collision 14.45% vs CTRL 18.55%, reach 80.76%.
S5-goal-distance fs 0.8250% with a 4-5% collision rate: the false-safe rate is
robust to the goal-range shift; the problem is the canonical value model, not
the shift itself.

### Failed naive adaptation
Adapting the head on ACTIVE replay data (A/A) does not fix fs (2.51%). The
failed naive fix is even sharper in the cross cell: ACTIVE online + OFF replay
(O/A) collapses into over-activation (actE 94-100%, AUC ~0.5, reach 36%):
mixing the online stream with OFF replay content destroys the controller.

### Causal diagnosis
The replay channel is dominant: OFF replay (O/O) lowers IID fs from 2.51% to
0.40% (7x) and S5 fs to 0.010% while keeping reach (82.7%) and AUC (0.938).
The mechanism is the OFF replay's 4.2x higher collision content (positive-
hindsight/collision-terminal tuples, 0.0453% vs 0.0107%), which re-anchors the
head's value on collision-adjacent states: targets there are 1.0 while the
frozen head's values are -0.54..-0.56. The residual 0.40% is the same content
mechanism, not the online stream (A2: online values flat across rounds) and
not an uncatchable state class (A1: frozen head catches 90.4% of the fs
episodes).

### Controlled interventions
2x2 channel attribution (replay x online) + this content attribution (two
predeclared ablations):
- E/O (ACTIVE states, OFF-level collision content 0.2227%): IID fs 0.4657%,
  S5 fs 0.1326% - reproduces O/O -> collision content is causal (H1).
- M/O (OFF content, ACTIVE-conditional goal-norm states): IID fs 0.3786%,
  S5 fs 0.2221% - states are irrelevant over the feasible support (H2
  rejected); the OFF pool provably cannot express ACTIVE's 43.4% near-goal
  mass (bin-0 infeasibility, 9 rows in 174.5M).
- Decision rules: E/O and M/O both <= 2xO/O -> H1 supported; H4 (online S5
  stream) rejected; no over-activation in any cell.

### Current best method
O/O: adaptation with recovery OFF at deployment time, replay from OFF
rollouts (replay_iid_2m_off.pt, 3x45k, lambda 1e-3, seed 21): IID fs 0.4037%
(per-seed 0.368/0.453/0.395), S5 fs 0.0103%, IID reach 82.71%, collision 7.18%
(from CTRL 18.55%), AUC 0.938. The content-attribution study shows the same
result is achievable with ACTIVE states and OFF-level collision content (E/O
0.4657% IID), i.e. the load-bearing ingredient is the collision content of the
replay, not the OFF trajectories per se.

### Remaining limitation
(1) The residual 0.40% IID fs: 18/188 episodes uncatchable by either head,
highest-speed, wide-clearance collisions. (2) The bin-0/near-goal factor
cannot be independently varied with OFF data. (3) Single lambda/seed
convention. (4) 420 s eval depth is the corpus-consistent depth; the natural
540k-step bound is hardware-infeasible (spec sec 8b).

### Next experiment
Vary the collision-content factor within the OFF content: (i) a replay with
only positive-hindsight tuples (pure collision-content replay) vs the OFF
replay, to test whether the ratio of collision to non-collision tuples is the
operative variable; (ii) a replay at an intermediate g_hs>0 level (e.g. 0.11%)
to map the fs response curve and check for saturation below the OFF level;
(iii) decouple the terminal frequency (done rate) from the collision content
(factor C, coupled in this design) by reweighting done tuples while holding
g_hs>0 at the OFF level. These are NOT to be implemented automatically; they
are recorded here per the study protocol.

STOP - per protocol, no further experiment is started after this report.