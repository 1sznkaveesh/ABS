# TARGET_FORMULATION_REVIEW.md — Independent review of the "RA target formulation" lever

_Independent senior-review document. Read-only: no code was modified, nothing was
trained, no new method was invented. All claims below are derived from the
project's stored evidence (docs/RESEARCH_LOG.md, docs/PAPER_SPEC.md,
docs/RA_CODE_TRACE.md, docs/D1_FAILURE_POSTMORTEM.md,
docs/RECOVERY_OFF_TARGET_ISOLATION_RESULTS.md, docs/RA_CHANNEL_ATTRIBUTION_RESULTS.md,
docs/OFF_REPLAY_CONTENT_ATTRIBUTION_RESULTS.md, docs/SPCER_RESULTS.md) and from
the verified target math in `scripts_smoke/d1_common.py` (bitwise refactor of
`testbed.py:513-549`, commit 9b95329)._

---

## 1. What the evidence actually establishes

The project has produced, in sequence, a clean causal chain. Each claim below is
labelled with the study that established it; I do not re-litigate them.

1. **The frozen offline RA fails under S5.** S5 false-safe 0.974%, AUC 0.643,
   reach cut −7.98 pp (arm A, all held-out studies). The S5 collision-state
   values sit at v ≈ −0.7±0.2, an order of magnitude below the switch threshold;
   P(collision|v) is flat (~0.001–0.01%) across the decision region (D1 postmortem
   §2, §9). The map is *non-discriminative in the decision region*; no threshold
   of the frozen map catches more than ~30% of collision steps (D2).
2. **D1 (recovery-ACTIVE supervision) fails badly.** IID false-safe 2.51%,
   collisions 5.1→14.45%. Root cause (postmortem §10): the ACTIVE replay's
   targets are 99.94% "safe" (mean g_hs −0.9988) — intervention-biased hindsight
   — and the head's value-scale collapse empties the boundary region. This is a
   **target-distribution** failure, not a representation failure (same-state
   corr 0.90; the head demonstrably can raise specific states).
3. **Recovery-OFF targets reverse the primary failure.** S5 fs 0.010% (100× below
   frozen), S5 coll 1.35%, S5 reach 62.0%, IID fs 0.405% (6× below A/A but 6.7×
   above frozen) — with the *same* 65-param head (isolation study, C1–G2).
4. **The 2x2 attribution localizes the dominant channel to the replay.**
   IID fs: A/A 2.511, A/O 1.678, O/A 0.062 (vacuous — degenerate over-activation),
   O/O 0.404. Replay is the dominant cause of the IID degradation; the online
   channel is the stability gate (O/A degenerates into actE 94–100%, reach 36%).
5. **Collision/hindsight content is the operative ingredient.** E/O (ACTIVE
   states + OFF-level collision content) reproduces O/O behavior (IID 0.466, S5
   0.133); M/O (OFF content, ACTIVE-conditional support) stays O/O-like (0.379).
   State distribution is irrelevant over the feasible support; the residual is
   content-driven (content study §4–§5).
6. **Support preservation does not remove the IID penalty (SPCER).** Three
   constructions with three supports/density layouts — O/O (OFF support) 0.404%,
   E/O (ACTIVE support, global-rate content) 0.466%, D (exact-ACTIVE support,
   per-stratum density-matched content) 0.511% — land in 0.40–0.51%. Enrichment
   is necessary AND sufficient for the S5 gain; support is causally inert.
   No replay construction under the fixed target equation closes the IID gap.
7. **The residual class is an activation-volume problem, not an uncatchable
   state class.** Of the O/O IID false-safe episodes, the frozen map would have
   fired on 170/188 (90.4%); both heads miss only 18 (content study A1). The
   adapted head fires *less* on IID than frozen (per-step 4.4% vs 7.6%, episodic
   48.2% vs 53.4%) — the residual episodes are episodes whose entire value trace
   sits in the depopulated mass below the switch.

**What the evidence does NOT establish:** (a) that the residual 0.40% is caused
by the target *equation* as opposed to the *fit* (capacity) — the content studies
varied replay content and support, never the equation; (b) that any target
formulation can separate the S5 signal from the IID penalty under a 65-parameter
linear head; (c) that the decision mechanism (threshold, activation rule) is
exhausted — D2 only proved the *frozen map's* decision region is non-discriminative,
and the O/O map is a different map.

**Bottom line for this review:** the project's own causal chain ends at "the
residual is a property of the collision/hindsight target content" (SPCER §7).
That is a statement about *what the head is trained on*, not about *the equation
through which that content enters*. Whether the equation is the right next lever
is exactly the question this review addresses, and the honest answer is
**conditional**: there is a concrete, mechanistically identified defect in the
canonical target (Section 3), a minimal repair exists (Section 4, candidate H),
and the repair is cheaply falsifiable (Section 8). If it fails, the evidence
points to the decision mechanism or to capacity, and the line should be closed
(Section 9).

---

## 2. Why replay changes are insufficient

The replay-construction axis has been explored to the point of saturation, and
the saturation itself is informative:

- **Support** (where states come from): OFF, ACTIVE, exact-ACTIVE — inert
  (O/O 0.404%, E/O 0.466%, D 0.511%; SPCER H2 rejected at high fidelity).
- **Enrichment layout** (how positives are placed): global-rate (E/O),
  per-stratum density-matched (D) — both land in the same band.
- **Collision density**: 0.22–0.31% g_hs>0 — the S5 gain saturates above
  ~0.22% (D's extra density buys nothing on IID).

Every construction so far shares the same training target: the canonical
Bellman backup with γ = 0.999999. The remaining replay-side degrees of freedom
(pure-positive replay, done-rate decoupling — content study §8's own next steps)
vary *how much* content enters, not *through what operator* it enters. The
SPCER result shows the content, at any support, deposits a fixed ~0.4–0.5% IID
penalty; the content study shows that penalty is a value-map drift (mean
−0.72 → −0.84 on OFF-replay IID states) that is *replay-driven* (A2). A replay
change that keeps the same equation and the same head will re-produce the same
drift, because the drift is the response of the linear head to the target
distribution, not to the replay's state distribution. This is why the only
untested axis is the equation itself — and why the target question is
scientifically meaningful rather than a reflex.

---

## 3. Mathematical diagnosis of the canonical target

### 3.1 Exact reconstruction (verified against code)

Training tuple (s_t, s_{t+1}, l_t, g_hs_{t+1}, done_{t+1}); loss is 100·MSE
(`d1_common.py:78-88`, bitwise ≡ `testbed.py:540-545`):

```
T_t = γ·max{ g_hs(s_{t+1}), min{ l(s_t), V̂_old(s_{t+1}) } }
    + (1−γ)·max{ l(s_t), g_hs(s_{t+1}) }
```
with
- γ = 0.999999;
- `V̂_old(s_{t+1}) = V̂(s_{t+1})·(~done) + 1.0·done` (stop-gradient old head;
  terminal frames get +1.0, the Tanh maximum; the paper's +∞);
- l(s) = tanh(log2(‖goal_xy‖ / 0.65)), reach signal, in (−1,1);
- g_hs(s) = ζ(s) softened in hindsight: the 11 frames ending at a collision
  terminal are relabelled −1.0,…,0.8 (terminal 1.0), ramp slope 0.2/step
  (`hindsight_per_env`, `testbed.py:513-528`); all other frames −1.0;
- the network: MLP[19→64→64→1]+Tanh; adaptation = SGD on the 65-param linear
  head only, backbone bitwise frozen.

Term-by-term role:

| term | role | effective behavior |
|---|---|---|
| `g_hs(s_{t+1})` (outer max) | failure signal at the *successor* | the ONLY place collision information enters directly; any tuple whose next state is in the 10-frame window gets target ≥ g_hs > 0 |
| `l(s_t)` (inner min) | reach cap | the only damper on value back-propagation; binds only when l(s_t) < V̂(s_{t+1}) — i.e., near the goal (d ≲ 0.65 m) or against values > +0.55. For far states (d ≥ 2 m, l ≥ 0.55; d = 9–11 m, l ≈ 0.999) the cap is effectively OFF |
| `V̂_old(s_{t+1})` | bootstrap | the only state-dependent term that is not externally labelled: the head's own value one step ahead — a self-reference |
| γ | discount | 0.999999 ⇒ the (1−γ) terminal term is inert (~1e-6); all temporal damping removed: γ^k ≈ 1 for k up to the 450-step episode |
| terminal bootstrap (+1.0 on done) | episode boundary | the predecessor of ANY terminal (collision, reach, OR timeout) gets target ≈ max{l, g_hs} ≈ l_t — ≈ +1 for far states. A second, non-collision source of high targets at episode ends (0.22–0.25% of replay tuples; S5 timeouts are 36–47% of episodes) |
| hindsight window | label localization | correctly localized in time (10 steps). NOT the leak |

### 3.2 Where the collision signal propagates into ordinary IID states

Decompose the operator by region. Outside the hindsight window (g_hs = −1), for
far states (l ≈ +1, so the min-cap and the max with g_hs are inactive):

```
T_t ≈ γ·V̂_old(s_{t+1}) + (1−γ)·l(s_t) ≈ V̂_old(s_{t+1})
```

The bulk target is the head's *own value one step ahead*. The expected backup
operator on the "safe, far" subspace is therefore approximately the identity:
V̂(s) ← E[V̂(s')]. The identity operator has **every map as a fixed point**.
Consequences:

1. **(I − γP) is nearly singular on the safe subspace.** The bulk of state
   space is pinned only by the initial condition and by whatever bias enters
   through the sparse collision terms. There is no attractor holding ordinary
   IID states at their prior values.
2. **The only bias that enters is the collision content** (window tuples with
   target ≥ 0, 0.22% of the OFF replay) plus the terminal bootstrap (0.25% of
   tuples with target ≈ l). The window bias does not shrink as the head learns:
   the window target is `max{g_hs, min{l, V̂}}` ≥ g_hs ≥ 0 regardless of V̂.
3. **The linear head must spread the bump in feature space.** A 65-parameter
   linear function cannot localize a raise to a 0.2% subset of states. The
   least-squares compromise moves the *dense* mass opposite to the bump
   direction (Tanh saturation at the −1 anchor absorbs the residual). Measured:
   OFF-replay IID mean −0.7186 → −0.839 across rounds (content study A2),
   replay loss rising 1.78→1.87 while the head moves toward the window targets,
   per-step IID activation 7.56% → 4.41%.
4. **The depopulation is the IID false-safe mechanism.** The switch fires when
   v > −0.05. A map whose mass moved from −0.72 to −0.84 leaves episodes whose
   entire trace sits below the threshold; the fs episodes are exactly the
   episodes with no activation at all (actE 48.2% vs frozen 53.4%; A1: the
   frozen map would fire on 170/188 of them).

**Answer to the central question.** Yes — the canonical construction *does*
inherently couple collision-aware safety with a shift of the IID value map, and
the coupling site is precisely identifiable:

> The outer `max{g_hs, ·}` is correctly localized (the hindsight window). The
> leak is the **bootstrap term γ·min{l, V̂_old(s')} at γ ≈ 1**: it converts the
> correctly-localized collision label into a feature-space-wide, time-undamped
> drift of the entire self-referential bulk, because the operator on the safe
> subspace is ≈ identity and the only pin is the sparse collision bias filtered
> through a linear head.

The construction is *in principle* capable of making dangerous OOD states
distinguishable while leaving ordinary states invariant — the exact fixed point
of the operator for γ→1 is the true reach-avoid value, whose level-0 set is
exactly the safe set. But the *sample-based semi-gradient fit with a linear
head and 0.22% labels* does not converge to that fixed point in a finite
budget; it converges to the bias-dominated compromise. The "capability" of the
equation is therefore irrelevant to the observed behavior: what the adaptation
actually solves is `min_w ‖w·φ(s_t) − B_γ(V̂_old)(s_t)‖²` over the replay, and
the minimizer of that problem is the depopulated map. **The defect is in the
target equation's interaction with the function class, not in the network.**

---

## 4. Candidate target formulations

Constraints honored throughout: RA input untouched; same network initialization;
same switch mechanism (threshold −0.05, per-step `v > −0.05`); same obs/action
interfaces; no replay changes (O/O winning cell: OFF replay + RECOVERY_OFF
online); no architecture changes; no policy changes; no arbitrary loss
weighting. All candidates modify only how T_t is computed at training time.
All require the frozen canonical head's value `V̂_frozen(s_t)` — an already
archived, SHA-pinned artifact — as an auxiliary target input.

---

### Candidate H — one-sided clamp (recommended)

**1. Equation.**

```
T_t^H = max{ T_t^canonical, V̂_frozen(s_t) }
T_t^canonical = γ·max{ g_hs(s_{t+1}), min{ l(s_t), V̂_old(s_{t+1}) } }
              + (1−γ)·max{ l(s_t), g_hs(s_{t+1}) }
```

**2. Difference from canonical.** The target is the pointwise maximum of the
canonical Bellman backup and the frozen head's value at the *same state*.
Identical to canonical on every tuple where the backup exceeds the prior;
replaced by the prior where the backup would go below it.

**3. Interpretation.** "The value may rise where collision evidence says so;
it may never fall below the certified offline prior." The frozen RA is the
only map in the corpus with IID fs 0.06% — it is the correct IID prior by
construction. Adaptation's legitimate job is to repair the S5 under-reaction
(raise far-goal collision-adjacent states); the lowering of the IID mass has
no justification in any target — it is an artifact of the free-floating
bootstrap. The clamp removes that artifact structurally, pointwise.

**4. Expected IID effect.** The bulk targets become externally pinned (frozen
values, independent of the drifting head): the −0.12 depopulation becomes
impossible by construction (any attempt to lower a bulk state's value is
clamped to the frozen target). Activation volume ≥ frozen's; IID fs expected to
track frozen's ~0.06–0.15% plus whatever the raised direction's re-timing
adds. Unnecessary recovery may rise (the collision direction's positive
projection on the bulk); reach may drop modestly.

**5. Expected S5 effect.** Window targets are ≥ 0 > V̂_frozen ≈ −0.55 at
collision-adjacent states, so the clamp is *inactive exactly where the S5
signal lives*: the S5 raise proceeds identically to O/O (S5 fs ~0.01–0.1%,
collision-step above-threshold ~40%).

**6. Possible failure modes.** (i) Monotone creep: the head's collision
direction may have a positive projection on far IID states, raising them above
−0.05 → over-activation, unnecessary recovery explosion, reach collapse — the
O/A signature at lower severity. (ii) The frozen prior is miscalibrated on the
*adapted* visited distribution (the switch changes where the robot spends its
time) → the clamp holds the map at a prior that is wrong on the new
distribution. (iii) Downward corrections become impossible: the 18/188 class
missed by both heads stays missed (frozen's own residual), and any frozen
over-confidence is unfixable by construction.

**7. Legitimacy as a Recovery Awareness value.** Both V̂_frozen and the
canonical-trained map are under-approximations of V* (γ<1, Hsu et al. theorem);
the pointwise max of two under-approximations is an under-approximation, and
its safe set {V̂ ≤ 0} is a *subset* of each component's safe set — i.e., it is
conservative (fires weakly more) and certificate-consistent in direction. It is
not the fixed point of any single Bellman equation, but neither is any
finite-budget fit; the switch semantics and the [−1,1] range are preserved.

---

### Candidate A — convex anchor (sensitivity arm, not primary)

**1. Equation.**

```
T_t^A = α·T_t^canonical + (1−α)·V̂_frozen(s_t),   α ∈ (0,1), e.g. 0.5
```

**2. Difference.** Convex mixture with the frozen prior; the family connecting
the canonical O/O target (α=1) and frozen (α=0). H is the α→1 extreme with a
lower clamp; A attenuates *both* the S5 signal and the drift proportionally.

**3. Interpretation.** "Adapt only part of the way toward the collision
evidence; keep the rest of the prior." Standard prior-anchoring / conservative
target.

**4. Expected IID effect.** Drift scaled by α: at α=0.5, roughly half the
depopulation (−0.06 rather than −0.12); IID fs between frozen and O/O.

**5. Expected S5 effect.** Window target ≈ α·g_hs + (1−α)·(−0.55) — at α=0.5
this is ≈ −0.02 to +0.13 for g_hs ∈ {0.2, 0.8}: marginally above the switch at
best. The S5 raise is materially weakened; S5 fs likely lands in the 0.1–0.5%
band. There is no reason to believe a single α satisfies both gates (both axes
scale together monotonically).

**6. Failure modes.** The IID-vs-S5 operating curve may not pass through the
(≤0.20%, ≤0.10%) corner at any α — which is precisely the information this arm
is designed to extract (Section 8, G5).

**7. Legitimacy.** Convex mixture of two under-approximations is an
under-approximation; same certificate direction as H; same caveats.

---

### Candidate B — discounted bootstrap (γ-lowering) — REJECTED analytically

**1. Equation.** The canonical operator with γ ∈ (0.9, 0.99), e.g. γ=0.95.

**2. Difference.** One scalar; the (1−γ)·max{l, g_hs} terminal term becomes
active (a uniform-ish lift proportional to l(s_t)).

**3. Interpretation.** "Localize the collision signal temporally: states more
than ~γ⁻¹ steps from a collision decouple from it; the reach signal anchors
the bulk."

**4–5. Analytic test — REJECTED.** The bulk fixed point of the discounted
operator is V̂ ≈ (1−γ)(I−γP)⁻¹l, i.e., a discounted average of the *reach
signal* l — and l = tanh(log2(d/0.65)) ≈ +0.55…+0.95 for every IID state beyond
0.65 m. The bulk would be anchored near +0.5…+0.9 — the entire IID mass fires,
actE → 90%+, reach collapses (the O/A degeneracy at every operating point). At
γ ≈ 0.999 the anchor is again inert (the current state). The γ axis has no
interior point that both pins the bulk below −0.05 and preserves the S5 raise;
the discount literature (Hsu et al. 2021; Li et al. 2024) treats γ as a
conservativeness knob with exactly this trade-off. The temporal localization
benefit (γ^k damping of the leak) is real but swamped by the l-anchor's
over-activation. Also note: the (1−γ)·l term is *l-shaped*, not
*safety-shaped* — anchoring to it cannot encode "safe IID, dangerous far".

**6–7.** Rejected on mechanism; no legitimacy question reached.

---

### Candidate C — window-only targets — REJECTED analytically

**1. Equation.**

```
T_t^C = canonical  if g_hs(s_{t+1}) > −0.05  (hindsight window or collision)
        V̂_frozen(s_t) otherwise
```

**2. Difference.** The self-referential bootstrap is removed everywhere outside
the window; the bulk is pinned to frozen.

**3. Interpretation.** "Only the labeled region is learnable; the prior holds
everywhere else."

**4–5. Analytic test — REJECTED.** The fit is a 500:1 mass-weighted regression
(99.78% of tuples carry frozen targets). A 65-param linear head cannot lift the
window states (target ≥ 0, gap ≈ +0.6 from their −0.55 values) without moving
the bulk it is 500× penalized for moving; the reachable compromise leaves S5
collision-step values below −0.05, i.e., S5 fs stays at the A/A-class 0.8–1%.
The frozen map's own A1 result (it catches 90.4% of the residual class) shows
the prior is *already* near-optimal on IID — the only information the replay
can add is the S5 raise, which C suppresses. C is the correct *constraint* but
the wrong *balance*: it proves the bulk must be pinned (H does that) without
giving the head a path to lift the window region.

**6–7.** Rejected; subsumed by H (which pins the bulk one-sidedly while leaving
the window targets fully active).

---

### Why these three and no more

The space of target-only modifications respecting the constraints is small:
one can change (i) the discount structure (B), (ii) the mixing of the prior
(A), (iii) the clamping of the prior (H), or (iv) the input/labels themselves
(changes replay or observation — excluded). Loss reweighting was excluded by
constraint, and is in any case dominated by H: a per-tuple weight
w(t) = 𝟙(window) + ε would stop the bulk gradient but would *not* stop the
bulk's movement through the shared linear direction — H stops the movement
structurally at the target level, which is the stronger, more interpretable
mechanism. No other equation-level degree of freedom exists within the stated
constraints.

---

## 5. Candidate rejection/selection — analytic test on stored data

Stored facts used: OFF-replay tuple content (g_hs>0 0.2227%, coll-term 0.0453%,
done 0.2514%, frozen v at collision-terminals −0.54…−0.56, bulk target mean
−0.754, frac>−0.05 3.80%); frozen head on OFF states (mean −0.7186, frac>−0.05
3.74%); O/O head drift on OFF-replay IID states (−0.831/−0.839/−0.842 across
rounds); IID per-step activation (frozen 7.56%, O/O 4.41%); A1 (frozen fires on
170/188 residual fs episodes); window target magnitudes (≥ g_hs, ramp
1.0…0.0).

| question | H (clamp) | A (α=0.5) | B (γ=0.95) | C (window-only) |
|---|---|---|---|---|
| Which states' targets change? | bulk only, one-sided (up to frozen) | every state, scaled | every state, lifted by (1−γ)·l | bulk pinned; window canonical |
| How many IID states change materially? | bulk target shift stops the drift: material change = *removal* of the −0.12 drift | half the drift remains (−0.06) | bulk re-anchored to +0.5…+0.9: *all* states change | bulk held; near-zero drift |
| How many S5 states change materially? | window states raised exactly as O/O | window raise weakened ≈ α-scaled | window raise intact; far bulk over-raised | window raise suppressed by 500:1 mass balance |
| Change concentrated near collisions? | yes (the only raise is the window bias) | yes, scaled | no — the l-lift is goal-distance-shaped, not collision-shaped | yes |
| Moves values around the switch threshold? | bulk cannot fall below prior ⇒ threshold region stays populated (≥ frozen volume) | partial depopulation remains | mass moves *above* threshold globally | threshold region populated, but window can't cross it |
| Preserves the OFF collision signal without shifting safe IID states? | **yes — by construction** (pointwise) | partially (both attenuated) | no (global shift) | no (signal suppressed) |
| Verdict | **SELECT** | sensitivity arm only | REJECT | REJECT |

The decisive property: **H is the only candidate whose target changes are
zero on ordinary IID states by construction** (the clamp binds exactly there)
**and non-zero exactly where the S5 signal lives** (the clamp never binds on
window targets, which are ≥ 0 ≫ V̂_frozen). B and C fail the "concentrate near
collisions" and "preserve the signal" tests respectively; A is retained only
as the mapping of the trade-off curve.

---

## 6. Literature overlap

Focused check across: reach-avoid value functions / reach-avoid Bellman
equations; recovery-aware and safety critics; safety-critic target shaping;
hindsight relabeling; risk-sensitive and discounted Bellman targets;
distribution-shift adaptation of safety critics.

- **The canonical target itself is prior work.** ABS's Eq. 5 is the
  time-discounted reach-avoid Bellman equation (DRABE) of Hsu, Rubies-Royo,
  Tomlin, Fisac (2021, arXiv 2112.12288), with the under-approximation /
  γ→1-tightness theorems; the same (1−γ)·max{l, ζ} "terminal mixing" trick
  appears in RC-PPO (NeurIPS 2024) and the semantics-preserving discounted
  reach formulations (Choi et al.; El-Hajj et al. 2026). Discounting as a
  conservativeness knob is thoroughly explored (Li et al. 2024: γ=0.95 for
  Lipschitz RA values). The γ-annealing remedy for learning reach-avoid values
  is standard. **Candidate B is therefore a re-tread of an explored axis.**
- **Hindsight relabeling of failure/avoid labels** is an established trick
  (HER lineage; RADT 2025 relabels avoid regions in hindsight; ABS's ζ-softening
  is itself a variant). The *novel* content here is not relabeling.
- **Safety critics and recovery-aware values** are a large, active area
  (safety critics / SCPO; LAG within ABS; safety-backup policies; BAS 2025 —
  an ABS follow-up that mitigates the *same* distribution-shift weakness via
  physics-conditioned RA values + on-policy fine-tuning; OCR 2024 — adaptive
  safety filters via observation-conditioned reachability + disturbance
  estimation). The project's S5-shift finding is a concrete instance of the
  known ABS weakness (the paper itself flags it, §12 of PAPER_SPEC).
- **Prior-anchored / conservative targets.** Anchoring an adapted critic to a
  prior is the standard mechanism in offline RL conservatism (CQL family) and
  in continual-learning priors (EWC-style). Candidate H is a *one-sided,
  pointwise, value-space* variant of prior-anchoring — I found no named
  technique that clamps a safety-critic Bellman target below a frozen prior
  during head-only adaptation under distribution shift, but the mechanism is
  a small variant of a well-trodden theme.

**Verdict.** The target-formulation direction is **likely related to prior
work and insufficiently differentiated as a method**: the equation-level
degrees of freedom (γ, prior mixing, clamping) are all precedented. Its
scientific value is not the formula — it is the **diagnosis** (γ ≈ 1 makes the
safe subspace of the operator nearly singular, so the self-referential bulk is
free-floating and the sparse collision bias drives the whole-map drift through
the linear fit). Do not claim novelty for the candidate; claim the mechanistic
finding. If a paper comes out of this line, it is a causal decomposition with a
bounded remedy, not a new algorithm.

---

## 7. Recommended single candidate

**Candidate H — one-sided clamp to the frozen prior:**

```
T_t = max{ γ·max{ g_hs(s_{t+1}), min{ l(s_t), V̂_old(s_{t+1}) } }
             + (1−γ)·max{ l(s_t), g_hs(s_{t+1}) },   V̂_frozen(s_t) }
```

with candidate A (α=0.5) as a single predeclared sensitivity arm to map the
IID↔S5 trade-off curve. The recommendation is conditional, and the condition is
stated in Section 8: if the experiment falsifies H, the target lever is dead
and the stronger alternative is the decision mechanism, not a fourth target.

**Why H and not "stop at the target level":** the evidence chain (Section 1,
items 6–7) isolates the residual to a replay-content-driven value-map drift
whose structural cause is identified in Section 3.2. H intervenes at exactly
that cause (the free-floating bulk) and nowhere else. The honest counterweight:
the *analytic* test cannot prove H passes both gates — it can only prove that
H is the unique candidate whose mechanism is aligned with the evidence. That
is why Section 8 is a falsification design, not a confirmation design.

**The stronger alternative if H fails.** The decision mechanism. The evidence
for it is already in the corpus: the frozen map fires on 90.4% of the residual
fs episodes (A1); the canonical RA's protection is *bulk early activation*, not
boundary discrimination (postmortem §3); D2 only showed the *frozen* map's
decision region is non-discriminative. An episode-level activation rule (e.g.,
recovery when the value has crossed −0.05 at any point in the trailing window,
with hysteresis) is a switch-side change the current evidence does not exclude
and the constraints only set aside "unless mathematically necessary". If H
fails, that lever, or capacity (the 65-param linear head cannot localize a
0.2% raise — the SPCER/content studies repeatedly hit the same wall), is where
the evidence points next — and if neither is pursued, the line should be
concluded with the coherent negative result the corpus already constitutes.

---

## 8. Exact experiment needed to falsify it

Predeclare a spec before any training (mirroring the corpus protocol exactly),
with the ONLY change being the target computation in `ra_batch_loss`:

- **Cells.** H (clamp) and A (α=0.5) as the sensitivity arm. Same head (65
  params), same frozen backbone (canonical 4aeb832f9ae0d484, SHA-verified
  before/after every round), SGD lr 0.002, clip 1.0, λ=1e-3, 1:1 online/replay,
  3 × 45,000 steps, seed 21, RECOVERY_OFF=1, OFF replay
  (`replay_iid_2m_off.pt`, sha 844a57a721035fbf) — the O/O winning cell
  unchanged. `V̂_frozen` = the canonical head, evaluated on each replay tuple's
  s_t at target time (no extra inference cost beyond the existing old-head
  evaluation). Unit tests: target-bitwise probes (as T3/T15 did for canonical),
  determinism, SHA gates, seed isolation. Sanity runs (SANITY=1, 2,000 steps)
  for both cells; canonical intact.
- **Evals.** Held-out seeds 23/24/25 sealed until both cells finish training;
  ARM=C, num_envs=1000, shifts {iid, s5_goal_distance}, 420 s SIGTERM-save
  protocol — 12 artifacts, validated exactly as the accepted corpus.
- **Gates (predeclared).**
  - G1 (primary): IID fs(H) ≤ 0.20% (SPCER's failed gate); report target
    ≤ 0.15% (i.e., ≥ 2.5× closer to frozen than O/O's 0.404%).
  - G2: S5 fs(H) ≤ 0.10% (O/O parity; the S5 regime must survive).
  - G3 (stability): IID actE ≤ 65%, IID reach ≥ 77%, S5 reach ≥ 55%, IID AUC
    ≥ 0.90, S5 AUC ≥ 0.80, no NaN/Inf, canonical SHA intact.
  - G4 (mechanism check, not gating): round-3 head on OFF-replay IID states:
    mean ≥ −0.75 (frozen −0.72; O/O −0.84) and per-step IID activation ≥ 6%
    — i.e., the depopulation must not occur. If G1 passes but G4 fails, the
    fs improvement has a different mechanism than claimed — report it.
  - G5 (model check): A(α=0.5) must lie strictly between on the trade-off
    curve (IID fs between 0.06% and 0.40%; S5 fs between O/O and frozen).
    If A beats H on both axes simultaneously, the operating-curve model is
    wrong and the H success is not attributable.
- **Decision rules.** Success = G1 ∧ G2 ∧ G3. PARTIAL = G2 ∧ (0.20 < IID fs
  ≤ 0.40). FAILURE = IID fs > 0.40% or any G3 breach.

**Falsification:** H fails ⇔ (IID fs ≥ 0.40% with S5 ≤ 0.10%) — the clamp was
structurally inactive or insufficient, i.e., the depopulation is not removable
by pinning the bulk at the target level (which would mean the drift is driven
by the window bias *through the fit* in a way target-side anchoring cannot
see, e.g., because the canonical backup stays above frozen on the bulk via the
self-bootstrap — the fit's own values — and the head converges to a biased
equilibrium regardless). That outcome kills the target direction and routes to
Section 7's alternative (decision mechanism, then capacity), or to closure.

---

## 9. What result would make the whole idea a dead end

The target-formulation direction is dead if and only if **both** of the
following hold after the Section 8 experiment:

1. H fails G1 (IID fs ≥ ~0.35%) with G2 intact (S5 ≤ 0.10%), **and**
2. the A-curve shows IID fs ≥ 0.35% at every α achieving S5 fs ≤ 0.10% —
   i.e., the trade-off is 1:1 in the operating region of interest and no
   target-side scheme can buy both gates.

Under that outcome, the coupling is *not* in the equation — it is in the
**fit**: a 65-parameter linear head cannot hold a 0.2%-localized raise without
a collateral map shift, no matter how the target is shaped, because the drift
is the least-squares compromise itself. Every study in the corpus already
touches this wall (A/A and both lambdas → same failure; O/A → degenerate;
E/O = M/O = D = O/O within noise on IID), and the honest reading of the corpus
is that **capacity may already be the binding constraint** — the content
studies excluded it only for the S5 direction, never for the IID direction
(isolation study §9 explicitly leaves capacity open for the residual). If the
target direction is falsified, the evidence-supported moves are, in order:
(a) the decision mechanism (episode-level/hysteresis activation — supported by
A1's "frozen would fire on 90.4%" and the postmortem's "protection = bulk
early activation"); (b) representation (widening/unfreezing under the O/O
protocol, with the O/A degeneracy as a warning about feedback instability);
(c) concluding the ABS-RA line with the negative result: *"the ABS safety
value, adapted head-only under the fixed switch, cannot simultaneously
certify IID and S5 within a linear-head class; the S5 fix is a genuine,
reproducible result (fs 0.010%) bought at a bounded IID cost (0.40%) that no
support, enrichment, or target change within the constraint set removes."*

---

## Verdict (challenge answered)

**Is the RA target formulation the next scientifically meaningful lever?**

Partially, and only in one specific form. The evidence does NOT establish that
the target equation is the right lever — the SPCER/content studies varied
content and support, never the equation, so the question was genuinely open.
The mathematical diagnosis shows the canonical target has a real, identifiable
defect (γ ≈ 1 ⇒ identity-floating safe subspace ⇒ collision bias drives a
global linear-fit drift), which is a *different* and stronger statement than
"content is the operative ingredient". Candidate H is the minimal, evidence-
consistent repair, and it is cheaply falsifiable. But the review does not
endorse the direction as clearly novel or guaranteed: the formula is prior
work adjacent, the analytic test cannot certify the gates, and the corpus
already hints that the 65-parameter head may be the true binding constraint.
If H fails, the target lever is dead and the stronger alternatives (decision
mechanism; capacity; or closure with the negative result) should be taken.

STOP — review complete. No implementation, no training, no further experiments
started. This document is the deliverable.