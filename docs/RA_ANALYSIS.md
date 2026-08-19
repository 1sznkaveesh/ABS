# RA_ANALYSIS.md — The Reach-Avoid (RA) mechanism: corrected analysis

_Supersedes the Phase-0 draft. Two Phase-0 errors are corrected here:
(1) RA is a **reach-avoid value function trained by a Bellman-MSE regression**,
NOT a supervised binary "recovery-success probability" classifier.
(2) The switching direction is **V̂ < V_thr → agile; V̂ ≥ V_thr → recovery**,
the opposite of the Phase-0 draft._

## 1. What RA is

RA = a learned **policy-conditioned reach-avoid value function** V̂(o^RA) that
approximates the discounted reach-avoid value of the **agile policy**. It is a
control-theoretic safety indicator (HJ-reachability flavor), not a reward Q-function,
not an obstacle classifier, and not a depth predictor.

- V̂ ≤ 0  ⇒ state is (approximately) inside the reach-avoid set (safe to keep agile).
- V̂ > 0  ⇒ heading toward failure (collision) or away from the goal.
- V̂ ∈ (−1,1) (Tanh head).

Terminology: the user brief says "Recovery Awareness (RA)". The paper's term is
**reach-avoid value / RA value**. They refer to the same module.

## 2. Exact math (verified from paper Eqs. 3–5, 14–19; code `testbed.py`)

- Failure indicator ζ(s): +1 on undesired collision, −1 otherwise; softened over the
  last 10 steps before collision (−0.8,…,1.0) for approximate Lipschitz continuity.
- Target indicator l(s) = tanh(log(d_goal/σ)) ; "reach" when d_goal ≤ σ.
  Code uses tanh(log2(d_goal/0.65)).
- Discounted reach-avoid Bellman (Eq.5):
  `V_RA(s) = γ·max{ζ(s), min{l(s), V_RA(f(s,π(s)))}} + (1−γ)·max{l(s), ζ(s)}`, γ=0.999999.
- Training target (Eq.17) uses a stop-gradient old network V̂^old for the next state.
- Loss: MSE between V̂(o_t) and the Bellman target (code scales by 100).
- Under-approximation property: V_RA ≤ 0 ⇒ safe; hence threshold shielding is sound.

## 3. Input / output

- Input o^RA (19-d): base lin vel(3) + base ang vel(3) + goal_xy(2) + log-rays(11).
  (No joint-level obs by design.) In sim the velocities are ground-truth.
- Output: scalar V̂ ∈ (−1,1). Architecture MLP[64,64], Tanh head.

## 4. Training data pipeline

- Roll out the **trained agile policy** among obstacles (highest/medium difficulty),
  stream (o^RA, ζ, l, done) into ring buffers (queue_len=1001 × num_envs).
- Every 20 steps, SGD-update V̂ on Bellman-MSE over batches of 200.
- Save when `false_safe` rate is minimized and sanity probes pass
  (die-state V̂>0.2, init/turn-state V̂<−0.1, step>3000).

## 5. Online use & threshold

- V_threshold = −0.05.
- **If V̂ ≥ −0.05 → recovery policy** takes control; a safe twist is found by
  constrained gradient descent on V̂ (10 steps, margin −0.1) and tracked.
- **If V̂ < −0.05 → agile policy** takes control.
- The threshold is **static, learned offline, fixed at deployment.**

## 6. Assumptions of the offline RA (central to the extension hypothesis)

1. **Stationary deployment distribution**: V̂ is only valid on the state/obstacle
   distribution it was trained on (agile policy, obstacle density, dynamics).
2. **Policy-conditioned**: V̂ is the value OF the specific trained agile policy.
   If the agile policy changes, V̂ is stale (it is not a value of the new policy).
3. **Fixed dynamics / sim-to-real**: V̂ learned in sim; real or shifted dynamics
   change the true reach-avoid set while V̂ stays frozen.
4. **Static obstacles**: the paper explicitly states RA generalizes only to
   quasi-static scenes (Sec IX-E).
5. **Privileged input in sim**: V̂ consumes ground-truth base twist in sim;
   deployment substitutes estimates — an additional sim-to-real input gap.
6. **Closed-loop feedback**: gating changes which policy acts, which changes the
   visited state distribution. Any online update of V̂ must handle this loop.
7. **Delayed terminal labels**: success/failure (collision vs reach) is observable
   only at episode end — sparse, delayed, binary.

## 7. Why distribution shift may break RA (hypothesis — NOT yet tested)

If deployment shifts the policy / terrain / obstacle distribution / dynamics, the
true P(reach-before-collision | s) changes while V̂ is frozen ⇒ miscalibration:
- **false-safe** (V̂ says safe, robot collides) — the dangerous failure mode;
- **false-recovery** (V̂ triggers recovery unnecessarily) — conservatism/agility loss.
The code already logs `false_safe` and `false_reach` during RA training — these are
exactly the calibration metrics we will measure under shift in Phase 2. Whether the
released RA is actually miscalibrated under shift is an empirical question Phase 2
must answer (it may be robust; that is a legitimate negative result).

## 8. What supervision exists online (for any future adaptation)

- Immediate: obs, actions, contacts, velocities — no safety label.
- Delayed/terminal: collision vs reach vs timeout at episode end (sparse, binary).
- The training code's own signals (false_safe/false_reach) require labels, hence are
  delayed. Any online RA adaptation is a delayed-label, off-policy, self-influencing
  problem — naive fine-tuning risks forgetting + feedback-loop bias.
