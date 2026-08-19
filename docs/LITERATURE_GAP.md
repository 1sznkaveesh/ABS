# LITERATURE_GAP.md — online/adaptive RA under distribution shift (Phase-0 web scan)

> Status: this is a **web-level** scan done in Phase 0 (search tools), NOT a full
> citation-graph review. Treat "no found prior art" as provisional. Reinforce with a
> proper arXiv/GitHub/connected-papers sweep before any novelty claim in Phase 2+.

## 1. Search themes used (Phase 0)

- "recovery awareness" / "reach-avoid value" + quadruped / legged RL
- online adaptation of safety critic / value function under distribution shift
- adaptive safety filter / shielding, legged locomotion
- follow-ups / citations of "Agile But Safe" (ABS, RSS 2024)
- continual / online RL for locomotion under nonstationarity

## 2. Nearest lines of work (by category, not exhaustive)

| Line | What it does | Why it is NOT the proposed gap |
|---|---|---|
| ABS (this paper) | Offline RA value + static threshold | The baseline; no online updating |
| HJ reachability / DeepReach | Compute reach-avoid value sets | Model-based/offline; not a deployed switching value adapted online |
| Safety critics / shielding (safety-prediction + backup policy) | Predict unsafe, apply backup | Typically assume backup restores safety; critics frozen, not adapted online |
| Constrained / Lagrangian safe RL (PPO-Lagrangian, "LAG" baseline) | Enforce cost constraint during training | Trains policy offline; no deployment-time value adaptation |
| Continual / online RL, nonstationary MDPs | Adapt policy/value to drift | Adapt task value or dynamics latent; not a recovery/reach-avoid switch value |
| Domain adaptation / system-ID for locomotion (RMA-style) | Adapt a dynamics latent online | Adapts dynamics encoding, not the safety switching value |

## 3. Gap statement (provisional)

No found work that (a) treats the ABS recovery-aware reach-avoid value as an
**online-adaptable** quantity, (b) **quantifies RA miscalibration** (false-safe /
false-reach) under policy/terrain/obstacle/dynamics shift, or (c) proposes a
**feedback-aware, delayed-label update rule** for a learned recovery-switch value.

## 4. Novelty risks / differentiators to defend

- If an online safety-critic adaptation exists, differentiate: ours adapts a
  reach-avoid *switching value* with terminal delayed labels and a closed-loop
  gating feedback, and measures calibration (false-safe/false-reach), not just return.
- If continual-RL value adaptation exists, differentiate: the RA value is
  policy-conditioned and safety-certifying (under-approximation), not a task value.

## 5. Hypotheses are NOT facts (per research rule)

- H1: "Offline RA becomes miscalibrated under deployment distribution shift." — TEST in Phase 2.
- H2: "Replay-regularized head adaptation (D1) is best." — TEST; D2 (calibration layer)
  or no adaptation may win. The online-RA idea may prove not useful. All acceptable.
