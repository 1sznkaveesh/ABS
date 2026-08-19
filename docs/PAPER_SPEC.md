# PAPER_SPEC.md — ABS (Agile But Safe): Paper-Faithful Specification

_Verified directly against arXiv 2401.17583v3 (RSS 2024), text extracted to
`paper_text.txt`. Every value below is cited from the paper unless marked
**[CODE]** (must be confirmed in the repo) or **NOT SPECIFIED BY PAPER**.
This supersedes the Phase-0 draft (which had two errors: the switching
direction and the RA training objective — both corrected here)._

## 0. Paper identity

| Item | Value |
|---|---|
| Title | Agile But Safe: Learning Collision-Free High-Speed Legged Locomotion |
| Authors | Tairan He (CMU), Chong Zhang (ETH), Wenli Xiao, Guanqi He, Changliu Liu, Guanya Shi (CMU) |
| Venue | RSS 2024; arXiv 2401.17583 (v3, generated 2024-05-24) |
| Code | `github.com/LeCAR-Lab/ABS` (paper's own title block; the old `TairanHe/ABS` link 404s) |
| Robot | Unitree Go1 (EDU), PD Kp=30, Kd=0.65 (Unitree built-in) |
| Simulator | Isaac Gym, PPO, **1280 parallel envs** |

## 1. Four modules (Fig. 1)

1. **Agile policy** π^Agile — goal-reaching RL policy, max agility amidst obstacles.
2. **Reach-Avoid (RA) value network** V̂ — safety indicator conditioned on π^Agile.
3. **Recovery policy** π^Recovery — tracks twist commands that lower RA values.
4. **Ray-prediction network** — depth image → 11 ray distances (exteroception).

## 2. Reach-Avoid (RA) mechanism — EXACT math

### Sets and indicators (Sec. III-B3, V-B)
- Failure set 𝓕 (collision): ζ(s)>0 ⇔ s∈𝓕.
- Target set Θ (goal): l(s)≤0 ⇔ s∈Θ.
- Reach-avoid set (Eq. 3):
  `RA^π(Θ;𝓕) := { s_t | ξ^π_{s_t}(T−t)∈Θ ∧ ∀t'∈[0,T−t], ξ^π_{s_t}(t')∉𝓕 }`

### Values
- Ground-truth RA value (Eq. 4, fixed-point Bellman):
  `V_RA*^π(s) = max{ ζ(s), min{ l(s), V_RA*^π(f(s,π(s))) } }`
- **Discounted RA Bellman equation (Eq. 5)** — what the network learns:
  `V_RA^π(s) = γ_RA·max{ ζ(s), min{ l(s), V_RA^π(f(s,π(s))) } } + (1−γ_RA)·max{ l(s), ζ(s) }`
  - V_RA^π is an **under-approximation** of V_RA*^π for γ_RA∈[0,1);
    `V_RA^π(s) ≤ 0 ⇒ s ∈ RA^π(Θ;𝓕)` (safety certificate).

### Network input (Eq. 14)
`o^RA = [ [v; ω]; G^c_{x,y}; R ]`
- base linear velocity v, angular velocity ω (base frame)
- goal (x,y) position in robot frame (heading NOT included)
- R = log ray distances (11-d exteroception)
- **No joint-level obs** (q, q̇ excluded by design).
- **Input dim = 19** (verified `testbed.py:498` = v(3)+ω(3)+G(2)+R(11); paper silent).
- **Privilege/noise [CODE, resolved]**: base_lin_vel & base_ang_vel buffers are raw
  ground-truth (filled in `legged_robot.py:122-124`, never noise-injected); goal
  x,y has noise_vec=0; only the 11-ray block inherits obs noise (noise_vec 0.2).
  base_lin_vel is not even part of the 61-d agile obs (comes from env buffer).

### Approximation (Eq. 15)
`V_RA^{π^Agile}(s) ≈ V̂(o^RA)` — V̂ is an MLP **MLP[19→64→64→1] + Tanh** (verified `testbed.py:205`; arch NOT in paper).

### Training loss (Eq. 16) — MSE regression, NOT a classifier
`L = (1/T)·Σ_t ( V̂(o^RA_t) − V̂^target )²`

### Target (Eq. 17) — Bellman backup with a STOP-GRADIENT old network
`V̂^target = γ_RA·max{ ζ(s_t), min{ l(s_t), V̂^old(o^RA_{t+1}) } } + (1−γ_RA)·max{ l(s_t), ζ(s_t) }`
- γ_RA = **0.999999**
- V̂^old = V̂ from previous iteration; boundary `V̂^old(o^RA_{T+1}) = +∞`.

### Target/failure functions (Sec. V-B, Eqs. 18–19)
- `l(s) = tanh( log( d_goal / σ_tight ) )`, bounded (−1,1); "reach" ⇔ d_goal ≤ σ_tight.
  σ_tight = 0.5 m (from agile reward, Sec. IV-B2).
- `ζ(s) = 2·𝟙(undesired collision) − 1` (Eq. 19), then **softened in hindsight**:
  when a collision occurs, ζ for the **last 10 timesteps** is relabelled to
  −0.8, −0.6, …, 0.8, 1.0 (to approximate Lipschitz continuity).
- "Undesired collision" = collisions on base, thighs, calves + horizontal foot collisions.

### RA dataset (Sec. V-B)
- Obstacles at the **highest difficulty level** of agile training.
- Roll out the **trained agile policy for 200k episodes**; collect trajectories.
- (README: done in `testbed.py --trainRA`, paper-scale `--num_envs=1000`.)

## 3. Threshold and switching (Sec. III-C, V-C) — DIRECTION IS CRITICAL

- `V_threshold = −ε`; paper sets **V_threshold = −0.05**.
- **If V̂(o^RA) ≥ V_threshold → RECOVERY policy takes control** (risky; search safe twist).
- **If V̂(o^RA) <  V_threshold → AGILE policy takes control** (safe).
- Rationale: RA value ≤0 inside reach-avoid (safe) set; threshold −0.05 adds margin.
- Threshold ablation (Table V): scanning −0.001…−0.1 changes little; V̂ bounded in [−1,1].
- Softened-ζ ablation (Table VI): collision 5.7% (soft) vs 14.7% (raw).

## 4. Recovery twist search (Sec. V-C, Eqs. 20–22)

- During recovery, optimize the twist command:
  `tw^c = argmin d_goal^future  s.t.  V̂([tw^c; G^c_{x,y}; R]) < V_threshold` (Eq. 21)
- `tw^c = [v_x^c, v_y^c, 0, 0, 0, ω_z^c]` (Eq. 20).
- `d_goal^future` via linearized displacement over δt = **0.05 s** (Eq. 22):
  `δx = v_x^c·δt − 0.5·v_y^c·ω_z^c·δt²`, `δy = v_y^c·δt + 0.5·v_x^c·ω_z^c·δt²`.
- Solved by **gradient descent with a Lagrangian multiplier**, ≤5 steps, initialized at current twist.

## 5. Agile policy (Sec. IV)

- **Obs o^Agile**: foot contacts c_f, base angular vel ω, projected gravity g,
  goal command G^c (rel. position + heading, base frame), time left (T−t),
  joint pos q, joint vel q̇, previous action a, exteroception R (log ray dist).
- **Action**: 12-d joint targets; PD: `τ = Kp(a−q) − Kd·q̇` (Eq. 6); MLP policy.
- **Reward** `r = r_penalty + r_task + r_regularization` (Eq. 7):
  - `r_penalty = −100·𝟙(undesired collision)` (Eq. 8).
  - `r_task = 60·r_possoft + 60·r_postight + 30·r_heading − 10·r_stand + 10·r_agile − 20·r_stall` (Eq. 9).
  - Tracking form (Eq. 10): `r_track = 1/(1+‖error/σ‖²) · 𝟙(t>T−Tr)/Tr`.
    - possoft σ=2, Tr=2; postight σ=0.5, Tr=1; heading σ=1 rad, Tr=2 (heading off when d_goal>σ_soft).
  - `r_stand = ‖q−q̄‖₁ · 𝟙(t>T−Tr,stand)/Tr,stand · 𝟙(d_goal<σ_tight)`, Tr,stand=1 (Eq. 11).
  - `r_agile = max{ ReLU(v_x/v_max)·𝟙(correct direction), 𝟙(d_goal<σ_tight) }`, v_max=4.5, correct-dir angle<105° (Eq. 12).
  - `r_stall = 1` if static ∧ d_goal>σ_soft ∧ not correct-direction.
  - Regularization (Eq. 13): −2·v_z² −0.05·(ω_x²+ω_y²) −20·(g_x²+g_y²) −0.0005·‖τ‖² −20·Σ ReLU(|τ_i|−0.85·τ_lim) −0.0005·‖q̇‖² −20·Σ ReLU(|q̇_i|−0.9·q̇_lim) −20·Σ ReLU(|q_i|−0.95·q_lim) −2e−7·‖q̈‖² −4e−6·‖ȧ‖² −20·𝟙(fly).
- **Sim**: Isaac Gym, 1280 envs, PPO. Terrains: flat/rough/stumbling-blocks, difficulty 0–9 (0–7 cm).
- **Obstacles**: cylinders r=0.4 m; 0–8 per episode in 11×5 m rectangle; curriculum on count.
- **Domain randomization** (Table II): illusion ON; joint-pos noise U(−0.01,0.01) rad; joint-vel U(−1.5,1.5); ang-vel U(−0.2,0.2); gravity U(−0.05,0.05); log-ray U(−0.2,0.2); ERFI-50 = 0.78×difficulty; friction U(0.4,1.1); base mass U(−1.5,1.5) kg; joint bias U(−0.08,0.08) rad; episode length U(7,9) s; init yaw U(−π,π); init twist U(−0.5,0.5); goal x U(1.5,7.5), y U(−2,2), heading atan2(y,x)+U(−0.3,0.3).
- **Curriculum**: promote if d_goal<σ_tight, demote if d_goal>σ_soft.

## 6. Recovery policy (Sec. VI)

- **Obs o^Rec**: foot contacts c_f, base angular vel ω, projected gravity g,
  twist command tw^c (non-zero vars only), joint pos q, joint vel q̇, prev action a.
  **No exteroception.**
- **Action**: 12-d joint targets; MLP.
- **Reward** `r_task = 10·r_linvel − 0.5·r_angvel + 5·r_alive − 0.1·r_posture` (Eq. 23):
  - `r_linvel = exp[−((v_x−v_x^c)²+(v_y−v_y^c)²)/σ_linvel²]`, σ_linvel=0.5 (Eq. 24).
  - `r_angvel = ‖ω_z−ω_z^c‖²` (Eq. 25).
  - `r_alive = 𝟙(alive)` (Eq. 26).
  - `r_posture = ‖q−q̄_rec‖₁` (Eq. 27).
  - Penalty/regularization same as agile **except knee ground contact allowed**.
- **DR changes**: episode length 2 s; init roll/pitch U(−π/6,π/6); init v_x U(−0.5,5.5); init ω U(−1,1); commands v_x^c U(−1.5,1.5), v_y^c U(−0.3,0.3), ω_z^c U(−3,3).
- **Curriculum**: promote if tracking error < 0.7·σ_linvel; demote if fallen.

## 7. Ray-prediction network (Sec. VII)

- 11 rays, horizontal from base, directions evenly spaced in **[−π/4, π/4]**.
- Maps **depth image → log ray distances**; inputs = **log depth values**; MSE loss.
- Architecture: **finetuned ResNet-18 (pretrained)**; image resolution **[160, 90]**.
- Data: (depth, rays) pairs from agile-policy rollouts; diverse object shapes; 250k images.
- Augmentation: horizontal flip, random erase, Gaussian blur, Gaussian noise; deployment hole-filling.

## 8. RL hyperparameters (Appendix Table X)

| Item | Value |
|---|---|
| Agile steps/iteration | 48 |
| Recovery steps/iteration | 24 |
| Entropy coeff (both) | 0.003 |
| Actor/Critic NN (both) | MLP [512, 256, 128] |
| Others | Same as Rudin et al. legged_gym [55] |
| LAG cost-critic NN | MLP [512,256,128]; coeff 1.0; γ 0.99; λ 0.97; limit 0.0; mult. lr 0.001 |

## 9. Training costs (Appendix X-A, on RTX 4090)

- Agile: ~1.5 s/iter; ~800 iters to converge (~20 min); tested at 10000 iters (~4 h).
- Recovery: converges <500 iters (~10 min).
- RA net: trained in parallel with agile rollouts, ~40 min.
- GPU memory during training **< 5 GB**.
- Ray-prediction: 250k labelled images.

## 10. Evaluation metrics (Sec. VIII)

- Outcomes: success / collision / timeout. Metrics: success rate, collision rate,
  timeout rate, mean peak velocity of success, mean velocity of success.
- 3 seeds; 10k random episodes; test obstacles: 8 in 5.5×4 m (train was 11×5 m).
- Baselines: ABS, π^Agile-only, LAG (PPO-Lagrangian). Variants −a (2× r_agile), −n, −c (0.5× r_agile).

## 11. Items NOT specified by the paper (must come from CODE)

1. RA value-network architecture (layers/units/activation).
2. Exact obs vector ordering & dims for agile/recovery/RA.
3. RA training optimizer, lr, epochs, batch size.
4. Control frequency / sim dt / decimation.
5. Exact "exported policy" format required by `testbed.py`.
6. Whether RA uses single-frame obs (yes, per Sec. IX-D "single-frame observations").
7. Episode horizon T (in steps) used for the RA Bellman rollout.
   **RESOLVED [CODE]**: `max_episode_length = 450` (9 s / 0.02 s), but actual
   episodes sample timer_left = U(7,9) s → 350–450 steps; 450 is only a ceiling.
   The RA rollout length is the queue (queue_len=1001) × envs, unbounded in steps.

## 12. Paper-stated limitations relevant to our hypothesis (Sec. IX-E)

- RA values learned with **static obstacles**; generalize only to quasi-static scenes.
- "Implicit system identification … is non-trivial to incorporate … The policy switch
  can also make the embedding **out of distribution** for the policies." ← direct
  textual support that distribution shift is a known, unaddressed weakness.
- 2D locomotion only; no flying phase; no 3D terrain.
