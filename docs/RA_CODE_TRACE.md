# RA_CODE_TRACE.md — End-to-end RA pipeline traced through the code

_All paths relative to `repo/training/legged_gym/legged_gym/` unless stated.
Line numbers reference the released code at commit `9b95329`. "Follow the
tensors" — shapes, dtypes, grad, train/eval, normalization, checkpoint I/O._

## 0. File map (RA-relevant)

| Role | File |
|---|---|
| RA train + test + switching (the core) | `scripts/testbed.py` |
| Agile env (goal-reaching, rays) | `envs/base/legged_robot_pos.py` |
| Agile config | `envs/go1/go1_pos_config.py` |
| Recovery env (twist-tracking) | `envs/base/legged_robot_rec.py` |
| Recovery config | `envs/go1/go1_rec_config.py` |
| Agile policy train | `scripts/train.py` |
| Agile policy play/export | `scripts/play.py` |
| Ray data collection | `scripts/camrec.py` |
| Ray-prediction net train | `scripts/train_depth_resnet.py` |
| Bundled recovery policy (TorchScript) | `resources/policy/recover_v{1..4}_*.pt` |
| Task registration | `envs/__init__.py` |

Registered tasks (`envs/__init__.py:58-63`):
- `go1_pos_rough` → agile policy (LeggedRobotPos + Go1PosRoughCfg)
- `go1_pos_rough_ppo_lagrangian` → LAG baseline
- `go1_rec_rough` → recovery policy (LeggedRobotRec + Go1RecRoughCfg)

## 1. Pipeline data-flow (trainRA + testRA)

```
[agile policy rollout]  testbed.py play() loop (line 289)
   actions = policy(obs)                                  # agile PPO actor
   obs,_,_,dones,_ = env.step(actions)                    # Isaac Gym physics
        |
        v
[stored obs]  ra_obs = cat[base_lin_vel(3), base_ang_vel(3),
                           obs[:,10:12](goal_xy 2), obs[:,-11:](rays 11)]
        |                                                  # (num_envs,19) f32
        v
[terminal/outcome]  collision / reach / timeout            # testbed.py:362-377
        |
        v
[RA target]  gs=ζ (collision, softened hindsight), ls=l (tanh-log2 goal dist)
        |
        v
[dataset]  ring buffers s_queue/g_queue/g_hs_queue/l_queue/done_queue
        |
        v
[RA training]  SGD step on Bellman-MSE (every 20 steps)    # testbed.py:530-559
        |
        v
[RA prediction]  v_pred = ra_vf(ra_obs)  ∈(-1,1)          # Tanh head
        |
        v
[threshold]  recovery = (v_pred > -twist_eps)  # twist_eps=0.05 → V_thr=-0.05
        |
        +-- recovery=True  -> twist search (10 grad steps) -> rec_policy(obs_rec)
        +-- recovery=False -> agile policy action
        |
        v
[resulting trajectory]  env.step(actions)
```

## 2. Stage-by-stage table

| Stage | File | Function/Class | Input | Output |
|---|---|---|---|---|
| Trajectory generation | `scripts/testbed.py` | `play()` main loop L289-360 | agile policy + env | obs, dones, contact_forces |
| Agile policy fwd | rsl_rl actor (MLP[512,256,128]) | `policy(obs.detach())` | obs (n,61) | actions (n,12) |
| Physics step | `envs/base/legged_robot.py` | `LeggedRobot.step` | actions | obs (n,61), dones |
| Agile obs build | `envs/base/legged_robot_pos.py` | `compute_observations` L217-255 | sim state | obs_buf (n,61) |
| RA obs build | `scripts/testbed.py` | L498 | env velocities + obs | ra_obs (n,19) |
| Outcome (collision) | `scripts/testbed.py` | L362-371 | contact_forces, obj_relpos | collision (n,) bool |
| Outcome (reach/timeout) | `scripts/testbed.py` | L375-377 | dist_to_goal | where_reach/timeout |
| ζ (failure) | `scripts/testbed.py` | L502 | collision | gs (n,) ∈{−1,+1} |
| l (target) | `scripts/testbed.py` | L503 | obs[:,10:12] | ls (n,) ∈(−1,1) |
| ζ softening (hindsight) | `scripts/testbed.py` | L513-528 | gs, dones | g_hs_queue |
| Dataset buffers | `scripts/testbed.py` | L234-242 | ra_obs, gs, ls, dones | s/g/l/done queues |
| RA target (Bellman) | `scripts/testbed.py` | L543-544 | queues, ra_vf | vs_discounted_old |
| RA loss + step | `scripts/testbed.py` | L545-549 | vs_old vs target | SGD update |
| RA prediction | `scripts/testbed.py` | L319 | ra_obs | v_pred (n,1) |
| Threshold/switch | `scripts/testbed.py` | L324 | v_pred | recovery (n,) bool |
| Twist search | `scripts/testbed.py` | L337-350 | current twist, ra_vf | twist_iter (m,3) |
| Recovery obs build | `scripts/testbed.py` | L351 | obs, twist_iter | obs_rec (m,49) |
| Recovery policy fwd | `resources/policy/recover_v4_twist.pt` | TorchScript | obs_rec | actions (m,12) |
| RA checkpoint save | `scripts/testbed.py` | L561-570 | ra_vf | `logs/go1_pos_rough/exported/RA/<name>_ra.pt` |
| RA checkpoint load | `scripts/testbed.py` | L218-221 | path | ra_vf module |

## 3. RA value network (architecture — NOT in paper, from code)

`testbed.py:205`
```python
ra_vf = nn.Sequential(nn.Linear(19,64), nn.ReLU(),
                      nn.Linear(64,64), nn.ReLU(),
                      nn.Linear(64,1),  nn.Tanh())
```
- Input dim **19** = lin_vel(3)+ang_vel(3)+goal_xy(2)+rays(11).
- Hidden [64,64], output 1, final **Tanh** ⇒ V̂ ∈ (−1,1) (matches paper "V̂ bounded in [−1,1]").
- Params ≈ 19·64+64 + 64·64+64 + 64·1+1 = 1216+64+4096+64+64+1 = 5505.

## 4. RA obs construction (L498) — normalization note

```python
ra_obs = cat([env.base_lin_vel, env.base_ang_vel, obs[:,10:12], obs[:,-11:]], dim=-1)
```
- `env.base_lin_vel`, `env.base_ang_vel`: **raw ground-truth** (filled
  `legged_robot.py:122-124`; no noise ever applied to those buffers).
  Privileged in sim; deployment substitutes estimates.
- `obs[:,10:12]`: goal (x,y) in base frame from agile obs_buf (commands;
  noise_vec[10:14]=0 → noise-free; body-frame distance via quat-rotated pos_diff).
- `obs[:,-11:]`: rays = `log2(ray_dist)*obs_scales.ray2d(=1.0)` (from `compute_observations`);
  **this is the only RA block that inherits obs noise** (noise_vec 0.2).
- dtype float32; device cuda.

## 5. Agile obs layout (num_observations=61) — `compute_observations` L232-251

| idx | content | dim |
|---|---|---|
| 0:4 | contact_filt·2−1 (foot contacts) | 4 |
| 4:7 | base_ang_vel·scale | 3 |
| 7:10 | projected_gravity | 3 |
| 10:13 | commands [goal_x, goal_y, heading_err] | 3 |
| 13:14 | timer_left / max_episode_length_s | 1 |
| 14:26 | (dof_pos−default−bias)·scale | 12 |
| 26:38 | dof_vel·scale(0.2) | 12 |
| 38:50 | previous actions | 12 |
| 50:61 | log2 rays (exteroception) | 11 |

Control: `decimation=4`, sim dt 0.005 ⇒ **policy dt = 0.02 s (50 Hz)**
(confirmed by `episode_max_velo/0.02` in testbed.py:393). `max_episode_length`
= episode_length_s/dt = 9/0.02 = **450** steps.

## 6. RA training target & loss (code) — L530-559

- `gamma = 0.999999` (matches paper).
- `vs_old = ra_vf(s_queue[t])` — **with grad** (the prediction).
- `vs_new = ra_vf(s_queue[t+1])·(~done) + 1.0·done` — **no_grad**.
  Boundary at episode end = **+1.0** (paper says +∞; code uses +1 = max of Tanh).
- Bellman target (L543-544):
  `vs_disc_old = γ·max(g_hs[t+1], min(l[t], vs_new)) + (1−γ)·max(l[t], g_hs[t+1])`
  - NOTE indexing: ζ taken at **t+1** (g_hs_queue shifted), l at **t**.
- Loss (L545): `v_loss = 100 * mean( (vs_old − vs_disc_old)² · (1+weight_end·done) )`,
  `weight_end=0.0`. ⇒ 100×MSE (paper Eq.16 is plain MSE; the 100 is a code scale).
- Optimizer (L207): **SGD lr=0.002, momentum=0.0**; `clip_grad_norm_(1.0)`.
- Cadence: every 20 env steps after `i>queue_len`; `queue_len=1001`, `batch_size=200`.
- ζ softening: `hindsight=10`, ramp `2/hindsight=0.2` per step.
  [VERIFIED off-by-one vs paper: the code overwrites the 10 frames before the
  terminal frame with −1.0…0.8 (terminal keeps 1.0) ⇒ 11-frame ramp −1.0→1.0.
  Paper says "last 10 timesteps −0.8,…,1.0". Same ramp slope, different span.]
- l function (L503): `ls = tanh(log2( ‖obs[:,10:12]‖ / 0.65 + 1e-8 ))`
  (uses **log2** and **0.65**; paper Eq.18 uses ln and σ_tight=0.5 — see discrepancies).
- Save gate (L561): save when `false_safe/(n_fail) < best_metric` AND
  `die_v>0.2 AND start_v<−0.1 AND turn_v<−0.1 AND i>3000`.
  - `false_safe` = fraction of failure samples with V̂≤0 (predicted safe but failed).
  - `false_reach` = fraction of reach samples with V̂>0.
  - These two are precisely the calibration metrics relevant to our hypothesis.
- Save format: `torch.save(ra_vf, .../exported/RA/<policy>_ra.pt)` (entire module).

## 7. Switching & twist search (testRA) — L318-357

- Load RA: `torch.load(.../exported/RA/<policy>_ra.pt)`.
- Load recovery: `torch.jit.load(resources/policy/recover_v4_twist.pt)` (**bundled**).
- Threshold: `recovery = (v_pred > -twist_eps)`, `twist_eps=0.05` ⇒ **V_thr=−0.05**.
  (Paper: V̂≥V_thr→recovery; code uses strict `>` at −0.05.)
- Twist search (L339-350), 10 iterations (paper says ≤5):
  - init `twist_iter = [vx, vy, wz]` (current), `requires_grad=True`.
  - `twist_ra_obs = cat[twist(vx,vy), base_lin_vel_z, base_ang_vel_xy, twist(wz),
                        obs[10:12](goal), obs[-11:](rays)]` (replaces actual twist in RA obs).
  - `loss = Σ twist_lam·(ra_value + 2·twist_eps).clip(min=0) + 0.02·(future_goal_dist²)`
    - constraint margin = **2·twist_eps = 0.1** (stricter than switch threshold −0.05).
    - `twist_lam=10`, `twist_lr=0.5`, grad clip 1.0, box clip to ±[1.5,0.3,3.0].
  - Objective: minimize future goal distance (`get_pos_integral`, τ=0.05s; matches Eq.22).
- Recovery obs (L351): `obs_rec = cat(obs[:10], twist_iter, obs[14:50])` ⇒ (m,49).
  Matches LeggedRobotRec layout [contact4,angvel3,grav3,cmd3,dofpos12,dofvel12,act12].
- `actions[where_recovery] = rec_policy(obs_rec.detach())`.

## 8. Grad / train-eval / checkpoint integrity facts

- RA training: `vs_old` has grad; `vs_new` is under `torch.no_grad()` ✓ (stop-grad target).
- testRA: no optimizer step on ra_vf; however twist search calls `loss.backward()`
  through ra_vf, so **ra_vf params accumulate `.grad` but are never updated**.
  Integrity check: assert ra_vf weights identical before/after a testRA run.
- `env.step(actions.detach())` — no grad flows into physics ✓.
- No `.eval()`/`.train()` toggling on ra_vf (no dropout/batchnorm ⇒ immaterial).
- Checkpoints: agile via rsl_rl `resume`; RA via `torch.save/load` of the module;
  recovery via `torch.jit.load`. Output RA dir: `logs/go1_pos_rough/exported/RA/`.

## 9. Dependencies for running each mode

- `--trainRA`: needs a trained agile checkpoint (`--load_run=<run>`), rolls it out,
  trains RA, saves to `exported/RA/`. `difficulty` forced to 1 (L110).
- `--testRA`: needs trained agile checkpoint + trained RA in `exported/RA/` +
  bundled recovery jit. Runs the full dual-policy switching eval.
- Neither requires training the recovery policy (bundled `recover_v4_twist.pt`).
- The `exported/` directory must exist (README: run `play.py` once to create it via
  `export_policy_as_jit`).
