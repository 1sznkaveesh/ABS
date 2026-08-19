# PAPER_CODE_DISCREPANCIES.md — Paper (A) vs Released Code (B)

_We are reproducing **(B) the authors' released implementation** as the primary
baseline, and using the paper (A) to interpret intent. Where A and B disagree,
B is used for reproduction (it is what produced the released behavior), and the
difference is logged here. Do NOT silently mix A/B._

| # | Component | Paper (A) | Code (B) | Diff? | Used for reproduction |
|---|---|---|---|---|---|
| 1 | RA net architecture | Not specified | MLP 19→64→64→1 + Tanh (`testbed.py:205`) | Paper silent | **B** |
| 2 | RA target fn l(s) | `tanh(ln(d_goal/σ_tight))`, σ_tight=0.5 (Eq.18) | `tanh(log2(d_goal/0.65))` (`testbed.py:503`) | log base + radius | **B** |
| 3 | RA "reach" radius | σ_tight = 0.5 m | 0.65 m (also eval `where_reach` <0.65) | 0.5 vs 0.65 | **B** |
| 4 | Bellman target indexing | ζ(s_t), l(s_t) (Eq.17) | ζ at t+1 (g_hs_queue), l at t (`testbed.py:543`) | off-by-one in ζ | **B** |
| 5 | Terminal boundary V̂(o_{T+1}) | +∞ | +1.0 (Tanh max) | +∞ vs +1 | **B** |
| 6 | RA loss | plain MSE (Eq.16) | 100 × MSE (`testbed.py:545`) | ×100 scale | **B** |
| 7 | RA optimizer | Not specified | SGD lr=0.002, momentum=0 (`testbed.py:207`) | Paper silent | **B** |
| 8 | Twist-search steps | ≤5 (Sec V-C) | 10 iterations (`testbed.py:339`) | 5 vs 10 | **B** |
| 9 | Twist constraint margin | V̂ < V_threshold (−0.05) (Eq.21) | V̂ < −2·twist_eps = −0.10 (`testbed.py:343`) | stricter in code | **B** |
| 10 | Switch inequality | V̂ ≥ V_thr → recovery | `v_pred > −twist_eps` (strict >) | ≥ vs > (measure-zero) | **B** |
| 11 | γ_RA | 0.999999 | 0.999999 (`testbed.py:537`) | none | A=B |
| 12 | V_threshold | −0.05 | −0.05 (twist_eps=0.05, `testbed.py:64,324`) | none | A=B |
| 13 | RA input v,ω | base twists | **raw ground-truth** base vel (privileged, no noise); goal x,y noise-free; only the 11-ray block inherits obs noise (0.2) | Paper silent on privilege | **B** |
| 14 | # rays | 11 in [−π/4,π/4] | 11 (θ_step=π/20, `go1_pos_config.py:142-144`) | none | A=B |
| 15 | Ray representation | log ray distances | log2(ray)·1.0 (`legged_robot_pos.py:248`) | none | A=B |
| 16 | Agile obs dim | listed qualitatively | 61 (`go1_pos_config.py:37`) | paper silent on dim | **B** |
| 17 | Recovery obs dim | listed qualitatively | 49 (`go1_rec_config.py:39`) | paper silent on dim | **B** |
| 18 | Agile num_envs | 1280 | 1280 (`go1_pos_config.py:38`) | none | A=B |
| 19 | Recovery num_envs | not stated | 4096 (`go1_rec_config.py:40`) | paper silent | **B** |
| 20 | RA-train obstacle difficulty | "highest difficulty level" | `difficulty=1` (medium) when trainRA (`testbed.py:110`); eval uses 2 (hard) | highest vs medium | **B** (flag) |
| 21 | Control frequency | not stated | dt=0.005, decimation=4 ⇒ 50 Hz | paper silent | **B** |
| 22 | Episode length (agile) | U(7,9) s | timer_left = U(7,9) s ⇒ 350–450 steps per reset; max_episode_length=450 is a ceiling | none | A=B |
| 23 | Agile reward weights | Eq.9 (60,60,30,−10,10,−20) | scales 60,60,30,−10,10,−20 (`go1_pos_config.py:186-207`) | none | A=B |
| 24 | Collision penalty | −100 | −100 (collision/feet/termination) | none | A=B |
| 25 | σ_soft/σ_tight/σ_heading | 2.0 / 0.5 / 1.0 | 2.0 / 0.5 / 1.0 (`go1_pos_config.py:212-214`) | none | A=B |
| 26 | v_max (agile term) | 4.5 | /4.5 (`legged_robot_pos.py:324`) | none | A=B |
| 27 | Recovery reward weights | Eq.23 (10,−0.5,5,−0.1) | walkback10,yawrate−0.5,alive5,posture−0.1 (`go1_rec_config.py:157-160`) | none | A=B |
| 28 | Recovery DR | ep 2s, roll/pitch±π/6, vx U(−0.5,5.5), ω U(−1,1), cmds ±1.5/±0.3/±3 | identical (`go1_rec_config.py:84-110`) | none | A=B |
| 29 | Actor/Critic hidden | [512,256,128] | [512,256,128] (`legged_robot_config.py:212-213`) | none | A=B |
| 30 | steps/iter (agile/rec) | 48 / 24 | 48 / 24 (`legged_robot_config.py:238`, `go1_rec_config.py:177`) | none | A=B |
| 31 | entropy coef | 0.003 | 0.003 (go1 cfgs override default 0.01) | none | A=B |
| 32 | PPO lr/gamma/lam | "same as [55]" | 1e-3 / 0.99 / 0.95 (`legged_robot_config.py:228-231`) | none | A=B |
| 33 | Recovery policy at test | trained recovery policy | **bundled** `recover_v4_twist.pt` TorchScript (`testbed.py:222`) | code ships a fixed policy | **B** |
| 34 | RA dataset size | 200k episodes | governed by `--num_envs`×rollout steps (no fixed 200k constant) | paper is a recipe, code is streaming | **B** |
| 35 | Domain randomization | Table II | `go1_pos_config.py:104-134` + noise scales | broadly consistent | **B** |

## Interpretation

- The RA **math (Bellman structure, γ, threshold, softened ζ, l/ζ roles) is
  faithfully implemented**; the differences are implementation-level constants
  (log base, reach radius 0.65, ×100 loss scale, +1 boundary, SGD, 10 twist iters,
  stricter twist margin) that the paper either omits or rounds.
- The most research-relevant discrepancies for our hypothesis are **#2/#3** (target-set
  definition), **#4** (ζ indexing), and **#20** (RA trained on medium obstacle density,
  evaluated on hard) — these define the exact "offline RA" we will study.
- For reproduction we run **B exactly as released** (no re-tuning), and cite A for
  the intended meaning.
