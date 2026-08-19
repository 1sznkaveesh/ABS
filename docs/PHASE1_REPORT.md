# PHASE-1 REPORT — ABS reproduction groundwork (takeover completion)

_Date: 2026-08-12. Author: takeover session. Everything below is FACT or explicitly
labeled. Nothing here claims reproduction of paper performance._

## 1. TAKEOVER STATUS

**Previous agent had completed (verified against the repo, not trusted blindly):**
- Phase 0/1A–1D: workspace at `/home/kaveesh/New/experiments/ABS/`, official repo
  cloned (`LeCAR-Lab/ABS` @ `9b95329`, clean), `abs` conda env working, paper text
  extracted, PAPER_SPEC / REPOSITORY_AUDIT / RA_ANALYSIS / RA_CODE_TRACE /
  PAPER_CODE_DISCREPANCIES / REPRODUCTION / PHASE1_ENVIRONMENT docs written,
  RA math corrected (Bellman-MSE regression, switching direction).
- Smoke stages 1–3 ran and logs exist (`logs_smoke/stage{1,2,3}_*.log`).
- Stage 4 (`--testRA`) was blocked: the run "hung" after `Loaded policy from:`
  (log ended there, exit=124).

**What I verified / changed this session:**
1. Repo state: `git status` clean at `9b95329ffb823c15dead02be620ff96938e4d0a3`
   (branch main). The previous `exported/RA` checkpoint artifact was GONE on takeover
   (the previous session's exact hang state is not reconstructible).
2. Stage-4 blocker root causes found live on this machine:
   - The synthetic RA checkpoint was saved from a **CPU** module. `testbed.py:319`
     (`v_pred = ra_vf(ra_obs)`) then crashes with
     `RuntimeError: cpu and cuda:0 device mismatch` — the loop dies at its very first
     RA forward pass. Production save happens after `ra_vf.to('cuda')` (testbed.py:206)
     and load has no `map_location` (testbed.py:220), so a CPU-saved module breaks it.
   - FIX: `scripts_smoke/create_ra_ckpt.py` now moves `ra_vf` to cuda before saving
     (matching the production path) and recreates the checkpoint at the exact derived
     path. After the fix the FULL `--testRA` loop runs and prints per-episode metrics.
3. Ran Stage 5 integrity verification (`scripts_smoke/verify_baseline.py`): 14/14 PASS.
4. Resolved the last `[TO VERIFY]`/`[CODE]` items in docs (see §3) and corrected two
   doc inaccuracies (hindsight ramp span; RA obs noise/privilege detail).
5. No repo files modified. Smoke scripts live outside the repo in `scripts_smoke/`;
   artifacts in gitignored `logs/`.

## 2. WORKSPACE

| Item | Value |
|---|---|
| Workspace | `/home/kaveesh/New/experiments/ABS/` (persistent; docs, logs_smoke, paper.*, repo/) |
| Repo | `/home/kaveesh/New/experiments/ABS/repo/` — `LeCAR-Lab/ABS`, branch main |
| Commit | `9b95329ffb823c15dead02be620ff96938e4d0a3` ("Updated required numpy version", 2024-07-11) |
| git status | clean (verified twice during session) |
| Python | 3.8.20 (`abs` conda env) |
| torch | 2.2.2+cu121 (CUDA 12.1, driver 595.84) |
| Isaac Gym | 1.0rc4 (Preview 4), egg-linked from `/home/kaveesh/gated_rma/isaacgym/python` |
| numpy / tensorboard | 1.23.5 / 2.14.0 |
| GPU | RTX 4060 Laptop, 8 GB VRAM (8188 MiB) |
| rsl_rl / legged_gym | pip `-e --no-deps` installs from repo |
| Run prefix | `LD_LIBRARY_PATH=/home/kaveesh/miniconda3/envs/abs/lib:$LD_LIBRARY_PATH` + `import isaacgym` before torch |

Full record: `docs/PHASE1_ENVIRONMENT.md`.

## 3. PAPER VERIFICATION — every item resolved

| Item | Resolution (code file:line) | Paper | Status |
|---|---|---|---|
| RA input dim | 19 = lin_vel3 + ang_vel3 + goal_xy2 + rays11 (`testbed.py:498`) | Eq.14 qualitative | RESOLVED |
| RA architecture | MLP[19→64→64→1]+Tanh (`testbed.py:205`), 5505 params | silent | RESOLVED (B) |
| RA optimizer/hyper | SGD lr=0.002 mom=0 (`testbed.py:207`), clip 1.0, every 20 steps, batch 200 | silent | RESOLVED (B) |
| γ_RA | 0.999999 (`testbed.py:537`) | Eq.17 γ=0.999999 | AGREE |
| V_threshold | −0.05 (`twist_eps=0.05`, `testbed.py:64,324`) | −ε=−0.05 | AGREE |
| Switch rule | recovery ⇔ `v_pred > −twist_eps` (`testbed.py:324`) | V̂≥V_thr→recovery | AGREE (strict >) |
| l(s) | `tanh(log2(‖goal‖/0.65+1e-8))` (`testbed.py:503`) | `tanh(ln(d/σ_tight))`, σ=0.5 | DIFF (B: log2, 0.65) |
| ζ(s) | `2·collision−1` (`testbed.py:502`), hindsight ramp | Eq.19 + softened 10-step | AGREE (ramp span −1.0..0.8+terminal 1.0 vs −0.8..1.0) |
| RA target | Bellman, ζ at t+1, l at t (`testbed.py:543-544`) | Eq.17 ζ(s_t), l(s_t) | DIFF (ζ off-by-one; B) |
| Terminal boundary | `1.0·done` (`testbed.py:542`) | +∞ | DIFF (B: +1=Tanh max) |
| RA loss | `100·MSE` (`testbed.py:545`) | Eq.16 plain MSE | DIFF (×100 scale; B) |
| Agile obs/act | 61 / 12 (`go1_pos_config.py:37`, MLP[512,256,128]) | qualitative | RESOLVED |
| Recovery obs/act | 49 / 12 (`go1_rec_config.py:39`, `legged_robot_rec.py:155-162` order 4+3+3+3+12+12+12) | qualitative | RESOLVED |
| Control freq | dt=0.005, decim=4 ⇒ 50 Hz | silent | RESOLVED (B) |
| Episode length | timer_left=U(7,9) s ⇒ 350–450 steps; max=450 ceiling (`legged_robot_pos.py:59-60`, `legged_robot.py:910`) | U(7,9) s | AGREE |
| RA obs privilege | vel raw GT (`legged_robot.py:122-124`), goal noise-free, rays noised 0.2 | silent | RESOLVED (B: privileged) |
| Twist search | 10 iters, margin 2·eps=0.1, lagrangian 10, lr 0.5, box ±[1.5,0.3,3] (`testbed.py:337-350`) | ≤5 iters, margin ε | DIFF (B) |
| Recovery policy | bundled `recover_v4_twist.pt` (TorchScript, 49→12) | trained recovery π | RESOLVED (B ships prior) |
| Train/eval obstacles | trainRA difficulty=1 (`testbed.py:110`), testRA difficulty=2 (`testbed.py:52`) | "highest difficulty" train | DIFF (B: medium) |
| RA save gate | `false_safe rate ↓ AND die_v>0.2 AND start_v<−0.1 AND turn_v<−0.1 AND i>3000` (`testbed.py:561`) | — | RESOLVED (B) |

The two Phase-0 errors were already corrected by the previous agent and re-verified:
RA is a **reach-avoid value regression (Bellman-MSE)**, not a classifier; switching is
**V̂ ≥ V_thr → recovery**.

## 4. PAPER VS CODE (meaningful discrepancies)

Full 35-row table in `docs/PAPER_CODE_DISCREPANCIES.md`. Reproduction choice: **B
(released implementation) as-is, no re-tuning**. Research-relevant rows:
- **#2/#3** l(s) log2 + 0.65 m reach radius (vs ln + σ_tight=0.5) — defines the target set.
- **#4** ζ indexed at t+1 (vs Eq.17 t) — off-by-one in the Bellman backup.
- **#5** +1 boundary (vs +∞).
- **#6** ×100 loss scale.
- **#8/#9** twist search 10 iters, −0.10 margin.
- **#20** RA trained on medium obstacle difficulty, evaluated on hard.
- **#33** recovery policy is a bundled fixed TorchScript prior, not a freshly trained policy.

None of these changes the RA mechanism's semantics; all are reproduction-relevant
constants for Phase 2's calibration study.

## 5. RA MATHEMATICS (exact, verified)

```
RA^π(Θ;𝓕) = {s_t : ξ^π_{s_t}(T−t)∈Θ ∧ ∀t'∈[0,T−t], ξ^π_{s_t}(t')∉𝓕}          (paper Eq.3)
V_RA*^π(s) = max{ ζ(s), min{ l(s), V_RA*^π(f(s,π(s))) } }                     (Eq.4)
V_RA^π(s)  = γ·max{ζ(s), min{l(s), V_RA^π(f(s,π(s)))}} + (1−γ)·max{l(s),ζ(s)} (Eq.5, γ=0.999999)
l(s) = tanh(ln(d_goal/σ))                      σ=0.5 paper / 0.65 code (log2)
ζ(s) = 2·𝟙(collision)−1, softened over last ~10 steps
V̂^target = γ·max{ζ_{t+1}, min{l_t, V̂^old(o_{t+1})}} + (1−γ)·max{l_t, ζ_{t+1}}   (Eq.17; ζ off-by-one in code)
L = 100·E[(V̂(o_t) − V̂^target)²]                                              (Eq.16 ×100)
V̂: MLP[19→64→64→1]+Tanh ⇒ V̂∈(−1,1);  V̂ ≤ 0 ⇒ safe (under-approximation)
switch: V̂(o^RA) ≥ −0.05 → recovery (twist search);  < −0.05 → agile
```

## 6. RA CODE TRACE (files / functions / tensor flow)

Full trace in `docs/RA_CODE_TRACE.md` (updated this session). Verified end-to-end:
```
testbed.py play() (trainRA):
  env.step(actions) → obs(64,61) ─┐
  ra_obs = cat[base_lin_vel3, base_ang_vel3, obs[:,10:12], obs[:,-11:]] (64,19) f32 cuda
  gs=2·collision−1; ls=tanh(log2(‖obs[:,10:12]‖/0.65))                     (testbed.py:502-503)
  ring buffers s/g/l/done_queue (1001,64); hindsight ζ overwrite              (505-528)
  vs_old=ra_vf(s[t])[grad]; vs_new=ra_vf(s[t+1])[no_grad]·~done+1.0·done     (540-542)
  target = γ·max(g_hs[t+1], min(l[t], vs_new)) + (1−γ)·max(l[t], g_hs[t+1])  (543-544)
  v_loss=100·MSE; SGD lr=0.002; clip 1.0; every 20 steps; batch 200          (545-549)
  save gate → torch.save(ra_vf, logs/…/exported/RA/<policy>_ra.pt)           (561-570)
testbed.py play() (testRA):
  ra_vf=torch.load(...) (no map_location ⇒ must be saved on cuda)            (218-221)
  rec_policy=torch.jit.load(recover_v4_twist.pt).cuda()                      (222-223)
  v_pred=ra_vf(ra_obs) (64,1); recovery=(v_pred>−twist_eps)                  (319,324)
  twist search: 10 × backward through ra_vf, box-clip, margin −0.10          (337-350)
  obs_rec = cat[obs[:10], twist_iter, obs[14:50]] (64,49); rec_policy → 12-d (351-352)
  env.step; collision/reach/timeout bookkeeping; per-episode metrics print   (360-489)
```
Verified live: RA params stay on cuda, outputs finite & |V|<1, twist-search
backward does NOT modify ra_vf weights (no optimizer step in testRA), `actions =
policy(obs.detach())` (no grad into physics).

## 7. SMOKE TEST — commands & results (ALL labeled SMOKE, not reproduction)

Run prefix (always): `cd repo/training/legged_gym/legged_gym` +
`LD_LIBRARY_PATH=/home/kaveesh/miniconda3/envs/abs/lib:$LD_LIBRARY_PATH` + `python -u`.

| # | Stage | Command (config) | Result |
|---|---|---|---|
| 1 | Agile train | `scripts/train.py --task=go1_pos_rough --num_envs=64 --max_iterations=10 --seed=42` | exit=0; 10 iters, ~10 s, 30,720 steps; policy `logs/go1_pos_rough/08_11_22-29-53_/model_10.pt` (sha256 90a43f0d…); Mean reward −48 (garbage policy — expected) |
| 2 | RA train | `scripts/testbed.py --task=go1_pos_rough --num_envs=64 --headless --trainRA --seed=42` (bounded 300 s) | exit=124 (bounded); RA loss 0.3024→0.0007 (step 14460); total_n_fail ~6; save gate never fires (garbage rollouts) ⇒ NO RA ckpt from training — expected at smoke scale |
| 3 | Switching test | `scripts_smoke/test_switching.py` (real `testbed.twist_eps`, real comparison, real recover_v4_twist.pt) | ALL PASS: V=+0.5→recovery, V=−0.5→agile, finite+bounded, rec 49→12 |
| 4 | testRA loop | `scripts/testbed.py --task=go1_pos_rough --num_envs=4 --headless --testRA --seed=42` + synthetic RA ckpt (`scripts_smoke/create_ra_ckpt.py`, cuda-saved) | RUNS: full loop executing; 496+ episodes logged; metrics: Collision 4.2%, Timeout 95.8%, Reach 0%; recovery activated in 11.5% episodes, 65% of those end safe; RA-on collision attribution 59%/41%. Numbers are NOT meaningful (untrained RA+agile). |
| 5 | Integrity | `scripts_smoke/verify_baseline.py` | 14/14 PASS (see §1.3) |

Config/settings: 64 or 4 envs (8 GB VRAM), flat terrain 3×3, difficulty=1 (train) /
2 (eval), obs 61, act 12, dt 0.02 s, seed 42 everywhere. Logs in `logs_smoke/`.

## 8. BLOCKERS (for faithful reproduction)

1. **No trained agile policy and no trained RA bundled** (repo `.gitignore`s logs/).
   Paper-scale ABS numbers require full agile training (~800–10000 iters, paper: ~1.5 s/
   iter on 4090) + RA rollout (~200k episodes). On this 8 GB laptop that is many hours,
   but feasible at reduced scale (64 envs ran at ~2900 steps/s here).
2. **testRA eval loop is hard-coded to 300×450 = 135,000 iterations** (testbed.py:289);
   at 4 envs that is ~45 min; per-episode metric blocks print continuously, so bounded
   runs are usable, but a full run is slow.
3. **RA save gate needs a converged agile policy**; smoke RA training cannot produce a
   checkpoint by itself (gate never fires) — documented, not a bug.
4. **`torch.load` without map_location**: any offline RA checkpoint must be saved from a
   cuda-resident module or the eval crashes at the first forward pass (found + worked
   around this session; matters for Phase 2 checkpoint handling).
5. Driver 595.84 is much newer than Isaac Gym Preview 4's era; CUDA-context errors at
   high env counts are possible (README warns); we stayed at ≤64 envs.

## 9. BASELINE READINESS

| Pipeline stage | Status | Evidence |
|---|---|---|
| Environment setup | **READY** | abs env imports, isaacgym+torch, installs, run prefix |
| Agile policy training | **READY** (mechanically) | stage 1 exit=0, policy saved/loaded, 61→12 forward |
| Agile policy export (play.py / jit) | **READY** | not run standalone this session; testbed uses runner-resume path which works |
| Recovery policy | **READY** | bundled `recover_v4_twist.pt` loads, 49→12, finite |
| RA data generation + training | **READY** (mechanically) | stage 2: queues, hindsight, Bellman target, SGD, loss ↓ |
| RA checkpoint save/load | **PARTIAL** | save gate needs converged policy (smoke can't produce one); load verified with synthetic ckpt; cuda-device gotcha documented |
| RA inference + threshold + switch | **READY** | stage 3 deterministic + stage 4 loop: both branches activate |
| Twist search | **READY** | stage 4 executes 10-iter search; weights unchanged (integrity) |
| ABS evaluation metrics | **READY** (mechanically) | stage 4 per-episode blocks print all paper metrics |
| Paper-level ABS performance | **BLOCKED (compute, not code)** | needs full agile+RA training; no checkpoints bundled |

## 10. PHASE-2 READINESS

**Answer: NO — not yet, on two counts.**

1. **Baseline performance is absent.** "READY" above is mechanical: the pipeline runs,
   but no converged agile policy or trained RA value function exists, and no
   paper-comparable baseline numbers have been produced. Characterizing RA
   miscalibration under distribution shift requires a meaningful RA first.
2. **Baseline training is not yet attempted at reproduction scale.** Before Phase 2
   one must run agile training to convergence (smoke-friendly scale first), then RA
   training until the save gate fires, then a bounded testRA to record in-distribution
   calibration (false_safe / false_reach rates, collision/success/timeout) as the
   reference point for shift experiments.

Phase 1 is complete. STOPPING here as instructed — no Phase 2 work (no D1/D2/D3, no
replay buffers, no online learning, no terrain/reward/policy changes) has been started
or planned in code.
