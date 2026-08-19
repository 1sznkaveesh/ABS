# RA (Reach-Avoid Value Network + Recovery) — Readiness Audit

Repo commit `9b95329ffb823c15dead02be620ff96938e4d0a3` (frozen baseline commit, unchanged).
Audit date: 2026-08-13. Scope: `legged_gym/scripts/testbed.py` RA modules vs paper (Agile But Safe, arXiv), Sec. V.

## Terminology
"RA" in this repository/paper = **Reach-Avoid value network** (safety indicator + recovery guidance),
NOT RMA-style "rapid adaptation" of the policy itself. The frozen agile policy is never updated by RA
training; RA is an auxiliary safety layer trained on top of it.

## Current implementation status
- `testbed.py play()` contains the full RA pipeline: value-network training (`--trainRA`), value-guided
  recovery (`--testRA`), twist-gradient optimization, hindsight relabeling, auto-save of best value net.
- RA value net: `nn.Sequential(Linear(19,64), ReLU, Linear(64,64), ReLU, Linear(64,1), Tanh)`, SGD lr=0.002.
- Recovery policy: pretrained JIT `resources/policy/recover_v4_twist.pt` (in_dim 49 verified) — provided, frozen.
- RA obs (19): base lin_vel(3), base ang_vel(3), goal pos in robot frame(2), 11 ray distances(log2).
- Checkpoint: `logs/<task>/exported/RA/<run><model>_ra.pt` (whole-module torch.save/load), named by policy path.

## Paper correspondence
| Paper (Sec. V) | Implementation | Verdict |
|---|---|---|
| o_RA = [v; ω; G^c_xy; R] (eq.14) | 19-dim concat as above | MATCH |
| V̂ ≈ V_RA^π (eq.15), policy-conditioned | trained on policy rollouts, frozen policy | MATCH |
| L = 1/T Σ (V̂ − V̂^target)² (eq.16) | 100·MSE with target = γ·max{ζ, min{l, V̂_old}} + (1−γ)·max{l, ζ} | MATCH (γ=0.999999) |
| Hindsight-softened ζ, last 10 steps −0.8..1.0 | hindsight=10, span relabel with 2/10 slope | MATCH |
| V_threshold = −0.05 | twist_eps=0.05, recover when v_pred > −0.05 | MATCH |
| Recovery twist via V̂ gradient (eq.21) | 10 iters grad descent on twist, lr 0.5, clip 1.0 | MATCH |
| Data: rollout of agile policy | online queue (1001 steps), update every 20 steps | DEVIATION (online vs paper's offline 200k-episode collection; same loss/targets) |
| Obstacles "highest difficulty" for RA data | train_ra forces difficulty=1 (init_obst_xy[1]) | DEVIATION (mild; distribution for RA data is normal not hard) |
| Friction domain rand during RA training | friction_range=[−0.2,−0.2] → μ = 0.6 fixed (slippery) | MATCH (distribution shift in training data) |

## Verified interfaces (by code reading)
- Obs flow: env obs(50-dim) → ra_obs(19) at `testbed.py:498` → ra_vf → scalar in [−1,1].
- Recovery gating: `recovery = (v_pred > −twist_eps) & ~collision` → twist optimization → `rec_policy(obs_rec)` (49-dim).
- Frozen policy: `actions = policy(obs.detach())`; RA optimizer ONLY touches `ra_vf.parameters()`.
- Checkpoint separation: RA saved under `exported/RA/`; baseline run dirs untouched (verified: no writes to run dir).
- Saving: auto-save when false-safe rate improves AND die_v>0.2, start_v<−0.1, turn_v<−0.1, i>3000.

## Known discrepancies / risks (to monitor during sanity run)
1. Online TD (every 20 steps) vs paper's offline dataset — accept as repo's official procedure.
2. RA training difficulty=1 (not hard) — accept as official; obstacles resampled every 1000 steps during training.
3. test_ra alters env slightly vs baseline evals: object mass 0.4→0.415, timer_minus 2.0→0.0 (paper's choice
   "slightly compensate for noise"). For A/B validity, the control run must use IDENTICAL test_ra env conditions.
4. `input()` prompt on existing RA file (testbed.py:213) — must pipe "n" in headless runs.
5. Stale `exported/RA/08_11_22-29-53_model_10_ra.pt` from an old run — NOT ours, never load (named by policy path, so unreachable from our run names).
6. train_ra obstacle sampling differs from test (uniform vs sample_obstacle_test) — as designed.

## Required changes before training
NONE to repo code. External wrappers only:
- Pre-flight probe (scripts_smoke/ra_probe.py): grad flow, param freeze, dims, update norms, output range.
- Seeded test harness reuses scripts_smoke/eval_seed_run.py + `--testRA` flag (get_args already supports it).
- RA-disabled control: identical test_ra env but ra_vf that never triggers recovery (constant −1 output),
  to isolate env-condition differences from RA behavior.

## Verdict
Implementation matches the paper's RA method on all core mechanisms; two deviations are the repo's official
procedure (online TD, difficulty-1 data). READY for a controlled sanity experiment (no code changes needed).
