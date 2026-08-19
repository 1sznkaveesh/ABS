# Baseline Checkpoint & Data Audit

Date: 2026-08-12
Repo: `LeCAR-Lab/ABS` @ `9b95329` (main, full git history: 16 commits, no tags, no releases)
Purpose: Step 1 of the ABS baseline acquisition process — locate, verify, and classify every
candidate checkpoint / dataset source before any training or evaluation.

## Summary verdicts

| Asset | Needed for | Status | Source |
|---|---|---|---|
| Agile policy ckpt (trained) | baseline agile `\pi_a` | **UNAVAILABLE** | none found anywhere |
| RA policy ckpt (trained) | baseline RA `\hat{f}` | **UNAVAILABLE** | none found anywhere |
| Recovery policies (4) | system-level "safe mode" | **AVAILABLE** | bundled in repo `resources/policy/` |
| RA trajectory dataset | RA training data | **UNAVAILABLE** | none committed; must regenerate |
| Actuator net (LSTM) | anydrive torque model | **AVAILABLE** | bundled `resources/actuator_nets/` |

Conclusion: no pretrained agile/RA checkpoints exist publicly; the baseline agile policy and
RA estimator must be trained from scratch. Recovery policies and the actuator net are
bundled and usable as-is.

## Sources checked

### 1. Repository (git history, full 16 commits)
- `git fetch --unshallow`: originally a 1-commit shallow clone; now full history.
- `git tag` → none. `git ls-remote --tags origin` → none. `git ls-remote --heads origin` → main only.
  GitHub API `releases` and `tags` endpoints → empty arrays.
- All files ever added/deleted across the full history (`git log --all --diff-filter=AD --name-only`):
  only `.pt` files ever tracked are the four recovery policies and the actuator net:

  | File | Size (B) | Content |
  |---|---|---|
  | `training/legged_gym/resources/policy/recover_v1_back.pt` | 771,006 | recovery "Back" (used for back-fall) |
  | `training/legged_gym/resources/policy/recover_v2_twist.pt` | 777,150 | recovery twist variant |
  | `training/legged_gym/resources/policy/recover_v3_twist.pt` | 777,150 | recovery twist variant |
  | `training/legged_gym/resources/policy/recover_v4_twist.pt` | 777,150 | recovery twist variant (used by `testbed.py`) |
  | `training/legged_gym/resources/actuator_nets/anydrive_v3_lstm.pt` | 13,537 | LSTM torque actuator model |

- No checkpoint files, `.pth`, `.pt`, `.ckpt` for agile/RA inside git objects (`git rev-list --objects --all` scan).
- No dataset directories anywhere: no `depth_data/`, `traj/`, `dataset/`, `data/` (excluding `resources/` assets and `logs/` run artifacts I generated).
- `.gitignore` exists but is empty (no `logs/` exclusion) — logs I generated got committed to the repo was NOT the case; repo stayed clean. (Noted for reproducibility: keep checkpoints OUT of git, or add `.gitignore` rules.)  *Verify: repo is currently clean; `logs/` under repo were created by captures, uncommitted.*

### 2. Project homepage
- `https://agile-but-safe.github.io/` — project page, code links only, no trained-model downloads.
- README of the repo: no pretrained model links, no dataset links; only mentions
  `resources/policy/recover_v{1..4}_*.pt` and the onnx conversion pipeline.

### 3. Web search
- Queries for ABS trained checkpoints / go1 pos policy / recovery policy downloads.
- Results: only the repo, the project page, and paper-related discussions; no model weights,
  no dataset hosting, no release artifacts.

### 4. CPU/GPU provenance verification (bundled assets)
- Recovery policy files verified loadable by `torch.load(..., weights_only=False)` (in-RAM smoke).
  They are legacy-format `OrderedDict` state dicts for the recovery MLP (obs 49 → act 12).
- Actuator net `anydrive_v3_lstm.pt` loads as the LSTM state dict used by `envs/base/actuator_nets.py`
  (`load_anydrive_from_file`). Requires `resources/actuator_nets/tracked_joint_5.csv` for joint name
  ordering; that CSV **is present** in `resources/actuator_nets/`.
- RA estimator format: NOT bundled. RA is a separate `ERActor` MLP (obs 19 → 1) trained by
  `scripts/train.py --trainRA`; no pretrained weights exist, only the ones I produced in smoke
  phase (`logs/go1_pos_rough/exported/RA/08_11_22-29-53_model_10_ra.pt`, smoke-only, NOT baseline).

## Implications for baseline plan
1. Agile policy: train from scratch at paper scale (1280 envs) — feasibility probe showed it fits
   on the 8 GB GPU (see `BASELINE_TRAINING_PLAN.md`, feasibility section).
2. RA estimator: the trajectory dataset must be generated from JB + agile rollouts
   (`commands` capture + `testRA` loop), train `ERActor`, and eval on held-out (D_validation / D_test).
3. Recovery policies: use bundled ones unchanged for "safe mode" components — no retraining needed.
4. Any asset classified UNAVAILABLE must be regenerated; do not silently substitute smoke checkpoints
   (smoke `model_10.pt`, `*_ra.pt` are pipeline-validation only).

## Provenance classification legend
- **AVAILABLE**: present, verifiable, usable as-is.
- **UNAVAILABLE**: does not exist in repo, git history, homepage, or web; must be (re)generated.
- **UNVERIFIED**: found but integrity/behavior not yet confirmed (none in this audit; bundled assets verified).
- **INCOMPATIBLE**: exists but not usable for this baseline (none).