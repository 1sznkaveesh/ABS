# PHASE 1A — Environment & Workspace Record

_Recorded: 2026-08-11. This is the authoritative environment snapshot for the ABS
reproduction. Do NOT "fix" dependency versions by upgrading; deviations from the
README are listed explicitly below._

## 1. Persistent workspace

| Item | Value |
|---|---|
| Workspace root | `/home/kaveesh/New/experiments/ABS/` |
| Source repo (official) | `/home/kaveesh/New/experiments/ABS/repo/` |
| Docs | `/home/kaveesh/New/experiments/ABS/docs/` |
| Paper HTML | `/home/kaveesh/New/experiments/ABS/paper.html` (arXiv 2401.17583v3) |
| Paper PDF | `/home/kaveesh/New/experiments/ABS/paper.pdf` |

> NOTE: The earlier `/tmp/ABS_PROJECT/` workspace was on an ephemeral sandbox
> layer that was wiped. Everything now lives under the persistent
> `/home/kaveesh/New/experiments/ABS/` path. Do not rely on `/tmp`.

## 2. Repository identity & state

| Item | Value |
|---|---|
| Canonical repo | **`LeCAR-Lab/ABS`** (official implementation) |
| Original repo | `TairanHe/ABS` — **now HTTP 404** (deleted/private). README still cites the old link. |
| Remote origin | `https://github.com/LeCAR-Lab/ABS.git` |
| Branch | `main` (tracking `origin/main`) |
| HEAD commit | `9b95329ffb823c15dead02be620ff96938e4d0a3` |
| Commit date/author | 2024-07-11, Tairan He, "Updated required numpy version" |
| `git status` | **clean** (no uncommitted source changes) |
| License | CC BY-NC 4.0 (+ inherited legged_gym/RSL-RL licenses) |

The repo moved from `TairanHe/ABS` to `LeCAR-Lab/ABS`. Both have the same
description "[RSS 2024] Agile But Safe...". `LeCAR-Lab` is the authors' CMU lab
org; the README inside states "Official Implementation". Treat `LeCAR-Lab/ABS`
as the authoritative released implementation (Option B in the A/B/C framing).

## 3. OS / hardware

| Item | Value |
|---|---|
| OS | Linux Mint 21.3 (Virginia) |
| Kernel | 6.8.0-136-generic (x86_64) |
| Host | Kaveesh-OMEN |
| GPU | NVIDIA GeForce **RTX 4060 Laptop GPU** |
| VRAM | **8188 MiB (~8 GB)** |
| Driver | 595.84 (supports up to CUDA 13.2) |
| Disk free on `/` | ~52 GB (of 190 GB) |

## 4. Python / runtime

| Item | Value |
|---|---|
| Conda root | `/home/kaveesh/miniconda3` |
| **ABS env (used for everything)** | `abs` (a clone of `gated_rma`) |
| Python (abs env) | 3.8.20 |
| PyTorch (abs env) | **2.2.2+cu121** (`torch.version.cuda` = 12.1), CUDA available = True |
| Isaac Gym | **1.0rc4 = Preview 4**, editable (egg-link) |
| Isaac Gym source path | `/home/kaveesh/gated_rma/isaacgym/python` (egg-link target) |
| numpy | 1.23.5 |
| tensorboard | 2.14.0 |
| matplotlib | 3.7.5 |
| scipy | 1.10.1 |
| setuptools | 75.1.0 |

## 5. ABS-specific packages installed into `abs` env

Installed with `pip install -e <pkg> --no-deps` (to avoid pip pulling a
conflicting `rsl-rl`/`isaacgym` from PyPI):

| Package | Location |
|---|---|
| `rsl_rl` (ABS fork, v1.0.2) | `repo/training/rsl_rl` |
| `legged_gym` (ABS fork, v1.0.0) | `repo/training/legged_gym` |

Both import successfully in the `abs` env.

## 6. Critical runtime requirements (verified)

1. **Import order**: `import isaacgym` MUST come before `import torch`.
   Importing torch first raises
   `ImportError: PyTorch was imported before isaacgym modules.`
2. **`LD_LIBRARY_PATH`**: must include the conda env `lib/` dir, else
   `ImportError: libpython3.8.so.1.0: cannot open shared object file`.
   Use: `export LD_LIBRARY_PATH=/home/kaveesh/miniconda3/envs/abs/lib:$LD_LIBRARY_PATH`
3. Canonical run prefix:
   ```
   LD_LIBRARY_PATH=/home/kaveesh/miniconda3/envs/abs/lib:$LD_LIBRARY_PATH \
   /home/kaveesh/miniconda3/envs/abs/bin/python <script>
   ```

## 7. Deviations from README-recommended versions (documented, NOT changed)

| Package | README suggests | abs env has | Status |
|---|---|---|---|
| torch | 2.0.1 (cu116) | 2.2.2+cu121 | Deviation; CUDA verified working. Keep unless a failure forces otherwise. |
| numpy | ==1.21 (must be >1.20,<1.24) | 1.23.5 | Within the stated constraint. Keep. |
| setuptools | ==59.5.0 | 75.1.0 | Deviation. `pip install -e` succeeded with a legacy-develop warning. Watch for build issues; do NOT downgrade preemptively. |
| python | 3.8 | 3.8.20 | Match. |
| Isaac Gym | Preview 4 | 1.0rc4 (Preview 4) | Match. |

## 8. Known compatibility problems / risks

- **8 GB VRAM**: README's paper-scale RA training uses `--num_envs=1000 --headless`.
  This will NOT fit; smoke tests must use far fewer envs (see REPRODUCTION.md).
- **Driver 595.84 is far newer than Isaac Gym Preview 4's era (2022).** The
  `gated_rma` env already ran Isaac Gym on this machine, so it is empirically
  workable, but CUDA-context errors at high env counts are possible
  (README itself warns about this). Reduce `num_envs` if seen.
- No trained policy checkpoints are bundled (see REPOSITORY_AUDIT.md):
  agile, recovery, and RA must all be trained from scratch.
