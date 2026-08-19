# VENDOR.md — Vendored canonical ABS material

## Provenance

| Field | Value |
|---|---|
| Upstream repository | `https://github.com/LeCAR-Lab/ABS` |
| Upstream commit | `9b95329ffb823c15dead02be620ff96938e4d0a3` (branch `main`, clean checkout) |
| Upstream license | **CC BY-NC 4.0** (see `training/legged_gym/LICENSE`, `training/rsl_rl/LICENSE`, `deployment/src/LICENSE`) |
| Vendor date | 2026-08-19 |
| Vendored by | this archive (ABS-GitHub-Archive), from the local research checkout of the upstream repo |

The vendored material is the **unmodified** upstream source as tracked at the
recorded commit. The upstream `.git` metadata is not included.

## What is vendored

- `README.md`, `images/` — upstream readme and figures.
- `training/legged_gym/` — legged_gym framework: `setup.py`, `README.md`,
  `LICENSE`, `.gitignore`, `.gitattributes`, `licenses/` (dependency licenses),
  `legged_gym/` source, `resources/{policy, objects, actuator_nets}`.
- `training/rsl_rl/` — forked rsl_rl (PPO / PPO-Lagrangian): `setup.py`,
  `README.md`, `LICENSE`, `.gitignore`, `licenses/`, `rsl_rl/` source.
- `deployment/` — real-robot deployment: `src/` (C++ SDK wrapper, ROS, ZED,
  ONNX converter, python wrapper incl. third-party pybind11), `3dprints/`.
- `logs/go1_pos_rough/exported/` — **NOT upstream.** These are this project's own
  exported artifacts (canonical reach-avoid checkpoints and adaptation manifests),
  placed under the vendor tree to keep checkpoint paths identical to the research
  workspace. See `docs/DATA_AND_ARTIFACT_MANIFEST.md` for their provenance.

## Explicitly excluded from the vendor tree (upstream files)

| Path | Reason |
|---|---|
| `training/legged_gym/resources/robots/` (111 MB) | Robot URDF/MESH assets; large. Re-obtainable from the upstream repository (committed there). |
| `.github/` (legged_gym) | GitHub CI metadata; not needed for reproduction. |
| `training/rsl_rl/rsl_rl.egg-info/` | Generated build metadata. |
| upstream `.git/` | VCS internals; the checkout is clean at `9b95329` and can be re-cloned to verify. |

## Verification against the upstream commit

Performed 2026-08-19 at vendor time:

- `legged_gym`: all upstream-tracked files (excluding `resources/robots`,
  `logs/`, `.github/`) are present in the vendor tree and **byte-identical**
  (`cmp` over every file, zero diffs). No vendored file is absent from the
  upstream tree.
- `rsl_rl`: all upstream-tracked files (excluding `*.egg-info`) present and
  byte-identical.
- `deployment`: every file in the upstream `deployment/` tree present and
  byte-identical (only local `__pycache__` junk excluded).

Reproduce the check:

```bash
cd <upstream-clone> && git checkout 9b95329ffb823c15dead02be620ff96938e4d0a3
diff -r <upstream-clone>/training/legged_gym/legged_gym vendor/training/legged_gym/legged_gym
```

## Licensing

The vendored ABS code is licensed by its authors under CC BY-NC 4.0. Vendoring
does not change authorship or license; this archive is a research/characterization
record built on that codebase. See the archive README, section "Licensing and
attribution", and the upstream LICENSE files.