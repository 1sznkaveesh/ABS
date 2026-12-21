# GITHUB_ARCHIVE_AUDIT.md

Full inventory + A/B/C classification of the ABS project working directory, produced
before any curation. **Nothing has been deleted, moved, or renamed yet.** The working
research directory remains the source of truth; this audit decides what the public
GitHub archive will contain.

Strategy: **clean research archive with preserved failure pathway** — failed
experiments are documented (never hidden), raw data stays local (never dumped into
Git), historical results are preserved verbatim (never rewritten).

Audit date: 2026-08-19.

---

## 0. Top-level size map

| Path | Size | Nature |
|---|---|---|
| `data_s5_diag/` | 49 G | raw rollout/evl tensors (seed-0 corpus) |
| `data_s1_diag/` | 15 G | raw rollout/evl tensors (seed-1 replication corpus) |
| `logs_smoke/` | 960 M | run logs + one provenance record |
| `repo/` | 580 M | canonical ABS upstream (code + training logs + exported checkpoints) |
| `runlogs/` | 119 M | seed-0 experiment run logs |
| `paper.pdf/html/txt` | 11 M | the ABS paper (RSS 2024, arXiv 2401.17583) |
| `docs/` | 1.2 M | all project documentation |
| `scripts_smoke/` | 624 K | all experiment source code |
| `RESUME_STATE.md` | 8 K | mid-abort handoff state doc |
| **Total** | **~65 G** | of which the curated archive is a few MB |

---

## 1. Classification

Legend: **A = MUST COMMIT** · **B = COMMIT SELECTIVELY** · **C = DO NOT COMMIT**

### A — MUST COMMIT (reproduction + documentation + provenance)

| Item | Why included | Stage |
|---|---|---|
| `docs/*.md` | Complete scientific record: specs, results, failure postmortems, professor package, replication, verdict | all stages |
| `docs/s5_diag_*.png`, `docs/s5_stratification.png` | Validated diagnostic figures referenced by results docs | distribution-shift stage |
| `scripts_smoke/*.py`, `*.sh` | All experiment source (adaptation, replays, evals, diag, fit, gates, health check, tests). **This is the actual scientific code of the project.** | all stages |
| `scripts_smoke/test_*.py` | Unit tests validating switching/fit behavior | all stages |
| `logs_smoke/repl_s1_provenance.txt` | Chronological, SHA-pinned provenance of the entire seed-1 replication (OOM events, recoveries, all artifact SHAs) | replication |
| `RESUME_STATE.md` | Documents a mid-experiment abort and the resume contract — part of the honest failure pathway | target-formulation |
| `repo/README.md`, `repo/training/legged_gym/README.md` | Upstream canonical documentation | upstream |
| `repo/training/legged_gym/setup.py`, `LICENSE`, `.gitignore` | Upstream metadata | upstream |
| `repo/training/legged_gym/legged_gym/**/*.py` | Canonical ABS training framework source (31 py files) | upstream |
| `repo/training/rsl_rl/**/*.py` | Canonical forked rsl_rl (PPO/PPO-Lagrangian) source | upstream |
| `repo/deployment/src/**`, `repo/deployment/3dprints/*.STL` | Canonical real-robot deployment code + prints | upstream |
| `repo/images/*.png` | Upstream system overview figures | upstream |
| `paper.pdf`, `paper.html`, `paper_text.txt` | The paper the project reproduces and interrogates | reference |
| `docs/REPRODUCTION.md` (rewritten) | Honest reproduction path (what runs from repo vs requires upstream/large artifacts) | all |

### B — COMMIT SELECTIVELY (small, informative, reproducible)

| Item | What to keep | Why |
|---|---|---|
| `logs_smoke/*.log` (156 files, 960 M) | Keep a **small representative set** (~15–25 logs, each ≤ ~2 M): baseline train logs (1/seed), round logs for seed-1 (r1/r2/r3 + resume), one sanity log, gate log, fit log, 2–3 eval logs, the `*_INVALID` log as an example of an invalid run being caught | Logs prove the runs happened and match the manifests; they are too big in bulk to commit |
| `runlogs/*.log` (30 files, 119 M) | Keep a small representative set: one round log per d1 arm for seed-0, one eval log per family (B2a/B2b/C/Ca/Ch/Clatch/Coff/Cp/Ctau/A/CTRL/EO/MO/OA/SN/SP), gate logs | Same rationale as above |
| `repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d2_fit*/*.json` | Small JSON fit artifacts (tau values, manifests) — the actual numbers feeding the threshold result | threshold stage |
| `repo/training/legged_gym/logs/go1_pos_rough/exported/RA/*.pt` | The 3 canonical RA value checkpoints (26 KB each) + manifest; SHA-pinned, tiny | canonical RA provenance |
| `repo/training/legged_gym/resources/actuator_nets/` + `policy/` | Small upstream resources needed to load/run policies | upstream |
| `data_s1_diag/replay_iid_2m_off_manifest.json` + `data_s5_diag/replay_iid_2m_*_manifest.json` | Small JSON manifests documenting the excluded replay tensors by SHA | replay stage |
| `repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/*/round*_stats.json` + `*_manifest.json` (head json only) | Small per-round stats/manifests for the included adaptation arms | adaptation stage |

### C — DO NOT COMMIT (raw data, duplicates, junk) — documented, never deleted

| Item | Why excluded |
|---|---|
| `data_s5_diag/*.pt` (top-level) | Multi-GB raw diag pools (4.4 G, 3.8 G, 3.0 G …); referenced by manifest; huge |
| `data_s5_diag/eval/*.pt` (110 files, 34 G) | Raw per-step eval tensors; only aggregate metrics go into result tables |
| `data_s5_diag/eval/EO_iid_s23_short_backup.pt`, `SP_iid_s25_short_backup.pt` | Duplicate/incomplete backups of eval artifacts |
| `data_s1_diag/*.pt`, `data_s1_diag/eval/*.pt` (18 files, 5.3 G) | Raw replication tensors; same reason |
| `logs_smoke/*.log` bulk | 960 M of logs; representative subset committed instead |
| `runlogs/*.log` bulk | 119 M; representative subset committed |
| `repo/training/legged_gym/logs/go1_pos_rough/{08_11_22-29-53_,08_12_12-38-06,08_12_12-35-33,08_12_17-15-27,08_13_12-50-11,08_13_12-02-36,08_13_17-16-21,08_12_12-57-10,08_13_12-55-59,08_13_12-50-11}*/` | 9–103 MB training run dirs (checkpoints + tb logs) — reproduce by re-running baseline training per docs |
| `repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/*/` round full/latest `.pt` checkpoints | 96 K–3.7 M per checkpoint; the seed-1 round-3 full head is the only one needed and it is SHA-pinned + referenced; keep only tiny round JSON manifests |
| `repo/training/legged_gym/resources/robots/` (111 M) | Upstream urdf/meshes — present in the upstream repo; keep `policy/` + `actuator_nets/` only |
| `repo/training/legged_gym/logs/go1_pos_rough/exported/RA_adapt/d2_fit/d2b_map.pt` | 2 M+ value-map tensor; only the tau JSON is needed |
| `scripts_smoke/__pycache__/`, all `__pycache__/` | bytecode |
| `repo/.DS_Store` | editor metadata |
| `.git/` dirs (incl. nested `repo/training/legged_gym/.git`) | VCS internals; the nested repo is a clean checkout of public `LeCAR-Lab/ABS` at `9b95329`, documented by SHA |
| any secrets/keys/tokens | none found (scan below); will be re-scanned at staging time |

---

## 2. Scan results (audit date)

- **Secrets scan** (regex: api_key, secret, token, password, private-key headers,
  `ghp_`, `sk-`): matches only inside upstream third-party `pybind11`
  test/workflow files (false positives — CI workflow tokens, test fixtures).
  **No project secrets found.**
- **Huge files (>100 MB): 151** — all `.pt` tensors or the largest logs; none are
  source/docs. All handled above.
- **Personal machine paths** (`/home/kaveesh/...`): appear in `scripts_smoke`
  (defaults + docs strings) and several docs. The archive README/reproduction docs
  must abstract these; script defaults will be noted in REPRODUCTION.md, not rewritten
  (history preserved).
- **Temp/junk**: `__pycache__` dirs (4), `repo/.DS_Store` (1), 2 `*_short_backup.pt`
  duplicate tensors (above).
- **Artifact floods**: 423 `.pt`, 0 `.npz`, 0 `.pth`, 185 `.log` — all classified above.

---

## 3. What the curated archive will look like (proposed tree)

See the proposed tree + exact staging list in the final report of the archive task.
Summary: a small (~4–6 MB) repo with `docs/`, `scripts_smoke/`, `results/`
(summary tables + figure scripts + rendered figures), a `reference/` folder with the
paper, a `vendor/` folder with the canonical ABS + rsl_rl source (`.git` stripped,
upstream SHA recorded), a representative `logs/` subset, and root
`README.md`, `.gitignore`, `LICENSE`, `CITATION`.

**Nothing is deleted from the working directory. The Git archive is an additive,
curated copy.**