# REPRODUCTION.md

Honest, tiered reproduction guide. The public archive is a curated copy of a
65 G working directory; it contains **source + specs + verified result tables**,
but **not** the multi-GB raw tensors. Everything below states exactly what can and
cannot be reproduced from the repository alone.

Legend for every run: which tier it belongs to, what it needs, and whether the
result tables in this repo were produced at smoke scale or paper scale.

---

## 0. Tiers

| Tier | Definition | Reproducible from this repo alone? |
|---|---|---|
| **T1 — Fully reproducible from the repo** | Runs on the committed source, using committed small artifacts (JSON tables, tiny checkpoints). | Yes |
| **T2 — Requires external large artifacts** | Needs raw diag/replay tensors that are documented by SHA in `docs/DATA_AND_ARTIFACT_MANIFEST.md` but stored outside Git. | Only with the external tensors |
| **T3 — Requires the original ABS repository** | Anything inside the canonical upstream (`LeCAR-Lab/ABS`, commit `9b95329`) — included here as `vendor/` for reference, but you may also clone upstream directly. | Yes (via `vendor/` or upstream clone) |
| **T4 — Requires full-scale resources** | Paper-scale training/evaluation (1280 envs, full episode lengths) that this project never ran. | No — not performed |

**Scale honesty:** all experiments in this project ran at **smoke scale**
(1000 envs, ~7,000-step held-out evaluation windows enforced by a 420 s
SIGTERM-save protocol). The paper's full-length evaluation depth was **not** run.
Never claim paper-scale reproduction.

---

## 1. What the repository contains

```
archive/
├── docs/            # specs, results, postmortems, professor package, verdict
├── scripts_smoke/   # all experiment source (adaptation, replays, evals, fit, gates)
├── results/         # final validated result tables (CSV/JSON) + figure scripts + figures
├── reference/       # paper.pdf / paper_text.txt
├── vendor/          # canonical ABS (legged_gym + rsl_rl source, .git stripped)
├── logs/            # small representative log subset (full logs local-only)
└── README.md, .gitignore, LICENSE, CITATION
```

## 2. Environment (T3)

Follow the canonical ABS README (`vendor/README.md`): Python 3.8, PyTorch 2.0.1
(cu116), Isaac Gym Preview 4, `pip install -e rsl_rl`, `pip install -e legged_gym`,
`numpy<1.24,>1.20`. The original project used a custom conda env; replace the
`/home/kaveesh/miniconda3/envs/abs/...` paths that appear in script defaults with
your environment. `setup.py` files are committed.

## 3. Baseline: train the three base agile policies (T3 → T1)

Seed-0 / seed-1 / seed-2 agile policies were trained with the **unmodified** upstream
legged_gym runner (`vendor/training/legged_gym/legged_gym/scripts/train.py`) using
the ABS task configs, seeds 0/1/2. Training dirs (`08_12_12-57-10_baseline_agile_seed0`,
`08_13_12-55-59_baseline_agile_seed1`, `08_13_17-16-21_baseline_agile_seed2`) are
**excluded** from Git (103 M each; regenerable by rerunning training). The exported
agile checkpoints used by every experiment are SHA-pinned in the manifest.

Checkpoint selection: see `docs/CHECKPOINT_SELECTION_PROTOCOL.md` and
`docs/BASELINE_CHECKPOINT_AUDIT.md`.

## 4. Train the canonical reach-avoid value (RA)

- Seed-0 RA: from `08_12_12-57-10_baseline_agile_seed0/model_3000.pt` via the
  official RA training loop → canonical RA checkpoint
  `vendor/logs/.../exported/RA/08_12_12-57-10_baseline_agile_seed0model_3000_ra.pt`
  (committed, 26 KB), **SHA `4aeb832f…`**.
- Seed-1 RA: from `08_13_12-55-59_baseline_agile_seed1/model_2000.pt` → canonical RA
  checkpoint (committed, 26 KB), **SHA `3a08e969…`**.

The RA training loop is the upstream `--trainRA --testRA` path
(`scripts_smoke/ra_probe.py` documents the invocation). Full loop results
(`ONLINE_RA_RESULTS.md`, `RA_BASELINE_RESULTS.md`) are **T2**: they consume raw
diag tensors.

## 5. Reproduction of each result table

| Result table (in `results/` and `docs/`) | Tier | What it needs |
|---|---|---|
| Baseline evaluation, `docs/BASELINE_RESULTS.md` | T3 (evals need trained checkpoints) | rerun `eval_seed_run.py` / `verify_baseline.py` on trained policies |
| Distribution-shift failure (`docs/S5_FAILURE_ANALYSIS.md`, `docs/DISTRIBUTION_SHIFT_PLAN.md`) | T2 | `diag_s5_s2{1,2,3}.pt` + `diag_iid_s2{1,2,3}.pt` tensors (SHA-pinned) |
| Online adaptation (seed-0, `docs/ONLINE_RA_RESULTS.md`, `ONLINE_RA_FAILURE_MODES.md`) | T2 | `diag_*_off.pt` + `replay_iid_2m_*.pt` tensors (SHA-pinned) |
| Mechanism diagnosis (`docs/DECISION_MECHANISM_RESULTS.md`, `OFF_REPLAY_*_RESULTS.md`, `SPCER_RESULTS.md`, `TARGET_FORMULATION_RESULTS.md`) | T2 | the same tensors + eval artifacts in `data_s5_diag/eval/` |
| Threshold fit (seed-0, `docs/ONLINE_RA_EXPERIMENT_SPEC.md` §D2) | T2 | `diag_s5_s21/s22.pt` + fit source |
| **Seed-1 replication** (`docs/SECOND_INSTANCE_REPLICATION_RESULTS.md`) | T2 | `data_s1_diag/*` tensors + `exported/RA_adapt/d1_off_l1e-3_s21_s1/*_round3_full*` head (SHA-pinned) |
| **Gates + final verdict** (`docs/FINAL_RESEARCH_VERDICT.md`) | T1 | committed `results/` tables recompute the gates with `scripts_smoke/d1_repl_analyze.py` |

## 6. Provenance / SHAs

- Seed-1 replication chronology with all artifact SHAs: `docs/RESEARCH_LOG.md`
  (2026-08-18→19 entries) and `logs/repl_s1_provenance.txt`.
- Canonical RA seed-0 `4aeb832f…`; seed-1 `3a08e969…`; seed-0 replay
  `844a57a7…`; seed-1 replay `c71a9cf2…`; seed-0 round-3 adapted head
  `920962307a459574…` (full hashes in `docs/DATA_AND_ARTIFACT_MANIFEST.md`).
- The upstream vendored source is the clean `LeCAR-Lab/ABS` checkout at commit
  `9b95329ffb823c15dead02be620ff96938e4d0a3`; its `.git` is not included (you can
  re-clone upstream to verify).

## 7. What is explicitly NOT reproducible from this archive

- Paper-scale training/evaluation (1280 envs, full episode windows).
- Any number in the result tables that depends on raw tensors excluded from Git —
  **until you re-obtain the SHA-pinned tensors** (they remain on the author's disk;
  requests handled case-by-case).
- The exact wall-clock OOM/crash events — they are documented in the provenance log
  but are environment-dependent.

## 8. Re-running the seed-1 replication end-to-end (T1+T2)

1. (T3) Train seed-1 agile + canonical RA (SHA `3a08e969…`).
2. (T2) Collect recovery-OFF IID diags (seeds 21/22) — `s5_diag_run.py`.
3. (T2) Build the OFF replay — `d1_replay_build.py` (SHA `c71a9cf2…`).
4. (T2) Collect S5+IID calibration diags (seeds 21/22) — `s5_diag_run.py`.
5. (T1) Sanity + O/O adaptation (3×45,000 steps) — `d1_adapt_run.py`
   (`RUN_TAG=d1_off_l1e-3_s21_s1`, λ=1e-3). Round 3 head SHA `920962307a459574…`.
6. (T1) Fresh threshold fit on seeds 21/22 only — `d2_fit_run.py` → τ = −0.5752
   (`results/d2_fit_oo_s1.json`).
7. (T1) 18 held-out evals (seeds 23/24/25 × {iid, s5_goal_distance} × {A, Coff, Ctau})
   — `eval_seed_run.py` with the 420 s SIGTERM-save protocol.
8. (T1) Gates + verdict — `d1_repl_analyze.py` → replicates `results/gates.json`.

## 9. Reproducing the figures

`results/figures/*.py` render the four figures from the committed `results/*.json`
tables only. No experiment is rerun to make a figure.