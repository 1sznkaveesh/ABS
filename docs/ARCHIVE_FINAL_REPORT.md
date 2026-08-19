# ARCHIVE_FINAL_REPORT.md

Final report of the GitHub archive build. Created 2026-08-19.

## Archive location

```
/home/kaveesh/New/experiments/ABS-GitHub-Archive/
```

An **additive** archive: the source research workspace
(`/home/kaveesh/New/experiments/ABS`, 65 GB) was never modified, deleted,
moved, or cleaned. All contents were copied.

## Commits

| # | SHA | Message |
|---|---|---|
| 1 | `e231ba4` | Archive scaffold: README, .gitignore, CITATION for the ABS safety-utility trade-off research archive |
| 2 | `c60e9e4` | Vendor canonical ABS (LeCAR-Lab/ABS @ 9b95329, CC BY-NC 4.0) with provenance and byte-level verification |
| 3 | `9c170cf` | Document ABS reproduction, baseline training, and the distribution-shift failure pathway |
| 4 | `0dbc7da` | Document online adaptation, mechanism diagnosis, and the failed repair experiments (data, target, decision-rule levers) |
| 5 | `93381c4` | Document independent seed-1 replication, final safety-utility verdict, and the professor-facing package |
| 6 | `52e4017` | Add experiment source: adaptation, replay, diagnostic, evaluation, threshold-fit, gate, and test scripts |
| 7 | `39c3319` | Add validated result tables, figure scripts and renders, reference paper, curated logs, and archive documentation |
| 8 | *final* | Add archive final report |

History is chronological and unsquashed; each commit is a stage of the
research pathway (reproduction → failure → adaptation → mechanism → repairs →
replication → verdict → package).

## Tag

```
abs-online-adaptation-final-v1
```
Points to the final clean commit (this report).

## Repository facts

- Tracked files: **496**
- Total tracked size: **60 MB**; archive directory **89 MB** incl. `.git`
  (26 MB of loose objects)
- Largest 20 tracked files:

| Size | Path |
|---|---|
| 9.7 M | reference/paper.pdf |
| 6.5 M | logs/baseline_agile_seed0.log |
| 5.7 M | logs/eval_C_iid_s23.log |
| 5.2 M | logs/eval_s1_A_iid_s23.log |
| 4.3 M | logs/gate_seed0_ckpt3000_evals1.log |
| 3.2 M | vendor/images/hardware.png |
| 1.9 M | vendor/images/Youtube-Cover[2M].png |
| 1.6 M | logs/diag_s5_s21.log |
| 1.5 M | vendor/images/systemoverview.png |
| 1.5 M | logs/ra_train_seed1_c2000.log |
| 1.5 M | logs/ra_train_seed0_c3000.log |
| 1.2 M ×6 | vendor/logs/…/RA_adapt/{d1_off_l1e-3_s21,d1_off_l1e-3_s21_s1}/*_round*_stats.json |
| 612 K | vendor/deployment/src/lib/python/amd64/robot_interface…so |
| 484 K | vendor/deployment/src/lib/python/arm64/robot_interface…so |
| 472 K | logs/d1_off_l1e-3_s21_s1_round3.log |

## License handling

- **Upstream ABS code/material** (`vendor/`): unmodified copy of LeCAR-Lab/ABS,
  licensed by its authors under **CC BY-NC 4.0** (upstream LICENSE files vendored
  alongside the code). Provenance: `vendor/VENDOR.md`.
- **Original research material** (everything outside `vendor/`): licensing
  intentionally left **unspecified**; stated as such in the archive README
  section "Licensing and attribution". No license was created for original
  material without explicit approval.
- No claim is made that the vendored ABS code is original to this project.

## Upstream provenance

- Upstream repo: `https://github.com/LeCAR-Lab/ABS`
- Upstream commit: `9b95329ffb823c15dead02be620ff96938e4d0a3`
- Verification: every upstream-tracked file (excluding `resources/robots`,
  `logs/`, `.github/`, egg-info) is present in `vendor/` and byte-identical
  (`cmp` over all files, zero diffs); see `vendor/VENDOR.md`.

## Excluded raw-artifact strategy

- The 65 GB of raw diag/eval/replay tensors, full run logs, training
  checkpoints, and robot mesh assets stay in the source workspace only.
- Every excluded artifact is recorded with full SHA-256, size, contents, why it
  is excluded, and which experiment consumes it:
  `docs/DATA_AND_ARTIFACT_MANIFEST.md` (421 artifact lines).
- The five story-critical small checkpoints ARE committed and their SHAs were
  re-verified in the archive: seed-0 RA `4aeb832f…`, seed-1 RA `3a08e969…`,
  pilot RA `e48d5e93…`, seed-1 round-3 head `92096230…`, seed-0 round-3 head
  `8f9ccfb2…`.
- No research result was altered; no historical numbers changed.

## Source workspace confirmation

- `ABS/` (source of truth): untouched — 65 GB, git tree of the nested upstream
  checkout still clean at `9b95329`, all 18 seed-1 and 110 seed-0 eval
  artifacts present, provenance files intact. Archive was built by copy only.

## Git state

- Branch: `research-final`
- Remotes: **none** — nothing was pushed, published, or uploaded; no remote
  was added; no external upload of any kind occurred.
- Final `git status --short`: clean.