# ABS Online Adaptation: Safety-Utility Trade-off

A mechanistic negative-result study of what happens when a recovery-switching
safety value function is adapted **online**, and why none of the obvious fixes
work. Built on the released **ABS** ("Agile But Safe", RSS 2024,
[arXiv 2401.17583](https://arxiv.org/abs/2401.17583)) system for agile legged
locomotion.

> Status: **research archive.** This is a characterization study, not a claimed
> method. Method development failed by design and that failure is the point.

---

## 1. Overview

ABS equips a fast goal-reaching quadruped with a small **safety value network**
that scores each state and switches the robot to a slow recovery policy when the
score crosses a threshold. The released system was reproduced end-to-end, then
asked a question the paper leaves open:

**Can a recovery-switching safety value be repaired by online adaptation, and at
what cost?**

The answer, established by predeclared, gated experiments on two independently
selected base policies: adaptation buys far-goal safety at the price of everyday
safety, and the intuitive repairs either cannot reach both or destroy the task.
This is the **safety-utility operating-point trade-off**.

## 2. Research question

> When a recovery-switching value function is retrained online from ordinary
> rollouts, can it fix its known failure under far-goal distribution shift
> **without breaking** everyday (in-distribution) safety, and if not, **why**?

## 3. ABS background

ABS (RSS 2024): agile policy + safety value `v(s)` (19-dim state to scalar, a
65-parameter linear head on a frozen backbone, `γ = 0.999999`) + recovery
policy; the robot runs agile while `v(s) ≤ −0.05`, otherwise recovery drives.
The paper's own limitation section admits distribution shift is unhandled; that admission was reproduced (0.97% of far-goal episodes collide with recovery
never firing) and built the rest of the study on it. All runs at smoke scale
(1,000 envs; ~7,000-step held-out evaluation windows). See `docs/PAPER_SPEC.md`
and `docs/REPOSITORY_AUDIT.md`.

## 4. Experimental pathway

| # | Stage | Docs | Outcome |
|---|---|---|---|
| 1 | ABS reproduction + paper-code audit | `docs/PHASE1_REPORT.md`, `docs/PAPER_CODE_DISCREPANCIES.md` | Released system reproduced at smoke scale |
| 2 | Baseline training + checkpoint selection | `docs/BASELINE_RESULTS.md`, `docs/CHECKPOINT_SELECTION_PROTOCOL.md` | 3 base policies (seeds 0/1/2) |
| 3 | Distribution-shift failure | `docs/S5_FAILURE_ANALYSIS.md`, `docs/DISTRIBUTION_SHIFT_PLAN.md` | Frozen RA: S5 fs 0.974%, IID fs 0.060% |
| 4 | Online adaptation (O/O, recovery-OFF data) | `docs/ONLINE_RA_RESULTS.md`, `docs/ONLINE_RA_EXPERIMENT_SPEC.md` | S5 fs --> 0.010%; IID fs --> 0.404% (**the trade-off**) |
| 5 | Mechanism diagnosis | `docs/DECISION_MECHANISM_RESULTS.md`, `docs/OFF_REPLAY_CONTENT_ATTRIBUTION_RESULTS.md`, `docs/SPCER_RESULTS.md`, `docs/TARGET_FORMULATION_RESULTS.md`, `docs/RECOVERY_OFF_TARGET_ISOLATION_RESULTS.md` | Map-ordering defect (depopulation), not a switch/calibration defect |
| 6 | Repair attempts (data / target / decision rule) | `docs/D1_FAILURE_POSTMORTEM.md`, `docs/DECISION_MECHANISM_RESULTS.md`, `docs/TARGET_FORMULATION_RESULTS.md` | All failed ≥1 predeclared gate |
| 7 | Independent seed-1 replication | `docs/SECOND_INSTANCE_REPLICATION_RESULTS.md`, `docs/SECOND_INSTANCE_REPLICATION_SPEC.md` | Trade-off reproduces; threshold-floor claim falsified |
| 8 | Final conclusion | `docs/FINAL_RESEARCH_VERDICT.md`, `docs/PROFESSOR_1PAGE_SUMMARY.md` | Safety-utility operating-point trade-off |

## 5. Main findings

- **The frozen safety value fails under far-goal shift** (0.97% false-safe;
  recovery cuts IID collisions ~5.1% vs ~18.5% without it, the paper's effect
  reproduces).
- **Online adaptation swaps the failure mode**: far-goal false-safe collapses
  to 0.010% (seed-0) / 0.088% (seed-1) while everyday false-safe rises ~7×
  (0.060% --> 0.404%; 0.102% --> 0.619%).
- **The mechanism is a value-map ordering failure**, not a calibration failure:
  ~0.2% of OFF-replay data carries grounded collision labels; a 65-parameter
  linear head smears them; the map bulk drifts below the switch threshold
  (−0.72 --> −0.84) and the decision region depopulates (activation 7.6% --> 4.4%);
  74-77% of everyday collision steps occur with recovery OFF under the *best*
  fitted threshold.
- **Every repair failed**: collision-enriched data (no change), pinned training
  target (recovery fires 92-99.6% of episodes; far-goal reach 1.3%, vacuous),
  fitted threshold and episode latch (cannot reach both safety gates; the
  threshold either leaves a floor or makes the robot stand still).

## 6. Independent replication (seed-1)

The entire pipeline (base policy by the same predeclared selection rule, RA
training, OFF replay, O/O adaptation, fresh threshold fit on calibration seeds,
18 held-out evals) was repeated on a second, independently trained base policy.

| Gate (predeclared) | Seed-1 | Limit | Verdict |
|---|---|---|---|
| G1 O/O far-goal false-safe | 0.0884% | ≤ 0.10% | **PASS** |
| G2 O/O everyday false-safe | 0.6192% | ≥ 0.20% | **PASS** |
| G3 O/O fitted-threshold everyday false-safe | 0.0322% | ≥ 0.20% | **FAIL** |

**Verdict: replication not confirmed as a general claim** (G3's "irreducible
floor" does not hold on the independent instance; the fresh threshold
`τ = −0.5752` cleared it). What *did* reproduce: the per-step IID-to-far-goal
trade-off (G1+G2) on two instances. The project closes as a single-instance
case study for the mechanism, with the trade-off established at n=2.

## 7. Final conclusion

Online adaptation of a recovery-switching safety value induces a reproducible
**safety-utility operating-point trade-off**: far-goal safety is bought at the
price of everyday safety (per-step rule) or of task-usefulness (aggressive
fitted threshold: S5 reach 77.8% --> 12.2%, 78% timeouts). The method class is
flanked by **depopulation** (switch misses dangers) and **over-activation**
(robot hides in recovery); no tested operating point lies in the usable region.

**This is not a method paper.** It is a complete, predeclared, gated,
mechanism-attributed characterization with a documented failure pathway.

## 8. Limitations

- One task (point-goal locomotion with obstacles), one shift type (goal
  distance), two independently selected base policies.
- **Smoke scale**: ~1,000 environments; ~7,000 steps per held-out seed
  (420-second SIGTERM-save protocol); **not** the paper's full-length
  evaluation. Paper-scale reproduction was never performed.
- Untested levers: capacity (unfrozen/wider head), other tasks/shifts/hardware,
  paper-scale training budgets.
- Per-seed G1 values (0.086/0.055/0.123%) straddle the 0.10% limit: the pooled
  PASS is near-margin.

## 9. Repository structure

```
docs/                complete scientific record: specs, results, postmortems,
                     professor-facing package, verdict, artifact manifest
scripts_smoke/       all experiment source (adaptation, replays, evals, fit,
                     gates, tests)
results/             final validated result tables (CSV/JSON) + figure
                     scripts + rendered figures
reference/           paper.pdf / paper_text.txt (RSS 2024)
vendor/              canonical ABS code (legged_gym + rsl_rl, .git stripped,
                     upstream commit 9b95329 documented)
logs/                small representative log subset (full logs local-only)
README.md, LICENSE, CITATION, .gitignore
```

## 10. Reproduction

**Read `docs/REPRODUCTION.md` first.** It separates what is fully reproducible
from the repo (analysis, gates, figures, tiny canonical checkpoints), what
needs external large artifacts (raw tensors, SHA-pinned in
`docs/DATA_AND_ARTIFACT_MANIFEST.md`), what needs the original ABS repository
(`vendor/` or upstream clone), and what was never performed (paper-scale).
All result tables are committed; no figure requires rerunning an experiment.

## 11. Artifact manifest

`docs/DATA_AND_ARTIFACT_MANIFEST.md` lists every large artifact excluded from
Git: full SHA-256, size, contents, why excluded, and which experiment consumes
it. Canonical provenance: seed-0 RA `4aeb832f…`, seed-1 RA `3a08e969…`, seed-0
replay `844a57a7…`, seed-1 replay `c71a9cf2…`, seed-1 round-3 adapted head
`920962307a459574…`.

## 12. Citation

```bibtex
@misc{abs-online-adaptation,
  title  = {The Safety--Utility Trade-off of Online Adaptation of a
            Recovery-Switching Value Function (ABS)},
  author = {Kaveesh (researcher)},
  year   = {2026},
  note   = {Mechanistic characterization study built on ABS (RSS 2024,
            arXiv:2401.17583); single-instance case study, negative/mechanistic result}
}
```

## Licensing and attribution

This repository contains material from two distinct sources. Please attribute
accordingly:

**1. Upstream ABS code and material (NOT mine).** The `vendor/` tree is an
unmodified copy of the released **ABS** system (LeCAR-Lab, RSS 2024,
arXiv 2401.17583) at upstream commit `9b95329`, licensed by its authors under
**CC BY-NC 4.0**. See `vendor/VENDOR.md` for provenance and
`vendor/training/legged_gym/LICENSE` (and the other upstream LICENSE files in
`vendor/`) for the license terms. This archive does not claim authorship of any
vendored ABS code.

**2. Original research material (mine).** Everything outside `vendor/` (
`docs/`, `scripts_smoke/`, `results/`, `reference/` (the paper copy is the
authors' work, included for reference only), `logs/`, `README.md`) is original
research documentation, source, and validated results produced by this project.
**The licensing of this original material is intentionally left unspecified for
now** and can be decided and added later. Until then, treat it as unpublished
research content.

**Citation.** If you use any part of this archive, cite both the upstream ABS
paper (see `CITATION.cff` and the Citation section above) and this repository.
Do not imply that the vendored ABS code belongs to this archive, and do not redistribute the
vendored code beyond the terms of CC BY-NC 4.0.