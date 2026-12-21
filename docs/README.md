# Documentation index

Every experiment in this project has a specification written **before** it ran and a
results document written after. They are grouped below in the order the study
progressed. If you only read three files, read the
[one-page summary](summary/ONE_PAGE_SUMMARY.md), the
[final verdict](FINAL_RESEARCH_VERDICT.md) and the
[replication results](SECOND_INSTANCE_REPLICATION_RESULTS.md).

## Overview

| Document | Contents |
|---|---|
| [summary/ONE_PAGE_SUMMARY.md](summary/ONE_PAGE_SUMMARY.md) | The question, what was done, and the key result on one page |
| [FINAL_RESEARCH_VERDICT.md](FINAL_RESEARCH_VERDICT.md) | Final interpretation, what is and is not claimed |
| [ARCHIVE_FINAL_REPORT.md](ARCHIVE_FINAL_REPORT.md) | Archive-level report of the complete study |
| [REPRODUCTION.md](REPRODUCTION.md) | What can be reproduced from this repository and how |
| [DATA_AND_ARTIFACT_MANIFEST.md](DATA_AND_ARTIFACT_MANIFEST.md) | Every large artifact kept outside Git, with SHA-256 |
| [RESEARCH_LOG.md](RESEARCH_LOG.md) | Chronological research log |

## 1. Reproducing ABS

| Document | Contents |
|---|---|
| [PAPER_SPEC.md](PAPER_SPEC.md) | The ABS system as described in the paper |
| [REPOSITORY_AUDIT.md](REPOSITORY_AUDIT.md) | Audit of the released code |
| [PAPER_CODE_DISCREPANCIES.md](PAPER_CODE_DISCREPANCIES.md) | Where the paper and the code differ |
| [PHASE1_ENVIRONMENT.md](PHASE1_ENVIRONMENT.md) | Software environment |
| [PHASE1_REPORT.md](PHASE1_REPORT.md) | Reproduction report |

## 2. Base policies and the frozen safety value

| Document | Contents |
|---|---|
| [BASELINE_TRAINING_PLAN.md](BASELINE_TRAINING_PLAN.md) | Training plan for the base policies |
| [BASELINE_EVAL_PROTOCOL.md](BASELINE_EVAL_PROTOCOL.md) | Evaluation protocol |
| [CHECKPOINT_SELECTION_PROTOCOL.md](CHECKPOINT_SELECTION_PROTOCOL.md) | Pre-declared checkpoint selection rule |
| [BASELINE_CHECKPOINT_AUDIT.md](BASELINE_CHECKPOINT_AUDIT.md) | Audit of the selected checkpoints |
| [BASELINE_RESULTS.md](BASELINE_RESULTS.md) | Base-policy results |
| [RA_CODE_TRACE.md](RA_CODE_TRACE.md) | How the reach-avoid (safety) value is computed and used in code |
| [RA_READINESS.md](RA_READINESS.md), [RA_BASELINE_RESULTS.md](RA_BASELINE_RESULTS.md), [RA_ANALYSIS.md](RA_ANALYSIS.md) | Training and analysis of the frozen safety value |

## 3. Failure under distribution shift

| Document | Contents |
|---|---|
| [DISTRIBUTION_SHIFT_PLAN.md](DISTRIBUTION_SHIFT_PLAN.md) | Choice of shifts to test |
| [S5_FAILURE_ANALYSIS.md](S5_FAILURE_ANALYSIS.md) | The far-goal (S5) failure of the frozen value |
| [RA_CHANNEL_ATTRIBUTION_SPEC.md](RA_CHANNEL_ATTRIBUTION_SPEC.md) → [RESULTS](RA_CHANNEL_ATTRIBUTION_RESULTS.md) | Which input channels drive the failure |

## 4. Online adaptation

| Document | Contents |
|---|---|
| [ONLINE_RA_EXPERIMENT_SPEC.md](ONLINE_RA_EXPERIMENT_SPEC.md) → [RESULTS](ONLINE_RA_RESULTS.md) | The main adaptation experiment |
| [ONLINE_RA_FAILURE_MODES.md](ONLINE_RA_FAILURE_MODES.md) | Failure modes anticipated before running |

## 5. Mechanism and repairs

| Document | Contents |
|---|---|
| [DECISION_MECHANISM_RESULTS.md](DECISION_MECHANISM_RESULTS.md) | Ordering vs. calibration; fitted-threshold and latch repairs |
| [OFF_REPLAY_CONTENT_ATTRIBUTION_SPEC.md](OFF_REPLAY_CONTENT_ATTRIBUTION_SPEC.md) → [RESULTS](OFF_REPLAY_CONTENT_ATTRIBUTION_RESULTS.md) | Is the replay's collision content the cause? |
| [SPCER_EXPERIMENT_SPEC.md](SPCER_EXPERIMENT_SPEC.md) → [RESULTS](SPCER_RESULTS.md) | Collision-enriched replay repair |
| [RECOVERY_OFF_TARGET_ISOLATION_SPEC.md](RECOVERY_OFF_TARGET_ISOLATION_SPEC.md) → [RESULTS](RECOVERY_OFF_TARGET_ISOLATION_RESULTS.md) | Isolating the effect of the training target |
| [TARGET_FORMULATION_REVIEW.md](TARGET_FORMULATION_REVIEW.md), [IMPLEMENTATION](TARGET_FORMULATION_IMPLEMENTATION.md) → [RESULTS](TARGET_FORMULATION_RESULTS.md) | Anchored-target repair |
| [D1_FAILURE_POSTMORTEM.md](D1_FAILURE_POSTMORTEM.md) | Postmortem of the repair attempts |
| [PROJECT_ENDGAME_ROADMAP.md](PROJECT_ENDGAME_ROADMAP.md) | Decision plan for the final experiments |

## 6. Replication

| Document | Contents |
|---|---|
| [SECOND_INSTANCE_REPLICATION_SPEC.md](SECOND_INSTANCE_REPLICATION_SPEC.md) → [RESULTS](SECOND_INSTANCE_REPLICATION_RESULTS.md) | Full pipeline repeated on an independent seed-1 policy |

## Related work

[LITERATURE_GAP.md](LITERATURE_GAP.md) positions the question against prior work.

## Presentation material ([`summary/`](summary/))

A one-page summary, a sixty-second and a five-minute version of the talk, a presentation
outline, a figure guide, and anticipated questions with answers.

## Working notes ([`notes/`](notes/))

Session handoffs, resume states, internal audits and a self-review of which parts of the
work are original. They are kept for transparency and provenance; they are not needed to
understand the results.
