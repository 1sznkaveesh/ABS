# Online Adaptation of a Learned Safety Value in *Agile But Safe*

A reproduction and follow-up study of **ABS** ("Agile But Safe: Learning Collision-Free
High-Speed Legged Locomotion", He et al., RSS 2024, [arXiv:2401.17583](https://arxiv.org/abs/2401.17583)).

ABS keeps a fast quadruped safe with a small learned **safety value** that decides when to
hand control from an agile policy to a conservative recovery policy. The paper notes that
this value can fail under distribution shift. This project asks whether retraining the
value **online**, from the robot's own experience, fixes that failure, and what it costs.

**Short answer:** on the first base policy, online adaptation removed the far-goal failure
(false-safe 0.974% → 0.010%) but made everyday safety about 7× worse (0.060% → 0.404%).
Three families of repairs each failed a pre-declared gate. On a second, independently
selected policy the everyday penalty reproduced, but that policy's frozen value never
showed the far-goal failure, and the full pre-declared hypothesis did not hold. The result
is a characterization, not a new method.

> **Status:** complete. All numbers below come from committed result tables in
> [`results/tables/`](results/tables/). Write-up: <https://1sznkaveesh.github.io/projects/abs-online-adaptation.html>

<p align="center">
  <img src="results/figures/fig2_two_instance_tradeoff.png" alt="False-safe rates of the frozen and adapted safety value on two base policies" width="820">
</p>

---

## At a glance

| | |
|---|---|
| **Question** | Can online adaptation repair a recovery-switching safety value under far-goal distribution shift without breaking in-distribution safety? |
| **Base system** | Official ABS release (Isaac Gym, Unitree Go1 in simulation), vendored unmodified in [`vendor/`](vendor/) |
| **What was adapted** | The final linear layer of the safety value (65 parameters), backbone frozen |
| **Evaluation** | Held-out seeds 23/24/25, never used for training or calibration; pass/fail gates declared before each experiment |
| **Scale** | Smoke scale: ~1,000 parallel environments, ~7,000 steps per held-out seed. Not the paper's full-length evaluation |
| **Outcome** | A reproducible everyday-safety penalty from adaptation; no tested repair or threshold reaches the usable region |

## Background

ABS runs an **agile policy** toward the goal and switches to a **recovery policy** whenever
the safety value `v(s)` rises above `−0.05`. The value network maps a 19-dimensional state
(base linear and angular velocity, goal position in the body frame, 11 log ray distances)
through a 64-64 MLP with a Tanh head. It is trained with a Bellman loss, a near-unit
discount (`γ = 0.999999`) and hindsight relabeling of the 10 steps before each collision.

The paper trains on goals 1.5–7.5 m away. Here, *everyday* means that training
distribution (IID) and *far-goal* (S5) means goals 9–11 m away. A **false-safe** episode is
one where the robot collides while the recovery switch never fired.

## Method

| Stage | What was done | Main document |
|---|---|---|
| 1. Reproduction | Reproduced the released system; audited paper vs. code | [`docs/PHASE1_REPORT.md`](docs/PHASE1_REPORT.md), [`docs/PAPER_CODE_DISCREPANCIES.md`](docs/PAPER_CODE_DISCREPANCIES.md) |
| 2. Base policies | Trained base policies on seeds 0/1/2; selected checkpoints with a pre-declared rule | [`docs/CHECKPOINT_SELECTION_PROTOCOL.md`](docs/CHECKPOINT_SELECTION_PROTOCOL.md) |
| 3. Failure under shift | Measured the frozen value at far goals | [`docs/S5_FAILURE_ANALYSIS.md`](docs/S5_FAILURE_ANALYSIS.md) |
| 4. Online adaptation | Recovery-off data collection; head-only SGD on a 1:1 online/replay mix with L2 toward the frozen head; 3 rounds × 45k steps | [`docs/ONLINE_RA_EXPERIMENT_SPEC.md`](docs/ONLINE_RA_EXPERIMENT_SPEC.md), [`docs/ONLINE_RA_RESULTS.md`](docs/ONLINE_RA_RESULTS.md) |
| 5. Mechanism | Attributed the everyday penalty to the value map's ordering, not to calibration | [`docs/DECISION_MECHANISM_RESULTS.md`](docs/DECISION_MECHANISM_RESULTS.md) |
| 6. Repairs | Tested data, target and decision-rule repairs against pre-declared gates | [`docs/D1_FAILURE_POSTMORTEM.md`](docs/D1_FAILURE_POSTMORTEM.md), [`docs/TARGET_FORMULATION_RESULTS.md`](docs/TARGET_FORMULATION_RESULTS.md) |
| 7. Replication | Repeated the whole pipeline on an independently selected seed-1 policy | [`docs/SECOND_INSTANCE_REPLICATION_RESULTS.md`](docs/SECOND_INSTANCE_REPLICATION_RESULTS.md) |
| 8. Verdict | Final interpretation and limits | [`docs/FINAL_RESEARCH_VERDICT.md`](docs/FINAL_RESEARCH_VERDICT.md) |

The ABS code itself was never modified. All adaptation and evaluation logic lives in
[`scripts_smoke/`](scripts_smoke/) and re-runs the environment loop with the adapted head.

## Results

### Frozen vs. adapted (policy instance #1, seed 0)

| Metric | Frozen | Adapted |
|---|---:|---:|
| Everyday (IID) false-safe | 0.060% | **0.404%** |
| Far-goal (S5) false-safe | 0.974% | **0.010%** |
| Everyday reach | 79.3% | 82.7% |
| Far-goal reach | 50.9% | 62.0% |

The recovery policy itself reproduces the paper's effect: it cuts everyday collisions from
~18.5% (no safety value) to ~5.1%.

### Mechanism

With `γ ≈ 1` the Bellman targets are almost entirely the network's own predictions; only
~0.2% of the training data carries a grounded collision label. A 65-parameter linear head
cannot localize that signal, so it shifts the whole map: the mean value drops from −0.72 to
−0.84, per-step recovery activation falls from 7.6% to 4.4%, and 74–77% of everyday
collision steps happen with recovery off.

### Repairs (each tested once, against pre-declared gates)

| Repair | Result |
|---|---|
| Collision-enriched or reweighted replay | Everyday false-safe stays at 0.38–0.47% (gate: ≤ 0.20%) |
| Target anchored to the frozen value (soft blend / hard clamp) | Blend inert. Clamp makes recovery fire in 92–99.6% of episodes; far-goal reach falls to ~1% and total collisions rise above baseline |
| Fitted threshold / episode-level latch | Best admissible threshold leaves everyday false-safe at 0.25%; the latch changes it by < 0.01 pp |

### Replication on a second base policy (seed 1)

| Metric | Frozen | Adapted | Pre-declared gate | Verdict |
|---|---:|---:|---|---|
| Far-goal (S5) false-safe | 0.048% | 0.088% | G1: adapted ≤ 0.10% | pass |
| Everyday (IID) false-safe | 0.102% | 0.619% | G2: adapted ≥ 0.20% | pass |
| Everyday false-safe with a fitted threshold | n/a | 0.032% | G3: ≥ 0.20% | **fail** |

What reproduced: adaptation again raised everyday false-safe about 6×, and the adapted head
stayed under the far-goal gate. What did not: seed 1's frozen value **never showed the
far-goal failure** (0.048%), so there was no far-goal gain to replicate, and the fitted
threshold cleared the everyday floor (G3 failed). The full hypothesis is therefore
falsified on the second instance, and the mechanism claim rests on seed 0.

That threshold was not free: on far goals it kept recovery on for 81.6% of steps, reach
fell from 77.8% to 12.2%, and 78% of episodes timed out.

<p align="center">
  <img src="results/figures/fig4_operating_point.png" alt="Everyday false-safe rate against far-goal reach for every tested operating point" width="720">
</p>

No adapted or re-thresholded operating point meets both the everyday-safety and
far-goal-reach gates: one side misses dangers (depopulation), the other hides in recovery
(over-activation).

## Limitations

- One task (point-goal locomotion with obstacles), one shift type (goal distance), two base policies.
- Smoke-scale evaluation; per-seed far-goal values (0.086 / 0.055 / 0.123%) straddle the 0.10% gate, so G1 passes only narrowly.
- Untested: a wider or unfrozen value head, paper-scale budgets, other shifts, other simulators, real hardware.
- This does not show that online adaptation is unsafe in general.

## Repository layout

```
README.md            this file
CITATION.cff         citation metadata
docs/                specifications, results, postmortems and the final verdict (index: docs/README.md)
scripts_smoke/       all experiment code: data collection, adaptation, evaluation, gates, tests
results/tables/      final validated result tables (CSV / JSON)
results/figures/     figure scripts and rendered figures
reference/           the ABS paper, for reference
vendor/              upstream ABS code, unmodified (commit 9b95329; see vendor/VENDOR.md)
logs/                a small representative subset of run logs
```

## Reproducing

Start with [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md). It separates what runs from this
repository alone (analysis, gates, figures, the small committed checkpoints), what needs
large external artifacts (SHA-256-pinned in
[`docs/DATA_AND_ARTIFACT_MANIFEST.md`](docs/DATA_AND_ARTIFACT_MANIFEST.md)), and what was
never run (paper scale). Every figure can be regenerated from the committed tables:

```bash
python results/figures/fig2_two_instance_tradeoff.py
python results/figures/fig4_operating_point.py
```

## Attribution and licensing

- **`vendor/`** is an unmodified copy of the released ABS code (LeCAR Lab, RSS 2024) at
  upstream commit `9b95329`, licensed by its authors under **CC BY-NC 4.0**. See
  [`vendor/VENDOR.md`](vendor/VENDOR.md) and the upstream LICENSE files. This repository
  claims no authorship of it.
- **`reference/`** contains the ABS paper, included for reference only.
- **Everything else** (`docs/`, `scripts_smoke/`, `results/`, `logs/`) is original work from
  this project. No license has been chosen for it yet; please ask before reusing it.

## Citation

Please cite the original ABS paper:

```bibtex
@inproceedings{he2024agile,
  title     = {Agile But Safe: Learning Collision-Free High-Speed Legged Locomotion},
  author    = {He, Tairan and Zhang, Chong and Xiao, Wenli and He, Guanqi and Liu, Changliu and Shi, Guanya},
  booktitle = {Robotics: Science and Systems (RSS)},
  year      = {2024}
}
```

and, if this study is useful, this repository:

```bibtex
@misc{chaudhari2026absadaptation,
  title  = {Online Adaptation of a Learned Safety Value in Agile But Safe: A Characterization Study},
  author = {Chaudhari, Kaveesh},
  year   = {2026},
  howpublished = {\url{https://github.com/1sznkaveesh/ABS}}
}
```
