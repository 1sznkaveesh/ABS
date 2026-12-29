# Agile But Safe: can the safety switch keep learning?

My first attempt with [Agile But Safe](https://agile-but-safe.github.io) (ABS, He et al., RSS 2024,
[arXiv:2401.17583](https://arxiv.org/abs/2401.17583)), from August 2026. It stands on its own: the [rest of this
repository](..) is the later work, a full reproduction and moving obstacles, and uses none of it. The
[project page](https://1sznkaveesh.github.io/projects/abs.html) tells the whole story.

ABS lets a Unitree Go1 sprint through obstacles. A small **safety network** watches the run and hands control to a careful
**recovery policy** when it expects a crash. It learned from goals 6 to 7.5 m away. The question: when goals lie farther
away, 9 to 11 m, can the network keep learning from the robot's own runs?

**Answer: not safely in this way.** Retraining made the network less careful in the runs it was built for, with both walking
policies I tested.

## Results

Simulation, 1,000 robots, three evaluation seeds that played no part in training or fitting. All numbers are percent of runs.

| Walking policy | Goals | Network | Arrives | Crashes | Crashes without warning |
|---|---|---|---:|---:|---:|
| 1 | normal | original | 79.3 | **5.1** | 0.06 |
| | | retrained | 82.7 | **7.2** | 0.40 |
| | far | original | 50.9 | 2.0 | 0.97 |
| | | retrained | 62.0 | 1.4 | 0.01 |
| 2 | normal | original | 77.4 | **10.3** | 0.10 |
| | | retrained | 79.7 | **15.1** | 0.62 |
| | far | original | 71.4 | 2.4 | 0.05 |
| | | retrained | 77.8 | 5.1 | 0.09 |

*Without warning* means that the recovery policy never took over during the run.

- **Normal goals get worse with both policies.** More robots arrive, but more crash.
- **Far goals get better with policy 1 only.** The original network of policy 2 had no problem there to repair.
- **Recovery hides the lesson.** While it catches the robot, almost no crash is left to learn from. Data from runs with
  recovery made policy 1 crash in 14.5% of the normal runs, data from runs without it in 7.2%.
- **No repair met all limits.** Set beforehand, they were at most 0.20% (normal) and 0.10% (far) crashes without warning, and at
  least 77% and 55% arrivals. Better data, staying closer to the original network, a new threshold and a recovery that stays on
  each miss at least one of them.

[`results/results.csv`](results/results.csv) has every version that was tested, with all runs of the three seeds together.

## Method

Only the last layer of the safety network learns (65 numbers). Half of each batch comes from new runs to far goals, the other
half from 2 million stored steps of normal runs. The recovery policy is switched off in both. There are three rounds of 45,000
steps, and the target is the one of the official code.

| Script | What it does |
|---|---|
| `record.py` | Drives with the original system and records what the safety network sees and says |
| `build_data.py`, `build_better_data.py` | Pick the stored steps, as recorded or with crashes added |
| `retrain.py` | Trains the last layer, also with a target tied to the original network |
| `fit_threshold.py`, `fit_threshold_retrained.py` | Fit a new switching threshold |
| `evaluate.py`, `evaluate_rule.py` | Test a network, also with other switching rules |
| `compare_data.py`, `compare_targets.py`, `judge_policy2.py` | Compute the results |
| `run_policy2.sh` | Every step for walking policy 2, in order |

The scripts run the [official code](https://github.com/LeCAR-Lab/ABS) (commit `9b95329`) and change it only in memory. They
expect it as `repo/` in the folder `ABS_ROOT`, and a folder `/tmp/abs`. They were renamed and tidied after the study, which
changed nothing they compute. [`networks/`](networks) holds the safety networks of both policies before and after retraining.

Short names in the code: `RA` is the safety network, `IID` are normal goals and `S5` far ones. `A` is the original network,
`Coff` or `O/O` the retrained one, `Ctau` the retrained one with a new threshold, `SPCER` the better data, `CTRL` the walking
policy alone.

## Mistakes in the code

I found two when I went through it again. The numbers above are what the code really computed.

- A penalty was meant to hold the last layer near the original one. It was computed and logged, but never added to the loss.
  Two runs that differ only in its strength are therefore repeats. They crashed in 14.5 and 14.8% of the normal runs.
- The new threshold of policy 1 was fitted on runs with recovery, the one of policy 2 on runs without it. So the two thresholds
  can't be compared.

## Limits

- Simulation only, two walking policies, one retraining run for each, one kind of change (farther goals).
- The walking policies had 3,000 and 2,000 of the 4,000 training iterations of the official code.
- The walking policies and the recordings no longer exist. The scripts show what was done, but the exact numbers cannot be
  computed again.
- Two side tests in `results/results.csv`, with crashes added to the steps with recovery and with matched goal distances, used a
  script that is not kept here.
- Other ways to retrain, such as the whole network or far more data, were not tested.

ABS is the work of its authors and licensed under CC BY-NC 4.0. Apart from the few lines that the scripts replace, their code
is not included here.
