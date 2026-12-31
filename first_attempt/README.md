# First attempt: can the safety network keep learning?

My first attempt with [Agile But Safe](https://agile-but-safe.github.io) (ABS), from August 2026. The rest of this repository
is later work and uses none of it.

The safety network of ABS hands control to the recovery policy when it expects a crash. It learned from goals 6 to 7.5 m away.
Can it keep learning from the robot's own runs when goals lie farther away, 9 to 11 m?

**Not safely in this way.** Afterwards the robot crashed more often in the runs the network was built for, with both walking
policies I tested.

## Results

1,000 robots in simulation and three evaluation seeds that played no part in training, in percent of runs:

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

- With policy 1, far goals get better. The original network of policy 2 had no problem there to repair.
- The recovery policy hides the lesson. While it catches the robot, almost no crash is left to learn from. Data from runs with
  it made policy 1 crash in 14.5% of the normal runs, data from runs without it in 7.2%.
- I also tried better data, a training target tied to the original network, a new threshold and a recovery that stays on. Each
  missed at least one of the limits I had set beforehand.

[`results.csv`](results.csv) has every version that was tested.

## Method

Only the last layer of the safety network learns (65 numbers). Half of each batch comes from new runs to far goals, the other
half from 2 million stored steps of normal runs, both with the recovery policy switched off. There are three rounds of 45,000
steps, and the target is the one of the official code.

## Mistakes in the code

I found two when I went through it again. The numbers above are what the code really computed.

- A penalty was meant to hold the last layer near the original one. It was computed and logged, but never added to the loss.
  Two runs that differ only in its strength are therefore repeats. They crashed in 14.5 and 14.8% of the normal runs.
- The new threshold of policy 1 was fitted on runs with recovery, the one of policy 2 on runs without it. So the two thresholds
  can't be compared.

## Limits

There were only two walking policies, with 3,000 and 2,000 of the 4,000 training iterations of the official code, and one
retraining for each. The policies and the recordings no longer exist, so the numbers cannot be computed again. That is why the
code is not kept here either. It is in [commit `b161319`](https://github.com/1sznkaveesh/ABS/tree/b161319/first_attempt), except
for the script of two side tests in `results.csv`, with crashes added to the steps with recovery and with matched goal distances.
