# Agile But Safe: reproduction and moving obstacles

A reproduction in simulation of [Agile But Safe](https://agile-but-safe.github.io) (ABS, He et al., RSS 2024,
[arXiv:2401.17583](https://arxiv.org/abs/2401.17583)), and a study of what happens to it when obstacles move.

ABS lets a Unitree Go1 sprint through a field of obstacles. A fast **walking policy** heads for the goal.
A small **safety network** watches the robot's speed, the goal and 11 distance rays. When it expects a crash, a
**recovery policy** takes over until the danger is gone.

The [project page](https://1sznkaveesh.github.io/projects/abs.html) tells the story with videos: what I tried first, what was
wrong with it, and this version.

![Original ABS seen from above: it arrives, gets stuck, and is hit by walking obstacles](figures/original_abs.gif)

*The first run of each kind with walking policy 3, drawn from recorded paths. The shaded area is what the 11 rays cover.*

## Results in short

1. **The full system is reproduced** with the official code: 76.7% arrivals and 4.5% collisions (paper: 79.1 and 5.7).
2. **Most failures are robots that get stuck**, not crashes. Remembering what the rays have seen and planning a way around
   it raises arrivals from 76.1% to 94.7%.
3. **When a quarter of the obstacles walk, collisions rise from 3.9% to 38.0%.** The safety network cannot see motion and
   warns too late.
4. **Estimating the obstacles' speeds from past rays cuts this to 20.6%.** Of these 17.4 points, 7.0 come from
   retraining among walking obstacles alone and 10.4 from the estimate.
5. **The estimate need not be explicit.** With wrong and late rays, a recurrent network that learned to imitate the one
   with true speeds does just as well (28.4% each). This is where the study stopped.

## 1. Reproduction

Official code (commit `9b95329`), three walking policies (training seeds 3, 4, 5; 1,280 robots; 10,000 iterations), three
evaluation seeds with at least 10,000 episodes each. The marks come from the paper's numbers and spreads. They, and the
choice of the last checkpoint, were fixed before these policies were trained to 10,000 iterations.

| | Arrivals, % | Collisions, % | Out of time, % | Mark | |
|---|---:|---:|---:|---|---|
| **Full system** | **76.7** | **4.5** | 18.7 | ≥ 74.7 and ≤ 8.6 | met |
| Paper | 79.1 ± 4.4 | 5.7 ± 2.9 | 15.2 | | |
| **Walking policy alone** | **71.8** | **26.9** | 1.3 | ≥ 73.1 and ≤ 25.6 | narrowly missed |
| The same after 4,000 iterations | 73.9 | 24.1 | 1.9 | | |
| Paper | 77.3 ± 4.2 | 21.7 ± 3.9 | 1.0 | | |

The average decides. Policy 4 misses the mark for arrivals on its own (70.9%). Three things to know about these numbers:

- **Recovery policy.** The full system uses the authors' released one, as their test program does. My own three fall rarely
  enough, but turn less precisely than the released policy allows for; with them the system reaches 70.6% arrivals and
  13.7% collisions.
- **Checkpoints matter.** The same walking policy moves by 5 to 12 points within 400 iterations, and 10,000 happened to be a
  low point for all three.
- **The two rows are not like for like.** The official program gives the full system more time and shows it slightly larger
  obstacles. With equal settings the walking policy alone arrives about as often (75.7% against 76.4%). What the safety part
  does is cut collisions, from 22.9% to 6.5%.

## 2. Robots that get stuck

Of all failures of the full system, 80% are robots that run out of time, and in 82 to 92% of those cases the robot stands
in one place while walking and recovery take turns. Making robots hold the recovery policy for at least a second ends the
switching, but arrivals fall from 76.4 to 64.6%: they still do not find a way. [`experiments/error_test`](experiments/error_test)
gives stuck robots a temporary goal on a way around the obstacles. 3,000 maps for each walking policy:

| | Nothing goes wrong: arrivals / collisions, % | Drift, wrong and late rays: arrivals / collisions, % |
|---|---:|---:|
| Original ABS | 76.1 / 3.9 | 72.8 / 10.0 |
| Random temporary goal | 83.7 / 9.9 | 76.3 / 17.0 |
| Way planned on a map of what the rays have seen | **94.7** / 4.4 | 84.6 / 10.4 |
| The same, but only close hits are believed | 93.7 / 5.0 | **87.9** / 10.7 |
| Way planned with all obstacles known | 95.2 / 3.8 | 88.3 / 10.1 |

The open field flatters the planners: 44% of the rescued robots walk around the outside of the field. If the way has to
stay inside it, 92.8% arrive. With large errors the planners gain almost nothing, and original ABS itself arrives in only
12.3% (drift of 11%) or 33.9% of the runs (rays 28% off and 30% of the obstacles missed). The ABS paper itself names memory as
a possible remedy, and such planners are known, so I did not take this further.

## 3. Obstacles that move

A quarter of the obstacles walk straight ahead at 1.34 m/s, the measured speed of people, and never give way. Original
ABS then collides in 38.0% of the runs.

**Why.** Twelve safety networks learned from the same steps and differ only in what they see and how they learn
([`safety_test`](experiments/safety_test)). What they see matters most: with the true speeds as input, collisions fall to
22.6% at the original threshold; the best network without them stays at 30.7%. [`swap_test`](experiments/swap_test)
exchanges only the alarm, or only the evasive search, between the network with true speeds and one with plain memory. The
alarm accounts for the whole difference between the two.

**What helps.** [`memory_test`](experiments/memory_test) and [`rival_test`](experiments/rival_test) compare ways to get
motion out of past rays. Each system drives at several alarm levels. The score is the fewest collisions at which it still
arrives as often as original ABS, read off straight lines between neighbouring levels:

![Collisions of each system with exact rays and with wrong and late rays](figures/moving_obstacles.png)

- Against a recurrent network that learned to imitate the one with true speeds, and the speeds as a second output, the
  learned estimate gains 0.0 points with wrong and late rays (1.9, −1.1, −0.7). The mark, set beforehand, was 3 points on
  average and a gain with every policy: **missed**.
- It beats a tuned Kalman tracker by 8.1 points there, with all three walking policies. That says little, because the
  tracker is then worse than a network without memory.
- Among standing obstacles nothing is lost. At the alarm level of 2%, 86.7% arrive and 2.0% collide, against 76.1 and 3.9 for
  the original.
- At that same fixed level, 65.8% arrive and 27.1% collide among walking obstacles, against 54.0 and 38.0 for the original.
  With wrong and late rays it is 58.0 and 36.6, against 49.8 and 43.7.
- Of the original's 38.0 points, 15.9 are hits from outside the 90 degrees that the rays cover, where at best the memory
  of an earlier sighting could help. 9.1 hit a robot that already stands at its goal; the two overlap.

## Where it stopped, and why

Memory trained with privileged information is an established recipe
([RMA](https://arxiv.org/abs/2107.04034); for the ABS safety network, [BAS](https://arxiv.org/abs/2501.04276)). Once it matched the
explicit speed estimate, there was no new method left to claim. With wrong and late rays about 10 points still separate both
from a network that is given the true speeds. That gap is open.

**Limits.** Simulation only, one robot model, one walking speed for obstacles, three walking policies, one training run
for each network, and the maps used during development. Nothing here was tested on hardware.

## Code

| Folder | What is in it |
|---|---|
| [`scripts/`](scripts) | Training and testing of ABS with the unchanged official code |
| [`results/`](results) | The reproduction tests, and in [`side_checks`](results/side_checks) the numbers of smaller checks, whose scripts are not here |
| [`experiments/error_test`](experiments/error_test) | Sensor errors, moving obstacles, and planners for stuck robots |
| [`experiments/safety_test`](experiments/safety_test) | Safety networks that differ in what they see and how they learn |
| [`experiments/swap_test`](experiments/swap_test) | Alarm of one network, evasive search of another |
| [`experiments/memory_test`](experiments/memory_test) | Networks that use the past: danger directly, or estimated speeds |
| [`experiments/rival_test`](experiments/rival_test) | The last comparison: speed estimate, Kalman tracker, memory that learns the danger directly |
| [`first_attempt/`](first_attempt) | What I tried first, in August 2026, and its results |

Each experiment has a `run.sh` that runs it and writes its numbers as JSON files. `figures/moving_obstacles.py` draws the
figure above. The recordings and the trained networks are not included.

**Setup.** Python 3.8 with PyTorch, SciPy, Matplotlib and TensorBoard, `ffmpeg`, an NVIDIA GPU with 8 GB,
[Isaac Gym Preview 4](https://developer.nvidia.com/isaac-gym) unpacked as `isaacgym/` and the [official ABS code](https://github.com/LeCAR-Lab/ABS) at commit `9b95329` as `official/`. Then:

```bash
export ABS_ENV=/path/to/conda/env
source scripts/env.sh
scripts/install_packages.sh

scripts/train.sh walking 3 4 5         # 4,000 iterations
scripts/train.sh longer 3 4 5          # continued to 10,000
scripts/train.sh recovery 0 1 2
scripts/train.sh safety 3 4 5
python scripts/abs_test.py system      # or walking, walking_4000, recovery, system_ours
scripts/record.sh                      # what happens to robots that run out of time

experiments/error_test/run.sh none still moving drift_high rays_high
for step in train judge drive equal still; do experiments/safety_test/run.sh $step; done
for step in collect learn drive "still 2"; do experiments/memory_test/run.sh $step; done
experiments/rival_test/run.sh
experiments/swap_test/run.sh
```

Tests: in the folder of a `test_*.py` file, `python -m unittest test_NAME`, one file at a time.

The limits in the JSON files belong to the networks trained here. After training new ones, run the steps in this order, because
each step writes the limits that the next one uses.

## First attempt

Before this, in August 2026, I tried to let the safety network keep learning from the robot's own runs when goals are farther
away than in its training. With both walking policies I used then, retraining raised the collisions at normal distances (5.1 →
7.2% and 10.3 → 15.1%). It repaired far goals with one policy only, and the other had no failure to repair. The results
and the mistakes I found in my code are in [`first_attempt`](first_attempt).

## Credit

ABS is the work of Tairan He, Chong Zhang, Wenli Xiao, Guanqi He, Changliu Liu and Guanya Shi. Their
[code](https://github.com/LeCAR-Lab/ABS) is licensed under CC BY-NC 4.0 and is not included here, apart from a few lines in
[`test_networks.py`](experiments/safety_test/test_networks.py) that check my version of the training against theirs.

```bibtex
@inproceedings{he2024agile,
  title     = {Agile But Safe: Learning Collision-Free High-Speed Legged Locomotion},
  author    = {He, Tairan and Zhang, Chong and Xiao, Wenli and He, Guanqi and Liu, Changliu and Shi, Guanya},
  booktitle = {Robotics: Science and Systems (RSS)},
  year      = {2024}
}
```
