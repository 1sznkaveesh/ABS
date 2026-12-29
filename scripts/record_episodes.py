"""Record whole episodes of the official test program, which is not changed: before each simulation step its own
variables are read.
EVAL_SEED fixes the random numbers, RECORD_TO is the file to write, EPISODES the least number of episodes
(10,000); it goes on until every robot has finished one.
"""

import os, runpy, sys
import isaacgym  # noqa: F401  must come before torch
import numpy as np, torch

sys.path.insert(0, os.path.join(os.environ["ABS_GYM"], "scripts"))
import testbed

OUTCOMES = ("collision", "reach", "timeout")


class Recorder:
    """Takes the place of env.step. Positions are in metres, relative to the goal."""

    def __init__(self, env, path, episodes):
        self.env, self.step, self.path, self.episodes = env, env.step, path, episodes
        self.steps, self.ended, self.obstacles, self.now = [], [], [], None

    def __call__(self, actions):
        caller = sys._getframe(1)
        play = caller.f_locals  # the variables of testbed.play
        if caller.f_code.co_name != "play":
            return self.step(actions)  # loading the policy also takes a step
        if self.steps:
            self.note_ended(play)
        if len(self.ended) >= self.episodes and len({robot for _, robot, _ in self.ended}) == len(self.now):
            self.save(play)  # robots that crash early start again and could fill the number alone
        s, goal = self.env.root_states, self.env.position_targets[:, :2]
        x, y, z, w = s[:, 3:7].T
        heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        self.steps.append(
            torch.cat(
                [s[:, :2] - goal, heading[:, None], play["v_pred"].detach(), play["current_recovery_status"][:, None]],
                1,
            )
            .half()
            .cpu()
        )
        self.now = torch.stack([o[:, :2] - goal for o in self.env.root_states_obj], 1).half().cpu()
        return self.step(actions)

    def note_ended(self, play):
        for number, outcome in enumerate(OUTCOMES):
            for robot in play[f"where_{outcome}"].tolist():
                self.ended.append((len(self.steps) - 1, robot, number))
                self.obstacles.append(self.now[robot])

    def save(self, play):
        counts = [sum(e[2] == number for e in self.ended) for number in range(3)]
        official = [play[f"total_n_{o}"] for o in OUTCOMES]
        if counts != official:
            sys.exit(f"recorded {counts} but the official program counted {official}")
        part = self.path + ".part.npz"  # renamed when complete, so a stopped run is not taken for a finished one
        np.savez_compressed(
            part,
            steps=torch.stack(self.steps).numpy(),
            ended=np.array(self.ended),
            obstacles=torch.stack(self.obstacles).numpy(),
        )
        os.replace(part, self.path)
        print("recorded", dict(zip(OUTCOMES, counts)))
        sys.stdout.flush()
        os._exit(0)  # Isaac Gym can crash while closing


def recorded(*a, make=testbed.task_registry.make_env, **k):
    env, config = make(*a, **k)
    env.step = Recorder(env, os.environ["RECORD_TO"], int(os.environ.get("EPISODES", 10000)))
    return env, config


testbed.task_registry.make_env = recorded
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "testbed_seeded.py"))
