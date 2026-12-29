"""../error_test/with_errors.py with another safety network: NETWORKS is a file written by learn.py, NETWORK the
name of one of them or "now original", LIMIT the value above which it warns. The official programs are not
changed.
"""

import os, sys
import isaacgym  # noqa: F401  must come before torch
import torch
from legged_gym.envs.base import legged_robot_pos
import with_errors
from networks import Inputs, SEES


class Chosen(torch.nn.Module):
    """Takes the place of the official safety network and adds what the chosen one sees besides the official
    inputs. Its values are shifted, because the official program always warns above -0.05.
    """

    def __init__(self, network, name, inputs, limit):
        super().__init__()
        self.network, self.sees, self.inputs, self.shift = network, SEES.get(name.split()[0]), inputs, limit + 0.05

    def forward(self, x):
        robots = slice(None)
        if x.requires_grad:  # the search for the recovery command, only for some robots
            caller = sys._getframe()
            while caller.f_code.co_name != "play":
                caller = caller.f_back
            robots = caller.f_locals["where_recovery"]
        elif len(x) != len(self.inputs.now):
            return x.new_zeros(len(x), 1)  # the three examples of the official program, whose values it does not use
        return self.answer(x, robots) - self.shift

    def measured(self):
        return self.inputs.env.compute_observations.rays.recent[
            0
        ].log2()  # the rays with the errors of the sensor, before the official program shortens some of them

    def answer(self, x, robots):
        return self.network(torch.cat([x, self.inputs.now[robots]], 1)[:, self.sees])


def main(chosen=Chosen):
    sys.path.insert(0, os.path.join(os.environ["ABS_GYM"], "scripts"))
    import testbed

    make, load, seen, name = testbed.task_registry.make_env, torch.load, [], os.environ["NETWORK"]

    def made(*a, **k):
        env, config = make(*a, **k)
        env.compute_observations = Inputs(env, legged_robot_pos, lambda: env.compute_observations.movers.velocity)
        seen.append(env.compute_observations)
        return env, config

    def opened(path, *a, **k):
        return (
            chosen(
                {**load(os.environ["NETWORKS"]), "now original": load(path)}[name],
                name,
                seen[0],
                float(os.environ["LIMIT"]),
            )
            if "/RA/" in str(path)
            else load(path, *a, **k)
        )

    testbed.task_registry.make_env, torch.load = made, opened
    with_errors.main()


if __name__ == "__main__":
    main()
