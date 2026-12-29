"""../safety_test/drive.py with a network of speeds.py, which estimates the speeds of the obstacles while it
drives. NETWORKS is a file written by speeds.py; the rest is as there.
"""

import drive
import torch
from networks import RAYS


class Estimates(drive.Chosen):
    """The memory begins empty in every run and takes in each step once. The search for the recovery command puts
    other speeds of the robot into the present step, but keeps the estimated speeds of the obstacles.
    """

    speeds = before = None

    def answer(self, x, robots):
        net = self.network
        if x.requires_grad:
            return net.safety(torch.cat([x, self.speeds[robots]], 1))
        if self.speeds is None:
            self.speeds = x.new_zeros(len(x), 2 * RAYS)
            return x.new_full((len(x), 1), -1.0)  # the official program asks once before it has looked
        with torch.no_grad():
            speeds, self.before = net.speeds.step(
                torch.cat([x, self.measured()], 1)[None], self.before, self.inputs.env.episode_length_buf == 0
            )
        self.speeds = speeds[0]
        return net.safety(torch.cat([x, self.speeds], 1))


if __name__ == "__main__":
    drive.main(Estimates)
