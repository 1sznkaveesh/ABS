"""../safety_test/drive.py with a network of rivals.py that gives the danger directly from what it remembers.
NETWORKS is a file written by rivals.py; the rest is as there.
"""

import drive
import torch


class Recalls(drive.Chosen):
    """The memory begins empty in every run and takes in each step once. The search for the recovery command puts
    other speeds of the robot into the present step, but keeps the memory of the steps before.
    """

    before = after = None
    asked = False

    def answer(self, x, robots):
        x = torch.cat([x, self.measured()[robots]], 1)[None]
        new = (self.inputs.env.episode_length_buf == 0)[robots]
        if x.requires_grad:
            return self.network.judge(x, self.before and [part[:, robots] for part in self.before], new)[0][0, :, None]
        if not self.asked:
            self.asked = True
            return x.new_full((x.shape[1], 1), -1.0)  # the official program asks once before it has looked
        self.before = self.after
        with torch.no_grad():
            value, self.after = self.network.judge(x, self.before, new)
        return value[0, :, None]


if __name__ == "__main__":
    drive.main(Recalls)
