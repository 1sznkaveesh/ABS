"""../safety_test/drive.py with a network of students.py, which remembers while it drives. NETWORKS is a file
written by students.py; the rest is as there.
"""

import drive
import torch
from students import Memory


class Remembers(drive.Chosen):
    """The memory begins empty in every run and takes in each step once. The search for the recovery command puts
    other speeds into the present step, but keeps the memory of the steps before.
    """

    before = after = None

    def answer(self, x, robots):
        net, x = self.network, torch.cat([x, self.measured()[robots]], 1)
        if not isinstance(net, Memory):
            return net(x)[:, None]
        if x.requires_grad:
            return net.net(net.memory(net.seen(x)[None], self.before[None, robots])[0][0])
        if self.after is None:
            self.after = x.new_zeros(len(x), net.memory.hidden_size)
            return x.new_full((len(x), 1), -1.0)  # the official program asks once before it has looked
        self.before = self.after * (self.inputs.env.episode_length_buf > 0)[:, None]
        out, after = net.memory(net.seen(x)[None], self.before[None])
        self.after = after[0].detach()
        return net.net(out[0])


if __name__ == "__main__":
    drive.main(Remembers)
