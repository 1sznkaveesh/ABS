"""The learned networks of the last comparison. Usage: rivals.py clear|noisy KIND, with IN the recording to learn
from, JUDGE the one to judge, TRUTH the networks of ../safety_test and OUT the file to write. KIND is "ours",
"memory, imitates" or "memory, whole". Needs no simulator.
"""

import os, sys
import torch, torch.nn as nn
from networks import OFFICIAL, whole_runs
from speeds import Estimated, Speeds, load
from students import learn, report, squared, whole
from worn import wear


class Direct(Speeds):
    """Gives the danger directly from what it remembers. It is the estimator with one more output, and the speeds
    are only something more to learn.
    """

    def __init__(self, numbers):
        super().__init__(numbers)
        self.value = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1), nn.Tanh())

    def judge(self, x, before=None, new=None):
        out, after = self.recall(x, before, new)
        return self.value(out)[..., 0], after

    def forward(self, x):
        return self.judge(x)[0]


class Both(nn.Module):
    """The danger and the speeds, to learn them together."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        out, _ = self.net.recall(x)
        return torch.cat([self.net.value(out), self.net.told(out, x)], -1)


def both(error):
    return error[..., 0] ** 2 + (error[..., 1:] ** 2).mean(-1)


def main():
    world, kind = sys.argv[1:]
    torch.manual_seed(1)
    steps, flags, goal, crash = load(os.environ["IN"])
    done = flags[..., 0].bool()
    which = whole(done)
    truth = torch.load(os.environ["TRUTH"])["truth whole Adam"]
    speeds = steps[..., 30:]
    if kind == "memory, imitates":
        with torch.no_grad():
            danger = torch.cat(
                [
                    truth(torch.cat([part[..., :OFFICIAL], part[..., 30:]], -1).float())[..., 0]
                    for part in steps.split(500)
                ]
            )  # of the clear rays, as this network has learned
    elif kind == "memory, whole":
        danger, _ = whole_runs(crash, goal, done)
    if world == "noisy":
        wear(steps, 1)
    if kind == "ours":
        net = Speeds(steps).cuda()
        errors = learn(net, squared, steps, speeds, which, batch=80)
        net = Estimated(net, truth)
    else:
        net = Direct(steps).cuda()
        errors = learn(Both(net), both, steps, torch.cat([danger[..., None].half(), speeds], -1), which, batch=80)
    report(f"{world}, {kind}", errors)
    torch.save({kind: net}, os.environ["OUT"] + ".pt")


if __name__ == "__main__":
    import rivals

    rivals.main()  # so that the saved networks belong to this module and others can load them
