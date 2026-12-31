#!/usr/bin/env python3
"""Tune the settings of tracker.py for both worlds and write settings.json. Usage: tune.py. It draws settings at
random, then again around the best ones, and keeps those with the smallest squared error of the speeds, the
error that the estimator learns by, on runs of the recordings from which the estimator learns.
"""

import json, os
import numpy as np, torch
from judged import runs
from speeds import met
from students import cut
from tracker import SETTINGS, Tracker
from worn import wear

HERE = os.path.dirname(os.path.abspath(__file__))
MEMORY = f"{HERE}/../memory_test"
STEPS, ROBOTS, TRIED, RUNS, ROUNDS = (
    1500,
    100,
    60,
    100,
    12,
)  # of each recording; settings compared at once, on this many new runs each time


def some_steps(noisy):
    """The first steps of some robots of the three recordings, side by side, and their whole runs."""
    steps, done = [], []
    for s in "345":
        numbers, flags = [
            torch.from_numpy(
                np.load(f"{MEMORY}/learn_seed{s}_{part}.npy", mmap_mode="r")[:STEPS, :ROBOTS].copy()
            ).cuda()
            for part in ("numbers", "flags")
        ]
        steps.append(torch.cat([numbers[..., :30], torch.cat([met(part) for part in numbers.split(100)]).half()], -1))
        done.append(flags[..., 0].bool())
    steps, done = torch.cat(steps, 1), torch.cat(done, 1)
    if noisy:
        wear(steps, 1)
    return steps, torch.tensor(np.array(list(runs(done.cpu().numpy()))), device="cuda")


@torch.no_grad()
def errors(settings, steps, which):
    """The mean squared error of each of these settings (setting, value) on the same runs."""
    x, valid = cut(steps, which)
    every = len(settings)
    tracker = Tracker(dict(zip(SETTINGS, settings.repeat_interleave(len(which), 0).T))).cuda()
    wrong = (tracker(x.repeat(1, every, 1)) - x[..., 30:].repeat(1, every, 1)) ** 2
    return (wrong.mean(-1).unflatten(1, (every, len(which))) * valid[:, None]).sum((0, 2)) / valid.sum()


def main():
    found = {}
    for world in ("clear", "noisy"):
        torch.manual_seed(1)
        steps, which = some_steps(world == "noisy")
        start = torch.tensor([*SETTINGS.values()], device="cuda")
        tried, score = start[None], torch.zeros(1, device="cuda")
        test = which[torch.randperm(len(which), device="cuda")[:400]]
        for wide in np.geomspace(1.5, 0.1, ROUNDS):  # the natural logarithm of each setting is moved by this much
            best = tried[score.argsort()[:10]]
            tried = torch.cat(
                [
                    best,
                    best[torch.randint(len(best), (TRIED - len(best),), device="cuda")]
                    * torch.exp(wide * torch.randn(TRIED - len(best), len(start), device="cuda")),
                ]
            )
            score = errors(tried, steps, which[torch.randperm(len(which), device="cuda")[:RUNS]])
        best = tried[score.argsort()[:5]]
        final = errors(torch.cat([start[None], best]), steps, test)
        found[world] = dict(zip(SETTINGS, [round(v, 4) for v in best[final[1:].argmin()].tolist()]))
        print(
            f"{world}: error {final[1:].min():.4f} "
            f"(before tuning {final[0]:.4f}, all standing {errors_of_nothing(steps, test):.4f}) with {found[world]}",
            flush=True,
        )
    with open(f"{HERE}/settings.json", "w") as file:
        json.dump(found, file, indent=1)


def errors_of_nothing(steps, which):
    x, valid = cut(steps, which)
    return (x[..., 30:].float() ** 2).mean(-1)[valid].mean().item()


if __name__ == "__main__":
    main()
