#!/usr/bin/env python3
"""Write the network of the tracker, and into limits.json for each network of a world the values above which it
warns in 5, 3.5, 2, 1 and 0.5% of the steps of runs without a crash. Usage: levels.py clear|noisy.
"""

import glob, json, os, sys
import numpy as np, torch
from limits import limits
from networks import OFFICIAL
from speeds import Estimated, load
from students import answers, whole
from tracker import Tracker
from worn import wear

HERE = os.path.dirname(os.path.abspath(__file__))
LIMITS = f"{HERE}/limits.json"


def main():
    world = sys.argv[1]
    found = json.load(open(LIMITS)) if os.path.exists(LIMITS) else {}
    settings = json.load(open(f"{HERE}/settings.json"))[world]
    found[world] = {}
    for s in "345":
        old = torch.load(f"{HERE}/../safety_test/networks_seed{s}.pt")
        truth = old["truth whole Adam"]
        torch.save({"tracker": Estimated(Tracker(settings), truth).cuda()}, f"{HERE}/{world}-tracker_seed{s}.pt")
        networks = {
            "now step Adam": lambda x: old["now step Adam"](x[..., :OFFICIAL].float())[..., 0],
            "truth whole Adam": lambda x: truth(torch.cat([x[..., :OFFICIAL], x[..., 30:]], -1).float())[..., 0],
        }
        for path in glob.glob(f"{HERE}/{world}-*_seed{s}.pt"):
            networks.update(torch.load(path))
        if world == "clear":
            networks["ours"] = torch.load(f"{HERE}/../memory_test/speeds_seed{s}.pt")["estimated speeds"]
        steps, flags, *_ = load(f"{HERE}/../memory_test/judge_seed{s}")
        done, crash = flags[..., 0].bool(), flags[..., 1].bool().cpu().numpy()
        which = whole(done)
        if world == "noisy":
            wear(steps, 2)
        values = torch.stack([answers(net, steps, which, batch=800) for net in networks.values()], -1).cpu().numpy()
        found[world][s] = limits(np.array(list(networks)), values, crash, done.cpu().numpy())
    with open(LIMITS, "w") as file:
        json.dump(found, file, indent=1)


if __name__ == "__main__":
    main()
