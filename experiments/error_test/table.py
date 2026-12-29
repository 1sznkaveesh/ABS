#!/usr/bin/env python3
"""Every system under every set of errors, on the same maps. Usage: table.py. Uses no GPU. Writes summary.json."""

import glob, json, os
from multiprocessing import Pool
import numpy as np
from timeouts import fate, first_episodes

HERE = os.path.dirname(os.path.abspath(__file__))

POLICIES, MAPS, SYSTEMS = (3, 4, 5), (61, 62, 63), ("original", "random", "memory", "close", "whole")


def read(path):
    """What became of each robot, where it began, whether it ended where it believed the goal to be, and how close
    it came to the middle of an obstacle.
    """
    run = first_episodes(path)
    outcome = np.array([fate(o, x) for o, x, _ in run])
    begins = np.array([x[0, :3] for _, x, _ in run])
    first = np.load(path.replace(".npz", ".first.npz"))
    return outcome, begins, (np.hypot(*first["believed"].T) < 0.65) & (outcome != "collision"), first["closest"]


def main():
    levels = sorted({os.path.basename(f).split("-")[0] for f in glob.glob(f"{HERE}/*-*_seed*.first.npz")})
    names = [
        (level, system)
        for level in levels
        for system in SYSTEMS
        if len(glob.glob(f"{HERE}/{level}-{system}_seed*.first.npz")) == 9
    ]
    with Pool(8) as pool:
        found = pool.map(
            read,
            [f"{HERE}/{level}-{system}_seed{s}_eval{e}.npz" for level, system in names for s in POLICIES for e in MAPS],
        )
    summary = {}
    for i, (level, system) in enumerate(names):
        runs = found[9 * i : 9 * i + 9]
        assert all((r[1] == b[1]).all() for r, b in zip(runs, found)), "not the same starts"
        policies = []
        for p in range(3):
            outcome, _, believed, closest = [np.concatenate(x) for x in zip(*runs[3 * p : 3 * p + 3])]
            policies.append(
                {
                    "arrives": (outcome == "reach").mean(),
                    "collides": (outcome == "collision").mean(),
                    "stuck": (outcome == "stuck").mean(),
                    "arrives where it believes the goal is": believed.mean(),
                    "came within 0.55 m of the middle of an obstacle": (closest < 0.55).mean(),
                }
            )
        summary[f"{level} {system}"] = {
            k: {
                "average": round(100 * np.mean([p[k] for p in policies]), 1),
                "policies": [round(100 * p[k], 1) for p in policies],
            }
            for k in policies[0]
        }
        print(
            f"{level:22}{system:10}"
            + " ".join(f"{summary[f'{level} {system}'][k]['average']:6.1f}" for k in policies[0])
        )
    with open(f"{HERE}/summary.json", "w") as file:
        json.dump(summary, file, indent=1)


if __name__ == "__main__":
    main()
