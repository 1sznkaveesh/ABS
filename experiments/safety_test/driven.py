#!/usr/bin/env python3
"""The full system with each safety network against the original on the same maps. Usage: driven.py
moving|equal|still. Reads what `run.sh drive|equal|still` wrote, uses no GPU and writes the table as SET.json.
"""

import glob, json, os, sys
from multiprocessing import Pool
import numpy as np
from timeouts import fate, first_episodes

HERE = os.path.dirname(os.path.abspath(__file__))

POLICIES, MAPS = (3, 4, 5), (61, 62, 63)


def read(path):
    run = first_episodes(path)
    return np.array([fate(o, x) for o, x, _ in run]), np.array(
        [x[0, :3] for _, x, _ in run]
    )  # what became of each robot, and where it began


def main():
    which = sys.argv[1]
    files = {
        "original": f"{HERE}/../error_test/{'none' if which == 'still' else 'moving'}-original"
    }  # with the threshold of ABS
    for path in glob.glob(f"{HERE}/{which}-*_seed3_eval61.npz"):
        files[os.path.basename(path)[len(which) + 1 : -17]] = path[:-17]
    files = {name: [f"{start}_seed{s}_eval{e}.npz" for s in POLICIES for e in MAPS] for name, start in files.items()}
    files = {name: f for name, f in files.items() if all(map(os.path.exists, f))}
    with Pool(8) as pool:
        found = pool.map(read, sum(files.values(), []))
    summary = {}
    for i, name in enumerate(files):
        runs = found[9 * i : 9 * i + 9]
        assert all((r[1] == o[1]).all() for r, o in zip(runs, found)), "not the same starts"
        fates = [np.concatenate([r[0] for r in runs[p : p + 3]]) for p in (0, 3, 6)]
        summary[name] = {
            what: [round(100 * (f == kind).mean(), 1) for f in fates]
            for what, kind in (("arrives", "reach"), ("collides", "collision"), ("stuck", "stuck"))
        }
    print(f"{'average (policies 3, 4, 5), %':32}" + "".join(f"{what:28}" for what in ("arrives", "collides", "stuck")))
    for name, row in sorted(summary.items(), key=lambda item: np.mean(item[1]["collides"])):
        print(f"{name:32}" + "".join(f"{f'{np.mean(v):5.1f}  ' + str(tuple(v)):28}" for v in row.values()))
    with open(f"{HERE}/{which}.json", "w") as file:
        json.dump(summary, file, indent=1)


if __name__ == "__main__":
    main()
