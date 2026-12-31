#!/usr/bin/env python3
"""How early do the networks warn? Usage: judged.py. Reads what `run.sh judge` wrote, uses no GPU and writes
limits.json, the value above which each network warns in 5% of the steps of calm runs, for `run.sh equal`.
"""

import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BEFORE = (50, 25, 15, 10)  # steps of 0.02 s before the crash
FALSE_ALARMS = 0.05


def runs(done):
    """First and last step and robot of every run that begins and ends in the record."""
    for robot in range(done.shape[1]):
        ends = np.flatnonzero(done[:, robot])
        for a, b in zip(ends[:-1], ends[1:]):
            yield a + 1, b, robot


def warned(values, crash, walks_seen, done):
    """For each network the share of the hits by a walking obstacle in view it had warned of, BEFORE by BEFORE,
    when each may warn in 5% of the steps of runs without a crash. Also the number of hits.
    """
    calm, hits = [], []
    for a, b, robot in runs(done):
        if not crash[b, robot]:
            calm.append(values[a : b + 1, robot])
        elif b - a >= BEFORE[0] and walks_seen[max(a, b - 25) : b + 1, robot].mean() > 0.5:
            hits.append(values[b - np.array(BEFORE), robot])
    limit = np.quantile(np.concatenate(calm).astype(np.float32), 1 - FALSE_ALARMS, axis=0)
    return (np.stack(hits) > limit).mean(0), len(hits), limit


def main():
    every, limits = [], {}
    for path in sorted(glob.glob(f"{HERE}/networks_seed*_judged.npz")):
        f = np.load(path)
        walks, seen = np.moveaxis(f["nearest_walks_seen"], -1, 0)
        crash, done = np.moveaxis(f["crash_done"], -1, 0)
        share, hits, limit = warned(f["values"], crash, walks & seen, done)
        every.append(share)
        names = f["networks"]
        limits[os.path.basename(path)[13]] = dict(zip(names.tolist(), limit.tolist()))
        print(
            f"{os.path.basename(path)}: {hits} hits by a walking obstacle in view; "
            f"warned 0.5 s before, and the limit for 5% false alarms: "
            + ", ".join(f"{n} {100 * q:.0f}% ({l:.2f})" for n, q, l in zip(names, share[1], limit))
        )
    with open(f"{HERE}/limits.json", "w") as file:
        json.dump(limits, file, indent=1)
    print("\naverage of the policies, % warned before the hit by " + ", ".join(f"{0.02 * b:.1f} s" for b in BEFORE))
    for name, share in zip(names, np.mean(every, 0).T):
        print(f"{name:22}" + " ".join(f"{100 * q:6.1f}" for q in share))


if __name__ == "__main__":
    main()
