#!/usr/bin/env python3
"""Write limits.json: for each walking policy and network the values above which it warns in 5, 3.5, 2, 1 and 0.5%
of the steps of runs without a crash. Usage: limits.py. Reads what `run.sh learn` here and `run.sh judge` there
wrote.
"""

import json, os
import numpy as np
from judged import runs

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = f"{HERE}/../safety_test"
LEVELS = (5, 3.5, 2, 1, 0.5)


def limits(names, values, crash, done):
    calm = np.concatenate([values[a : b + 1, robot] for a, b, robot in runs(done) if not crash[b, robot]]).astype(
        np.float32
    )
    return {
        name: dict(zip(map(str, LEVELS), column))
        for name, column in zip(
            names.tolist(), np.quantile(calm, [1 - level / 100 for level in LEVELS], axis=0).T.tolist()
        )
    }


if __name__ == "__main__":
    found = {}
    for s in "345":
        new, old = [np.load(f"{HERE}/{what}_seed{s}.npz") for what in ("students", "speeds")], np.load(
            f"{OLD}/networks_seed{s}_judged.npz"
        )
        done, crash = np.moveaxis(np.load(f"{HERE}/judge_seed{s}_flags.npy")[..., :2].astype(bool), -1, 0)
        crash_old, done_old = np.moveaxis(old["crash_done"], -1, 0)
        found[s] = {
            **{
                name: limit
                for some in new
                for name, limit in limits(some["names"], some["values"], crash, done).items()
            },
            **limits(old["networks"], old["values"], crash_old, done_old),
        }
    with open(f"{HERE}/limits.json", "w") as file:
        json.dump(found, file, indent=1)
