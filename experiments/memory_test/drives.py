#!/usr/bin/env python3
"""Do the networks that use the past avoid hits? Collisions at equal arrivals. Usage: drives.py. Reads what `run.sh
drive`, `run.sh still` and the earlier driving tests wrote, uses no GPU and writes the points as drives.json.
"""

import glob, json, os
from multiprocessing import Pool
import numpy as np
from driven import MAPS, POLICIES, read

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = f"{HERE}/../safety_test"
CANDIDATES, RIVALS = ("estimated speeds", "memory, chance"), (
    "now original",
    "now step SGD",
    "now step Adam",
    "present, chance",
)
OTHERS = ("estimated speeds, adapted", "memory, chance, clear rays", "past whole Adam", "truth whole Adam")


def score(points, least):
    """The fewest collisions with at least this many arrivals, on the straight lines between neighbouring points
    (arrives, collides).
    """
    enough = [c for a, c in points if a >= least] + [
        c + (d - c) * (least - a) / (b - a)
        for (a, c), (b, d) in zip(points, points[1:])
        if min(a, b) < least < max(a, b)
    ]
    return min(enough, default=float("inf"))


def file_name(network):
    """As file_name in common.sh."""
    return network.replace(", ", "_").replace(" ", "_")


def files(start):
    return [f"{start}_seed{s}_eval{e}.npz" for s in POLICIES for e in MAPS]


def shares(starts):
    """How many robots arrive and collide, in %, by system, policy and these two. The names of a system's
    recordings begin with `starts`; all systems begin at the same places.
    """
    with Pool(8) as pool:
        runs = pool.map(read, sum(map(files, starts), []))
    assert all((r[1] == runs[i % 9][1]).all() for i, r in enumerate(runs)), "not the same starts"
    return (
        np.array([[(fate == what).mean() for what in ("reach", "collision")] for fate, _ in runs])
        .reshape(len(starts), 3, 3, 2)
        .mean(2)
        * 100
    )


def main():
    limits = {s: json.load(open(f"{HERE}/limits.json"))[str(s)] for s in POLICIES}
    found = {}
    for name in (
        *CANDIDATES,
        *RIVALS,
        *OTHERS,
    ):  # the beginning of the names of the files of each point, and its threshold with each policy
        file = file_name(name)
        found[name] = {
            **{
                f"{level}%": (f"{HERE}/drive-{level}-{file}", [limits[s][name][level] for s in POLICIES])
                for level in limits[3][name]
            },
            "-0.05": (
                f"{HERE}/../error_test/moving-original" if name == "now original" else f"{OLD}/moving-{file}",
                [-0.05] * 3,
            ),
        }
        if glob.glob(f"{OLD}/equal-{file}_seed*"):
            found[name]["5%"] = (f"{OLD}/equal-{file}", found[name]["5%"][1])
    points = [
        (name, level, start, limit)
        for name, levels in found.items()
        for level, (start, limit) in levels.items()
        if all(map(os.path.exists, files(start)))
    ]
    share = shares([start for _, _, start, _ in points])
    asked = share[[p[:2] for p in points].index(("now original", "-0.05")), :, 0]
    scores, table = {}, []
    for name in found:
        mine = [i for i, p in enumerate(points) if p[0] == name]
        scores[name] = [
            score([tuple(share[i, p]) for i in sorted(mine, key=lambda i: points[i][3][p])], asked[p]) for p in range(3)
        ]
        for i in sorted(mine, key=lambda i: points[i][3][0]):
            table.append(
                {
                    "network": name,
                    "level": points[i][1],
                    "arrives": share[i, :, 0].round(1).tolist(),
                    "collides": share[i, :, 1].round(1).tolist(),
                }
            )
            print(
                f"{name:28}{points[i][1]:>7}  "
                f"arrives {share[i, :, 0].mean():5.1f}  collides {share[i, :, 1].mean():5.1f}"
            )
    print(f"\nfewest collisions with at least {asked.round(1).tolist()}% arrivals, policies 3, 4, 5")
    for name in sorted(scores, key=lambda name: np.mean(scores[name])):
        print(f"{name:28}{np.mean(scores[name]):6.1f}  ", np.round(scores[name], 1).tolist())
    best = min(RIVALS, key=lambda name: np.mean(scores[name]))
    print(f"\nbest without memory: {best}")
    for name in CANDIDATES:
        less = np.subtract(scores[best], scores[name])
        print(
            f"{name}: {less.mean():.1f} points fewer collisions {less.round(1).tolist()}; "
            "first mark (5 on average, fewer with each policy): "
            f"{'met' if less.mean() >= 5 and (less > 0).all() else 'missed'}"
        )
    stills = [path[:-17] for path in glob.glob(f"{HERE}/still-*_seed3_eval61.npz")]
    original, *still = shares([f"{HERE}/../error_test/none-original", *stills]).round(1)
    print(
        f"\nwhere nothing moves, policies 3, 4, 5: "
        f"original arrives {original[:, 0].tolist()}, collides {original[:, 1].tolist()}"
    )
    nothing_moves = {"original": {"arrives": original[:, 0].tolist(), "collides": original[:, 1].tolist()}}
    for name, now in zip(stills, still):
        nothing_moves[os.path.basename(name)] = {"arrives": now[:, 0].tolist(), "collides": now[:, 1].tolist()}
        less, more = (original - now).mean(0) * (1, -1)
        print(
            f"{os.path.basename(name)}: arrives {now[:, 0].mean():.1f} {now[:, 0].tolist()}, "
            f"collides {now[:, 1].mean():.1f} {now[:, 1].tolist()}; "
            "second mark (at most 3 points fewer arrivals and 2 more collisions): "
            f"{'met' if less <= 3 and more <= 2 else 'missed'}"
        )
    with open(f"{HERE}/drives.json", "w") as file:
        json.dump({"points": table, "scores": scores, "nothing moves": nothing_moves}, file, indent=1)


if __name__ == "__main__":
    main()
