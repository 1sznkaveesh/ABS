#!/usr/bin/env python3
"""Collisions at equal arrivals in both worlds, and the marks. Usage: verdict.py. Reads what is there, uses no GPU
and writes verdict.json.
"""

import json, os
import numpy as np
from drives import file_name, files, score, shares

HERE = os.path.dirname(os.path.abspath(__file__))
MEMORY, SAFETY = f"{HERE}/../memory_test", f"{HERE}/../safety_test"
MEMORIES = ("memory, imitates", "memory, whole")
NAMES = ("ours", "tracker", *MEMORIES, "now step Adam", "truth whole Adam", "now original")
LEVELS = ("5", "3.5", "2", "1", "0.5", "-0.05")
EARLIER = {
    ("now original", "-0.05"): f"{HERE}/../error_test/moving-original",
    ("truth whole Adam", "5"): f"{SAFETY}/equal-truth_whole_Adam",
    ("truth whole Adam", "1"): f"{MEMORY}/drive-1-truth_whole_Adam",
    ("truth whole Adam", "-0.05"): f"{SAFETY}/moving-truth_whole_Adam",
    ("now step Adam", "-0.05"): f"{SAFETY}/moving-now_step_Adam",
    **{("ours", level): f"{MEMORY}/drive-{level}-estimated_speeds" for level in LEVELS[:-1]},
    **{("now step Adam", level): f"{MEMORY}/drive-{level}-now_step_Adam" for level in LEVELS[:-1]},
}  # recordings of the clear world from the tests before


def passes(ours, rival):
    less = np.subtract(rival, ours)
    return bool(less.mean() >= 3 and (less > 0).all())


def main():
    limits, found = json.load(open(f"{HERE}/limits.json")), {}
    for world in limits:
        starts = {
            (name, level): EARLIER.get(
                (name, level) if world == "clear" else None,
                f"{HERE}/{world}-{level}-{file_name(name)}",
            )
            for name in NAMES
            for level in LEVELS
        }
        starts = {key: start for key, start in starts.items() if all(map(os.path.exists, files(start)))}
        share = dict(zip(starts, shares([*starts.values()])))
        asked = share["now original", "-0.05"][:, 0]
        found[world] = {
            "asked": asked.round(1).tolist(),
            "points": {
                f"{name} {level}": {"arrives": s[:, 0].round(1).tolist(), "collides": s[:, 1].round(1).tolist()}
                for (name, level), s in share.items()
            },
            "scores": {},
        }
        for name in dict.fromkeys(name for name, _ in share):
            threshold = lambda level, p: -0.05 if level == "-0.05" else limits[world][str(p + 3)][name][level]
            mine = [level for n, level in share if n == name]
            found[world]["scores"][name] = [
                score(
                    [tuple(share[name, level][p]) for level in sorted(mine, key=lambda level: threshold(level, p))],
                    asked[p],
                )
                for p in range(3)
            ]
        print(f"\n{world} world, arrives / collides, average of the policies")
        [
            print(
                f"{name:20}"
                + "".join(
                    f"{level:>7}: {share[name, level][:, 0].mean():4.1f} / {share[name, level][:, 1].mean():4.1f}"
                    for level in LEVELS
                    if (name, level) in share
                )
            )
            for name in found[world]["scores"]
        ]
        print(f"fewest collisions with at least {asked.round(1).tolist()}% arrivals, policies 3, 4, 5")
        [
            print(f"{name:20}{np.mean(s):6.1f}  {np.round(s, 1).tolist()}")
            for name, s in sorted(found[world]["scores"].items(), key=lambda item: np.mean(item[1]))
        ]
    clear, noisy = (found.get(world, {"scores": {}})["scores"] for world in ("clear", "noisy"))
    if all(name in clear for name in MEMORIES):
        print("better memory network:", min(MEMORIES, key=lambda name: np.mean(clear[name])))
    for rival in ("tracker", *MEMORIES):
        if "ours" in noisy and rival in noisy:
            print(
                f'noisy world, mark against "{rival}" (3 points fewer collisions, fewer with every policy): '
                f"{'met' if passes(noisy['ours'], noisy[rival]) else 'missed'}, "
                f"{np.subtract(noisy[rival], noisy['ours']).round(1).tolist()}"
            )
    with open(f"{HERE}/verdict.json", "w") as file:
        json.dump(found, file, indent=1)


if __name__ == "__main__":
    main()
