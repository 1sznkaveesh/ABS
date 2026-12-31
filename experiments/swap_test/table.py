#!/usr/bin/env python3
"""Which half of the better system wins back its lead, the alarm or the search? Usage: table.py.

Reads the recordings, uses no GPU and writes summary.json.
"""

import json, os

from drives import shares

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEMS = {
    "memory, whole system": f"{HERE}/../memory_test/drive-5-memory_chance",
    "alarm of truth, search of memory": f"{HERE}/recordings/alarm_truth_search_memory",
    "alarm of memory, search of truth": f"{HERE}/recordings/alarm_memory_search_truth",
    "truth, whole system": f"{HERE}/../safety_test/moving-truth_whole_Adam",
}


def main():
    share = dict(zip(SYSTEMS, shares([*SYSTEMS.values()])))
    collides = {name: s[:, 1].mean() for name, s in share.items()}
    for name, s in share.items():
        print(
            f"{name:34} arrives {s[:, 0].mean():5.1f} {s[:, 0].round(1).tolist()}  "
            f"collides {s[:, 1].mean():5.1f} {s[:, 1].round(1).tolist()}"
        )
    worst = collides["memory, whole system"]
    gap = worst - collides["truth, whole system"]
    for name in [*SYSTEMS][1:3]:
        print(f"{name}: wins back {worst - collides[name]:.1f} of {gap:.1f} points")
    with open(f"{HERE}/summary.json", "w") as file:
        json.dump(
            {
                name: {"arrives": s[:, 0].round(1).tolist(), "collides": s[:, 1].round(1).tolist()}
                for name, s in share.items()
            },
            file,
            indent=1,
        )


if __name__ == "__main__":
    main()
