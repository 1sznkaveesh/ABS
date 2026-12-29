#!/usr/bin/env python3
"""Why do robots run out of time? Describes the recordings of record_episodes.py. Usage: timeouts.py FOLDER
Reads FOLDER/seedN.npz. Writes summary.json, and for each policy a picture and a video of nine timeouts picked
at random.
"""

import json, os, sys
from glob import glob
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation

DT, LAST = 0.02, 100  # seconds per step, and the last 2 seconds
OUTCOMES = ("collision", "reach", "timeout")
KINDS = ("stuck, switching", "stuck, recovery", "stuck, walking", "still approaching", "moving elsewhere")
WALKING, RECOVERY, INK, GREY = "#257de0", "#f47230", "#191919", "#c8c8c8"


def episodes(file):
    """Every episode as (outcome, steps, obstacles). A step is x, y, heading, value, recovery; the goal is at 0, 0."""
    r = np.load(file)
    every, start = r["steps"], {}
    for (end, robot, outcome), obstacles in zip(r["ended"], r["obstacles"]):
        yield OUTCOMES[outcome], every[start.get(robot, 0) : end + 1, robot].astype(float), obstacles
        start[robot] = end + 1


def distance(steps):
    return np.hypot(steps[:, 0], steps[:, 1])


def entered(steps):
    return int((np.diff(steps[:, 4], prepend=0) > 0).sum())  # times recovery took over


def kind(steps):
    """What the robot did in its last 2 seconds.."""
    end = steps[-LAST:]
    if np.hypot(*(end[:, :2] - end[-1, :2]).T).max() <= 0.5:  # it stayed within half a metre
        if (np.diff(end[:, 4]) > 0).sum() >= 2:
            return "stuck, switching"
        return "stuck, recovery" if end[:, 4].mean() >= 0.5 else "stuck, walking"
    return "still approaching" if distance(end)[0] - distance(end)[-1] >= 0.5 else "moving elsewhere"


def fate(outcome, steps):
    """collision, reach, stuck, still approaching or moving elsewhere"""
    return kind(steps).split(",")[0] if outcome == "timeout" else outcome


def first_episodes(file):
    """Each robot's first episode, in the order of the robots. Later maps depend on when robots finish."""
    robots = np.load(file)["ended"][:, 1]
    found = list(episodes(file))
    first = np.unique(robots, return_index=True)
    assert len(first[0]) == 1000, f"{file}: only {len(first[0])} robots finished an episode"
    return [found[i] for i in first[1]]


def describe(found):
    of = {o: [steps for outcome, steps, _ in found if outcome == o] for o in OUTCOMES}
    kinds = [kind(s) for s in of["timeout"]]
    return {
        "episodes": len(found),
        "timeouts_by_kind": {k: 100 * kinds.count(k) / max(len(kinds), 1) for k in KINDS},
        "outcomes": {
            o: {
                "share": 100 * len(e) / len(found),
                "time_in_recovery": 100 * np.mean([s[:, 4].mean() for s in e]),
                "times_entered_recovery": np.median([entered(s) for s in e]),
                "final_distance": np.median([distance(s)[-1] for s in e]),
                "closest_distance": np.median([distance(s).min() for s in e]),
            }
            for o, e in of.items()
            if e
        },
    }


def draw(timeouts, name):
    """Nine timeouts seen from above, as a picture and as a video at normal speed."""
    picked = [timeouts[i] for i in np.random.default_rng(0).permutation(len(timeouts))[:9]]
    figure, axes = plt.subplots(3, 3, figsize=(13, 10), layout="constrained")
    moving = []
    for ax in axes.flat[len(picked) :]:
        ax.axis("off")
    for ax, (steps, obstacles) in zip(axes.flat, picked):
        ax.set(xlim=(-8.2, 1.8), ylim=(-3.8, 3.8), aspect="equal", xticks=[], yticks=[])
        ax.set_title(f"{kind(steps)}, {distance(steps)[-1]:.1f} m short", fontsize=11, color=INK)
        for o in obstacles:
            ax.add_patch(plt.Circle(o, 0.4, color=GREY))
        ax.add_patch(plt.Circle((0, 0), 0.65, fill=False, color=INK, lw=1.5))
        ax.text(0, 0, "goal", ha="center", va="center", fontsize=8, color=INK)
        trail = ax.scatter(*steps[:, :2].T, s=5, c=np.where(steps[:, 4] > 0, RECOVERY, WALKING), zorder=3)
        moving.append((steps, trail, ax.plot([], [], color=INK, lw=4, solid_capstyle="round", zorder=4)[0]))
    marks = [
        plt.Line2D([], [], marker="o", ls="", color=c, label=l)
        for c, l in ((WALKING, "walking policy"), (RECOVERY, "recovery policy"))
    ]
    figure.legend(handles=marks, loc="outside lower center", ncols=2, frameon=False)
    clock = figure.suptitle(" ")
    figure.canvas.draw()
    figure.set_layout_engine("none")  # lay the page out once, not for every video frame

    def show(step):
        for steps, trail, body in moving:
            now = min(step, len(steps) - 1)
            x, y, heading = steps[now, :3]
            trail.set_offsets(steps[: now + 1, :2])
            body.set_data(
                [x - 0.2 * np.cos(heading), x + 0.2 * np.cos(heading)],
                [y - 0.2 * np.sin(heading), y + 0.2 * np.sin(heading)],
            )
        clock.set_text(
            f"{os.path.basename(name)}: nine episodes that ran out of time, picked at random. {step * DT:.1f} s"
        )

    longest = max(len(s) for s, *_ in moving)
    every = 4
    FuncAnimation(figure, show, range(0, longest, every)).save(
        f"{name}.mp4", FFMpegWriter(fps=1 / (every * DT)), dpi=80
    )
    show(longest - 1)
    figure.savefig(f"{name}.png", dpi=100)
    plt.close(figure)


def main():
    folder, summary = sys.argv[1], {}
    for file in sorted(glob(f"{folder}/seed*.npz")):
        name = os.path.basename(file)[:-4]
        found = list(episodes(file))
        r = summary[name] = describe(found)
        timeouts = [(steps, obstacles) for outcome, steps, obstacles in found if outcome == "timeout"]
        print(
            f"{name}: {len(timeouts)} of {len(found)} episodes ran out of time:",
            ", ".join(f"{k} {v:.0f}%" for k, v in r["timeouts_by_kind"].items()),
            flush=True,
        )
        if timeouts:
            draw(timeouts, f"{folder}/{name}")
    with open(f"{folder}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
