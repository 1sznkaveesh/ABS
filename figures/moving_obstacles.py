#!/usr/bin/env python3
"""Draw moving_obstacles.png from experiments/rival_test/verdict.json. Usage: moving_obstacles.py"""

import json, os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEMS = {
    "now original": "Original ABS",
    "tracker": "Kalman tracker for speeds",
    "now step Adam": "Retrained, no memory",
    "memory, whole": "Memory, learns outcomes",
    "memory, imitates": "Memory, imitates true speeds",
    "ours": "Learned speed estimate (ours)",
    "truth whole Adam": "Given the true speeds",
}
BLUE, GREY, INK, MUTED, LINE = "#257de0", "#b8b8b8", "#191919", "#666666", "#e6e6e6"


def main():
    with open(f"{HERE}/../experiments/rival_test/verdict.json") as file:
        found = json.load(file)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK})
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, layout="constrained")
    for ax, world, title in zip(axes, ("clear", "noisy"), ("Exact rays", "Rays 13% off and 60 ms late")):
        for row, name in enumerate(SYSTEMS):
            scores = found[world]["scores"].get(name)
            if scores is None:
                ax.text(0.6, row, "not run", va="center", color=MUTED)
                continue
            ax.barh(row, np.mean(scores), 0.55, color=GREY if name == "truth whole Adam" else BLUE)
            ax.scatter(scores, [row] * 3, s=26, color=INK, edgecolor="white", linewidth=1, zorder=3)
            ax.text(max(scores) + 0.9, row, f"{np.mean(scores):.1f}", va="center")
        ax.set_title(title, loc="left", fontsize=12)
        ax.set(
            xlim=(0, 49),
            xticks=range(0, 41, 10),
            yticks=range(len(SYSTEMS)),
            yticklabels=SYSTEMS.values(),
            xlabel="Collisions, % of runs",
        )
        ax.invert_yaxis() if world == "clear" else None
        ax.grid(axis="x", color=LINE)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    figure.suptitle(
        "Collisions with walking obstacles, at the arrival rate of original ABS. Dots: the three walking policies",
        x=0.01,
        ha="left",
        fontsize=12.5,
    )
    figure.savefig(f"{HERE}/moving_obstacles.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
