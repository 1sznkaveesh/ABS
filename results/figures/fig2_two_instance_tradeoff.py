#!/usr/bin/env python3
"""Figure 2: false-safe rates of the frozen and the online-adapted safety value,
on two independently selected base policies.

Data: results/tables/seed0_reference.json   (seed-0, pooled held-out seeds 23/24/25)
      results/tables/seed1_final_false_safe.csv (seed-1, pooled held-out seeds 23/24/25)
Both come from validated evaluation corpora; no experiments are rerun.

Run from the repository root:  python results/figures/fig2_two_instance_tradeoff.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

s1 = pd.read_csv("results/tables/seed1_final_false_safe.csv", comment="#")
s0 = json.load(open("results/tables/seed0_reference.json"))["pooled"]


def s1_fs(shift, arm):
    return s1.loc[(s1["shift"] == shift) & (s1["arm"] == arm), "fs_pct"].iloc[0]


# fs[instance][shift] = (frozen, adapted), in % of episodes
fs = {
    "Policy instance #1 (seed 0)": {
        "everyday (IID)": (s0["iid"]["A"]["fs"], s0["iid"]["Coff"]["fs"]),
        "far-goal (S5)": (s0["s5_goal_distance"]["A"]["fs"], s0["s5_goal_distance"]["Coff"]["fs"]),
    },
    "Policy instance #2 (seed 1)": {
        "everyday (IID)": (s1_fs("iid", "A"), s1_fs("iid", "Coff")),
        "far-goal (S5)": (s1_fs("s5_goal_distance", "A"), s1_fs("s5_goal_distance", "Coff")),
    },
}

FROZEN, ADAPTED = "#8fb0cf", "#c0392b"
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
w = 0.34
for ax, (title, groups) in zip(axes, fs.items()):
    x = np.arange(len(groups))
    frozen = [v[0] for v in groups.values()]
    adapted = [v[1] for v in groups.values()]
    b1 = ax.bar(x - w / 2, frozen, w, color=FROZEN, edgecolor="black", linewidth=0.6, label="frozen value")
    b2 = ax.bar(x + w / 2, adapted, w, color=ADAPTED, edgecolor="black", linewidth=0.6, label="adapted online (O/O)")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.18, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(list(groups.keys()))
    ax.set_yscale("log")
    ax.set_ylim(0.004, 4.0)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

axes[0].set_ylabel("false-safe rate, % of episodes (log scale)")
axes[0].legend(loc="upper left", fontsize=9, frameon=False)
fig.suptitle("False-safe collisions before and after online adaptation", fontsize=12.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("results/figures/fig2_two_instance_tradeoff.png", dpi=200)
print("wrote results/figures/fig2_two_instance_tradeoff.png")
