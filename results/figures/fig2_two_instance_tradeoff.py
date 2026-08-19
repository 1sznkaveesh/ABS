#!/usr/bin/env python3
"""Figure 2: the reproduced safety-utility trade-off on two independent base policies.

Data: results/tables/seed1_final_false_safe.csv (seed-1, pooled seeds 23/24/25)
      results/tables/seed0_reference.json (seed-0, pooled seeds 23/24/25)
Both from validated eval corpora; no experiments are rerun.
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

s1 = pd.read_csv("results/tables/seed1_final_false_safe.csv", comment="#")
s0 = json.load(open("results/tables/seed0_reference.json"))["pooled"]

instances = ["Policy instance #1\n(seed-0)", "Policy instance #2\n(seed-1)"]
arms = ["frozen (A)", "adapted (Coff)"]

frozen_iid = [s0["iid"]["A"]["fs"], s1.loc[(s1["shift"] == "iid") & (s1.arm == "A"), "fs_pct"].iloc[0]]
adapted_iid = [s0["iid"]["Coff"]["fs"], s1.loc[(s1["shift"] == "iid") & (s1.arm == "Coff"), "fs_pct"].iloc[0]]
frozen_s5 = [s0["s5_goal_distance"]["A"]["fs"], s1.loc[(s1["shift"] == "s5_goal_distance") & (s1.arm == "A"), "fs_pct"].iloc[0]]
adapted_s5 = [s0["s5_goal_distance"]["Coff"]["fs"], s1.loc[(s1["shift"] == "s5_goal_distance") & (s1.arm == "Coff"), "fs_pct"].iloc[0]]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=False)
x = np.arange(2); w = 0.19
colors = {"frozen": "#9db8d2", "adapted": "#c0392b"}

for ax, i in zip(axes, range(2)):
    ax.bar(x - w/2, [frozen_iid[i], adapted_iid[i]], w, color=[colors["frozen"], colors["adapted"]], label="everyday (IID)")
    ax.bar(x + w/2, [frozen_s5[i], adapted_s5[i]], w, color=[colors["frozen"], colors["adapted"]], label="far-goal (S5)")
    for xi, vals in zip(x, zip([frozen_iid[i], frozen_s5[i]], [adapted_iid[i], adapted_s5[i]])):
        for xj, v in zip([xi - w/2, xi + w/2], vals):
            ax.text(xj, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(arms)
    ax.set_yscale("log"); ax.set_ylim(0.004, 3.0)
    ax.set_title(instances[i], fontsize=11)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("false-safe rate, % of episodes (log)")
axes[0].legend(loc="upper center", fontsize=8.5, ncol=2)
fig.suptitle("Online adaptation exchanges far-goal safety for everyday safety - reproduced on two base policies",
             fontsize=12.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("results/figures/fig2_two_instance_tradeoff.png", dpi=200)
print("wrote results/figures/fig2_two_instance_tradeoff.png")