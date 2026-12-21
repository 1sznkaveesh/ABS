#!/usr/bin/env python3
"""Figure 4: the operating-point trap - safety can be bought, but the price is the task.

Note: the frozen points are baselines. The seed-1 frozen value already lies inside the
usable region; no adapted or re-thresholded point does.

Data:
  seed-1 (pooled seeds 23/24/25): results/tables/seed1_final_false_safe.csv
  seed-0 (pooled seeds 23/24/25): results/tables/seed0_reference.json
  seed-0 H target-pinning point:  docs/TARGET_FORMULATION_RESULTS.md (validated)
No experiments are rerun.

Run from the repository root:  python results/figures/fig4_operating_point.py
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

s1 = pd.read_csv("results/tables/seed1_final_false_safe.csv", comment="#")
s0 = json.load(open("results/tables/seed0_reference.json"))["pooled"]

pts = {
    "seed-0 frozen":     (s0["iid"]["A"]["fs"],      s0["s5_goal_distance"]["A"]["reach"]),
    "seed-0 adapted":    (s0["iid"]["Coff"]["fs"],   s0["s5_goal_distance"]["Coff"]["reach"]),
    "seed-0 + threshold":(s0["iid"]["Ctau"]["fs"],   s0["s5_goal_distance"]["Ctau"]["reach"]),
    "seed-1 frozen":     (0.1023, 71.41),
    "seed-1 adapted":    (0.6192, 77.84),
    "seed-1 + threshold":(0.0322, 12.15),
    "seed-0 target-pin (H)": (0.000, 1.34),
}
styles = {
    "seed-0 frozen": ("o", "#9db8d2"), "seed-0 adapted": ("o", "#c0392b"), "seed-0 + threshold": ("o", "#8a6d1f"),
    "seed-1 frozen": ("s", "#9db8d2"), "seed-1 adapted": ("s", "#c0392b"), "seed-1 + threshold": ("s", "#8a6d1f"),
    "seed-0 target-pin (H)": ("^", "#6c3483"),
}

fig, ax = plt.subplots(figsize=(9, 5.6))
ax.add_patch(plt.Rectangle((0, 55), 0.20, 100, color="#2f6b2f", alpha=0.10))
ax.text(0.10, 56.5, "usable region (predeclared gates):\nIID fs <= 0.20%  AND  S5 reach >= 55%",
        ha="center", fontsize=8, color="#2f6b2f")
ax.add_patch(plt.Rectangle((0.20, 0), 2.0, 100, color="#c0392b", alpha=0.05))
ax.text(1.1, 3.5, "everyday-unsafe zone", fontsize=8, color="#8a2f2f", ha="center")

for name, (fs, reach) in pts.items():
    mk, c = styles[name]
    if fs <= 0:  # zero false-safe cannot be shown on a log axis; pin it to the left edge
        fs = 0.0055
        name = name + "  (fs = 0, drawn at axis edge)"
    ax.scatter(fs, reach, marker=mk, s=110, color=c, edgecolor="black", linewidth=0.8, zorder=3)
    ax.annotate(name, (fs, reach), textcoords="offset points", xytext=(8, 6), fontsize=8.5)

ax.annotate("", xy=(0.0322, 12.15), xytext=(0.6192, 77.84),
            arrowprops=dict(arrowstyle="->", color="#8a6d1f", lw=2))
ax.text(0.30, 40, "seed-1: buying safety with a fitted\nthreshold collapses far-goal reach\n(77.8% -> 12.2%, timeouts 78%)",
        fontsize=8.5, color="#8a6d1f")

ax.set_xscale("log"); ax.set_xlim(0.005, 3.0); ax.set_ylim(0, 100)
ax.set_xlabel("everyday (IID) false-safe rate, % of episodes")
ax.set_ylabel("far-goal (S5) reach, % of episodes")
ax.set_title("No adapted operating point reaches the usable region", fontsize=12.5, fontweight="bold")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/fig4_operating_point.png", dpi=200)
print("wrote results/figures/fig4_operating_point.png")