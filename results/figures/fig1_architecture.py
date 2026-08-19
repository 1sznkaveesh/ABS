#!/usr/bin/env python3
"""Figure 1: ABS architecture schematic (Agile But Safe, RSS 2024).

Schematic only - no experimental data. Renders the four-module switching system.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(9, 5.2))
ax.set_xlim(0, 10); ax.set_ylim(0, 5.6); ax.axis("off")

def box(x, y, w, h, title, sub, fc="#eef4fb", ec="#2b5f8a"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12",
                       linewidth=1.4, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w/2, y + h - 0.42, title, ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="#123a5c")
    ax.text(x + w/2, y + 0.30, sub, ha="center", va="center",
            fontsize=8.2, color="#333333", wrap=True)

ax.text(5, 5.42, "ABS - Agile But Safe: recovery-switching safety value (RSS 2024, arXiv 2401.17583)",
        ha="center", fontsize=12.5, fontweight="bold", color="#0d1f33")

box(0.4, 3.4, 2.6, 1.7, "AGILE POLICY", "fast goal-reaching\npolicy (expert-trained)", "#eef9ee", "#2f6b2f")
box(3.6, 3.4, 2.8, 1.7, "SAFETY VALUE  v(s)", "19-dim state -> scalar risk\n65-param linear head on\nfrozen backbone; gamma=0.999999", "#fff6e8", "#8a6d1f")
box(7.2, 3.4, 2.5, 1.7, "SWITCH", "recovery on when\nv(s) > threshold\n(fixed -0.05 or fitted)", "#fdf0f0", "#8a2f2f")
box(3.6, 0.5, 2.8, 1.7, "RECOVERY POLICY", "slow conservative policy\ntakes over while switch is on", "#f3f0fb", "#4a3f8a")
box(7.2, 0.5, 2.5, 1.7, "AGILE EXECUTES", "robot runs fast\nwhile switch is off", "#eef4fb", "#2b5f8a")

ax.add_patch(FancyArrowPatch((3.0, 4.6), (3.6, 4.6), arrowstyle="-|>", mutation_scale=18, color="#333333"))
ax.add_patch(FancyArrowPatch((6.4, 4.6), (7.2, 4.6), arrowstyle="-|>", mutation_scale=18, color="#333333"))
ax.add_patch(FancyArrowPatch((5.0, 3.4), (5.0, 2.2), arrowstyle="-|>", mutation_scale=18, color="#8a2f2f",
                             connectionstyle="arc3,rad=0"))
ax.add_patch(FancyArrowPatch((8.45, 3.4), (8.45, 2.2), arrowstyle="-|>", mutation_scale=18, color="#2f6b2f",
                             connectionstyle="arc3,rad=0"))

ax.text(5.0, 1.95, "switch ON: recovery drives", ha="center", fontsize=8, color="#8a2f2f")
ax.text(8.45, 1.95, "switch OFF: agile drives", ha="center", fontsize=8, color="#2f6b2f")
ax.text(5, 0.08, "Every step, the safety value decides who drives. This project adapts v(s) online and studies the safety-utility trade-off that results.",
        ha="center", fontsize=8.5, style="italic", color="#444444")

plt.tight_layout()
plt.savefig("results/figures/fig1_architecture.png", dpi=200)
print("wrote results/figures/fig1_architecture.png")