#!/usr/bin/env python3
"""Figure 3: the mechanism - why the adapted safety value misses everyday dangers.

Data: results/tables/mechanism.json (documented validated summary statistics).
Schematic value-map illustration uses the documented mean drift and threshold;
raw per-step value distributions live in the excluded tensors (SHA-pinned).
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

m = json.load(open("results/tables/mechanism.json"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})

# --- Left: schematic value distributions (documented means -0.72 / -0.84, threshold -0.05)
rng = np.random.default_rng(0)
frozen = rng.normal(m["quantities"]["value_mean_frozen"], 0.28, 4000)
adapted = rng.normal(m["quantities"]["value_mean_adapted"], 0.28, 4000)
bins = np.linspace(-1.6, 0.6, 80)
ax1.hist(frozen, bins=bins, density=True, alpha=0.55, color="#9db8d2", label="frozen RA (canonical)")
ax1.hist(adapted, bins=bins, density=True, alpha=0.55, color="#c0392b", label="adapted head (O/O)")
ax1.axvline(-0.05, color="#111111", ls="--", lw=1.4)
ax1.text(-0.05, 1.72, "switch threshold  -0.05", rotation=90, va="top", fontsize=8.5, color="#111111")
ax1.annotate("bulk drifts below threshold\n(mean -0.72 -> -0.84)", xy=(-0.84, 0.55), xytext=(-1.15, 1.35),
             fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#333333"))
ax1.set_xlabel("safety value  v(s)"); ax1.set_ylabel("density (schematic)")
ax1.set_title("Value-map shift: decision region empties", fontsize=11)
ax1.legend(fontsize=8.5); ax1.grid(alpha=0.25)

# --- Right: causal chain stats
labels = ["collision labels\nin OFF replay", "per-step\nactivation (IID)",
          "miss at switch\n(IID, best threshold)", "recovery OFF steps\nwhen it matters"]
vals = [0.22, 4.41, 77.24, 92.28]
ticks = ["~0.2%", "4.4%", "74-77%", "92%"]
colors = ["#8a6d1f", "#c0392b", "#c0392b", "#8a2f2f"]
bars = ax2.barh(range(len(labels)), vals, color=colors, alpha=0.85)
for i, (v, t) in enumerate(zip(vals, ticks)):
    ax2.text(v + 1, i, t, va="center", fontsize=9, fontweight="bold")
ax2.set_yticks(range(len(labels))); ax2.set_yticklabels(labels, fontsize=8.5)
ax2.set_xlim(0, 105)
ax2.set_title("The chain (validated summary statistics)", fontsize=11)
ax2.set_xlabel("% of steps / tuples")
ax2.grid(axis="x", alpha=0.25)
for s in ["top", "right"]:
    ax2.spines[s].set_visible(False)

fig.suptitle("Mechanism: sparse labels -> smeared map -> empty decision region (ordering failure, not calibration)",
             fontsize=12, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig("results/figures/fig3_mechanism.png", dpi=200)
print("wrote results/figures/fig3_mechanism.png")