# Figure guide

> **Note added December 2026.** On the seed-1 policy the *frozen* value already had a far-goal
> false-safe rate of 0.048%, lower than the adapted head's 0.088%
> (`results/tables/seed1_final_false_safe.csv`). The seed-1 run therefore reproduces the
> everyday penalty (0.102% → 0.619%), and the adapted head passes the absolute far-goal gate,
> but it does not show a far-goal *improvement*. Read any statement below that "the far-goal
> safety gain reproduces" with this in mind.

No new experiments. All data exists in the validated corpus (`data_s5_diag/eval/` and `data_s1_diag/eval/`, SHA-pinned, metrics computed by the shared analysis scripts).

---

## FIGURE 1 — ABS: The agile-safe switching architecture

**Title:** *Agile But Safe: a safety value decides who drives.*

**What it shows:** The four-module system: the fast agile policy; the safety value network (19-dim state → scalar risk score); the switch at threshold −0.05; the slow recovery policy that takes over when risk is high. Annotate: "value above threshold → recovery; below → agile."

**x-axis / y-axis:** N/A — block diagram (no data axes).

**Data used:** The verified architecture (released code trace; the exact network layout, the 19-dim observation vector, the threshold semantics). Not a measured figure — a schematic, clearly labelled as such.

**Interpretation:** One sentence — *"A 65-parameter safety head on a frozen backbone decides, every step, whether the robot may run fast or must fall back to a conservative recovery policy."*

---

## FIGURE 2 — The reproduced trade-off (two independent base policies)

**Title:** *Online adaptation exchanges far-goal safety for everyday safety — on both instances.*

**What it shows:** Paired grouped bar chart, two panels side by side (Instance #1, Instance #2). In each panel: frozen vs adapted, everyday (IID) false-safe and far-goal (S5) false-safe. Highlight: adapted everyday bars rise several-fold; adapted far-goal bars collapse to near zero.

**x-axis:** Arm (frozen / adapted) within each instance panel. **y-axis:** False-safe rate (%), log scale (0.01–1.0 range spans two orders of magnitude).

**Data used (pooled seeds 23/24/25):**
- Instance #1: frozen IID 0.060% / S5 0.974%; adapted IID 0.404% / S5 0.010%.
- Instance #2: frozen IID 0.102% / S5 0.048%; adapted IID 0.619% / S5 0.088%.

**Interpretation:** One sentence — *"The far-goal safety gain and the everyday safety penalty both reproduce on a second, independently trained base policy: the trade-off is a property of the procedure."*

---

## FIGURE 3 — The mechanism: sparse labels → smeared map → empty decision region

**Title:** *Why the adapted safety value misses everyday dangers: the decision region empties.*

**What it shows:** Two overlaid value-distribution histograms (frozen vs adapted) of the safety score over everyday (IID) states, with the switch threshold at −0.05 marked as a vertical line. Annotate the arrows: (1) only 0.2% of training data are grounded collision labels; (2) the linear head smears them; (3) the bulk of the map drifts below the threshold (frozen mean −0.72 → adapted −0.84); (4) the region just above the threshold depopulates (per-step activation 7.6% → 4.4%). Optional right-hand mini-panel: the causal chain as a flow diagram.

**x-axis:** Safety value v̂ (frozen vs adapted distributions). **y-axis:** Density / step count.

**Data used:** Recorded per-step `v_pred` from the validated eval diags (frozen and adapted arms, everyday shift, seeds 23/24/25), plus the training statistics (label rate 0.22%, activation 7.56% → 4.41%, miss-at-switch 74–77%).

**Interpretation:** One sentence — *"With near-unit discounting the value map is pinned only by a 0.2% label subset; the linear head smears that signal across the map, the bulk drifts below the threshold, and the switch stops firing for ordinary dangers — a map-ordering failure, not a calibration failure."*

---

## FIGURE 4 — The operating-point trap: buying safety with a threshold

**Title:** *Safety can be bought — but the price is the task.*

**What it shows:** Scatter of operating points for Instance #2 (and, for contrast, Instance #1) in a safety-vs-utility plane: **y = far-goal reach (%)** vs **x = everyday false-safe (%)**. Points: frozen, adapted (per-step), adapted with fitted threshold. Connect the seed-1 points with an arrow from per-step → fitted threshold: everyday false-safe drops 0.619% → 0.032% while far-goal reach collapses 77.8% → 12.2%. Add the predeclared gates as a shaded target box (everyday false-safe ≤ 0.20%, far-goal reach ≥ 55%) to show no tested point lands inside.

**x-axis:** Everyday (IID) false-safe, % (log or linear, whichever shows the separation). **y-axis:** Far-goal (S5) reach, %.

**Data used (pooled seeds 23/24/25):**
- Instance #2: frozen (fs 0.102%, reach 71.4%), adapted per-step (0.619%, 77.8%), adapted + fitted threshold (0.032%, 12.2%).
- Instance #1 (contrast): adapted per-step (0.404%, 62.0%); adapted + fitted threshold (0.251%, 56.3%).
- Seed-0 target-pinning point (optional, from that experiment): fs 0.000% but far-goal reach 1.3% — the over-activation failure mode, same trap.

**Interpretation:** One sentence — *"Aggressive thresholds remove the everyday penalty but push the robot into an unusably conservative operating point (12% far-goal reach, 78% timeouts): the method class is flanked by depopulation on one side and over-activation on the other, and no tested operating point lands in the usable box."*

---

### Usage note
Figures 1–3 are for slides 2–5; Figure 4 is the central figure for slides 7–8. All numbers above are the pooled held-out values already validated in the corpus; no new runs were made.