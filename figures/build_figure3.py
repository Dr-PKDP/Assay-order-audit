"""
build_figure3.py

Manuscript Figure 3: same-label pairing, the attainability bound, and the
single-partner (k = 1) proxy.
  A. Accuracy by confidence-margin subset: mRNA-only; k = 20 same-label
     construction (30-seed mean +/- SD, fixed-seed value marked); bound from
     the estimated posterior Bayes error e-hat with its 95% bootstrap CI
     (Table 8, "Bound from e-hat"), with the observed-accuracy bound marked;
     single-partner k = 1 construction (200-seed mean +/- SD, Table 10).
  B. Fusion meta-model ablation under same-label and random pairing.

Sources: results/bayes_error_corrected_bound.csv (bounds and CIs),
results/k20_seed_sensitivity.csv (30-seed k = 20 means and SDs),
results/table10_learned_model.csv (k = 1), results/ablation_study_summary.json.
"""
import json
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_style import *

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"

ablation = json.load(open(RES / "ablation_study_summary.json"))

# label, mRNA-only, k20 fixed seed, k20 30-seed mean, k20 sd,
# bound from e-hat, CI lo, CI hi, bound from observed accuracy, k1 mean, k1 sd
SUBSETS = [
    ("Margin < 0.2", 66.67, 95.83, 88.33, 6.23, 64.15, 57.63, 70.40, 73.62, 64.71, 9.12),
    ("Margin < 0.4", 70.73, 95.12, 89.27, 5.19, 67.68, 61.88, 73.35, 76.84, 69.59, 5.93),
    ("Margin < 0.6", 68.97, 93.10, 85.00, 4.82, 71.60, 66.22, 77.00, 75.44, 68.25, 4.31),
    ("Whole cohort", 96.56, 98.57, 97.91, 0.41, 96.06, 95.07, 96.93, 97.28, 96.49, 0.36),
]

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 7.5})

H_IN, BOT_IN, TOP_IN = 1.885, 0.62, 0.16
FIG_H = H_IN + BOT_IN + TOP_IN
fig = plt.figure(figsize=(7.6, FIG_H))
AX_B, AX_H = BOT_IN / FIG_H, H_IN / FIG_H

# ---------------------------------------------------------------- Panel A
ax_a = fig.add_axes([0.07, AX_B, 0.46, AX_H])
panel_label(ax_a, "A", x=-0.2, y=1.06)
x = np.arange(len(SUBSETS))
w = 0.2
col = lambda i: [s[i] for s in SUBSETS]
ek = dict(capsize=2, elinewidth=0.8, ecolor="black")

ax_a.bar(x - 1.5*w, col(1), width=w, color=COLOR_INTERNAL, label="mRNA-only")
ax_a.bar(x - 0.5*w, col(3), width=w, yerr=col(4), color=COLOR_REPORTED, error_kw=ek,
         label="Same-label $k$ = 20 (mean ± SD)")
ax_a.scatter(x - 0.5*w, col(2), marker="x", s=14, color="black", zorder=5, lw=0.9,
             label="Same-label $k$ = 20, fixed seed")
b = np.array(col(5)); lo = np.array(col(6)); hi = np.array(col(7))
ax_a.bar(x + 0.5*w, b, width=w, yerr=[b - lo, hi - b], color=COLOR_BOUND, error_kw=ek,
         label="Bound from ê (95% CI)")
ax_a.scatter(x + 0.5*w, col(8), marker="D", s=12, facecolor="white", edgecolor="black",
             zorder=5, lw=0.8, label="Bound from observed accuracy")
ax_a.bar(x + 1.5*w, col(9), width=w, yerr=col(10), color=COLOR_HONEST, error_kw=ek,
         label="Single-partner $k$ = 1 (mean ± SD)")
ax_a.set_xticks(x)
ax_a.set_xticklabels([s[0].replace(" ", "\n", 1) if s[0].startswith("Whole") else s[0].replace("Margin ", "Margin\n") for s in SUBSETS])
ax_a.set_ylabel("Accuracy (%)")
ax_a.set_ylim(40, 102)
h, l = ax_a.get_legend_handles_labels()
order = [l.index(t) for t in ["mRNA-only", "Same-label $k$ = 20 (mean \u00b1 SD)",
                              "Same-label $k$ = 20, fixed seed", "Bound from \u00ea (95% CI)",
                              "Bound from observed accuracy", "Single-partner $k$ = 1 (mean \u00b1 SD)"]]
ax_a.legend([h[i] for i in order], [l[i] for i in order], loc="upper center",
            bbox_to_anchor=(0.5, -0.27), ncol=2, frameon=False, handlelength=1.4, columnspacing=1.6, borderaxespad=0)

# ---------------------------------------------------------------- Panel B
ax_c = fig.add_axes([0.77, AX_B, 0.22, AX_H])
panel_label(ax_c, "B", x=-0.95, y=1.06)
fmd = ablation["fusion_meta_model_design"]
names = ["mRNA-only", "Average, same-label", "Learned, same-label",
         "Average, random", "Learned, random"]
accs = [d["accuracy"] * 100 for d in fmd]
colors_c = [COLOR_INTERNAL if "no fusion" in d["name"] else
            (COLOR_REPORTED if "CEILING" in d["name"] else COLOR_HONEST) for d in fmd]
yy = np.arange(len(fmd))[::-1]
ax_c.barh(yy, accs, color=colors_c, height=0.62)
ax_c.set_yticks(yy)
ax_c.set_yticklabels(names)
ax_c.set_xlabel("Accuracy (%)")
ax_c.set_xlim(94, 100)

for ext in ("png", "svg", "pdf"):
    fig.savefig(FIG / f"figure3_fusion_bound.{ext}", bbox_inches="tight")
plt.close(fig)
print("Saved figure3_fusion_bound.png/.svg/.pdf")
