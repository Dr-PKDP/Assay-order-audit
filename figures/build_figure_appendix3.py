"""
build_figure_appendix3.py

Appendix Figure A3: cost-accuracy sensitivity of margin-routed ordering
(results/cost_accuracy_pareto.csv, from scripts/07_fusion_and_cost_pareto.py).
Mean assay cost per patient (mRNA = 1.0) against overall accuracy when
patients below the confidence-margin threshold receive the second assay.
The x-axis is truncated at 1.4 (accuracy is flat beyond it). Solid lines: same-label construction at methylation-to-mRNA cost ratios 1.2,
1.45 and 1.8. Dashed line: random pairing at ratio 1.45.
"""
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_style import *

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"

d = pd.read_csv(RES / "cost_accuracy_pareto.csv").dropna(subset=["overall_accuracy_ceiling"])
base = d[(d.meth_cost_ratio == 1.45) & (d.tau == 0.02)].iloc[0]

fig, ax = plt.subplots(figsize=(4.6, 3.4))
cols = {1.2: "#8fb8d8", 1.45: COLOR_INTERNAL, 1.8: "#0b3d66"}
for r, c in cols.items():
    s = d[d.meth_cost_ratio == r].sort_values("avg_cost_per_patient")
    ax.plot(s.avg_cost_per_patient, s.overall_accuracy_ceiling * 100, color=c, lw=1.5,
            label=f"Same-label, cost ratio {r}")
s = d[d.meth_cost_ratio == 1.45].sort_values("avg_cost_per_patient")
ax.plot(s.avg_cost_per_patient, s.overall_accuracy_floor * 100, color=COLOR_REPORTED, lw=1.5, ls="--",
        label="Random pairing, cost ratio 1.45")
ax.scatter([1.0], [base.overall_accuracy_floor * 100], marker="s", s=24, color=COLOR_HONEST, zorder=5,
           label="mRNA-only")
ax.set_xlim(0.99, 1.4)
ax.set_xlabel("Mean assay cost per patient (mRNA = 1.0)")
ax.set_ylabel("Overall accuracy (%)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, handlelength=1.6)
for ext in ("png", "svg", "pdf"):
    fig.savefig(FIG / f"figureA3_cost_accuracy.{ext}", bbox_inches="tight")
plt.close(fig)
print("Saved figureA3_cost_accuracy.png/.svg/.pdf")
