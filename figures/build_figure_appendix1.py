"""
build_figure_appendix1.py

Appendix Figure A1: robustness checks (harmonization and leave-one-series-out).
  A. Stage-1 accuracy and AUC on both external cohorts under self-standardization,
     FSQN and ComBat (results/harmonization/<cohort>_predictions.csv).
  B. Leave-one-series-out retrain versus the pooled-training baseline
     (results/leave_one_series_out.csv; only the GSE44770-to-GSE33000 direction has enough test brains).
"""
import numpy as np
import pandas as pd
from pathlib import Path
import sys
from sklearn.metrics import accuracy_score, roc_auc_score
from matplotlib.patches import Patch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_style import *

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"
FIG.mkdir(exist_ok=True, parents=True)

METHODS = [("baseline", "Self-standardization", COLOR_REPORTED),
           ("fsqn", "FSQN", COLOR_HONEST),
           ("combat", "ComBat", COLOR_INTERNAL)]
COHORTS = ["GSE118553", "GSE5281"]

metrics = {}
for c in COHORTS:
    d = pd.read_csv(ROOT / "results" / "harmonization" / f"{c}_predictions.csv")
    y = d["label"].to_numpy()
    for m, _, _ in METHODS:
        p = d[f"{m}_prob"].to_numpy()
        metrics[(c, m)] = (accuracy_score(y, (p >= 0.5).astype(int)), roc_auc_score(y, p))

import json
s1 = json.load(open(ROOT / "results" / "stage1_summary.json"))
lo = pd.read_csv(ROOT / "results" / "leave_one_series_out.csv")
r = lo[lo["direction"].str.startswith("train GSE44770")].iloc[0]
# the reverse direction has three test brains and no AUC, so it is not plotted
loso = [("Pooled training\n(470 brains)", s1["internal_oof_accuracy"], s1["internal_oof_auc"]),
        ("Train GSE44770,\ntest 240 GSE33000-only", float(r["accuracy"]), float(r["auc"]))]

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})

ax = axes[0]
panel_label(ax, "A")
bw = 0.12
centers = np.arange(len(COHORTS)) * 1.25
for i, c in enumerate(COHORTS):
    for j, (m, _, col) in enumerate(METHODS):
        acc, auc = metrics[(c, m)]
        ax.bar(centers[i] + (j - 1) * 2 * bw - bw / 2, acc, width=bw, color=col, alpha=0.95)
        ax.bar(centers[i] + (j - 1) * 2 * bw + bw / 2, auc, width=bw, color=col, alpha=0.55, hatch="//")
ax.axhline(0.5, color=COLOR_CHANCE, ls=":", lw=1)
ax.set_xticks(centers); ax.set_xticklabels(COHORTS)
ax.set_ylabel("Accuracy or AUC")
ax.set_ylim(0, 1)
ax.legend(handles=[Patch(facecolor=col, label=lab) for _, lab, col in METHODS] +
          [Patch(facecolor="white", edgecolor="black", label="Accuracy (solid)"),
           Patch(facecolor="white", edgecolor="black", hatch="//", label="AUC (hatched)")],
          loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=8.5)

ax = axes[1]
panel_label(ax, "B")
x = np.arange(len(loso))
ax.bar(x - 0.18, [r[1] for r in loso], width=0.34, color=COLOR_BOUND, alpha=0.95)
ax.bar(x + 0.18, [r[2] for r in loso], width=0.34, color=COLOR_BOUND, alpha=0.55, hatch="//")
ax.set_xticks(x); ax.set_xticklabels([r[0] for r in loso], fontsize=9)
ax.set_ylabel("Accuracy or AUC")
ax.set_ylim(0, 1)
ax.legend(handles=[Patch(facecolor="white", edgecolor="black", label="Accuracy (solid)"),
                   Patch(facecolor="white", edgecolor="black", hatch="//", label="AUC (hatched)")],
          loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=8.5)

fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(FIG / f"figureA1_harmonization_robustness.{ext}", bbox_inches="tight")
plt.close(fig)
print("Saved figureA1_harmonization_robustness.png/.svg")
for k, v in metrics.items():
    print(k, "acc=%.4f auc=%.4f" % v)
