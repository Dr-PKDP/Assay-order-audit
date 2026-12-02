"""
build_figure3.py

Manuscript Figure 3: accuracy of the same-label construction against the
number of averaged partners, with the model-implied prediction, and the
partner-selection contrasts against the matched mRNA-only meta-model.

  A. Margin < 0.6 subset. Same-label construction, 30-seed mean with the
     2.5-97.5th seed percentile band, against feature-level partner count k;
     k = 1 fusion probabilities averaged over m draws (prediction-level
     averaging, x = m); Bayes combination with the known partner likelihood
     ratio; model-implied accuracy at separation sqrt(k) d; matched mRNA-only
     meta-model; Eq. 3 bound at the assay's own d with its bootstrap upper limit.
  B. Difference from the matched mRNA-only meta-model, margin < 0.6, with
     patient-bootstrap 95% CIs, at k = 20 and at k = 1.

Source: results/fusion_audit/ (analysis/fusion_audit.py).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_style import *

ROOT = Path(__file__).resolve().parent.parent
FA = ROOT / "results" / "fusion_audit"
FIG = ROOT / "results" / "figures"
SUB = "margin<0.6"

ks = pd.read_csv(FA / "k_sweep.csv")
oc = pd.read_csv(FA / "oracle_combination.csv")
pa = pd.read_csv(FA / "prediction_aggregation.csv")
bd = pd.read_csv(FA / "bounds.csv")
ct = pd.read_csv(FA / "contrasts.csv")

same = ks[(ks.condition == "same") & (ks.subset == SUB)].sort_values("k")
meta = float(ks[(ks.condition == "mrna_meta") & (ks.subset == SUB)].mean_pct.iloc[0])
o = oc[oc.subset == SUB].sort_values("k")
p = pa[(pa.subset == SUB) & (pa.draws_averaged.isin([1, 2, 5, 10, 20, 50, 200]))].sort_values("draws_averaged")
b = bd[(bd.subset == SUB) & (bd.calibration == "raw")].iloc[0]

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 7.5})
fig = plt.figure(figsize=(7.6, 3.2))
ax = fig.add_axes([0.075, 0.36, 0.50, 0.60])
panel_label(ax, "A", x=-0.2, y=1.04)
ax.fill_between(same.k, same.seed_p2_5, same.seed_p97_5, color=COLOR_REPORTED, alpha=0.25, lw=0)
ax.plot(same.k, same.mean_pct, "-o", color="black", ms=3.5, lw=1.2, label="Same-label, feature-level $k$")
ax.plot(p.draws_averaged, p.mean_pct, "--s", color=COLOR_STAGE2, ms=3, lw=1.1,
        label="$k$ = 1, prediction-level ($m$ draws)")
ax.plot(o.k, o.bayes_combination_pct, ":^", color=COLOR_STAGE1, ms=3.5, lw=1.1, label="Bayes combination")
ax.plot(o.k, o.exact_prediction_pct, "-", color=COLOR_BOUND, lw=1.3, label="Model-implied at $\\sqrt{k}\\,d$")
ax.axhline(meta, color="black", lw=0.8, ls="-.", label="Matched mRNA-only")
ax.axhspan(b.bound_d, b.bound_d_ci_hi, color=COLOR_BOUND, alpha=0.12, lw=0)
ax.axhline(b.bound_d, color=COLOR_BOUND, lw=0.8, ls="--", label="Eq. 3 bound at $d$")
ax.set_xscale("log")
ax.set_xticks([1, 2, 5, 10, 20, 50, 200])
ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "200"])
ax.set_xlabel("Partners averaged ($k$ or $m$)")
ax.set_ylabel("Accuracy, margin < 0.6 (%)")
ax.set_ylim(60, 100)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, handlelength=2.2, columnspacing=1.2, borderaxespad=0)

# ---------------------------------------------------------------- Panel B
axb = fig.add_axes([0.80, 0.36, 0.19, 0.60])
panel_label(axb, "B", x=-0.75, y=1.04)
rules = [("same", "Same-label"), ("opposite", "Opposite-label"), ("permuted", "Label-permuted"),
         ("random", "Random"), ("predicted", "Predicted-label"), ("gaussian", "Gaussian")]
yy = np.arange(len(rules))[::-1]
for kval, off, mk, col in ((20, 0.15, "o", "black"), (1, -0.15, "D", COLOR_STAGE2)):
    for (c, _), yv in zip(rules, yy):
        r = ct[(ct.condition == c) & (ct.k == kval) & (ct.reference == "meta") & (ct.subset == SUB)].iloc[0]
        axb.errorbar(r.delta_pp, yv + off, xerr=[[r.delta_pp - r.ci95_lo], [r.ci95_hi - r.delta_pp]],
                     fmt=mk, color=col, ms=3.5, elinewidth=0.9, capsize=1.5,
                     label=f"$k$ = {kval}" if c == "same" else None)
axb.axvline(0, color=COLOR_CHANCE, lw=0.8)
axb.set_yticks(yy)
axb.set_yticklabels([r[1] for r in rules])
axb.set_xlabel("Δ accuracy vs. matched\nmRNA-only (pp)")
axb.legend(loc="upper center", bbox_to_anchor=(0.35, -0.33), ncol=2, frameon=False, handlelength=1.0, borderaxespad=0)

for ext in ("png", "svg"):
    fig.savefig(FIG / f"figure3_fusion_bound.{ext}", bbox_inches="tight")
plt.close(fig)
print("Saved figure3_fusion_bound.png/.svg")
