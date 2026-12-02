"""
build_figure_appendix2.py

Appendix Figure A2: seed-level distributions for the single-partner (k = 1)
construction in the margin < 0.6 subset (n = 43), 200 partner-draw seeds.
  A. Accuracy of the k = 1 construction and of the matched mRNA-only
     meta-model (same seeds and folds).
  B. Seed-paired difference, k = 1 minus matched meta-model.
Source: results/fusion_audit/seed_arrays.npz (analysis/fusion_audit.py).
"""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_style import *

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"
arr = np.load(ROOT / "results" / "fusion_audit" / "seed_arrays.npz")
k1, meta = arr["k1_same_200"], arr["mrna_meta_200"]

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8})
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6), gridspec_kw={"wspace": 0.35})
lo = np.floor(min(meta.min(), k1.min())) - 1
hi = np.ceil(max(meta.max(), k1.max())) + 2
bins = np.arange(lo, hi, 1.72)
ax = axes[0]
panel_label(ax, "A", x=-0.22, y=1.05)
ax.hist(meta, bins=bins, color=COLOR_REPORTED, alpha=0.7, label="Matched mRNA-only")
ax.hist(k1, bins=bins, histtype="step", color=COLOR_STAGE1, lw=1.6, label="$k$ = 1 construction")
ax.set_xlabel("Accuracy, margin < 0.6 (%)")
ax.set_ylabel("Seeds (of 200)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False, borderaxespad=0)
ax = axes[1]
panel_label(ax, "B", x=-0.22, y=1.05)
ax.hist(k1 - meta, bins=np.arange(np.floor((k1 - meta).min()) - 1, np.ceil((k1 - meta).max()) + 2, 1.72), color=COLOR_BOUND, alpha=0.85)
ax.axvline(0, color="black", lw=0.9, ls="--")
ax.set_xlabel("Seed-paired difference (pp)")
ax.set_ylabel("Seeds (of 200)")
for ext in ("png", "svg"):
    fig.savefig(FIG / f"figureA2_seed_distributions.{ext}", bbox_inches="tight")
plt.close(fig)
print("Saved figureA2_seed_distributions.png/.svg")
