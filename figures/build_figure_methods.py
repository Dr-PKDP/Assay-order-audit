"""
build_figure_methods.py

Manuscript Figure 1. Study workflow: unpaired Stage-1 (mRNA) and Stage-2
(methylation) cohorts, single-assay classifiers, the partner constructions
(same-label k = 20 and k = 1, four partner controls), the fusion meta-model
and the three audit comparisons. Counts and values are those reported in
Sections 3 to 5. Two hues: a blue ramp for the pipeline and amber for the
oracle construction.
Output: results/figures/figure_methods_workflow.{png,svg}
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_style import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"

INK = "#0b2a45"                      # deep blue: edges, arrows, rules
B1, B2, B3 = "#e6eff8", "#c3d8ee", "#9bbfe3"   # blue ramp, light to mid
AMB, AMBF = "#b8741a", "#f7dca4"     # amber accent for the oracle rule

plt.rcParams.update({"font.size": 7})
W, H = 100, 33
fig = plt.figure(figsize=(6.8, 6.8 * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

def box(x, y, w, h, fc, ec=INK, lw=0.8, r=0.7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))

def text(x, y, s, **kw):
    kw.setdefault("ha", "center"); kw.setdefault("va", "center"); kw.setdefault("color", "black")
    ax.text(x, y, s, linespacing=1.3, **kw)

def arrow(p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6.5, lw=0.9,
                                 color=INK, shrinkA=0, shrinkB=0))

# stage headers: numbered tab on a thin rule
cols = [(1, 22, "Data"), (25.5, 46.5, "Single-assay models"), (50, 75, "Partner construction"), (79, 99, "Fusion and audit")]
for i, (x0, x1, s) in enumerate(cols):
    ax.add_patch(Rectangle((x0, H - 3.3), x1 - x0, 0.35, fc=INK, ec="none"))
    ax.add_patch(plt.Circle((x0 + 1.3, H - 1.5), 1.25, fc=B3, ec=INK, lw=0.7))
    text(x0 + 1.3, H - 1.55, str(i + 1), fontsize=6.8, fontweight="bold")
    text(x0 + 3.4, H - 1.5, s, fontsize=7.4, fontweight="bold", ha="left")

# column 1 and 2: the two single-assay branches
y1, y2, h = 18.2, 4.6, 8.6
box(1, y1, 21, h, B1); text(11.5, y1 + h / 2, "Stage-1 cohort, mRNA\n$n$ = 470 unique brains\n310 AD, 160 control", fontsize=6.5)
box(25.5, y1, 21, h, B2); text(36, y1 + h / 2, "Stage-1 classifier\nout-of-fold posterior $p$\nmargin 2|$p$ − 0.5|", fontsize=6.6)
box(1, y2, 21, h, B1); text(11.5, y2 + h / 2, "Stage-2 cohort, methylation\n$n$ = 142\n74 AD, 68 control", fontsize=6.5)
box(25.5, y2, 21, h, B2); text(36, y2 + h / 2, "Stage-2 classifier\nout-of-fold logit pool\nAUC 0.646, $d$ = 0.528", fontsize=6.6)
text(11.5, 14.9, "no shared samples", fontsize=6.2, style="italic")
arrow((22, y1 + h / 2), (25.5, y1 + h / 2)); arrow((22, y2 + h / 2), (25.5, y2 + h / 2))

# column 3: partner construction
box(50, 1.2, 25, 22.7, "#f4f8fc", INK, lw=0.8)
text(62.5, 21.4, "Partner logits drawn from the pool,\naveraged per Stage-1 sample", fontsize=6.3)
box(51.2, 13.4, 22.6, 5.6, AMBF, AMB, lw=1.1, r=0.6)
text(62.5, 17.4, "Same-label, $k$ = 20 and $k$ = 1", fontsize=6.6, fontweight="bold")
text(62.5, 14.9, "oracle: uses the sample's true label", fontsize=5.9)
text(62.5, 11.7, "Partner controls", fontsize=6.2, style="italic")
chips = ["Opposite-label", "Label-permuted", "Random", "Predicted-label"]
for j, s in enumerate(chips):
    cx = 51.2 + (j % 2) * 11.5; cy = 6.5 - (j // 2) * 4.7
    box(cx, cy, 11.1, 4.0, "white", INK, lw=0.8, r=0.5)
    text(cx + 5.55, cy + 2.0, s, fontsize=6.3)
arrow((46.5, y2 + h / 2), (50, y2 + h / 2))

# column 4: fusion and audit
box(79, 15.0, 20, 11.5, B3); 
text(89, 20.75, "Logistic meta-model on\nmRNA logit and mean\npartner logit; 5-fold CV;\n30 partner-draw seeds", fontsize=6.4)
box(79, 1.2, 20, 11.9, "white", INK, lw=0.9)
text(89, 11.0, "Audit comparisons", fontsize=6.6, fontweight="bold")
text(80.6, 5.9, "1  partner AUC vs Φ(√$k$·$d$/√2)\n2  accuracy vs Eq. 3 bound\n3  gain vs partner controls", fontsize=6.0, ha="left")
arrow((46.5, 25.3), (79, 25.3))
text(62.5, 26.2, "mRNA logit", fontsize=6.0)
arrow((75, 18.5), (79, 18.5))
arrow((89, 15.0), (89, 13.1))

for ext in ("png", "svg"):
    fig.savefig(FIG / f"figure_methods_workflow.{ext}", bbox_inches="tight", pad_inches=0.03)
plt.close(fig)
print("Saved figure_methods_workflow.png/.svg")
