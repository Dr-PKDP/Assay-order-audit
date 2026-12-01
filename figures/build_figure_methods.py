"""
build_figure_methods.py

Manuscript Figure 1. Study workflow: unpaired Stage-1 (mRNA) and Stage-2 (methylation) cohorts,
single-assay classifiers, the partner constructions (same-label k = 20 and
k = 1, four partner controls), the fusion meta-model and the three audit
comparisons. Counts and values are those reported in Sections 3 to 5.
Output: results/figures/figure_methods_workflow.{png,svg,pdf}
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_style import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"

plt.rcParams.update({"font.size": 7})
fig = plt.figure(figsize=(6.8, 3.5))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100); ax.set_ylim(0, 51); ax.axis("off")

def box(x, y, w, h, fc, ec, lw=1.0, r=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))

def text(x, y, s, **kw):
    kw.setdefault("ha", "center"); kw.setdefault("va", "center")
    ax.text(x, y, s, linespacing=1.35, **kw)

def arrow(p, q, style="-|>", ls="-", color="#333333", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=7, lw=0.9, ls=ls,
                                 color=color, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

T1, T1F = COLOR_STAGE1, "#e1f0ef"
T2, T2F = COLOR_STAGE2, "#f8e3e6"
BD, BDF = COLOR_BOUND, "#e4e8f5"

# column headings
for x, s in [(11, "1  Data"), (35, "2  Single-assay models"), (62, "3  Partner construction"), (88.5, "4  Fusion and audit")]:
    text(x, 48.6, s, fontweight="bold", fontsize=7.5, va="baseline")

# column 1: cohorts
box(1, 31, 20, 13, T1F, T1)
text(11, 37.5, "Stage-1 cohort\nmRNA, $n$ = 697\n439 AD, 258 control")
box(1, 8, 20, 13, T2F, T2)
text(11, 14.5, "Stage-2 cohort\nmethylation, $n$ = 142\n74 AD, 68 control")
text(11, 26, "no shared samples", fontsize=6.3, style="italic", color="#444444")

# column 2: classifiers
box(25, 31, 21, 13, T1F, T1)
text(35.5, 37.5, "Stage-1 classifier\nout-of-fold posterior $p$\nmargin 2|$p$ − 0.5|")
box(25, 8, 21, 13, T2F, T2)
text(35.5, 14.5, "Stage-2 classifier\nout-of-fold logit pool\nAUC 0.646, $d$ = 0.530")
arrow((21, 37.5), (25, 37.5)); arrow((21, 14.5), (25, 14.5))

# column 3: partner construction
box(50, 1.5, 25, 31.5, "#f3f3f3", "#777777")
text(62.5, 30.3, "Partners drawn from the logit pool and\naveraged, one set per Stage-1 sample", fontsize=6.3)
rows = [("Same-label, $k$ = 20 and $k$ = 1", "oracle: uses the sample's true label", "#cfcfcf", "#555555"),
        ("Opposite-label", "partner control", "white", T1),
        ("Label-permuted", "partner control", "white", T1),
        ("Random", "partner control", "white", T1),
        ("Predicted-label", "partner control", "white", T1)]
y0 = 24.0
for i, (a, b, fc, ec) in enumerate(rows):
    yy = y0 - i * 4.65
    box(51.5, yy - 2.0, 22, 4.2, fc, ec, lw=1.0, r=0.6)
    text(62.5, yy + 0.7, a, fontsize=6.2 if i == 0 else 6.6, fontweight="bold" if i == 0 else "normal")
    text(62.5, yy - 1.0, b, fontsize=5.6, color="#444444")
arrow((46, 14.5), (50, 14.5))

# column 4: fusion and audit
box(78, 24, 21.5, 20, BDF, BD)
text(88.75, 34, "Logistic meta-model\non mRNA logit and\nmean partner logit\n5-fold CV, threshold 0.5\n30 partner-draw seeds", fontsize=6.6)
box(78, 3, 21.5, 17, "white", BD)
text(88.75, 16.8, "Audit comparisons", fontsize=6.6, fontweight="bold")
text(79.4, 10.6, "1  partner AUC vs\n    Φ(√$k$·$d$/√2)\n2  accuracy vs Eq. 3 bound\n3  gain vs partner controls", fontsize=6.0, ha="left")
arrow((46, 40.0), (78, 40.0))
text(62, 41.4, "mRNA logit", fontsize=6.0, color="#444444")
arrow((75, 25), (78, 28))
arrow((88.75, 24), (88.75, 20))

for ext in ("png", "svg", "pdf"):
    fig.savefig(FIG / f"figure_methods_workflow.{ext}", bbox_inches="tight", pad_inches=0.03)
plt.close(fig)
print("Saved figure_methods_workflow.png/.svg/.pdf")
