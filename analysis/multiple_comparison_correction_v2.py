"""Multiple-comparison correction for the harmonization tests in Table A4.

The four paired DeLong tests comparing FSQN and ComBat with self-standardization
on the two external Stage-1 cohorts form the correction family. The fusion
tests in Table A4 are seed-level descriptive summaries computed by
seed_controls_unified.py and are not part of the family.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_fsqn_vs_baseline import paired_delong

ROOT = Path(__file__).resolve().parents[1]


def harmonization_tests():
    """Paired DeLong p-values from results/harmonization/<cohort>_predictions.csv."""
    out = []
    for cohort in ("GSE118553", "GSE5281"):
        d = pd.read_csv(ROOT / "results" / "harmonization" / f"{cohort}_predictions.csv")
        y = d["label"].to_numpy().astype(float)
        for method, col in (("FSQN", "fsqn_prob"), ("ComBat", "combat_prob")):
            p = paired_delong(y, d["baseline_prob"].to_numpy(), d[col].to_numpy())[3]
            out.append((f"{method} vs baseline ({cohort}, paired DeLong)", float(p)))
    return out


TESTS = harmonization_tests()
if __name__ == "__main__":
    names = [t[0] for t in TESTS]
    pvals = [t[1] for t in TESTS]

    reject_h, padj_h, _, _ = multipletests(pvals, alpha=0.05, method="holm")
    reject_b, padj_b, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")

    print("Harmonization test family (four tests)")
    print("=" * 90)
    print(f"{'Test':<62}{'raw p':>10}{'Holm':>10}{'BH':>10}")
    print("-" * 90)
    for n, p, ph, pb in zip(names, pvals, padj_h, padj_b):
        print(f"{n:<62}{p:>10.4f}{ph:>10.4f}{pb:>10.4f}")

    import pandas as pd
    pd.DataFrame({
        "test": names, "raw_p": pvals,
        "holm_adj_p": padj_h, "holm_reject": reject_h,
        "bh_adj_p": padj_b, "bh_reject": reject_b,
    }).to_csv(ROOT / "results" / "multiple_comparison_correction_v2.csv", index=False)
    print("\nWrote results/multiple_comparison_correction_v2.csv")
