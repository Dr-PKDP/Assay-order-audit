"""
paired_reversed_recalibration.py

Model-implied gain of the role-reversed paired control (methylation first,
mRNA as the second assay) computed from raw and from cross-fitted recalibrated
methylation posteriors, for comparison with the observed true-pair gain.

The implied gain is the model-implied fused accuracy at the mRNA separation
minus the implied baseline accuracy 1 - E[min(p, 1 - p)], both averaged over
the methylation posteriors of the subset. Margin subsets are defined on the raw
methylation probabilities, as in paired_control_reversed.py. Recalibration is
cross-fitted with five stratified folds (fusion_audit.crossfit_calibrate).

Input:  results/paired_donor_scores.csv
Output: results/paired_reversed_recalibration.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from fusion_audit import auc_to_d, crossfit_calibrate, exact_accuracy  # noqa: E402

RES = ROOT / "results"

if __name__ == "__main__":
    s = pd.read_csv(RES / "paired_donor_scores.csv")
    y = s["label"].to_numpy().astype(int)
    p_rna, p_meth = s["rna_prob"].to_numpy(), s["meth_prob"].to_numpy()
    d_rna = auc_to_d(roc_auc_score(y, p_rna))
    margin = 2 * np.abs(p_meth - 0.5)
    obs = pd.read_csv(RES / "paired_control_reversed.csv")
    subsets = {"whole": np.ones(len(y), bool), "meth_margin<0.6": margin < 0.6, "meth_margin<0.4": margin < 0.4}
    rows = []
    for cal in ("raw", "platt", "isotonic"):
        p = p_meth if cal == "raw" else crossfit_calibrate(p_meth, y, cal)
        for name, mk in subsets.items():
            base = 1 - np.minimum(p[mk], 1 - p[mk]).mean()
            fused = exact_accuracy(p[mk], d_rna)
            o = obs[(obs.subset == name) & (obs.contrast == "true pair - meth only")]
            rows.append({"calibration": cal, "subset": name, "n": int(mk.sum()),
                         "implied_baseline_pct": round(100 * base, 2),
                         "realised_baseline_pct": round(100 * ((p[mk] > 0.5) == y[mk]).mean(), 2),
                         "implied_fused_pct": round(100 * fused, 2),
                         "implied_gain_pp": round(100 * (fused - base), 2),
                         "observed_true_pair_gain_pp": float(o.diff_pp.iloc[0]) if len(o) else np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "paired_reversed_recalibration.csv", index=False)
    print(f"d_mRNA = {d_rna:.4f}")
    print(out.to_string(index=False))
