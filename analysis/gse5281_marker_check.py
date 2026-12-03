"""
gse5281_marker_check.py

Tests whether the inverted Stage-1 AUC in GSE5281 (laser-captured neurons)
follows from a tissue-composition mismatch with the bulk prefrontal training
series.

Neuronal, astrocytic, oligodendrocytic and microglial marker composites are
built from marker genes that lie in the 16,193-gene panel. Each gene is
z-scored with the training-cohort mean and standard deviation so that both
cohorts share one scale. Three readouts:
  1. composite mean by diagnosis in the training brains and in GSE5281;
  2. AUC of each composite for AD (percentile bootstrap CI);
  3. dependence of the Stage-1 probability on the composites: Spearman
     correlation and the R^2 of a linear model of the probability logit on the
     four composites, in the training out-of-fold predictions and in GSE5281.

Outputs
  results/gse5281_marker_check.csv
  results/gse5281_marker_check_summary.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, RES = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "results"
N_BOOT = 2000

MARKERS = {
    "neuron": ["SNAP25", "SYT1", "RBFOX3", "NEFL", "SLC17A7", "GAD1", "STMN2", "SYN1"],
    "astrocyte": ["GFAP", "AQP4", "SLC1A2", "SLC1A3", "ALDH1L1", "GJA1"],
    "oligodendrocyte": ["MBP", "PLP1", "MOBP", "MOG", "MAG"],
    "microglia": ["AIF1", "CD68", "TYROBP", "C1QA", "C1QB", "CSF1R"],
}
ALL = sorted({g for v in MARKERS.values() for g in v})


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def boot_auc(y, s, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            out.append(roc_auc_score(y[i], s[i]))
    return np.percentile(out, [2.5, 97.5])


def composites(df, mu, sd, present):
    z = (df[sorted(set(ALL) & set(df.columns))] - mu) / sd
    comp = {}
    for name, genes in MARKERS.items():
        use = [g for g in genes if g in z.columns]
        comp[name] = z[use].mean(axis=1) if use else pd.Series(np.nan, index=df.index)
    return pd.DataFrame(comp)


train = pd.read_csv(RAW / ("gene_data_unique.csv" if (RAW / "gene_data_unique.csv").exists() else "gene_data.csv"),
                    usecols=lambda c: c in set(ALL) | {"sample", "label"})
ext = pd.read_csv(PROC / "external_validation2_GSE5281_SFG_AD_control.csv",
                  usecols=lambda c: c in set(ALL) | {"sample", "label"})
present = sorted((set(ALL) & set(train.columns)) & set(ext.columns))
missing = sorted(set(ALL) - set(present))
print(f"marker genes present in both cohorts: {len(present)}; absent: {missing}")
mu, sd = train[present].mean(), train[present].std().replace(0, 1)

oof = pd.read_csv(RES / "stage1_mrna_oof_predictions.csv")
ext_pred = pd.read_csv(RES / "stage1_mrna_external2_GSE5281_predictions.csv")
tr = train.merge(oof[["sample", "oof_prob"]], on="sample")
ex = ext.merge(ext_pred[["sample", "ext_prob"]], on="sample")
print(f"training brains with predictions: {len(tr)}; GSE5281 samples with predictions: {len(ex)}")

rows, summary = [], {"absent_markers": missing}
for cohort, df, pcol in (("training (bulk prefrontal)", tr, "oof_prob"),
                         ("GSE5281 (laser-captured neurons)", ex, "ext_prob")):
    comp = composites(df, mu[present], sd[present], present)
    y = df["label"].to_numpy().astype(int)
    for name in MARKERS:
        s = comp[name].to_numpy()
        lo, hi = boot_auc(y, s)
        rows.append({"cohort": cohort, "composite": name, "n": len(y),
                     "mean_control": round(float(s[y == 0].mean()), 3),
                     "mean_AD": round(float(s[y == 1].mean()), 3),
                     "auc_for_AD": round(float(roc_auc_score(y, s)), 3),
                     "auc_lo": round(float(lo), 3), "auc_hi": round(float(hi), 3),
                     "spearman_with_stage1_prob": round(float(spearmanr(s, df[pcol])[0]), 3)})
    lg = logit(df[pcol].to_numpy())
    r2 = LinearRegression().fit(comp.values, lg).score(comp.values, lg)
    summary[cohort] = {"stage1_auc": round(float(roc_auc_score(y, df[pcol])), 3),
                       "r2_logit_on_four_composites": round(float(r2), 3)}

pd.DataFrame(rows).to_csv(RES / "gse5281_marker_check.csv", index=False)
json.dump(summary, open(RES / "gse5281_marker_check_summary.json", "w"), indent=2)
print(pd.DataFrame(rows).to_string(index=False))
print(json.dumps(summary, indent=2))
