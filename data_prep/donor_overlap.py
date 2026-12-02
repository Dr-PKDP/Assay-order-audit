"""
donor_overlap.py

Detects brains profiled in both Stage-1 primary series. GSE33000 and GSE44770
both come from the Harvard Brain Tissue Resource Center prefrontal cortex on
the same platform, and samples re-deposited in the second series carry new GSM
accessions, so an accession check cannot find them.

Method
  1. Series membership from the GSM accession lists of the two series matrices.
  2. Pearson correlation between every GSE44770 profile and every GSE33000
     profile over the 16,193 panel genes of data/raw/gene_data.csv.
  3. A GSE44770 sample is called a re-deposit of its best GSE33000 match when
     the two are mutual best matches and the best correlation exceeds the
     largest best-match correlation seen among GSE33000 sample pairs within
     GSE33000 itself (a within-series ceiling for distinct brains).
  4. Characteristics shared by both records (age, sex, PMI, pH, RIN, diagnosis)
     are compared for every called pair as an independent check.

Outputs
  results/donor_overlap.csv     one row per GSE44770 sample: best match, r,
                                second-best r, mutual flag, call, covariate
                                agreement
  results/donor_overlap_summary.json
  data/raw/gene_data_unique.csv gene_data.csv with the GSE44770 copy of every
                                called duplicate removed (one profile per brain)

Usage
  python data_prep/donor_overlap.py
"""
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RES = ROOT / "results"


def series_meta(path):
    gsm, chars = None, []
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                gsm = [v.strip('"') for v in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                chars.append([v.strip('"') for v in line.rstrip("\n").split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                break
    meta = pd.DataFrame(index=gsm)
    for row in chars:
        for g, v in zip(gsm, row):
            if ":" in v:
                k, val = v.split(":", 1)
                k = re.sub(r"\s+", "_", k.strip().lower())
                meta.loc[g, k] = val.strip()
    return meta


def standardise(X):
    X = X - X.mean(axis=1, keepdims=True)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


if __name__ == "__main__":
    gene = pd.read_csv(RAW / "gene_data.csv")
    feats = [c for c in gene.columns if c not in ("sample", "label")]
    m33 = series_meta(RAW / "GSE33000_series_matrix.txt.gz")
    m44 = series_meta(RAW / "GSE44770_series_matrix.txt.gz")
    s33 = gene["sample"].isin(m33.index).to_numpy()
    s44 = gene["sample"].isin(m44.index).to_numpy()
    print(f"gene_data.csv: {len(gene)} samples; GSE33000 {s33.sum()}, GSE44770 {s44.sum()}, "
          f"neither {(~s33 & ~s44).sum()}")

    X = gene[feats].to_numpy(dtype=float)
    A, B = standardise(X[s44]), standardise(X[s33])
    R = A @ B.T                                   # GSE44770 x GSE33000
    RB = B @ B.T
    np.fill_diagonal(RB, -np.inf)
    ceiling = float(RB.max(axis=1).max())         # closest distinct pair inside GSE33000

    ids44, ids33 = gene["sample"].to_numpy()[s44], gene["sample"].to_numpy()[s33]
    best = R.argmax(axis=1)
    best_r = R[np.arange(len(best)), best]
    second = np.sort(R, axis=1)[:, -2]
    back = R.argmax(axis=0)
    mutual = back[best] == np.arange(len(best))
    called = mutual & (best_r > ceiling)

    lab = dict(zip(gene["sample"], gene["label"]))
    rows = []
    for i, g44 in enumerate(ids44):
        g33 = ids33[best[i]]
        row = {"gse44770": g44, "best_gse33000": g33, "r_best": round(float(best_r[i]), 4),
               "r_second": round(float(second[i]), 4), "mutual": bool(mutual[i]),
               "duplicate": bool(called[i]), "label_44770": int(lab[g44]), "label_33000": int(lab[g33])}
        for k in sorted(set(m44.columns) & set(m33.columns)):
            a, b = m44.at[g44, k] if g44 in m44.index else None, m33.at[g33, k] if g33 in m33.index else None
            row[f"{k}_44770"], row[f"{k}_33000"] = a, b
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "donor_overlap.csv", index=False)

    dup = out[out.duplicate]
    summary = {"n_gse33000": int(s33.sum()), "n_gse44770": int(s44.sum()),
               "within_gse33000_ceiling_r": round(ceiling, 4),
               "n_duplicates_called": int(len(dup)),
               "label_agreement_in_called": int((dup.label_44770 == dup.label_33000).sum()),
               "median_r_called": round(float(dup.r_best.median()), 4) if len(dup) else None,
               "median_r_not_called": round(float(out[~out.duplicate].r_best.median()), 4)
               if (~out.duplicate).any() else None,
               "best_r_quantiles_gse44770": {q: round(float(np.quantile(best_r, q)), 4)
                                             for q in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)},
               "within_gse33000_best_r_quantiles": {q: round(float(np.quantile(RB.max(axis=1), q)), 4)
                                                    for q in (0.5, 0.95, 0.99, 1.0)}}
    shared = sorted(set(m44.columns) & set(m33.columns))
    for k in shared:
        both = dup[[f"{k}_44770", f"{k}_33000"]].dropna()
        if len(both):
            summary[f"{k}_agreement_in_called"] = f"{int((both.iloc[:, 0] == both.iloc[:, 1]).sum())}/{len(both)}"
    json.dump(summary, open(RES / "donor_overlap_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))

    keep = ~gene["sample"].isin(set(dup.gse44770))
    gene[keep].to_csv(RAW / "gene_data_unique.csv", index=False)
    print(f"wrote data/raw/gene_data_unique.csv: {int(keep.sum())} samples "
          f"({int((~keep).sum())} GSE44770 re-deposits removed)")
