"""
demographics.py

Age and sex by diagnosis for every cohort whose GEO record carries them, and
an age-only check of the external Stage-1 errors.

For each series matrix the characteristics fields are parsed; age and sex keys
are detected by name (age, age_at_death, age (yrs), gender, sex). Ages given
as "67 yrs" or "90+" are read as numbers (90+ as 90).

The age-only check fits a logistic model of diagnosis on age in the Stage-1
training brains that have an age (unique brains only, see donor_overlap.py)
and scores the external cohorts, to show whether an age difference between
training and external controls could by itself produce AD calls.

Outputs
  results/demographics.csv
  results/age_only_external.csv
"""
import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RAW, RES, PROC = ROOT / "data" / "raw", ROOT / "results", ROOT / "data" / "processed"
SERIES = ["GSE33000", "GSE44770", "GSE118553", "GSE5281", "GSE80970"]


def chars(gse):
    gsm, rows = None, []
    with gzip.open(RAW / f"{gse}_series_matrix.txt.gz", "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                gsm = [v.strip('"') for v in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                rows.append([v.strip('"') for v in line.rstrip("\n").split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                break
    meta = pd.DataFrame(index=gsm)
    for r in rows:
        for g, v in zip(gsm, r):
            if ":" in v:
                k, val = v.split(":", 1)
                meta.loc[g, re.sub(r"\W+", "_", k.strip().lower()).strip("_")] = val.strip()
    return meta


def num(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    m = re.search(r"(\d+(\.\d+)?)", str(v))
    return float(m.group(1)) if m else np.nan


def pick(meta, pattern):
    for c in meta.columns:
        if re.fullmatch(pattern, c):
            return c
    return None


if __name__ == "__main__":
    # Labels of every primary-cohort sample, including the GSE44770 brains that
    # also appear in GSE33000, so each series is described as deposited.
    gene = pd.read_csv(RAW / "gene_data.csv", usecols=["sample", "label"])
    labels = dict(zip(gene["sample"], gene["label"]))
    unique_ids = set(pd.read_csv(RAW / "gene_data_unique.csv", usecols=["sample"])["sample"]) \
        if (RAW / "gene_data_unique.csv").exists() else set(labels)
    ext_labels = {}
    for f in ("external_validation_AD_control.csv", "external_validation2_GSE5281_SFG_AD_control.csv"):
        p = PROC / f
        if p.exists():
            d = pd.read_csv(p, usecols=["sample", "label"])
            ext_labels.update(dict(zip(d["sample"], d["label"])))
    meth_path = RAW / "methylation_data.csv"
    if meth_path.exists():
        d = pd.read_csv(meth_path, usecols=["sample", "label"])
        ext_labels.update(dict(zip(d["sample"], d["label"])))

    rows, ages = [], {}
    for gse in SERIES:
        p = RAW / f"{gse}_series_matrix.txt.gz"
        if not p.exists():
            continue
        meta = chars(gse)
        print(gse, "characteristic keys:", list(meta.columns))
        a_col = pick(meta, r"(age.*|.*_age|.*age_at_death.*)")
        s_col = pick(meta, r"(gender|sex)")
        lab = {g: labels.get(g, ext_labels.get(g)) for g in meta.index}
        meta["label"] = pd.Series(lab)
        meta = meta.dropna(subset=["label"])
        meta["age_num"] = meta[a_col].map(num) if a_col else np.nan
        for y, name in ((1, "AD"), (0, "control")):
            sub = meta[meta["label"] == y]
            sex = sub[s_col].str.lower() if s_col else pd.Series(dtype=str)
            rows.append({"series": gse, "group": name, "n": len(sub),
                         "age_field": a_col, "n_with_age": int(sub["age_num"].notna().sum()),
                         "age_mean": round(sub["age_num"].mean(), 1) if sub["age_num"].notna().any() else None,
                         "age_sd": round(sub["age_num"].std(), 1) if sub["age_num"].notna().sum() > 1 else None,
                         "sex_field": s_col,
                         "pct_female": round(100 * sex.str.startswith("f").mean(), 1) if s_col and len(sex) else None})
        ages[gse] = meta[["age_num", "label"]].dropna()
    pd.DataFrame(rows).to_csv(RES / "demographics.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    train = pd.concat([ages[g] for g in ("GSE33000", "GSE44770") if g in ages])
    train = train[train.index.isin(unique_ids)]
    out = []
    if len(train) and train["label"].nunique() == 2:
        m = LogisticRegression().fit(train[["age_num"]], train["label"].astype(int))
        for gse in ("GSE118553", "GSE5281"):
            if gse in ages and ages[gse]["label"].nunique() == 2:
                d = ages[gse]
                pr = m.predict_proba(d[["age_num"]])[:, 1]
                ctrl = d["label"] == 0
                out.append({"cohort": gse, "n": len(d), "age_only_auc": round(roc_auc_score(d["label"].astype(int), pr), 3),
                            "controls_called_AD_by_age": int((pr[ctrl.to_numpy()] >= 0.5).sum()),
                            "n_controls": int(ctrl.sum())})
    pd.DataFrame(out).to_csv(RES / "age_only_external.csv", index=False)
    print(pd.DataFrame(out).to_string(index=False))
