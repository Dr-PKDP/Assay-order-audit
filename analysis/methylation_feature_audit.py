"""
methylation_feature_audit.py

Two checks on the Stage-2 methylation features.

1. Column audit of data/raw/methylation_data.csv (the curated Zenodo matrix):
   how many of the gene-level columns are constant, all-zero, or contain
   missing values, and the value range of the informative columns. The
   AE-Trans description builds gene-level features from CpGs within 1,500 bp
   upstream of the transcription start site, which yields far fewer
   informative genes than the matrix has columns.

2. External re-aggregation of GSE134379 under the TSS1500 rule. scripts/12
   averages every probe annotated to a gene in any region; here only probes
   whose UCSC_RefGene_Group entry for that gene is TSS1500 are averaged, which
   matches the training-feature definition. The Stage-2 ensemble is refit on
   the informative training columns shared with the re-aggregated cohort,
   exactly as in scripts/14, and scored on GSE134379.

Outputs
  results/methylation_feature_audit.json
  results/stage2_methylation_external_GSE134379_tss1500_predictions.csv
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, RES = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "results"


def fit_bootstrap_ensemble(X, y, n_boot=25, k=150, seed=2998):
    ens, rng = [], np.random.RandomState(seed)
    for _ in range(n_boot):
        idx = resample(np.arange(len(y)), replace=True, n_samples=len(y),
                       random_state=rng.randint(0, 1_000_000), stratify=y)
        sc = StandardScaler().fit(X[idx])
        sel = SelectKBest(f_classif, k=min(k, X.shape[1])).fit(sc.transform(X[idx]), y[idx])
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)
        clf.fit(sel.transform(sc.transform(X[idx])), y[idx])
        ens.append((sc, sel, clf))
    return ens


if __name__ == "__main__":
    meth = pd.read_csv(RAW / "methylation_data.csv")
    cols = [c for c in meth.columns if c not in ("sample", "label")]
    V = meth[cols]
    sd = V.std(axis=0)
    audit = {"n_columns": len(cols), "n_samples": len(meth),
             "constant_columns": int((sd == 0).sum()),
             "all_zero_columns": int((V == 0).all(axis=0).sum()),
             "columns_with_missing": int(V.isna().any(axis=0).sum()),
             "informative_columns": int((sd > 0).sum()),
             "value_min": float(np.nanmin(V.values)), "value_max": float(np.nanmax(V.values)),
             "median_column_sd_informative": float(sd[sd > 0].median()) if (sd > 0).any() else None}
    print(json.dumps(audit, indent=2))
    informative = [c for c in cols if sd[c] > 0]
    target = {c[len("Methy_"):] for c in informative if c.startswith("Methy_")}

    man = pd.read_csv(RAW / "GPL13534_manifest.csv.gz", skiprows=7, dtype=str, low_memory=False,
                      usecols=["Name", "UCSC_RefGene_Name", "UCSC_RefGene_Group"]).dropna(subset=["Name"])
    probe2gene = {}
    for name, genes, groups in man[["Name", "UCSC_RefGene_Name", "UCSC_RefGene_Group"]].itertuples(index=False):
        if pd.isna(genes) or pd.isna(groups):
            continue
        for g, grp in zip(str(genes).split(";"), str(groups).split(";")):
            if grp == "TSS1500" and g in target:
                probe2gene[name] = g
                break
    audit["tss1500_probes_on_informative_genes"] = len(probe2gene)
    audit["informative_genes_with_tss1500_probe"] = len(set(probe2gene.values()))
    keep = RAW / "gse134379_tss1500_probes.txt"
    keep.write_text("\n".join(probe2gene) + "\n")
    awk = RAW / "filter_beta.awk"
    if not awk.exists():
        raise SystemExit("run scripts/12_process_gse134379_methylation.py first (it writes filter_beta.awk)")

    frames = []
    for tag, label in (("mtgAD", 1), ("mtgND", 0)):
        dst = RAW / f"GSE134379_{tag}_tss1500.tsv"
        cmd = f"zcat {RAW / f'GSE134379_processedSamples_{tag}.txt.gz'} | awk -f {awk} {keep} -"
        with open(dst, "w") as out:
            subprocess.run(["bash", "-c", cmd], stdout=out, check=True)
        df = pd.read_csv(dst, sep="\t")
        df = df.rename(columns={df.columns[0]: "probe"})
        df["gene"] = df["probe"].map(probe2gene)
        g = df.dropna(subset=["gene"]).groupby("gene")[[c for c in df.columns if c not in ("probe", "gene")]].mean().T
        g.columns = [f"Methy_{c}" for c in g.columns]
        g.insert(0, "label", label)
        frames.append(g)
    ext = pd.concat(frames, axis=0, ignore_index=True)

    common = [c for c in informative if c in ext.columns]
    audit["tss1500_common_features"] = len(common)
    y = meth["label"].to_numpy(int)
    ens = fit_bootstrap_ensemble(meth[common].to_numpy(float), y)
    Xe = StandardScaler().fit_transform(ext[common].to_numpy(float))
    prob = np.mean([clf.predict_proba(sel.transform(Xe))[:, 1] for sc, sel, clf in ens], axis=0)
    ye = ext["label"].to_numpy(int)
    rng = np.random.RandomState(102)
    boots = []
    for _ in range(2000):
        i = rng.randint(0, len(ye), len(ye))
        if len(np.unique(ye[i])) == 2:
            boots.append(roc_auc_score(ye[i], prob[i]))
    audit["tss1500_external_auc"] = round(float(roc_auc_score(ye, prob)), 4)
    audit["tss1500_external_auc_ci"] = [round(float(np.percentile(boots, 2.5)), 4),
                                        round(float(np.percentile(boots, 97.5)), 4)]
    audit["tss1500_external_accuracy"] = round(float(accuracy_score(ye, prob >= 0.5)), 4)
    pd.DataFrame({"label": ye, "ext_prob": prob}).to_csv(
        RES / "stage2_methylation_external_GSE134379_tss1500_predictions.csv", index=False)
    json.dump(audit, open(RES / "methylation_feature_audit.json", "w"), indent=2)
    print(json.dumps(audit, indent=2))
