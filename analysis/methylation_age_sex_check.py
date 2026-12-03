"""
methylation_age_sex_check.py

Checks whether the Stage-2 methylation signal (AUC 0.646, GSE80970, n = 142)
reflects age or sex rather than diagnosis.

  1. Age and sex are read from the GSE80970 series matrix and matched to the
     Stage-2 samples by GSM accession (or by title when the accession is absent).
  2. Age + sex alone: 5-fold x 10-repeat cross-validated logistic AUC.
  3. Methylation out-of-fold probability (results/stage2_methylation_oof_
     predictions.csv) adjusted for age and sex: logistic model of diagnosis on
     the probability logit, age and sex, with the probability coefficient and its
     Wald p-value, and the AUC of the cross-validated adjusted model.
  4. Stage-2 protocol rerun (same ensemble, k = 150, 10 x 5 CV) after removing
     every Methy_<gene> column whose gene carries a probe on chromosome X or Y in
     the GPL13534 manifest.

Outputs
  results/methylation_age_sex_check.json
  results/stage2_methylation_no_sexchr_oof_predictions.csv
"""
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

ROOT = Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
K_FEATURES, N_BOOT, N_SPLITS, N_REPEATS = 150, 25, 5, 10


def series_meta(path):
    gsm, titles, rows = None, None, []
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                gsm = [v.strip('"') for v in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                titles = [v.strip('"') for v in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                rows.append([v.strip('"') for v in line.rstrip("\n").split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                break
    meta = pd.DataFrame({"title": titles}, index=gsm)
    for r in rows:
        for g, v in zip(gsm, r):
            if ":" in v:
                k, val = v.split(":", 1)
                meta.loc[g, re.sub(r"\W+", "_", k.strip().lower()).strip("_")] = val.strip()
    return meta


meth = pd.read_csv(RAW / "methylation_data.csv")
y = meth["label"].to_numpy().astype(int)
meta = series_meta(RAW / "GSE80970_series_matrix.txt.gz")
print("GSE80970 characteristic columns:", [c for c in meta.columns if c != "title"])
age_col = next((c for c in meta.columns if re.search(r"(^|_)age($|_)", c)), None)
sex_col = next((c for c in meta.columns if c in ("gender", "sex") or "gender" in c or c.startswith("sex")), None)
print(f"age column: {age_col}; sex column: {sex_col}")
if age_col is None or sex_col is None:
    raise SystemExit("age or sex is not in the GSE80970 record; nothing to adjust for")

key = meth["sample"].astype(str)
if key.isin(meta.index).mean() > 0.9:
    m = meta.loc[key]
elif key.isin(meta["title"]).mean() > 0.9:
    m = meta.reset_index().set_index("title").loc[key]
else:
    raise SystemExit(f"cannot match Stage-2 sample ids (e.g. {key.iloc[0]}) to GSE80970 accessions or titles")
age = pd.to_numeric(m[age_col].astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce").to_numpy()
sex = (m[sex_col].astype(str).str.lower().str.startswith("m")).astype(int).to_numpy()
ok = ~np.isnan(age)
print(f"samples with age: {ok.sum()} of {len(y)}; AD mean age {age[ok & (y == 1)].mean():.1f}, "
      f"control {age[ok & (y == 0)].mean():.1f}; AD male fraction {sex[y == 1].mean():.2f}, control {sex[y == 0].mean():.2f}")

out = {"n": int(len(y)), "n_with_age": int(ok.sum()),
       "mean_age_AD": round(float(age[ok & (y == 1)].mean()), 2),
       "mean_age_control": round(float(age[ok & (y == 0)].mean()), 2),
       "male_fraction_AD": round(float(sex[y == 1].mean()), 3),
       "male_fraction_control": round(float(sex[y == 0].mean()), 3)}

rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42)
yo, ao, so = y[ok], age[ok], sex[ok]


def cv_auc(X, yy):
    s, c = np.zeros(len(yy)), np.zeros(len(yy))
    for tr, te in rskf.split(X, yy):
        sc = StandardScaler().fit(X[tr])
        s[te] += LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), yy[tr]).predict_proba(sc.transform(X[te]))[:, 1]
        c[te] += 1
    return float(roc_auc_score(yy, s / c))


oof = pd.read_csv(RES / "stage2_methylation_oof_predictions.csv").set_index("sample").loc[key]
p = np.clip(oof["oof_prob"].to_numpy()[ok], 1e-6, 1 - 1e-6)
lg = np.log(p / (1 - p))
out["auc_age_sex_only"] = round(cv_auc(np.column_stack([ao, so]), yo), 4)
out["auc_age_only"] = round(cv_auc(ao.reshape(-1, 1), yo), 4)
out["auc_methylation_oof"] = round(float(roc_auc_score(yo, p)), 4)
out["auc_methylation_plus_age_sex_cv"] = round(cv_auc(np.column_stack([lg, ao, so]), yo), 4)
fit = sm.Logit(yo, sm.add_constant(np.column_stack([lg, ao, so]))).fit(disp=0)
out["adjusted_logit_coef_methylation"] = {"coef": round(float(fit.params[1]), 3), "p": float(fit.pvalues[1])}
out["adjusted_age_coef"] = {"coef": round(float(fit.params[2]), 4), "p": float(fit.pvalues[2])}
out["adjusted_sex_coef"] = {"coef": round(float(fit.params[3]), 3), "p": float(fit.pvalues[3])}

# --- Stage-2 rerun without sex-chromosome genes -----------------------------
man = pd.read_csv(RAW / "GPL13534_manifest.csv.gz", skiprows=7, dtype=str, low_memory=False,
                  usecols=["Name", "CHR", "UCSC_RefGene_Name"]).dropna(subset=["UCSC_RefGene_Name"])
sexgenes = set()
for chrom, genes in man[["CHR", "UCSC_RefGene_Name"]].itertuples(index=False):
    if chrom in ("X", "Y"):
        sexgenes.update(g for g in str(genes).split(";") if g)
feat = [c for c in meth.columns if c not in ("sample", "label")]
drop = [c for c in feat if c.replace("Methy_", "", 1) in sexgenes]
keep = [c for c in feat if c not in drop]
print(f"Stage-2 features {len(feat)}; sex-chromosome genes removed {len(drop)}; kept {len(keep)}")
X = meth[keep].to_numpy()
prob, cnt = np.zeros(len(y)), np.zeros(len(y))
done = RES / "stage2_methylation_no_sexchr_oof_predictions.csv"
if done.exists() and len(pd.read_csv(done)) == len(y):
    prob, cnt = pd.read_csv(done)["oof_prob"].to_numpy(), np.ones(len(y))
    rskf_iter = []
else:
    rskf_iter = list(rskf.split(X, y))
for fold, (tr, te) in enumerate(rskf_iter):
    rng = np.random.RandomState(fold)
    ps = []
    for _ in range(N_BOOT):
        idx = resample(np.arange(len(tr)), replace=True, n_samples=len(tr), random_state=rng.randint(0, 1_000_000), stratify=y[tr])
        sc = StandardScaler().fit(X[tr][idx])
        Xb = sc.transform(X[tr][idx])
        sel = SelectKBest(f_classif, k=min(K_FEATURES, Xb.shape[1])).fit(Xb, y[tr][idx])
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(sel.transform(Xb), y[tr][idx])
        ps.append(clf.predict_proba(sel.transform(sc.transform(X[te])))[:, 1])
    prob[te] += np.mean(ps, axis=0)
    cnt[te] += 1
prob /= cnt
pd.DataFrame({"sample": meth["sample"], "label": y, "oof_prob": prob}).to_csv(
    RES / "stage2_methylation_no_sexchr_oof_predictions.csv", index=False)
out["n_features_all"], out["n_sexchr_removed"] = len(feat), len(drop)
out["auc_methylation_without_sexchr"] = round(float(roc_auc_score(y, prob)), 4)
json.dump(out, open(RES / "methylation_age_sex_check.json", "w"), indent=2)
print(json.dumps(out, indent=2))
