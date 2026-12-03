"""
paired_control.py

Positive control for the pairing audit on genuinely paired donors. GSE132903
(HT-12 expression) and GSE134379 (450K methylation) both profile the Banner
middle temporal gyrus and share the donors linked by data_prep/pairing_link.py.

Expectations written before the run
  1. Same-label partner averaging at k = 20 raises accuracy and AUC well above the
     matched RNA-only meta-model and above true pairs, as the construction implies.
  2. If RNA and methylation scores are conditionally independent given diagnosis
     (within-class correlation near zero), the single-partner (k = 1) same-label
     arm matches the true-pair arm. A positive within-class correlation puts the
     true-pair gain below the k = 1 gain.
  3. A random-partner arm (partner drawn from any other donor) carries no
     diagnostic information and shows no gain.

Protocol
  - RNA ("Stage 1" role) and methylation ("Stage 2" role) scores are repeated
    5-fold CV out-of-fold probabilities (10 repeats, averaged), each from the
    Stage-2 recipe: within-fold standardisation, ANOVA top-150 features, L2
    logistic regression (C = 1, balanced weights). Folds are drawn by donor.
  - Meta-model arms use the audit's meta-model: L2 logistic (C = 1), stratified
    5-fold CV on the donor logits; seeds 0-99 for k = 1 and random, 0-29 for k = 20.
    Same-label partners are drawn from the methylation scores of the OTHER donors
    of the same diagnosis.
  - Contrasts are seed-averaged per-donor accuracy differences against the
    matched RNA-only meta-model, with a donor bootstrap (2,000 replicates).

Inputs
  data/raw/GSE132903_series_matrix.txt.gz, GSE134379_series_matrix.txt.gz,
  GPL10558.annot.gz, GSE134379_mtgAD_filtered.tsv, GSE134379_mtgND_filtered.tsv,
  data/processed/GSE134379_mtg_methylation_gene_level.csv
Outputs
  results/paired_control.csv, paired_control.json, paired_donor_scores.csv
"""
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, RES = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "results"
K_FEATURES, N_SPLITS, N_REPEATS, N_BOOT = 150, 5, 10, 2000
SEEDS_K1, SEEDS_K20 = list(range(100)), list(range(30))
KEY = re.compile(r"(\d{2})\s*-+\s*(\d+)")
KEY_LOOSE = re.compile(r"(?<!\d)(\d{2})[_.\s]+(\d{1,3})(?!\d)")


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def auc_to_d(a):
    return float(np.sqrt(2.0) * norm.ppf(a))


def norm_key(s):
    m = KEY.search(str(s)) or KEY_LOOSE.search(str(s))
    return "-".join(str(int(g)) for g in m.groups()) if m else None


def read_series(gse, want_table):
    gsm, rows, meta, probes, data, in_table = None, {}, {}, [], [], False
    with gzip.open(RAW / f"{gse}_series_matrix.txt.gz", "rt", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("!series_matrix_table_begin"):
                if not want_table:
                    break
                in_table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if in_table:
                if line.startswith('"ID_REF"'):
                    continue
                parts = line.split("\t")
                probes.append(parts[0].strip('"'))
                data.append([float(x) if x not in ("", "null", "NA") else np.nan for x in parts[1:]])
            elif line.startswith("!Sample_"):
                k, *v = line.split("\t")
                v = [x.strip('"') for x in v]
                if k == "!Sample_geo_accession":
                    gsm = v
                elif k == "!Sample_characteristics_ch1":
                    name = v[0].split(":")[0].strip().lower()
                    meta[name] = [x.split(":", 1)[1].strip() if ":" in x else x for x in v]
                else:
                    meta.setdefault(k[len("!Sample_"):], v)
    m = pd.DataFrame(meta, index=gsm)
    expr = pd.DataFrame(data, index=probes, columns=gsm) if want_table else None
    return expr, m


# ------------------------------------------------------------------ RNA
print("RNA: GSE132903")
expr, rmeta = read_series("GSE132903", True)
rmeta["gsm"] = rmeta.index
rmeta["key"] = rmeta["description"].map(norm_key)
rmeta["label"] = (rmeta["diagnosis"].str.upper().str[:2] == "AD").astype(int)
if expr.values.max() > 100:
    expr = np.log2(expr.clip(lower=1.0))
probe2gene = {}
with gzip.open(RAW / "GPL10558.annot.gz", "rt", errors="replace") as f:
    hdr, tbl = None, False
    for line in f:
        line = line.rstrip("\n")
        if line.startswith("!platform_table_begin"):
            tbl = True
            continue
        if line.startswith("!platform_table_end"):
            break
        if tbl:
            parts = line.split("\t")
            if hdr is None:
                hdr = parts
                continue
            if len(parts) > 2 and parts[2]:
                probe2gene[parts[0]] = parts[2].split("///")[0].strip()
gene = pd.Series({p: probe2gene.get(p, "") for p in expr.index})
expr = expr.loc[gene[gene != ""].index]
rna = expr.groupby(gene[gene != ""].values).mean().T
rna = rna.loc[:, rna.std() > 0]
print(f"  samples {rna.shape[0]}, genes {rna.shape[1]}, AD {int(rmeta['label'].sum())}")

# ------------------------------------------------------------ methylation
print("Methylation: GSE134379")
_, mmeta = read_series("GSE134379", False)
gsm_key = {g: norm_key(t) for g, t in mmeta["title"].items()}
meth = pd.read_csv(PROC / "GSE134379_mtg_methylation_gene_level.csv")
names = []
for tag in ("mtgAD", "mtgND"):
    head = pd.read_csv(RAW / f"GSE134379_{tag}_filtered.tsv", sep="\t", nrows=0).columns[1:]
    n = int((meth["sample"].str.startswith(tag)).sum())
    if len(head) != n:
        sys.exit(f"{tag}: {len(head)} header names but {n} rows in the processed matrix")
    names += list(head)
print("  first sample names in the beta files:", names[:4])
keys = []
for nm in names:
    keys.append(gsm_key.get(nm) if re.fullmatch(r"GSM\d+", nm) else norm_key(nm))
meth["key"] = keys
print(f"  methylation samples with a donor key: {meth['key'].notna().sum()} of {len(meth)}")
if meth["key"].notna().mean() < 0.9:
    sys.exit("cannot read donor keys from the beta-file column names; send the printed names")
meth = meth.dropna(subset=["key"]).drop_duplicates("key")

# ---------------------------------------------------------------- align
rmeta = rmeta.dropna(subset=["key"])
donors = sorted(set(rmeta["key"]) & set(meth["key"]))
rl = rmeta.drop_duplicates("key").set_index("key").loc[donors, "label"].to_numpy()
ml = meth.set_index("key").loc[donors, "label"].to_numpy()
print(f"  linked donors {len(donors)}; diagnosis agreement between series {np.mean(rl == ml):.3f}")
if np.mean(rl == ml) < 0.98:
    sys.exit("diagnosis disagrees between the two series; the donor link is not reliable")
y = rl.astype(int)
Xr = rna.loc[rmeta.drop_duplicates("key").set_index("key").loc[donors, "gsm"]].to_numpy()
Xm = meth.set_index("key").loc[donors].drop(columns=["sample", "label"]).to_numpy()
Xr, Xm = (np.where(np.isnan(a), np.nanmean(a, axis=0, keepdims=True), a) for a in (Xr, Xm))
assert not np.isnan(Xr).any() and not np.isnan(Xm).any(), "all-missing feature column"


def oof_scores(X, y):
    rs = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42)
    s, c = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in rs.split(X, y):
        sc = StandardScaler().fit(X[tr])
        a, b = sc.transform(X[tr]), sc.transform(X[te])
        sel = SelectKBest(f_classif, k=min(K_FEATURES, a.shape[1])).fit(a, y[tr])
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(sel.transform(a), y[tr])
        s[te] += clf.predict_proba(sel.transform(b))[:, 1]
        c[te] += 1
    return s / c


p1, p2 = oof_scores(Xr, y), oof_scores(Xm, y)
a1, a2 = roc_auc_score(y, p1), roc_auc_score(y, p2)
l1, l2 = logit(p1), logit(p2)
d2 = auc_to_d(a2)
print(f"RNA AUC {a1:.4f}; methylation AUC {a2:.4f}")
pd.DataFrame({"donor": donors, "label": y, "rna_prob": p1, "meth_prob": p2}).to_csv(
    RES / "paired_donor_scores.csv", index=False)


def fuse(X, seed):
    X = X.reshape(len(y), -1)
    prob = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        prob[te] = LogisticRegression(C=1.0, max_iter=5000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return prob


def draw(kind, k, rng):
    out = np.zeros(len(y))
    for i in range(len(y)):
        others = np.arange(len(y)) != i
        pool = l2[others & (y == y[i])] if kind == "same" else l2[others]
        out[i] = rng.choice(pool, size=k, replace=True).mean()
    return out


def arm(kind, k, seeds):
    corr, auc = [], []
    for s in seeds:
        if kind == "rna_only":
            X = l1
        elif kind == "true_pair":
            X = np.column_stack([l1, l2])
        else:
            X = np.column_stack([l1, draw(kind, k, np.random.RandomState(s))])
        pr = fuse(X, s)
        corr.append(((pr > 0.5).astype(int) == y).astype(np.int8))
        auc.append(roc_auc_score(y, pr))
    return np.array(corr), float(np.mean(auc))


margin = np.abs(p1 - 0.5) * 2
subsets = {"whole": np.ones(len(y), bool), "rna_margin<0.6": margin < 0.6}
arms = {"rna_only": ("rna_only", 0, SEEDS_K1), "true_pair": ("true_pair", 0, SEEDS_K1),
        "same_label_k1": ("same", 1, SEEDS_K1), "same_label_k20": ("same", 20, SEEDS_K20),
        "random_partner_k1": ("random", 1, SEEDS_K1)}
res = {name: arm(*spec) for name, spec in arms.items()}
base = res["rna_only"][0].mean(0)

rows = []
for sname, mk in subsets.items():
    for name, (corr, auc) in res.items():
        acc = corr.mean(0)[mk].mean() * 100
        row = {"subset": sname, "n": int(mk.sum()), "arm": name, "accuracy_pct": round(acc, 2),
               "auc_whole_cohort": round(auc, 4)}
        if name != "rna_only":
            diff = (corr.mean(0) - base)[mk]
            bs = np.array([diff[np.random.default_rng(b).integers(0, len(diff), len(diff))].mean() for b in range(N_BOOT)]) * 100
            row.update({"gain_pp": round(diff.mean() * 100, 2),
                        "ci_lo": round(float(np.percentile(bs, 2.5)), 2),
                        "ci_hi": round(float(np.percentile(bs, 97.5)), 2)})
        rows.append(row)
pd.DataFrame(rows).to_csv(RES / "paired_control.csv", index=False)

out = {"n_donors": int(len(y)), "n_AD": int(y.sum()), "rna_auc": round(a1, 4), "meth_auc": round(a2, 4),
       "partner_auc_k20_closed_form": round(float(norm.cdf(np.sqrt(20) * d2 / np.sqrt(2))), 4)}
for lab, name in ((1, "AD"), (0, "ND")):
    r = float(np.corrcoef(l1[y == lab], l2[y == lab])[0, 1])
    n = int((y == lab).sum())
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    out[f"within_class_r_{name}"] = {"r": round(r, 3), "ci": [round(float(np.tanh(z - 1.96 * se)), 3),
                                                              round(float(np.tanh(z + 1.96 * se)), 3)], "n": n}
json.dump(out, open(RES / "paired_control.json", "w"), indent=2)
print(pd.DataFrame(rows).to_string(index=False))
print(json.dumps(out, indent=2))
