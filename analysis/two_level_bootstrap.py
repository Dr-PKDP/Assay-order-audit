"""
two_level_bootstrap.py

Two-level bootstrap for the same-label contrasts of the fusion audit.

Each replicate
  1. resamples the Stage-2 pool within class (donor level), so the partner
     distribution itself varies;
  2. draws M same-label partner sets (k = 1 and k = 20) from that pool and refits
     the stratified 5-fold logistic meta-model for each draw, with the same fold
     seeds as the matched mRNA-only meta-model;
  3. averages per-patient correctness over the M draws;
  4. resamples Stage-1 patients within each margin subset (patient level).
The interval for a contrast therefore reflects patient sampling, Stage-2 pool
sampling, partner-draw variation and the meta-model refit in every replicate.
The Stage-2 out-of-fold logits are fixed; the Stage-2 classifier is not refit.

Outputs
  results/fusion_audit/two_level_bootstrap.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "fusion_audit"
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
M = 10
KS = (1, 20)


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def fuse_correct(X, y, seed):
    X = X.reshape(len(y), -1)
    out = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        out[te] = LogisticRegression(C=1.0, max_iter=5000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return ((out > 0.5).astype(int) == y).astype(float)


s1 = pd.read_csv(RES / "stage1_mrna_oof_predictions.csv")
s2 = pd.read_csv(RES / "stage2_methylation_oof_predictions.csv")
y1 = s1["label"].to_numpy().astype(int)
y2 = s2["label"].to_numpy().astype(int)
l1, l2 = logit(s1["oof_prob"].to_numpy()), logit(s2["oof_prob"].to_numpy())
margin = s1["confidence_margin"].to_numpy()
subsets = {"margin<0.2": margin < 0.2, "margin<0.4": margin < 0.4, "margin<0.6": margin < 0.6,
           "margin<0.8": margin < 0.8, "margin<0.9": margin < 0.9, "whole": np.ones(len(y1), bool)}
sub_idx = {k: np.where(v)[0] for k, v in subsets.items()}
pool0, pool1 = l2[y2 == 0], l2[y2 == 1]
n = len(y1)
meta = np.mean([fuse_correct(l1, y1, m) for m in range(M)], axis=0)


def one(b):
    rng = np.random.default_rng(10_000 + b)
    q0 = rng.choice(pool0, len(pool0), replace=True)
    q1 = rng.choice(pool1, len(pool1), replace=True)
    pp = {}
    for k in KS:
        acc = np.zeros(n)
        for m in range(M):
            part = np.where(y1 == 1, q1[rng.integers(0, len(q1), (n, k))].mean(axis=1),
                            q0[rng.integers(0, len(q0), (n, k))].mean(axis=1))
            acc += fuse_correct(np.column_stack([l1, part]), y1, m)
        pp[k] = acc / M
    res = {}
    for name, idx in sub_idx.items():
        bi = idx[rng.integers(0, len(idx), len(idx))]
        res[name] = ((pp[1][bi] - meta[bi]).mean() * 100,
                     (pp[20][bi] - meta[bi]).mean() * 100,
                     (pp[20][bi] - pp[1][bi]).mean() * 100)
    return res


t0 = time.time()
reps = Parallel(n_jobs=-1)(delayed(one)(b) for b in range(B))
print(f"{B} replicates in {time.time() - t0:.0f} s")

prior = pd.read_csv(OUT / "contrasts.csv")
rows = []
for name in subsets:
    arr = np.array([r[name] for r in reps])
    for j, (label, key) in enumerate([("k=1 same-label - matched mRNA-only", (1, "meta")),
                                      ("k=20 same-label - matched mRNA-only", (20, "meta")),
                                      ("k=20 - k=1 same-label", None)]):
        v = arr[:, j]
        if key:
            pt = prior[(prior.condition == "same") & (prior.k == key[0]) & (prior.reference == key[1])
                       & (prior.subset == name)].iloc[0]
            est, plo, phi = float(pt.delta_pp), float(pt.ci95_lo), float(pt.ci95_hi)
        else:
            est, plo, phi = np.nan, np.nan, np.nan
        rows.append({"subset": name, "n": int(len(sub_idx[name])), "contrast": label,
                     "estimate_pp": round(est, 2) if est == est else np.nan,
                     "patient_only_lo": plo, "patient_only_hi": phi,
                     "two_level_lo": round(float(np.percentile(v, 2.5)), 2),
                     "two_level_hi": round(float(np.percentile(v, 97.5)), 2),
                     "two_level_mean": round(float(v.mean()), 2),
                     "two_level_se": round(float(v.std(ddof=1)), 2),
                     "mde80_pp": round(2.8 * float(v.std(ddof=1)), 2)})
df = pd.DataFrame(rows)


def boot_p(v):
    return max(2 * min((v <= 0).mean(), (v >= 0).mean()), 1.0 / len(v))


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.zeros(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(run, 1.0)
    return adj


five = [k for k in subsets if k != "whole"]
df["p_boot"] = np.nan
df["p_holm_five_subsets"] = np.nan
for j, label in enumerate(["k=1 same-label - matched mRNA-only", "k=20 same-label - matched mRNA-only",
                           "k=20 - k=1 same-label"]):
    ps = np.array([boot_p(np.array([r[nm][j] for r in reps])) for nm in five])
    adj = holm(ps)
    for nm, a, b in zip(five, ps, adj):
        m = (df.subset == nm) & (df.contrast == label)
        df.loc[m, "p_boot"] = round(float(a), 4)
        df.loc[m, "p_holm_five_subsets"] = round(float(b), 4)
    m = (df.subset == "whole") & (df.contrast == label)
    df.loc[m, "p_boot"] = round(float(boot_p(np.array([r["whole"][j] for r in reps]))), 4)
df.to_csv(OUT / "two_level_bootstrap.csv", index=False)
pd.set_option("display.width", 220)
print(df.to_string(index=False))
