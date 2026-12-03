"""
paired_control_contrasts.py

Follow-up contrasts on the donor-level scores written by paired_control.py
(results/paired_donor_scores.csv); needs no raw data. Reproduces the arms of
paired_control.py from the same seeds and adds:
  - true pair versus single-partner same-label, and k = 20 versus true pair,
    as seed-averaged per-donor accuracy differences with a donor bootstrap;
  - the model-implied gain of a genuine conditionally independent second assay
    with the methylation separation d2, from the RNA out-of-fold probabilities
    (accuracy 1 - E[min posterior] against 1 - E[min(p, 1 - p)]).
Outputs results/paired_control_contrasts.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
d = pd.read_csv(RES / "paired_donor_scores.csv")
y, p1, p2 = d["label"].to_numpy(int), d["rna_prob"].to_numpy(), d["meth_prob"].to_numpy()
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
l1, l2 = lg(p1), lg(p2)
d2 = float(np.sqrt(2) * norm.ppf(roc_auc_score(y, p2)))
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(301)
GH_W = GH_W / GH_W.sum()


def post_err(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    lo = np.log(p / (1 - p))[:, None]
    out = np.zeros(len(p))
    for mu, w in ((d2, p), (0.0, 1 - p)):
        q = 1 / (1 + np.exp(-(lo + d2 * (GH_X[None, :] + mu) - d2 ** 2 / 2)))
        out += w * (np.minimum(q, 1 - q) * GH_W[None, :]).sum(axis=1)
    return out


def fuse(X, seed):
    X = X.reshape(len(y), -1)
    pr = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        pr[te] = LogisticRegression(C=1.0, max_iter=5000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return pr


def draw(kind, k, rng):
    out = np.zeros(len(y))
    for i in range(len(y)):
        o = np.arange(len(y)) != i
        pool = l2[o & (y == y[i])] if kind == "same" else l2[o]
        out[i] = rng.choice(pool, size=k, replace=True).mean()
    return out


def arm(kind, k, seeds):
    c = []
    for s in seeds:
        X = l1 if kind == "rna" else np.column_stack([l1, l2]) if kind == "true" else \
            np.column_stack([l1, draw(kind, k, np.random.RandomState(s))])
        c.append(((fuse(X, s) > 0.5).astype(int) == y).astype(float))
    return np.mean(c, axis=0)


s100, s30 = range(100), range(30)
A = {"rna": arm("rna", 0, s100), "true": arm("true", 0, s100),
     "k1": arm("same", 1, s100), "k20": arm("same", 20, s30)}
margin = np.abs(p1 - 0.5) * 2
rows = []
for sname, mk in (("whole", np.ones(len(y), bool)), ("rna_margin<0.6", margin < 0.6)):
    for lab, a, b in (("true pair - rna only", "true", "rna"), ("k=1 same-label - rna only", "k1", "rna"),
                      ("k=1 same-label - true pair", "k1", "true"), ("k=20 same-label - true pair", "k20", "true")):
        diff = (A[a] - A[b])[mk]
        bs = np.array([diff[np.random.default_rng(i).integers(0, len(diff), len(diff))].mean() for i in range(2000)]) * 100
        rows.append({"subset": sname, "n": int(mk.sum()), "contrast": lab, "diff_pp": round(diff.mean() * 100, 2),
                     "ci_lo": round(float(np.percentile(bs, 2.5)), 2), "ci_hi": round(float(np.percentile(bs, 97.5)), 2)})
    base = 1 - np.minimum(p1, 1 - p1)[mk].mean()
    rows.append({"subset": sname, "n": int(mk.sum()), "contrast": "model-implied gain, independent assay with d2",
                 "diff_pp": round((1 - post_err(p1)[mk].mean() - base) * 100, 2), "ci_lo": np.nan, "ci_hi": np.nan})
    rows.append({"subset": sname, "n": int(mk.sum()), "contrast": "check: rna only accuracy",
                 "diff_pp": round(A["rna"][mk].mean() * 100, 2), "ci_lo": np.nan, "ci_hi": np.nan})
out = pd.DataFrame(rows)
out.to_csv(RES / "paired_control_contrasts.csv", index=False)
print(f"d2 = {d2:.4f}")
print(out.to_string(index=False))
