"""
paired_control_reversed.py

Role-reversed paired control on the 195 donors profiled in both GSE132903 and
GSE134379: methylation is the first (recipient) assay, mRNA the second. The mRNA
logits are strongly informative (AUC about 0.96), so a conditionally independent
mRNA partner adds a large gain to the weak methylation scores and the k = 1
comparison with true pairs has room to differ. Arms and seeds follow
paired_control_contrasts.py; needs only results/paired_donor_scores.csv.

Outputs results/paired_control_reversed.csv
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
y, prna, pmeth = d["label"].to_numpy(int), d["rna_prob"].to_numpy(), d["meth_prob"].to_numpy()
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
lrec, lpar = lg(pmeth), lg(prna)          # recipient = methylation, partner = mRNA
d_par = float(np.sqrt(2) * norm.ppf(roc_auc_score(y, prna)))
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(301)
GH_W = GH_W / GH_W.sum()


def post_err(p, dd):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    lo = np.log(p / (1 - p))[:, None]
    out = np.zeros(len(p))
    for mu, w in ((dd, p), (0.0, 1 - p)):
        q = 1 / (1 + np.exp(-(lo + dd * (GH_X[None, :] + mu) - dd ** 2 / 2)))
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
        pool = lpar[o & (y == y[i])] if kind == "same" else lpar[o]
        out[i] = rng.choice(pool, size=k, replace=True).mean()
    return out


def arm(kind, k, seeds):
    c = []
    for s in seeds:
        X = lrec if kind == "meth" else np.column_stack([lrec, lpar]) if kind == "true" else \
            np.column_stack([lrec, draw(kind, k, np.random.RandomState(s))])
        c.append(((fuse(X, s) > 0.5).astype(int) == y).astype(float))
    return np.mean(c, axis=0)


s100, s30 = range(100), range(30)
A = {"meth": arm("meth", 0, s100), "true": arm("true", 0, s100), "k1": arm("same", 1, s100),
     "k20": arm("same", 20, s30), "rand1": arm("random", 1, s100)}
margin = np.abs(pmeth - 0.5) * 2
rows = []
for sname, mk in (("whole", np.ones(len(y), bool)), ("meth_margin<0.6", margin < 0.6), ("meth_margin<0.4", margin < 0.4)):
    for lab, a, b in (("true pair - meth only", "true", "meth"), ("k=1 same-label - meth only", "k1", "meth"),
                      ("k=1 same-label - true pair", "k1", "true"), ("k=20 same-label - true pair", "k20", "true"), ("k=20 same-label - meth only", "k20", "meth"),
                      ("random partner k=1 - meth only", "rand1", "meth")):
        diff = (A[a] - A[b])[mk]
        bs = np.array([diff[np.random.default_rng(i).integers(0, len(diff), len(diff))].mean() for i in range(2000)]) * 100
        rows.append({"subset": sname, "n": int(mk.sum()), "contrast": lab, "diff_pp": round(diff.mean() * 100, 2),
                     "ci_lo": round(float(np.percentile(bs, 2.5)), 2), "ci_hi": round(float(np.percentile(bs, 97.5)), 2)})
    base = 1 - np.minimum(pmeth, 1 - pmeth)[mk].mean()
    rows.append({"subset": sname, "n": int(mk.sum()), "contrast": "model-implied gain, independent assay with d_mRNA",
                 "diff_pp": round((1 - post_err(pmeth, d_par)[mk].mean() - base) * 100, 2), "ci_lo": np.nan, "ci_hi": np.nan})
    for nm, key in (("meth only", "meth"), ("true pair", "true"), ("k=1 same-label", "k1"),
                    ("k=20 same-label", "k20"), ("random partner k=1", "rand1")):
        rows.append({"subset": sname, "n": int(mk.sum()), "contrast": f"accuracy: {nm}",
                     "diff_pp": round(A[key][mk].mean() * 100, 2), "ci_lo": np.nan, "ci_hi": np.nan})
    rows.append({"subset": sname, "n": int(mk.sum()), "contrast": "model-implied baseline accuracy, 1 - E[min(p, 1 - p)]",
                 "diff_pp": round(base * 100, 2), "ci_lo": np.nan, "ci_hi": np.nan})
out = pd.DataFrame(rows)
out.to_csv(RES / "paired_control_reversed.csv", index=False)
print(f"d_mRNA = {d_par:.4f}")
print(out.to_string(index=False))
