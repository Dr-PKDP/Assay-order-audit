"""
seed_controls_unified.py

Partner-selection controls at k = 20 on one shared set of 30 partner-draw
seeds (0-29), the same seeds and protocol as the k-sweep (k_sweep.py), so the
same-label row reproduces the k = 20 row of the sweep exactly.

Conditions: same-label, opposite-label, label-permuted, random, and
predicted-label (partners matched to the Stage-1 predicted class).
For every condition and confidence-margin subset the script reports the seed
mean, SD and 2.5-97.5th percentile of accuracy, the paired seed-level
difference from same-label pairing (mean and 2.5-97.5th percentile across
seeds, which share their cross-validation split) and seed-level paired DeLong
p-values against the mRNA-only baseline. The seed-level quantities are
descriptive: no equivalence margin is tested and no seed-level significance
test is reported, since such a p-value depends on the number of seeds run.

Outputs: results/pairing_controls_unified.csv,
         results/pairing_controls_delong_by_seed.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

K = 20
SEEDS = range(30)
CUTS = [0.2, 0.4, 0.6, 0.8, 0.9, None]
CONDITIONS = ["same", "opposite", "permuted", "random", "predicted"]


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n); out[j] = t
    return out


def delong_p(y, a, b):
    from scipy.stats import norm
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()

    def comp(pr):
        tx, ty, tz = midrank(pr[pos]), midrank(pr[neg]), midrank(pr)
        return (tz[pos] - tx) / n, 1.0 - (tz[neg] - ty) / m, tz[pos].sum() / (m * n) - (m + 1) / (2 * n)

    v01a, v10a, auca = comp(a); v01b, v10b, aucb = comp(b)
    s = np.cov(np.vstack([v01a, v01b])) / m + np.cov(np.vstack([v10a, v10b])) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    if var <= 0:
        return 1.0
    return float(2 * (1 - norm.cdf(abs(aucb - auca) / np.sqrt(var))))


def partners(kind, y1, base_pred, pool, l2, rng):
    if kind == "same":
        return np.array([rng.choice(pool[int(v)], size=K, replace=True).mean() for v in y1])
    if kind == "opposite":
        return np.array([rng.choice(pool[1 - int(v)], size=K, replace=True).mean() for v in y1])
    if kind == "permuted":
        yp = rng.permutation(y1)
        return np.array([rng.choice(pool[int(v)], size=K, replace=True).mean() for v in yp])
    if kind == "random":
        return np.array([rng.choice(l2, size=K, replace=True).mean() for _ in y1])
    if kind == "predicted":
        return np.array([rng.choice(pool[int(v)], size=K, replace=True).mean() for v in base_pred])
    raise ValueError(kind)


def fuse(l1, y1, part, seed):
    X = np.column_stack([l1, part])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pred = np.zeros(len(y1), dtype=int); prob = np.zeros(len(y1))
    for tr, te in skf.split(X, y1):
        clf = LogisticRegression(max_iter=1000).fit(X[tr], y1[tr])
        pred[te] = clf.predict(X[te]); prob[te] = clf.predict_proba(X[te])[:, 1]
    return pred, prob


if __name__ == "__main__":
    s1 = pd.read_csv(RES / "stage1_mrna_oof_predictions.csv")
    s2 = pd.read_csv(RES / "stage2_methylation_oof_predictions.csv")
    y1 = s1["label"].to_numpy().astype(int); y2 = s2["label"].to_numpy().astype(int)
    p1 = s1["oof_prob"].to_numpy(); l1 = logit(p1); l2 = logit(s2["oof_prob"].to_numpy())
    margin = s1["confidence_margin"].to_numpy()
    base_pred = (p1 > 0.5).astype(int)
    pool = {1: l2[y2 == 1], 0: l2[y2 == 0]}
    masks = {("whole" if c is None else c): (np.ones(len(y1), bool) if c is None else margin < c) for c in CUTS}

    acc = {c: {m: [] for m in masks} for c in CONDITIONS}
    dl = []
    for seed in SEEDS:
        for c in CONDITIONS:
            rng = np.random.RandomState(seed)
            pred, prob = fuse(l1, y1, partners(c, y1, base_pred, pool, l2, rng), seed)
            for m, mk in masks.items():
                acc[c][m].append((pred[mk] == y1[mk]).mean() * 100)
            if c in ("same", "random"):
                b = (base_pred == y1); f = (pred == y1)
                n01, n10 = int((b & ~f).sum()), int((~b & f).sum())
                mcn = float(binomtest(n10, n01 + n10, 0.5).pvalue) if n01 + n10 > 0 else 1.0
                dl.append({"seed": seed, "condition": c, "mcnemar_p_whole": mcn,
                           "p_whole": delong_p(y1, p1, prob),
                           "p_margin_lt_0.6": delong_p(y1[masks[0.6]], p1[masks[0.6]], prob[masks[0.6]])})

    rows = []
    for m, mk in masks.items():
        base = (base_pred[mk] == y1[mk]).mean() * 100
        for c in CONDITIONS:
            a = np.array(acc[c][m])
            row = {"subset": m, "n": int(mk.sum()), "condition": c, "mrna_only_pct": round(base, 2),
                   "mean_pct": round(a.mean(), 2), "sd_pct": round(a.std(ddof=1), 2),
                   "p2_5": round(np.percentile(a, 2.5), 2), "p97_5": round(np.percentile(a, 97.5), 2),
                   "delta_vs_mrna_pp": round(a.mean() - base, 2)}
            if c != "same":
                diff = a - np.array(acc["same"][m])
                row["mean_diff_vs_same_pp"] = round(diff.mean(), 2)
                row["diff_vs_same_p2_5"] = round(np.percentile(diff, 2.5), 2)
                row["diff_vs_same_p97_5"] = round(np.percentile(diff, 97.5), 2)
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "pairing_controls_unified.csv", index=False)
    pd.DataFrame(dl).to_csv(RES / "pairing_controls_delong_by_seed.csv", index=False)
    print(out.to_string())
    d = pd.DataFrame(dl)
    for c in ("same", "random"):
        s = d[d.condition == c]
        for col in ("p_whole", "p_margin_lt_0.6", "mcnemar_p_whole"):
            print(c, col, "median", round(s[col].median(), 4), "range", round(s[col].min(), 5), round(s[col].max(), 4),
                  "frac<0.05", round((s[col] < 0.05).mean(), 3))
