"""
fusion_audit_extras.py

Four additions to fusion_audit.py, computed from the same two out-of-fold
prediction files and the same partner-draw protocol (RandomState(seed) for
partners, StratifiedKFold(5, shuffle=True, random_state=seed) for the
meta-model; seeds 0-29 for k > 1, 0-199 for k = 1).

Outputs (results/fusion_audit/):
  multiplicity.csv      k = 20 and k = 1 contrasts against the matched mRNA-only
                        meta-model in the five margin subsets, with percentile
                        95% CIs, Bonferroni-adjusted 99% simultaneous CIs
                        (alpha = 0.05/5 per subset) and Holm-adjusted bootstrap
                        p-values over the five subsets
  bagging_control.csv   accuracy when the fusion probabilities (k = 1, same-label)
                        and, as a control, the matched mRNA-only meta-model
                        probabilities are averaged over m seeds
  penalty_scale.csv     k = 1, 20 and 50 same-label fusion and the matched
                        baseline with features standardised inside each training
                        fold (L2 penalty C = 1 on a common scale)
  fused_auc.csv         empirical AUC of the out-of-fold fusion probability by k
                        against the closed form
                        Phi(sqrt(d1^2 + k d2^2) / sqrt(2))
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fusion_audit import (K_VALUES, N_BOOT, OUT, RES, SEEDS, SEEDS_K1,  # noqa: E402
                          auc_to_d, fuse, logit, partners)

s1 = pd.read_csv(RES / "stage1_mrna_oof_predictions.csv")
s2 = pd.read_csv(RES / "stage2_methylation_oof_predictions.csv")
y1 = s1["label"].to_numpy().astype(int)
y2 = s2["label"].to_numpy().astype(int)
p1, p2 = s1["oof_prob"].to_numpy(), s2["oof_prob"].to_numpy()
l1, l2 = logit(p1), logit(p2)
margin = s1["confidence_margin"].to_numpy()
base_pred = (p1 > 0.5).astype(int)
pool = {1: l2[y2 == 1], 0: l2[y2 == 0]}
d = auc_to_d(roc_auc_score(y2, p2))
subsets = {"margin<0.2": margin < 0.2, "margin<0.4": margin < 0.4,
           "margin<0.6": margin < 0.6, "margin<0.8": margin < 0.8,
           "margin<0.9": margin < 0.9, "whole": np.ones(len(y1), bool)}
five = [n for n in subsets if n != "whole"]


def fuse_std(X, seed, C=1.0):
    """Meta-model with features standardised inside each training fold."""
    X = X.reshape(len(y1), -1)
    prob = np.zeros(len(y1))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y1):
        sc = StandardScaler().fit(X[tr])
        prob[te] = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(X[tr]), y1[tr]) \
            .predict_proba(sc.transform(X[te]))[:, 1]
    return prob


def arm(cond, k, seeds, std=False):
    """Returns (correct seeds x patients, probability seeds x patients)."""
    f = fuse_std if std else (lambda X, s: fuse(X, y1, s))
    probs = np.zeros((len(seeds), len(y1)))
    for i, s in enumerate(seeds):
        rng = np.random.RandomState(s)
        X = l1 if cond == "mrna_meta" else np.column_stack(
            [l1, partners("same", k, y1, base_pred, pool, l2, rng)])
        probs[i] = f(X, s)
    return ((probs > 0.5).astype(int) == y1[None, :]).astype(np.int8), probs


def boot(diff, key, level=95):
    rb = np.random.default_rng(zlib.crc32(key.encode()))
    bs = np.array([diff[rb.integers(0, len(diff), len(diff))].mean() for _ in range(N_BOOT)]) * 100
    a = (100 - level) / 2
    return bs, float(np.percentile(bs, a)), float(np.percentile(bs, 100 - a))


def holm(p):
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


# ------------------------------------------------ multiplicity (S6)
c20, _ = arm("same", 20, SEEDS)
m30, _ = arm("mrna_meta", 0, SEEDS)
c1, pr1 = arm("same", 1, SEEDS_K1)
m200, pm200 = arm("mrna_meta", 0, SEEDS_K1)
rows = []
for label, a, b, ref in (("k=20 vs matched baseline", c20.mean(0), m30.mean(0), "meta"),
                         ("k=1 vs matched baseline", c1.mean(0), m200.mean(0), "meta")):
    k = 20 if "20" in label else 1
    pvals, tmp = [], []
    for name in five:
        mk = subsets[name]
        diff = (a - b)[mk]
        key = f"same|{k}|{ref}|{name}"
        bs, lo95, hi95 = boot(diff, key)
        _, lo99, hi99 = boot(diff, key, level=99)
        p = 2 * (min((bs <= 0).sum(), (bs >= 0).sum()) + 1) / (N_BOOT + 1)
        pvals.append(min(p, 1.0))
        tmp.append({"contrast": label, "subset": name, "n": int(mk.sum()),
                    "delta_pp": round(diff.mean() * 100, 2), "ci95_lo": round(lo95, 2), "ci95_hi": round(hi95, 2),
                    "simult99_lo": round(lo99, 2), "simult99_hi": round(hi99, 2)})
    adj = holm(np.array(pvals))
    for r, p, q in zip(tmp, pvals, adj):
        r["p_boot"] = round(p, 4)
        r["p_holm"] = round(float(q), 4)
        rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "multiplicity.csv", index=False)

# ------------------------------------------------ bagging control (S2)
brow = []
for m in [1, 2, 5, 10, 20, 50, 100, 200]:
    groups = [slice(g * m, (g + 1) * m) for g in range(len(SEEDS_K1) // m)]
    for name, mk in subsets.items():
        fus = [(((pr1[g].mean(0) > 0.5).astype(int) == y1)[mk]).mean() * 100 for g in groups]
        ctl = [(((pm200[g].mean(0) > 0.5).astype(int) == y1)[mk]).mean() * 100 for g in groups]
        brow.append({"seeds_averaged": m, "subset": name, "n_groups": len(groups),
                     "fusion_k1_bagged_pct": round(float(np.mean(fus)), 2),
                     "mrna_meta_bagged_pct": round(float(np.mean(ctl)), 2)})
pd.DataFrame(brow).to_csv(OUT / "bagging_control.csv", index=False)

# ------------------------------------------------ penalty scale (S3)
prow = []
base_s, _ = arm("mrna_meta", 0, SEEDS, std=True)
for k in (1, 20, 50):
    cs, _ = arm("same", k, SEEDS, std=True)
    for name in ("margin<0.6", "whole"):
        mk = subsets[name]
        prow.append({"k": k, "subset": name, "n": int(mk.sum()),
                     "fusion_standardised_pct": round(cs[:, mk].mean() * 100, 2),
                     "matched_baseline_standardised_pct": round(base_s[:, mk].mean() * 100, 2),
                     "gain_pp": round((cs.mean(0) - base_s.mean(0))[mk].mean() * 100, 2)})
pd.DataFrame(prow).to_csv(OUT / "penalty_scale.csv", index=False)

# ------------------------------------------------ fused AUC (S4)
arow = []
for k in K_VALUES:
    aucs = {n: [] for n in ("margin<0.6", "whole")}
    for s in SEEDS:
        rng = np.random.RandomState(s)
        pr = fuse(np.column_stack([l1, partners("same", k, y1, base_pred, pool, l2, rng)]), y1, s)
        for n in aucs:
            aucs[n].append(roc_auc_score(y1[subsets[n]], pr[subsets[n]]))
    for n in aucs:
        mk = subsets[n]
        a1 = roc_auc_score(y1[mk], p1[mk])
        d1 = auc_to_d(a1)
        arow.append({"k": k, "subset": n, "stage1_auc": round(a1, 4),
                     "partner_auc": round(float(norm.cdf(np.sqrt(k) * d / np.sqrt(2))), 4),
                     "closed_form_fused_auc": round(float(norm.cdf(np.sqrt(d1 ** 2 + k * d ** 2) / np.sqrt(2))), 4),
                     "empirical_fused_auc": round(float(np.mean(aucs[n])), 4)})
pd.DataFrame(arow).to_csv(OUT / "fused_auc.csv", index=False)
json.dump({"stage2_d": round(d, 4)}, open(OUT / "extras_summary.json", "w"), indent=2)
print("done")
