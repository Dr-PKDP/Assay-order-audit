"""
gaussian_partner_checks.py

Two checks of the pairing-arithmetic identity that do not depend on the
142-logit Stage-2 pool.

PART A -- Replicated controlled simulation. Synthetic scores S|Y=0 ~ N(0,1),
   S|Y=1 ~ N(d,1) for standalone AUC 0.55-0.90. For each partner count k the
   averaged same-class partner feature is generated N_REP times (N_SIM
   recipients each) and its AUC is compared with the predicted
   Phi(sqrt(k) d / sqrt(2)).
   Output: results/sqrtk_simulation_replicated.csv

PART B -- Direct prediction of the fusion accuracy-vs-k curve. The partner
   feature is replaced by a Gaussian feature with class means 0 and d and
   within-class variance 1/k (the population-level identity), where d comes
   from the Stage-2 out-of-fold AUC. The same two-feature logistic meta-model,
   cross-validation scheme and seeds (0-29) as k_sweep.py are applied to the
   Stage-1 out-of-fold logits. The resulting accuracy is the value the
   identity predicts for the construction; it is compared with the observed
   pool-based sweep (results/k_sweep.csv, k_sweep_uncertainty.csv).
   Output: results/gaussian_partner_prediction.csv

Usage (repo root):  python analysis/gaussian_partner_checks.py
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score

K_VALUES = [1, 2, 3, 5, 10, 20, 50, 100]
AUC_GRID = [0.55, 0.60, 0.646, 0.70, 0.80, 0.90]
N_SIM, N_REP = 4000, 50
N_SEEDS, MARGIN = 30, 0.6


def auc_to_d(a):
    return np.sqrt(2) * norm.ppf(a)


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def part_a():
    rng = np.random.RandomState(42)
    rows = []
    for a in AUC_GRID:
        d = auc_to_d(a)
        for k in K_VALUES:
            obs = []
            for _ in range(N_REP):
                y = rng.binomial(1, 0.5, size=N_SIM)
                feat = rng.normal(d * y, 1.0 / np.sqrt(k))
                obs.append(roc_auc_score(y, feat))
            obs = np.array(obs)
            th = norm.cdf(np.sqrt(k) * d / np.sqrt(2))
            rows.append({"standalone_auc": a, "k": k, "auc_theory": round(th, 4),
                         "auc_sim_mean": round(obs.mean(), 4),
                         "auc_sim_p2_5": round(np.percentile(obs, 2.5), 4),
                         "auc_sim_p97_5": round(np.percentile(obs, 97.5), 4),
                         "abs_dev_of_mean": round(abs(obs.mean() - th), 4),
                         "n_rep": N_REP, "n_sim": N_SIM})
    out = pd.DataFrame(rows)
    out.to_csv("results/sqrtk_simulation_replicated.csv", index=False)
    print(out.to_string())
    print("max abs deviation of replicate mean:", out.abs_dev_of_mean.max())


def fuse(l1, y1, part, seed):
    X = np.column_stack([l1, part])
    pred = np.zeros(len(y1), dtype=int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y1):
        pred[te] = LogisticRegression(max_iter=1000).fit(X[tr], y1[tr]).predict(X[te])
    return pred


def part_b():
    s1 = pd.read_csv("results/stage1_mrna_oof_predictions.csv")
    s2 = pd.read_csv("results/stage2_methylation_oof_predictions.csv")
    y1 = s1["label"].to_numpy().astype(int)
    l1 = logit(s1["oof_prob"].to_numpy())
    low = s1["confidence_margin"].to_numpy() < MARGIN
    d = auc_to_d(roc_auc_score(s2["label"], s2["oof_prob"]))
    emp = pd.read_csv("results/k_sweep.csv").set_index("k")
    empu = pd.read_csv("results/k_sweep_uncertainty.csv").set_index("k")
    rows = []
    for k in [1, 2, 3, 5, 10, 20, 50]:
        aw, al = [], []
        for seed in range(N_SEEDS):
            rng = np.random.RandomState(seed)
            part = rng.normal(d * y1, 1.0 / np.sqrt(k))
            pred = fuse(l1, y1, part, seed)
            aw.append((pred == y1).mean() * 100)
            al.append((pred[low] == y1[low]).mean() * 100)
        aw, al = np.array(aw), np.array(al)
        rows.append({"k": k, "d": round(d, 4),
                     "gauss_low_mean": round(al.mean(), 2), "gauss_low_sd": round(al.std(ddof=1), 2),
                     "gauss_low_p2_5": round(np.percentile(al, 2.5), 2),
                     "gauss_low_p97_5": round(np.percentile(al, 97.5), 2),
                     "gauss_whole_mean": round(aw.mean(), 2),
                     "pool_low_mean": emp.loc[k, "acc_lowconf_mean_pct"],
                     "pool_low_p2_5": empu.loc[k, "ci_lo_pct"], "pool_low_p97_5": empu.loc[k, "ci_hi_pct"],
                     "pool_whole_mean": emp.loc[k, "acc_whole_mean_pct"],
                     "pool_minus_gauss_low_pp": round(emp.loc[k, "acc_lowconf_mean_pct"] - al.mean(), 2),
                     "n_seeds": N_SEEDS})
    out = pd.DataFrame(rows)
    out.to_csv("results/gaussian_partner_prediction.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    part_a()
    part_b()
