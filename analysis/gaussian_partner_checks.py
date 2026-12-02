"""
gaussian_partner_checks.py

Controlled simulation of the pairing-arithmetic identity, independent of the
Stage-2 pool. The fusion-level Gaussian partner check is in fusion_audit.py.

PART A -- Replicated controlled simulation. For standalone AUC 0.55-0.90 each
   recipient's partner feature is the mean of k independently drawn same-class
   scores, for Gaussian scores (S|Y ~ N(d Y, 1)) and for right-skewed scores
   (Gamma(2) shifted by a location chosen to give the same AUC). Each setting
   is replicated N_REP times with N_SIM recipients and the AUC is compared with
   the identity Phi(sqrt(k) Phi^-1(AUC)), which equals Phi(sqrt(k) d / sqrt(2)).
   Output: results/sqrtk_simulation_replicated.csv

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


def skew_shift(a, rng, n=400000, shape=2.0):
    """Location shift giving AUC a between two Gamma(shape) score distributions."""
    x0, x1 = rng.gamma(shape, size=n), rng.gamma(shape, size=n)
    lo, hi = 0.0, 10.0
    for _ in range(50):
        mid = (lo + hi) / 2
        auc = (x1[:20000, None] + mid > x0[None, :20000]).mean()
        lo, hi = (mid, hi) if auc < a else (lo, mid)
    return (lo + hi) / 2


def part_a():
    """Each recipient's feature is the mean of k independently drawn partner
    scores (true averaging, not a draw from the limiting distribution), for a
    Gaussian and a right-skewed Gamma(2) class-conditional family with the same
    standalone AUC."""
    rng = np.random.RandomState(42)
    rows = []
    for a in AUC_GRID:
        d = auc_to_d(a)
        shift = skew_shift(a, rng)
        for k in K_VALUES:
            th = norm.cdf(np.sqrt(k) * norm.ppf(a))
            for family in ("gaussian", "gamma2"):
                obs = []
                for _ in range(N_REP):
                    y = rng.binomial(1, 0.5, size=N_SIM)
                    if family == "gaussian":
                        draws = rng.normal(d * y[:, None], 1.0, size=(N_SIM, k))
                    else:
                        draws = rng.gamma(2.0, size=(N_SIM, k)) + shift * y[:, None]
                    obs.append(roc_auc_score(y, draws.mean(axis=1)))
                obs = np.array(obs)
                rows.append({"family": family, "standalone_auc": a, "k": k, "auc_theory": round(th, 4),
                             "auc_sim_mean": round(obs.mean(), 4),
                             "auc_sim_p2_5": round(np.percentile(obs, 2.5), 4),
                             "auc_sim_p97_5": round(np.percentile(obs, 97.5), 4),
                             "abs_dev_of_mean": round(abs(obs.mean() - th), 4),
                             "n_rep": N_REP, "n_sim": N_SIM})
    out = pd.DataFrame(rows)
    out.to_csv("results/sqrtk_simulation_replicated.csv", index=False)
    print(out.to_string())
    for fam, g in out.groupby("family"):
        print(fam, "max abs deviation of replicate mean:", g.abs_dev_of_mean.max())


if __name__ == "__main__":
    part_a()
