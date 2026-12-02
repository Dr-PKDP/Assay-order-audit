"""
fusion_audit.py

Single entry point for every fusion-layer quantity reported in the paper.
Inputs are the two out-of-fold prediction files only:
    results/stage1_mrna_oof_predictions.csv
    results/stage2_methylation_oof_predictions.csv
so a rerun of either classifier propagates to every fusion table by
re-running this script.

Protocol (unchanged from the paper): for partner-draw seed s, partners are
drawn with numpy RandomState(s); the logistic meta-model is cross-validated
with StratifiedKFold(5, shuffle=True, random_state=s). Seeds 0-29 for the
k-sweep and the pairing controls, seeds 0-199 for k = 1.

Outputs (results/fusion_audit/):
  k_sweep.csv              accuracy by k, condition and subset (seed mean, SD,
                           2.5-97.5th seed percentiles)
  contrasts.csv            seed-mean contrasts with patient-bootstrap 95% CIs,
                           against the raw mRNA-only rule and against the
                           matched mRNA-only meta-model
  prediction_aggregation.csv  accuracy when k = 1 fusion probabilities are
                           averaged over m independent partner draws
  bounds.csv               Eq. 3 bound and exact model-implied accuracy at d and
                           at sqrt(k) d, for raw, Platt and isotonic posteriors,
                           with bootstrap CIs and joint (observed - bound) CIs
  bound_detection.csv      share of single draws that exceed each upper limit
  oracle_combination.csv   accuracy of the Bayes combination rule with the
                           known partner likelihood ratio (no meta-model)
  stage2_variance.csv      class-conditional variance of Stage-2 logits,
                           Levene test, and the unequal-variance bound
  k1_inference.csv         k = 1 effect, percentile CIs, minimum detectable
                           effect, equivalence margin supported
  summary.json             headline values used in the text
"""
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, levene
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "fusion_audit"
OUT.mkdir(parents=True, exist_ok=True)

K_VALUES = [1, 2, 3, 5, 10, 20, 50]
SEEDS = list(range(30))
SEEDS_K1 = list(range(200))
CONTROL_K = 20
N_BOOT = 2000
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(301)
GH_W = GH_W / GH_W.sum()


# ----------------------------------------------------------------- helpers
def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def auc_to_d(auc):
    return np.sqrt(2.0) * norm.ppf(auc)


def post_error(p, d):
    """E[min(p', 1-p')] after observing s ~ N(d y, 1) with prior p (vectorised)."""
    p = np.clip(np.atleast_1d(p), 1e-12, 1 - 1e-12)
    lo = np.log(p / (1 - p))[:, None]
    out = np.zeros(len(p))
    for mu, w in ((d, p), (0.0, 1 - p)):
        q = 1 / (1 + np.exp(-(lo + d * (GH_X[None, :] + mu) - d ** 2 / 2)))
        out += w * (np.minimum(q, 1 - q) * GH_W[None, :]).sum(axis=1)
    return out


def v_half(d):
    return 0.5 - post_error(np.array([0.5]), d)[0]


def eq3_bound(p, d):
    """Eq. 3: 1 - e + 2 e V(1/2; d), e = mean min(p, 1 - p)."""
    e = np.minimum(p, 1 - p).mean()
    return 1 - e + 2 * e * v_half(d)


def exact_accuracy(p, d):
    """Model-implied accuracy of the Bayes rule after a second assay of separation d."""
    return 1 - post_error(p, d).mean()


def partners(kind, k, y1, base_pred, pool, l2, rng, gauss_d=None):
    if kind == "same":
        return np.array([rng.choice(pool[int(v)], size=k, replace=True).mean() for v in y1])
    if kind == "opposite":
        return np.array([rng.choice(pool[1 - int(v)], size=k, replace=True).mean() for v in y1])
    if kind == "permuted":
        yp = rng.permutation(y1)
        return np.array([rng.choice(pool[int(v)], size=k, replace=True).mean() for v in yp])
    if kind == "random":
        return np.array([rng.choice(l2, size=k, replace=True).mean() for _ in y1])
    if kind == "predicted":
        return np.array([rng.choice(pool[int(v)], size=k, replace=True).mean() for v in base_pred])
    if kind == "gaussian":
        return rng.normal(gauss_d * y1, 1.0 / np.sqrt(k))
    raise ValueError(kind)


def fuse(X, y1, seed, C=1.0):
    """Logistic meta-model, stratified 5-fold CV; C = 1 is the default L2
    penalty used throughout, C = 1e6 is effectively unregularised."""
    X = X.reshape(len(y1), -1)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    prob = np.zeros(len(y1))
    for tr, te in skf.split(X, y1):
        prob[te] = LogisticRegression(C=C, max_iter=5000).fit(X[tr], y1[tr]).predict_proba(X[te])[:, 1]
    return prob


def crossfit_calibrate(p, y, kind, seed=42):
    out = np.zeros(len(p))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    lo = logit(p)
    for tr, te in skf.split(lo.reshape(-1, 1), y):
        if kind == "platt":
            m = LogisticRegression(max_iter=1000).fit(lo[tr].reshape(-1, 1), y[tr])
            out[te] = m.predict_proba(lo[te].reshape(-1, 1))[:, 1]
        else:
            m = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p[tr], y[tr])
            out[te] = m.predict(p[te])
    return out


def pct(a, q):
    return float(np.percentile(a, q))


def delong_p(y, a, b):
    """Paired DeLong test of two score vectors on the same samples."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()

    def midrank(x):
        j = np.argsort(x); z = x[j]; t = np.zeros(len(x)); i = 0
        while i < len(x):
            k = i
            while k < len(x) and z[k] == z[i]:
                k += 1
            t[i:k] = 0.5 * (i + k - 1) + 1
            i = k
        out = np.empty(len(x)); out[j] = t
        return out

    def comp(pr):
        tx, ty, tz = midrank(pr[pos]), midrank(pr[neg]), midrank(pr)
        return (tz[pos] - tx) / n, 1.0 - (tz[neg] - ty) / m, tz[pos].sum() / (m * n) - (m + 1) / (2 * n)

    v01a, v10a, auca = comp(a); v01b, v10b, aucb = comp(b)
    s_ = np.cov(np.vstack([v01a, v01b])) / m + np.cov(np.vstack([v10a, v10b])) / n
    var = s_[0, 0] + s_[1, 1] - 2 * s_[0, 1]
    return 1.0 if var <= 0 else float(2 * (1 - norm.cdf(abs(aucb - auca) / np.sqrt(var))))


# ----------------------------------------------------------------- main
if __name__ == "__main__":
    s1 = pd.read_csv(RES / "stage1_mrna_oof_predictions.csv")
    s2 = pd.read_csv(RES / "stage2_methylation_oof_predictions.csv")
    y1 = s1["label"].to_numpy().astype(int)
    y2 = s2["label"].to_numpy().astype(int)
    p1 = s1["oof_prob"].to_numpy()
    p2 = s2["oof_prob"].to_numpy()
    l1, l2 = logit(p1), logit(p2)
    margin = s1["confidence_margin"].to_numpy()
    base_pred = (p1 > 0.5).astype(int)
    pool = {1: l2[y2 == 1], 0: l2[y2 == 0]}
    auc2 = roc_auc_score(y2, p2)
    d = auc_to_d(auc2)
    subsets = {"margin<0.2": margin < 0.2, "margin<0.4": margin < 0.4,
               "margin<0.6": margin < 0.6, "margin<0.8": margin < 0.8,
               "margin<0.9": margin < 0.9, "whole": np.ones(len(y1), bool)}
    bound_subsets = ("margin<0.2", "margin<0.4", "margin<0.6", "margin<0.8", "margin<0.9", "whole")
    rng_boot = np.random.default_rng(42)

    # per-patient correctness, stored per (condition, k) as seeds x patients
    correct = {}

    def run(cond, k, seeds, C=1.0):
        mat = np.zeros((len(seeds), len(y1)), dtype=np.int8)
        probs = np.zeros((len(seeds), len(y1)))
        for i, s in enumerate(seeds):
            rng = np.random.RandomState(s)
            if cond == "mrna_meta":
                X = l1
            else:
                part = partners(cond.replace("_unreg", ""), k, y1, base_pred, pool, l2, rng, gauss_d=d)
                X = np.column_stack([l1, part])
            pr = fuse(X, y1, s, C=C)
            probs[i] = pr
            mat[i] = ((pr > 0.5).astype(int) == y1)
        return mat, probs

    # k-sweep (same-label and Gaussian), controls at k = 20 and k = 1
    # k = 1 arms use 200 seeds (seeds 0-29 are the first 30 rows, identical to
    # a 30-seed run); k > 1 arms use 30 seeds.
    jobs = [("same", k) for k in K_VALUES if k > 1] + [("gaussian", k) for k in K_VALUES if k > 1]
    jobs += [(c, CONTROL_K) for c in ("opposite", "permuted", "random", "predicted")]
    for c, k in jobs:
        correct[(c, k)], _ = run(c, k, SEEDS)
    for c in ("opposite", "permuted", "random", "predicted", "gaussian"):
        correct[(c, 1)], _ = run(c, 1, SEEDS_K1)
    correct[("mrna_meta", 0)], _ = run("mrna_meta", 0, SEEDS)
    k1_mat, k1_probs = run("same", 1, SEEDS_K1)
    correct[("same", 1)] = k1_mat
    mm200, _ = run("mrna_meta", 0, SEEDS_K1)
    for k in K_VALUES:
        correct[("same_unreg", k)], _ = run("same_unreg", k, SEEDS, C=1e6)
    raw_correct = (base_pred == y1).astype(float)

    rows = []
    for (c, k), mat in correct.items():
        mat30 = mat[:len(SEEDS)]
        for name, mk in subsets.items():
            a = mat30[:, mk].mean(axis=1) * 100
            rows.append({"condition": c, "k": k, "subset": name, "n": int(mk.sum()),
                         "mean_pct": round(a.mean(), 2), "sd_pct": round(a.std(ddof=1), 2),
                         "seed_p2_5": round(pct(a, 2.5), 2), "seed_p97_5": round(pct(a, 97.5), 2)})
    for name, mk in subsets.items():
        a = k1_mat[:, mk].mean(axis=1) * 100
        rows.append({"condition": "same_200seeds", "k": 1, "subset": name, "n": int(mk.sum()),
                     "mean_pct": round(a.mean(), 2), "sd_pct": round(a.std(ddof=1), 2),
                     "seed_p2_5": round(pct(a, 2.5), 2), "seed_p97_5": round(pct(a, 97.5), 2)})
        rows.append({"condition": "mrna_raw", "k": 0, "subset": name, "n": int(mk.sum()),
                     "mean_pct": round(raw_correct[mk].mean() * 100, 2)})
        a = mm200[:, mk].mean(axis=1) * 100
        rows.append({"condition": "mrna_meta_200seeds", "k": 0, "subset": name, "n": int(mk.sum()),
                     "mean_pct": round(a.mean(), 2), "sd_pct": round(a.std(ddof=1), 2),
                     "seed_p2_5": round(pct(a, 2.5), 2), "seed_p97_5": round(pct(a, 97.5), 2)})
    pd.DataFrame(rows).to_csv(OUT / "k_sweep.csv", index=False)

    # contrasts with patient bootstrap (per-patient seed-mean correctness)
    def boot_contrast(a_pp, b_pp, mk, key, n_boot=N_BOOT, level=95):
        """Patient bootstrap of the mean per-sample difference. The resampling
        stream is seeded by the comparison key, so a given comparison has the
        same replicates wherever it is reported (95% and 90% intervals included)."""
        idx = np.where(mk)[0]
        diff = (a_pp - b_pp)[idx]
        rb = np.random.default_rng(zlib.crc32(key.encode()))
        bs = np.array([diff[rb.integers(0, len(idx), len(idx))].mean() for _ in range(n_boot)])
        lo, hi = (100 - level) / 2, 100 - (100 - level) / 2
        return diff.mean() * 100, pct(bs, lo) * 100, pct(bs, hi) * 100, bs.std(ddof=1) * 100

    pp = {key: m.mean(axis=0) for key, m in correct.items()}
    pp_meta = pp[("mrna_meta", 0)]
    pp_meta200 = mm200.mean(axis=0)
    crows = []
    comparisons = [(("same", 20), "raw"), (("opposite", 20), "raw"), (("permuted", 20), "raw"),
                   (("random", 20), "raw"), (("predicted", 20), "raw"),
                   (("same", 20), "meta"), (("opposite", 20), "meta"), (("permuted", 20), "meta"),
                   (("random", 20), "meta"), (("predicted", 20), "meta"),
                   (("same", 20), ("opposite", 20)), (("same", 1), "meta"), (("same", 1), "raw"),
                   (("gaussian", 20), "meta"), (("gaussian", 1), "meta"),
                   (("opposite", 1), "meta"), (("random", 1), "meta"), (("permuted", 1), "meta"),
                   (("predicted", 1), "meta")]
    for a_key, ref in comparisons:
        b = raw_correct if ref == "raw" else (
            (pp_meta200 if a_key[1] == 1 else pp_meta) if ref == "meta" else pp[ref])
        for name, mk in subsets.items():
            refname = ref if isinstance(ref, str) else f"{ref[0]}_k{ref[1]}"
            est, lo, hi, se = boot_contrast(pp[a_key], b, mk, f"{a_key[0]}|{a_key[1]}|{refname}|{name}")
            crows.append({"condition": a_key[0], "k": a_key[1],
                          "reference": ref if isinstance(ref, str) else f"{ref[0]}_k{ref[1]}",
                          "subset": name, "delta_pp": round(est, 2), "ci95_lo": round(lo, 2),
                          "ci95_hi": round(hi, 2)})
    pd.DataFrame(crows).to_csv(OUT / "contrasts.csv", index=False)

    # prediction-level aggregation: average k = 1 fusion probabilities over m draws
    arows = []
    for m in [1, 2, 5, 10, 20, 50, 100, 200]:
        groups = [list(range(g * m, (g + 1) * m)) for g in range(len(SEEDS_K1) // m)]
        for name, mk in subsets.items():
            accs = [(((k1_probs[g].mean(axis=0) > 0.5).astype(int) == y1)[mk]).mean() * 100 for g in groups]
            arows.append({"draws_averaged": m, "subset": name, "n_groups": len(groups),
                          "mean_pct": round(float(np.mean(accs)), 2)})
    pd.DataFrame(arows).to_csv(OUT / "prediction_aggregation.csv", index=False)

    # bounds and exact model-implied accuracy
    p_platt = crossfit_calibrate(p1, y1, "platt")
    p_iso = crossfit_calibrate(p1, y1, "isotonic")
    posts = {"raw": p1, "platt": p_platt, "isotonic": p_iso}
    k20 = pp[("same", 20)]
    k1_obs = correct[("same", 1)].mean(axis=0)
    sk_d = np.sqrt(CONTROL_K) * d
    brows, drows = [], []
    seed_acc20 = correct[("same", 20)]
    for name in bound_subsets:
        mk = subsets[name]
        idx = np.where(mk)[0]
        obs = k20[idx].mean() * 100
        for cal, p in posts.items():
            pi = p[idx]
            e_hat = np.minimum(pi, 1 - pi).mean() * 100
            realised_err = 100 - ((pi > 0.5).astype(int) == y1[idx]).mean() * 100
            b_d = eq3_bound(pi, d) * 100
            x_d = exact_accuracy(pi, d) * 100
            b_sk = eq3_bound(pi, sk_d) * 100
            x_sk = exact_accuracy(pi, sk_d) * 100
            # bootstrap: patients (subset) and Stage-2 samples resampled jointly
            rb = np.random.default_rng(zlib.crc32(f"{name}|{cal}".encode()))
            bb, xb, gb, gx, g1 = [], [], [], [], []
            for _ in range(N_BOOT):
                bi = idx[rb.integers(0, len(idx), len(idx))]
                b2 = rb.integers(0, len(y2), len(y2))
                db = auc_to_d(roc_auc_score(y2[b2], p2[b2])) if len(np.unique(y2[b2])) > 1 else 0.0
                bnd = eq3_bound(p[bi], db) * 100
                xa = exact_accuracy(p[bi], db) * 100
                ob = k20[bi].mean() * 100
                bb.append(bnd); xb.append(xa); gb.append(ob - bnd); gx.append(ob - xa)
                g1.append(k1_obs[bi].mean() * 100 - xa)
            brows.append({"subset": name, "n": len(idx), "calibration": cal,
                          "e_hat_pct": round(e_hat, 2), "realised_error_pct": round(realised_err, 2),
                          "observed_k20_pct": round(obs, 2),
                          "bound_d": round(b_d, 2), "bound_d_ci_hi": round(pct(bb, 97.5), 2),
                          "exact_d": round(x_d, 2), "exact_d_ci_hi": round(pct(xb, 97.5), 2),
                          "gap_obs_minus_bound": round(obs - b_d, 2),
                          "gap_bound_ci_lo": round(pct(gb, 2.5), 2), "gap_bound_ci_hi": round(pct(gb, 97.5), 2),
                          "gap_obs_minus_exact": round(obs - x_d, 2),
                          "gap_exact_ci_lo": round(pct(gx, 2.5), 2), "gap_exact_ci_hi": round(pct(gx, 97.5), 2),
                          "bound_sqrtk_d": round(b_sk, 2), "exact_sqrtk_d": round(x_sk, 2),
                          "observed_k1_pct": round(k1_obs[idx].mean() * 100, 2),
                          "gap_k1_minus_exact": round(k1_obs[idx].mean() * 100 - x_d, 2),
                          "gap_k1_exact_ci_lo": round(pct(g1, 2.5), 2), "gap_k1_exact_ci_hi": round(pct(g1, 97.5), 2)})
            seed_accs = seed_acc20[:, idx].mean(axis=1) * 100
            drows.append({"subset": name, "calibration": cal, "upper_limit": round(pct(bb, 97.5), 2),
                          "draws_above_bound_ci_hi": int((seed_accs > pct(bb, 97.5)).sum()),
                          "draws_above_exact_ci_hi": int((seed_accs > pct(xb, 97.5)).sum()),
                          "n_draws": len(seed_accs)})
    bdf = pd.DataFrame(brows)
    bdf.to_csv(OUT / "bounds.csv", index=False)
    pd.DataFrame(drows).to_csv(OUT / "bound_detection.csv", index=False)

    # Bayes combination with the known partner likelihood ratio (no meta-model),
    # same-label partners, seeds 0-29; partner logits standardised by the pooled
    # within-class SD of the Stage-2 pool.
    mu0, mu1 = pool[0].mean(), pool[1].mean()
    sd_w = np.sqrt(((pool[0] - mu0) ** 2).sum() + ((pool[1] - mu1) ** 2).sum()) / np.sqrt(len(l2) - 2)
    orows = []
    for k in K_VALUES:
        accs = {n: [] for n in subsets}
        for s in SEEDS:
            rng = np.random.RandomState(s)
            part = partners("same", k, y1, base_pred, pool, l2, rng)
            llr = k * (mu1 - mu0) / sd_w ** 2 * (part - (mu0 + mu1) / 2)
            for cal, p in (("raw", p1),):
                q = 1 / (1 + np.exp(-(logit(p) + llr)))
                for n, mk in subsets.items():
                    accs[n].append(((q > 0.5).astype(int) == y1)[mk].mean() * 100)
        for n in subsets:
            orows.append({"k": k, "subset": n, "posterior": "raw",
                          "bayes_combination_pct": round(float(np.mean(accs[n])), 2),
                          "meta_model_pct": round(correct[("same", k)][:len(SEEDS)][:, subsets[n]].mean() * 100, 2),
                          "meta_model_unreg_pct": round(pp[("same_unreg", k)][subsets[n]].mean() * 100, 2),
                          "exact_prediction_pct": round(exact_accuracy(p1[subsets[n]], np.sqrt(k) * d) * 100, 2)})
    pd.DataFrame(orows).to_csv(OUT / "oracle_combination.csv", index=False)

    # Stage-2 class-conditional variances and the unequal-variance bound
    v1, v0 = pool[1].var(ddof=1), pool[0].var(ddof=1)
    lev = levene(pool[1], pool[0])

    def post_error_uv(p, m0, s0, m1, s1, n=4001):
        grid = np.linspace(min(m0, m1) - 8 * max(s0, s1), max(m0, m1) + 8 * max(s0, s1), n)
        f1, f0 = norm.pdf(grid, m1, s1), norm.pdf(grid, m0, s0)
        dx = grid[1] - grid[0]
        p = np.clip(np.atleast_1d(p), 1e-12, 1 - 1e-12)[:, None]
        joint1, joint0 = p * f1[None, :], (1 - p) * f0[None, :]
        return (np.minimum(joint1, joint0).sum(axis=1) * dx)

    sd1, sd0 = np.sqrt(v1), np.sqrt(v0)
    vrows = [{"var_ad": round(v1, 3), "var_control": round(v0, 3), "ratio": round(v1 / v0, 3),
              "levene_p": round(lev.pvalue, 4), "auc_binormal_uv": round(norm.cdf((mu1 - mu0) / np.sqrt(v1 + v0)), 4)}]
    v_half_uv = 0.5 - post_error_uv(np.array([0.5]), mu0, sd0, mu1, sd1)[0]
    for name, mk in subsets.items():
        e = np.minimum(p1[mk], 1 - p1[mk]).mean()
        vrows.append({"subset": name, "bound_equal_var": round(eq3_bound(p1[mk], d) * 100, 2),
                      "bound_unequal_var": round((1 - e + 2 * e * v_half_uv) * 100, 2),
                      "exact_unequal_var": round((1 - post_error_uv(p1[mk], mu0, sd0, mu1, sd1).mean()) * 100, 2)})
    pd.DataFrame(vrows).to_csv(OUT / "stage2_variance.csv", index=False)

    # k = 1 inference: seed-averaged effect over 200 seeds
    pp_k1 = k1_mat.mean(axis=0)
    krows = []
    for ref_name, ref in (("raw", raw_correct), ("meta", pp_meta200)):
        for name, mk in subsets.items():
            key = f"same|1|{ref_name}|{name}"
            est, lo95, hi95, se = boot_contrast(pp_k1, ref, mk, key)
            _, lo90, hi90, _ = boot_contrast(pp_k1, ref, mk, key, level=90)
            krows.append({"reference": ref_name, "subset": name, "delta_pp": round(est, 2),
                          "ci95_lo": round(lo95, 2), "ci95_hi": round(hi95, 2),
                          "ci90_lo": round(lo90, 2), "ci90_hi": round(hi90, 2),
                          "boot_se_pp": round(se, 2), "mde80_pp": round(2.8 * se, 2),
                          "equivalence_margin_supported_pp": round(max(abs(lo90), abs(hi90)), 2)})
    pd.DataFrame(krows).to_csv(OUT / "k1_inference.csv", index=False)

    # Calibration of seed-level DeLong tests of a fusion arm against the raw
    # Stage-1 probability: random pairing is a true null.
    drows = []
    for c in ("same", "random"):
        for s_ in SEEDS:
            rng = np.random.RandomState(s_)
            part = partners(c, CONTROL_K, y1, base_pred, pool, l2, rng)
            pr = fuse(np.column_stack([l1, part]), y1, s_)
            drows.append({"condition": c, "seed": s_, "delong_p_whole": delong_p(y1, p1, pr)})
    dd = pd.DataFrame(drows)
    dd.to_csv(OUT / "delong_calibration.csv", index=False)
    summary_delong = {c: int((dd[dd.condition == c].delong_p_whole < 0.05).sum()) for c in ("same", "random")}

    low = subsets["margin<0.6"]
    np.savez_compressed(OUT / "seed_arrays.npz",
                        k1_same_200=k1_mat[:, low].mean(axis=1) * 100,
                        mrna_meta_200=mm200[:, low].mean(axis=1) * 100,
                        **{f"{c}_k{k}": correct[(c, k)][:, low].mean(axis=1) * 100 for (c, k) in correct})

    summary = {"stage2_auc": round(auc2, 4), "d": round(d, 4), "sqrt20_d": round(sk_d, 4),
               "v_half_d": round(v_half(d), 4), "v_half_uv": round(v_half_uv, 4),
               "delong_p_below_0.05_of_30_seeds": summary_delong}
    json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
