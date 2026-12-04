"""
meta_model_sensitivity.py

Sensitivity of the partner-selection result to the fusion meta-model.

The audit fuses the Stage-1 mRNA logit with an averaged Stage-2 partner logit
using an L2-regularised logistic regression. This script repeats the same
partner arms with other meta-models, each paired with its own matched
mRNA-only baseline (same model class, same folds and seeds, mRNA logit only),
so every gain isolates the partner feature:

    logistic_C1        default of the paper (positive control for the harness)
    logistic_C1e6      effectively unpenalised logistic regression
    gradient_boosting  100 trees, depth 2, learning rate 0.1
    random_forest      200 trees, min_samples_leaf 5
    mlp                standardised input, one hidden layer of 16 units, L2 1e-2

Partner draws, fold splits and seeds are those of fusion_audit.py:
partners use numpy RandomState(seed) and the meta-model is cross-validated
with StratifiedKFold(5, shuffle=True, random_state=seed). Seeds 0-29 for the
k = 20 arms and 0-199 for the k = 1 arms and the matched baselines. The k = 1
arms are same-label (a genuine conditionally independent assay under A3), the
permuted and random null controls, a Gaussian partner of the Stage-2 separation
(a synthetic conditionally independent assay), and a split-pool same-label arm
in which training and test recipients draw partners from disjoint halves of each
class pool, so that no partner value serves both.

Because a flexible meta-model can have a weak one-feature baseline, the gain
over the matched baseline is reported together with the arm accuracy itself,
which is compared with the Eq. 3 bound and the model-implied accuracy read
from results/fusion_audit/bounds.csv (raw calibration).

Inputs (outputs of the Stage-1 and Stage-2 classifiers):
    results/stage1_mrna_oof_predictions.csv
    results/stage2_methylation_oof_predictions.csv
Outputs:
    results/fusion_audit/meta_model_sensitivity.csv
    results/fusion_audit/meta_model_sensitivity_summary.json

Usage (from the repository root):
    python analysis/meta_model_sensitivity.py [n_jobs] [n_boot]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from fusion_audit import auc_to_d, logit, partners  # noqa: E402

RES = ROOT / "results"
OUT = RES / "fusion_audit"
OUT.mkdir(parents=True, exist_ok=True)

N_JOBS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
N_BOOT = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
SEEDS = list(range(30))
SEEDS_K1 = list(range(200))
MODELS = ["logistic_C1", "logistic_C1e6", "gradient_boosting", "random_forest", "mlp"]
ARMS_K20 = ["same", "opposite", "permuted", "random", "predicted", "gaussian"]
LABEL_TIED = ("same", "opposite", "gaussian")
NULL_ARMS = ("permuted", "random", "predicted")
HARNESS_TOL_PP = 0.1


def make_model(name, seed):
    if name == "logistic_C1":
        return LogisticRegression(C=1.0, max_iter=5000)
    if name == "logistic_C1e6":
        return LogisticRegression(C=1e6, max_iter=5000)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.1,
                                          random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=seed, n_jobs=1)
    if name == "mlp":
        return make_pipeline(StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(16,), alpha=1e-2, solver="lbfgs",
                                           max_iter=2000, random_state=seed))
    raise ValueError(name)


def one_run(model, cond, k, seed, l1, y1, base_pred, pool, l2, d):
    """Per-patient correctness (0/1) of one meta-model run for one seed."""
    warnings.filterwarnings("ignore")
    if cond == "same_split":
        # same-label k = 1 with a split pool: in each fold every class pool is divided at random
        # into two halves, training recipients draw from one and test recipients from the other,
        # so no partner value serves both a training and a test recipient
        rng = np.random.RandomState(seed)
        prob = np.zeros(len(y1))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(l1.reshape(-1, 1), y1):
            halves = {c: np.array_split(rng.permutation(pool[c]), 2) for c in (0, 1)}
            z_tr = np.array([rng.choice(halves[int(v)][0]) for v in y1[tr]])
            z_te = np.array([rng.choice(halves[int(v)][1]) for v in y1[te]])
            m = make_model(model, seed).fit(np.column_stack([l1[tr], z_tr]), y1[tr])
            prob[te] = m.predict_proba(np.column_stack([l1[te], z_te]))[:, 1]
        return ((prob > 0.5).astype(int) == y1).astype(np.int8)
    if cond == "baseline":
        X = l1.reshape(-1, 1)
    else:
        rng = np.random.RandomState(seed)
        part = partners(cond, k, y1, base_pred, pool, l2, rng, gauss_d=d)
        X = np.column_stack([l1, part])
    prob = np.zeros(len(y1))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y1):
        prob[te] = make_model(model, seed).fit(X[tr], y1[tr]).predict_proba(X[te])[:, 1]
    return ((prob > 0.5).astype(int) == y1).astype(np.int8)


def boot_gain(diff, key):
    """Patient bootstrap of the mean per-patient difference (in points)."""
    rb = np.random.default_rng(zlib.crc32(key.encode()))
    bi = rb.integers(0, len(diff), (N_BOOT, len(diff)))
    bs = diff[bi].mean(axis=1) * 100
    return diff.mean() * 100, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


if __name__ == "__main__":
    t0 = time.time()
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
    subsets = {"margin<0.4": margin < 0.4, "margin<0.6": margin < 0.6,
               "margin<0.8": margin < 0.8, "whole": np.ones(len(y1), bool)}
    print(f"n1={len(y1)} n2={len(y2)} d={d:.4f} n(margin<0.6)={int((margin < 0.6).sum())}", flush=True)

    # (model, cond, k, seeds) jobs; the baseline uses 200 seeds and its first 30
    # rows serve the k = 20 contrasts, as in fusion_audit.py.
    plan = []
    for m in MODELS:
        plan.append((m, "baseline", 0, SEEDS_K1))
        plan.append((m, "same", 1, SEEDS_K1))
        plan.append((m, "permuted", 1, SEEDS_K1))
        plan.append((m, "random", 1, SEEDS_K1))
        plan.append((m, "gaussian", 1, SEEDS_K1))
        plan.append((m, "same_split", 1, SEEDS_K1))
        for c in ARMS_K20:
            plan.append((m, c, 20, SEEDS))
    tasks = [(m, c, k, s) for (m, c, k, seeds) in plan for s in seeds]
    print(f"{len(tasks)} runs on {N_JOBS} workers", flush=True)
    res = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(one_run)(m, c, k, s, l1, y1, base_pred, pool, l2, d) for (m, c, k, s) in tasks)

    mats, i = {}, 0
    for (m, c, k, seeds) in plan:
        mats[(m, c, k)] = np.vstack(res[i:i + len(seeds)])
        i += len(seeds)

    rows = []
    for m in MODELS:
        base = mats[(m, "baseline", 0)]
        for c, k in [("same", 1), ("permuted", 1), ("random", 1), ("gaussian", 1), ("same_split", 1)] + [(c, 20) for c in ARMS_K20]:
            arm = mats[(m, c, k)]
            nb = len(arm)
            pp_arm, pp_base = arm.mean(axis=0), base[:nb].mean(axis=0)
            for name, mk in subsets.items():
                idx = np.where(mk)[0]
                # the default meta-model uses the resampling key of fusion_audit.py, so its
                # intervals reproduce contrasts.csv; other meta-models get their own stream
                key = f"{c}|{k}|meta|{name}" if m == "logistic_C1" else f"{m}|{c}|{k}|meta|{name}"
                gain, lo, hi = boot_gain((pp_arm - pp_base)[idx], key)
                rows.append({"meta_model": m, "condition": c, "k": k, "subset": name, "n": len(idx),
                             "n_seeds": nb,
                             "arm_acc_pct": round(arm[:, idx].mean() * 100, 2),
                             "matched_baseline_acc_pct": round(base[:nb][:, idx].mean() * 100, 2),
                             "gain_pp": round(gain, 2), "ci95_lo": round(lo, 2), "ci95_hi": round(hi, 2)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "meta_model_sensitivity.csv", index=False)

    # Harness check: the default meta-model must reproduce the published contrasts.
    ref = pd.read_csv(OUT / "contrasts.csv")
    ref = ref[(ref.reference == "meta") & (ref.subset == "margin<0.6")]
    checks = []
    for _, r in ref.iterrows():
        if r.condition not in ARMS_K20:
            continue
        got = df[(df.meta_model == "logistic_C1") & (df.condition == r.condition) &
                 (df.k == r.k) & (df.subset == "margin<0.6")]
        if len(got) == 1:
            g = got.iloc[0]
            diff = max(abs(float(g.gain_pp) - float(r.delta_pp)), abs(float(g.ci95_lo) - float(r.ci95_lo)),
                       abs(float(g.ci95_hi) - float(r.ci95_hi)))
            checks.append({"condition": r.condition, "k": int(r.k),
                           "published": [float(r.delta_pp), float(r.ci95_lo), float(r.ci95_hi)],
                           "rerun": [float(g.gain_pp), float(g.ci95_lo), float(g.ci95_hi)],
                           "max_abs_diff": round(diff, 2), "ok": diff <= HARNESS_TOL_PP})
    harness_ok = bool(checks) and all(c["ok"] for c in checks)

    # Eq. 3 bound and model-implied accuracy of a genuine assay (margin < 0.6, raw calibration).
    bnd = pd.read_csv(OUT / "bounds.csv")
    bnd = bnd[(bnd.subset == "margin<0.6") & (bnd.calibration == "raw")].iloc[0]
    bound_pct, exact_pct = float(bnd.bound_d), float(bnd.exact_d)

    # Detection summary per meta-model at margin < 0.6 and whole cohort.
    summary = {"reference_margin<0.6": {"eq3_bound_pct": bound_pct, "model_implied_genuine_pct": exact_pct},
               "harness_check_default_meta_model": {"ok": harness_ok, "tolerance_pp": HARNESS_TOL_PP,
                                                     "rows": checks}, "models": {}}
    for m in MODELS:
        entry = {}
        for sub in ("margin<0.6", "whole"):
            sel = df[(df.meta_model == m) & (df.subset == sub)]
            k20 = sel[sel.k == 20].set_index("condition")
            tied_ok = all(k20.loc[c, "ci95_lo"] > 0 for c in LABEL_TIED)
            null_ok = all(k20.loc[c, "ci95_lo"] <= 0 <= k20.loc[c, "ci95_hi"] for c in NULL_ARMS)
            entry[sub] = {"label_tied_arms_gain_above_zero": bool(tied_ok),
                          "null_arms_include_zero": bool(null_ok),
                          "gains_pp_k20": {c: [float(k20.loc[c, "gain_pp"]), float(k20.loc[c, "ci95_lo"]),
                                               float(k20.loc[c, "ci95_hi"])] for c in ARMS_K20},
                          "k1_gain_pp": {c: [float(x) for x in sel[(sel.k == 1) & (sel.condition == c)][
                              ["gain_pp", "ci95_lo", "ci95_hi"]].iloc[0]] for c in ("same", "permuted", "random", "gaussian", "same_split")},
                          "same_label_k1_acc_pct": float(sel[(sel.k == 1) & (sel.condition == "same")].arm_acc_pct.iloc[0]),
                          "same_label_k20_acc_above_eq3_bound": bool(k20.loc["same", "arm_acc_pct"] > bound_pct),
                          "matched_baseline_acc_pct": float(k20["matched_baseline_acc_pct"].iloc[0]),
                          "same_label_k20_acc_pct": float(k20.loc["same", "arm_acc_pct"])}
        summary["models"][m] = entry
    (OUT / "meta_model_sensitivity_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nHARNESS CHECK (logistic_C1 gains and 95% CIs vs published contrasts, tolerance {HARNESS_TOL_PP} pp): "
          f"{'PASS' if harness_ok else 'FAIL'}")
    for c in checks:
        pu, ru = c["published"], c["rerun"]
        print(f"  {c['condition']:9s} k={c['k']:2d} published {pu[0]:+6.2f} ({pu[1]:+.2f}, {pu[2]:+.2f})"
              f"  rerun {ru[0]:+6.2f} ({ru[1]:+.2f}, {ru[2]:+.2f})")
    show = df[(df.subset == "margin<0.6") & (df.k == 20)].pivot(index="condition", columns="meta_model",
                                                                   values="gain_pp")[MODELS]
    print("\nk = 20 gain over matched mRNA-only (pp), margin<0.6, n=43")
    print(show.round(2).to_string())
    show = df[(df.subset == "margin<0.6") & (df.k == 1)].set_index(["meta_model", "condition"])[
        ["arm_acc_pct", "matched_baseline_acc_pct", "gain_pp", "ci95_lo", "ci95_hi"]]
    print("\nk = 1 arms, margin<0.6 (accuracy %, matched baseline %, gain pp with 95% CI)")
    print(show.round(2).to_string())
    acc = df[(df.subset == "margin<0.6") & (df.condition == "same")].pivot(
        index="k", columns="meta_model", values="arm_acc_pct")[MODELS]
    print(f"\nSame-label arm accuracy (%), margin<0.6; Eq. 3 bound {bound_pct:.2f}, "
          f"model-implied genuine assay {exact_pct:.2f}")
    print(acc.round(2).to_string())
    for m in MODELS:
        e = summary["models"][m]["margin<0.6"]
        print(f"{m:18s} label-tied arms gain CI above zero: {e['label_tied_arms_gain_above_zero']}; "
              f"null arms CI include zero: {e['null_arms_include_zero']}; "
              f"k=20 same-label above Eq.3 bound: {e['same_label_k20_acc_above_eq3_bound']}")
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min")
