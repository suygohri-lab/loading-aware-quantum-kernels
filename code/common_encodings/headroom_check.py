"""Headroom: could any model gain accuracy on these datasets if the features were not reduced?

PRE-SPECIFIED DESIGN (fixed on 2026-11-12, before any result of this script was seen; written to headroom_design.txt)
Motivation: in the main study every model sees n = min(d, 4) principal components, and nearly all non-linear models tie
with the tuned RBF kernel (about 0.88 to 0.90).  A null result for quantum kernels is informative only if the regime left
room for a better model.  This script measures how much accuracy the reduction costs strong classical models.
Data and splits: exactly those of the main study (16 datasets, <= 500 points, stratified 10-fold x 2 = 20 resamples,
seed 2026).  Reference: the tuned RBF kernel on the reduced features of the main study (preprocess(): standardise,
PCA to min(d, 4), min-max to [0, pi]; recomputed here on the same splits).
Models on the UNREDUCED features (standardised on the training part only, all d features):
  rbf_raw   RBF kernel exp(-gamma |x - x'|^2) with gamma = s^2 / d, s on the shared 12-point grid, C in {0.1, 1, 10, 100},
            same inner 3-fold CV and tie rule (QK_TIE) as the main study (gamma scaled by d so the grid has the same reach)
  rf_raw    random forest, 200 trees, max_depth in {2, 4, 8, None}, min_samples_leaf in {1, 5} (main-study grid)
  gbm_raw   gradient boosting, n_estimators in {50, 100, 200}, max_depth in {1, 2, 3} (main-study grid)
and the same three on the reduced features (rbf_red is the reference; rf_red, gbm_red as in the main study).
Endpoints: pooled paired difference of each model to rbf_red (corrected resampled t, 95% interval, margin 0.02), and
the per-dataset mean of the best unreduced model minus rbf_red.  Nothing else in the study is changed; the result is
reported whatever it is.

Outputs (--out): hr_cells.csv, hr_paired.csv, hr_report.txt, headroom_design.txt
Usage:  python common_encodings/headroom_check.py --out results_headroom --n-jobs 10
        python common_encodings/headroom_check.py --out results_headroom_test --quick
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from datasets_cv import ALL_DATASETS, BASE_SEED, DatasetSkip, load_full, preprocess, resamples
from extended_study import DELTA, S_WIDE, corrected
from gram_spread import tie_rule, tune


def one(name, ri, Xtr_raw, Xte_raw, ytr, yte):
    ntr = len(ytr)
    seed = BASE_SEED + ri
    rows = []
    Rtr, Rte = preprocess(Xtr_raw, Xte_raw)
    sc = StandardScaler().fit(Xtr_raw)
    Utr, Ute = sc.transform(Xtr_raw), sc.transform(Xte_raw)
    folds = StratifiedKFold(3, shuffle=True, random_state=seed)
    for tag, (A, B) in (("red", (Rtr, Rte)), ("raw", (Utr, Ute))):
        X = np.vstack([A, B])
        d = X.shape[1]
        d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
        scale = 1.0 if tag == "red" else 1.0 / d
        Kd = {s: np.exp(-(s ** 2) * scale * d2) for s in S_WIDE}
        _, s, C = tune(Kd, ytr, ntr, seed)
        K = Kd[s]
        acc = float(SVC(kernel="precomputed", C=C).fit(K[:ntr, :ntr], ytr).score(K[ntr:, :ntr], yte))
        rows.append(dict(dataset=name, resample=ri, model=f"rbf_{tag}", features=d, test_acc=acc))
        specs = {f"rf_{tag}": (RandomForestClassifier(n_estimators=200, random_state=seed),
                              {"max_depth": [2, 4, 8, None], "min_samples_leaf": [1, 5]}),
                 f"gbm_{tag}": (GradientBoostingClassifier(random_state=seed),
                               {"n_estimators": [50, 100, 200], "max_depth": [1, 2, 3]})}
        for k, (est, grid) in specs.items():
            gs = GridSearchCV(est, grid, cv=folds).fit(A, ytr)
            rows.append(dict(dataset=name, resample=ri, model=k, features=d, test_acc=float(gs.score(B, yte))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_headroom")
    ap.add_argument("--datasets", nargs="+", default=ALL_DATASETS)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--cap", type=int, default=500)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.quick:
        a.datasets, a.folds, a.repeats = a.datasets[:3], 3, 1
    (out / "headroom_design.txt").write_text(__doc__.split("Outputs")[0] + f"\nRUN: tie rule = {tie_rule()}, grid = {S_WIDE}, "
                                             f"datasets = {a.datasets}, {a.folds}-fold x {a.repeats}\n")
    jobs = []
    for name in a.datasets:
        try:
            X, y, _ = load_full(name, a.cap, a.cache, a.csv_dir)
        except DatasetSkip as e:
            print(f"SKIPPED {name}: {e}")
            continue
        for ri, (tr, te) in enumerate(resamples(y, a.folds, a.repeats)):
            jobs.append((name, ri, X[tr], X[te], y[tr], y[te]))
    print(f"{len(jobs)} jobs, tie rule {tie_rule()}")
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5 if a.n_jobs != 1 else 0)(delayed(one)(*j) for j in jobs)
    cells = pd.DataFrame([r for rs in res for r in rs])
    cells.to_csv(out / "hr_cells.csv", index=False)
    piv = cells.pivot_table(index=["dataset", "resample"], columns="model", values="test_acc")
    ratio = 1.0 / (a.folds - 1)
    st = []
    for m in [c for c in piv.columns if c != "rbf_red"]:
        d = (piv[m] - piv["rbf_red"]).unstack("dataset")
        st.append(dict(model=m, dataset="POOLED", **corrected(d.mean(axis=1).values, 1.0, ratio)))
        for ds in d.columns:
            st.append(dict(model=m, dataset=ds, **corrected(d[ds].values, 1.0, ratio)))
    st = pd.DataFrame(st)
    st.to_csv(out / "hr_paired.csv", index=False)
    means = cells.groupby(["dataset", "model"]).test_acc.mean().unstack()
    raw = [c for c in means.columns if c.endswith("_raw")]
    best = pd.DataFrame({"best_raw_model": means[raw].idxmax(axis=1), "best_raw_minus_rbf_red": means[raw].max(axis=1) - means["rbf_red"],
                         "features": cells[cells.model == "rbf_raw"].groupby("dataset").features.first()})
    lines = [f"Headroom: classical models on unreduced features ({len(set(cells.dataset))} datasets, {a.folds}-fold x "
             f"{a.repeats}; time {time.time() - t0:.0f}s)", "", "MEAN TEST ACCURACY", cells.groupby("model").test_acc.mean().round(4).to_string(), "",
             f"POOLED PAIRED DIFFERENCE TO rbf_red (corrected resampled t, 95% interval, margin {DELTA})",
             st[st.dataset == "POOLED"][["model", "mean", "lo", "hi", "equivalent_95ci"]].round(4).to_string(index=False), "",
             "PER DATASET: best unreduced model minus rbf_red (mean over resamples)", best.round(4).sort_values("best_raw_minus_rbf_red").to_string()]
    (out / "hr_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
