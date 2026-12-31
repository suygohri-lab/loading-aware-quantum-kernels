"""Lever 2: which reduction to 4 features loses the least information?  (4 qubits, main-study protocol)

PRE-SPECIFIED DESIGN (written to rm_design.txt at the start of every run, before any result is computed)
------------------------------------------------------------------------------------------------------
Datasets: the 10 datasets with at least 8 features (pima, ilpd, wine, breast_cancer, ionosphere, sonar, spambase,
  digits17, digits38, digits49).  Resampling: datasets_cv.py (cap 500, repeated stratified 10-fold x 2 = 20; --pilot 1).
Reductions to 4 features (all fitted on the training part only, after standardising):
  pca         PCA to 4 components, per-component min-max to [0, pi]        (= main study)
  pca_common  PCA to 4 components, one common min-max (keeps the PCA variance ratios)
  pca_mi      PCA to min(16, d) components, keep the 4 with the largest mutual information with the label
  mi_select   keep the 4 ORIGINAL features with the largest mutual information with the label
  pls         partial least squares, 4 components (supervised directions; one-hot labels for multiclass)
  All but pca_common use per-component min-max to [0, pi].
Kernels on every reduction: angle fidelity and ZZ fidelity (qkcommon.py, 4 qubits, L = 2) and the RBF on the same
  4 features (the fair classical match).  Ceiling: rbf_all = RBF on all features.
Tuning: grid S_WIDE (QK_S_GRID) x C grid, inner 3-fold CV, tie rule QK_TIE; RBF gamma = s^2.
Endpoints (pooled over datasets per resample; corrected resampled t, ratio 1/9; margin 0.02):
  primary   <kernel>_<method> - <kernel>_pca for each method and kernel   (does the reduction beat PCA?)
            q_<method> - rbf_<method>                                     (quantum vs classical, same 4 features)
  secondary share of the reduction gap (rbf_all - rbf_pca) recovered; balanced accuracy; macro-F1.
Outputs (--out): rm_design.txt, rm_cells.csv, rm_paired.csv, rm_report.txt, rm_summary.png/.pdf
Usage: python design_choices/reduction_methods_study.py --selftest | --out results_reduce --n-jobs 8 [--pilot | --quick]
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from datasets_cv import BASE_SEED, DatasetSkip, load_full, resamples
from extended_study import S_WIDE, corrected
from gram_spread import tie_rule, tune
from foldtune import tune_infold
from qkcommon import fidelity_gram
from qkcommon import states as qk_states

DATASETS = ["pima", "ilpd", "wine", "breast_cancer", "ionosphere", "sonar", "spambase",
            "digits17", "digits38", "digits49"]
PILOT = ["pima", "breast_cancer", "ionosphere", "sonar"]
METHODS = ["pca", "pca_common", "pca_mi", "mi_select", "pls"]
KERNELS = ["angle", "zz", "rbf"]
K = 4


def _scale(Xtr, Xte, common):
    if common:
        lo, hi = Xtr.min(), Xtr.max()
        f = np.pi / (hi - lo) if hi > lo else 1.0
        return (Xtr - lo) * f, (Xte - lo) * f
    mm = MinMaxScaler(feature_range=(0.0, np.pi)).fit(Xtr)
    return mm.transform(Xtr), mm.transform(Xte)


def reduce(method, Xtr, Xte, ytr, seed):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    keep = Xtr.std(0) > 1e-12
    Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    d = Xtr.shape[1]
    if method in ("pca", "pca_common"):
        p = PCA(n_components=min(K, d), random_state=seed).fit(Xtr)
        a, b = p.transform(Xtr), p.transform(Xte)
        return _scale(a, b, method == "pca_common")
    if method == "pca_mi":
        p = PCA(n_components=min(16, d), random_state=seed).fit(Xtr)
        a, b = p.transform(Xtr), p.transform(Xte)
        mi = mutual_info_classif(a, ytr, random_state=seed)
        idx = np.sort(np.argsort(-mi, kind="stable")[:K])
        return _scale(a[:, idx], b[:, idx], False)
    if method == "mi_select":
        mi = mutual_info_classif(Xtr, ytr, random_state=seed)
        idx = np.sort(np.argsort(-mi, kind="stable")[:K])
        return _scale(Xtr[:, idx], Xte[:, idx], False)
    if method == "pls":
        classes = np.unique(ytr)
        Y = (ytr[:, None] == classes[None, :]).astype(float) if len(classes) > 2 else ytr.astype(float)
        p = PLSRegression(n_components=min(K, d), scale=False).fit(Xtr, Y)
        return _scale(p.transform(Xtr), p.transform(Xte), False)
    raise ValueError(method)


def scores(Kmat, ytr, yte, ntr, C):
    pred = SVC(kernel="precomputed", C=C).fit(Kmat[:ntr, :ntr], ytr).predict(Kmat[ntr:, :ntr])
    return (float((pred == yte).mean()), float(balanced_accuracy_score(yte, pred)),
            float(f1_score(yte, pred, average="macro")))


def grams(kernel, X):
    if kernel == "rbf":
        D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
        return {s: np.exp(-s * s * D) for s in S_WIDE}
    return {s: (lambda P: fidelity_gram(P, P))(qk_states(X, s, kernel, X.shape[1])) for s in S_WIDE}


def evaluate_split(name, ri, Xtr_raw, Xte_raw, ytr, yte):
    seed = BASE_SEED + ri
    ntr = len(ytr)
    rows = []

    def run(model, method, kernel, G, tuned=None):
        cv, s, C = tune(G, ytr, ntr, seed) if tuned is None else tuned
        acc, bacc, f1 = scores(G[s], ytr, yte, ntr, C)
        rows.append(dict(dataset=name, resample=ri, model=model, method=method, kernel=kernel, s_star=s, C_star=C,
                         cv_acc=cv, test_acc=acc, test_bacc=bacc, test_f1=f1))

    for m in METHODS:
        a, b = reduce(m, Xtr_raw, Xte_raw, ytr, seed)
        X = np.vstack([a, b])
        for k in KERNELS:
            tuned = None
            if m in ("pca_mi", "mi_select", "pls"):   # use the labels: refit inside every inner fold (leak fix)
                tuned = tune_infold(lambda Xa, Xb, ya, m=m: reduce(m, Xa, Xb, ya, seed),
                                    lambda F, k=k: grams(k, F), Xtr_raw, ytr, seed)
            run(f"{k}_{m}", m, k, grams(k, X), tuned)
    sc = StandardScaler().fit(Xtr_raw)
    a, b = _scale(sc.transform(Xtr_raw), sc.transform(Xte_raw), False)
    run("rbf_all", "all", "rbf", grams("rbf", np.vstack([a, b])))
    return rows


def pooled(cells, metric):
    piv = cells.pivot_table(index=["resample", "dataset"], columns="model", values=metric)
    comps = []
    for k in KERNELS:
        comps += [(f"{k}_{m}", f"{k}_pca") for m in METHODS if m != "pca"]
    for q in ("angle", "zz"):
        comps += [(f"{q}_{m}", f"rbf_{m}") for m in METHODS]
    comps += [("rbf_all", "rbf_pca")]
    out = []
    for a, b in comps:
        d = (piv[a] - piv[b]).groupby(level="resample").mean().dropna()
        if len(d) < 2:
            continue
        r = corrected(d.values, 1.0, 1.0 / 9.0)
        out.append(dict(metric=metric, model=a, reference=b, mean=r["mean"], lo=r["lo"], hi=r["hi"], p=r["p"],
                        noninferior=bool(r["lo"] > -0.02), equivalent_95ci=r["equivalent_95ci"]))
    return pd.DataFrame(out)


def write_report(cells, out, info, elapsed):
    tab = pd.concat([pooled(cells, m) for m in ("test_acc", "test_bacc", "test_f1")], ignore_index=True)
    tab.to_csv(out / "rm_paired.csv", index=False)
    per = cells.pivot_table(index="dataset", columns="model", values="test_acc", aggfunc="mean")
    means = per.mean()
    gap = means["rbf_all"] - means["rbf_pca"]
    summ = pd.DataFrame({k: [means[f"{k}_{m}"] for m in METHODS] for k in KERNELS}, index=METHODS)
    for k in KERNELS:
        summ[f"{k}_share_of_gap"] = (summ[k] - means["rbf_pca"]) / gap if abs(gap) > 1e-12 else np.nan
    with open(out / "rm_report.txt", "w") as f:
        f.write(f"Reduction-methods study (4 features / 4 qubits). tie rule = {tie_rule()}, grid = {S_WIDE}\n")
        f.write(f"datasets: {', '.join(sorted(cells.dataset.unique()))}; run time {elapsed / 60:.1f} min\n\n")
        f.write(f"MEAN ACCURACY BY REDUCTION AND KERNEL (rbf_all ceiling = {means['rbf_all']:.4f}, "
                f"rbf_pca = {means['rbf_pca']:.4f}, gap = {gap:.4f})\n")
        f.write(summ.to_string(float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write("POOLED PAIRED DIFFERENCES (corrected resampled t, 95% CI; margin 0.02)\n")
        f.write(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write("MEAN TEST ACCURACY PER DATASET\n" + per.to_string(float_format=lambda v: f"{v:.3f}") + "\n\n")
        f.write("Dataset information\n" + pd.DataFrame(info).to_string(index=False) + "\n")
    return summ


def make_figure(summ, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 3.4), dpi=150)
    x = np.arange(len(summ))
    for i, (k, col) in enumerate([("angle", "#1f77b4"), ("zz", "#2ca02c"), ("rbf", "#9e9e9e")]):
        ax.bar(x + (i - 1) * 0.27, summ[f"{k}_share_of_gap"], 0.27, label={"angle": "Quantum angle",
               "zz": "Quantum ZZ", "rbf": "Classical RBF (same 4 features)"}[k], color=col)
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(summ.index, fontsize=8)
    ax.set_ylabel("Share of reduction gap recovered\n(0 = RBF on PCA-4, 1 = RBF on all)", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "rm_summary.png")
    fig.savefig(out / "rm_summary.pdf")
    plt.close(fig)


def selftest():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 12))
    y = (X[:, 3] + 0.3 * rng.normal(size=120) > 0).astype(int)
    ok = True
    for m in METHODS:
        a, b = reduce(m, X[:100], X[100:], y[:100], 0)
        if a.shape != (100, 4) or b.shape != (20, 4) or a.min() < -1e-9 or a.max() > np.pi + 1e-9:
            ok = False
            print(f"FAIL shape/range {m}: {a.shape} [{a.min():.3f}, {a.max():.3f}]")
    a, _ = reduce("mi_select", X[:100], X[100:], y[:100], 0)
    sc = StandardScaler().fit(X[:100])
    if np.abs(np.corrcoef(a[:, :], sc.transform(X[:100])[:, 3], rowvar=False)[-1, :-1]).max() < 0.99:
        ok = False
        print("FAIL mi_select did not keep the informative feature 3")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_reduce")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    names = a.datasets or (["breast_cancer", "wine"] if a.quick else PILOT if a.pilot else DATASETS)
    repeats = 1 if (a.pilot or a.quick) else 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rm_design.txt").write_text(__doc__.split("Outputs")[0] + f"\nRUN: datasets = {names}, repeats = "
                                       f"{repeats}, quick = {a.quick}, tie rule = {tie_rule()}, grid = {S_WIDE}\n")
    jobs, info = [], []
    for name in names:
        try:
            X, y, inf = load_full(name, cache=a.cache, csv_dir=a.csv_dir)
        except DatasetSkip as e:
            info.append(dict(dataset=name, status=f"skipped: {e}"))
            continue
        info.append(dict(**inf, status="used"))
        rs = resamples(y, folds=10, repeats=repeats)
        if a.quick:
            rs = rs[:2]
        jobs += [(name, ri, X[tr], X[te], y[tr], y[te]) for ri, (tr, te) in enumerate(rs)]
    print(f"{len(jobs)} resamples; tie rule {tie_rule()}; grid {S_WIDE}", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(evaluate_split)(*j) for j in jobs)
    elapsed = time.time() - t0
    cells = pd.DataFrame([r for rows in res for r in rows])
    cells.to_csv(out / "rm_cells.csv", index=False)
    summ = write_report(cells, out, info, elapsed)
    make_figure(summ, out)
    print(f"done in {elapsed / 60:.1f} min -> {out / 'rm_report.txt'}")


if __name__ == "__main__":
    main()
