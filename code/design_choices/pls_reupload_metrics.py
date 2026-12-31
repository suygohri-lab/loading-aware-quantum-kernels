"""Precision, recall, AUC and ROC curves for the PLS + re-uploading study, WITHOUT re-tuning.

Every model of results_pls_reupload/pr_cells.csv is refitted on its outer training part with the bandwidth s* and C*
that the original run selected (same resamples, same seeds, same preprocessing), so the models are exactly the ones
already reported.  Check: the refitted test accuracy must equal the stored one (the script stops if more than 1% of
the cells differ).
Metrics on the outer test part:
  test_prec   macro precision        test_rec   macro recall (= balanced accuracy)
  test_f1     macro F1               test_auc   ROC AUC from the SVM decision function (binary: positive class 1;
                                                 3-class wine: mean of the one-vs-rest AUCs)
Pooled paired comparisons: the same comparisons, test and margin (0.02) as pls_reupload_study.py.
ROC curves: binary datasets; per resample roc_curve, then the mean true-positive rate on a common false-positive
  grid (vertical averaging), one panel per dataset.
Outputs (--out, default = the results folder): pm_cells.csv, pm_paired.csv, pm_report.txt, pm_scores.csv
  (decision score of every test point), pm_roc_k8.png/.pdf (4 qubits), pm_roc_k24.png/.pdf (12 qubits)
Usage: python design_choices/pls_reupload_metrics.py --results results_pls_reupload --n-jobs 8
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from datasets_cv import BASE_SEED, DatasetSkip, load_full, resamples
from extended_study import corrected
from pls_reupload_study import reduce
from qkcommon import fidelity_gram
from reupload_scaling_study import reupload_states

METRICS = ["test_acc", "test_prec", "test_rec", "test_f1", "test_auc"]
FPR = np.linspace(0, 1, 101)


def auc(y, dec, classes):
    if len(classes) == 2:
        return float(roc_auc_score(y, dec))
    vals = [roc_auc_score(y == c, dec[:, j]) for j, c in enumerate(classes) if 0 < (y == c).sum() < len(y)]
    return float(np.mean(vals))


def features(model, Xtr, Xte, ytr, seed):
    if model == "rbf_pca4":
        sc = StandardScaler().fit(Xtr)
        a, b = sc.transform(Xtr), sc.transform(Xte)
        p = PCA(n_components=min(4, a.shape[1]), random_state=seed).fit(a)
        mm = MinMaxScaler(feature_range=(0.0, np.pi)).fit(p.transform(a))
        return np.vstack([mm.transform(p.transform(a)), mm.transform(p.transform(b))])
    if model == "rbf_all":
        sc = StandardScaler().fit(Xtr)
        a, b = sc.transform(Xtr), sc.transform(Xte)
        mm = MinMaxScaler(feature_range=(0.0, np.pi)).fit(a)
        return np.vstack([mm.transform(a), mm.transform(b)])
    _, method, k = model.split("_")
    tr, te = reduce(method, Xtr, Xte, ytr, int(k), seed)
    return np.vstack([tr, te])


def gram(model, X, s, n):
    if model.startswith("q_"):
        P = reupload_states(X, s, n, 1)
        return fidelity_gram(P, P)
    D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    return np.exp(-s * s * D)


def refit(name, ri, Xtr, Xte, ytr, yte, cells):
    seed = BASE_SEED + ri
    ntr = len(ytr)
    classes = np.unique(ytr)
    rows, scores, cache = [], [], {}
    for c in cells.itertuples():
        key = "rbf_pca4" if c.model == "rbf_pca4" else "rbf_all" if c.model == "rbf_all" else \
            f"x_{c.model.split('_')[1]}_{c.model.split('_')[2]}"
        if key not in cache:
            cache[key] = features(c.model if c.model in ("rbf_pca4", "rbf_all") else key, Xtr, Xte, ytr, seed)
        K = gram(c.model, cache[key], c.s_star, int(c.n_qubits))
        clf = SVC(kernel="precomputed", C=c.C_star).fit(K[:ntr, :ntr], ytr)
        pred = clf.predict(K[ntr:, :ntr])
        dec = clf.decision_function(K[ntr:, :ntr])
        rows.append(dict(dataset=name, resample=ri, model=c.model, n_qubits=c.n_qubits, features=c.features,
                         s_star=c.s_star, C_star=c.C_star, stored_acc=c.test_acc,
                         test_acc=float((pred == yte).mean()),
                         test_prec=float(precision_score(yte, pred, average="macro", zero_division=0)),
                         test_rec=float(recall_score(yte, pred, average="macro")),
                         test_f1=float(f1_score(yte, pred, average="macro")),
                         test_auc=auc(yte, dec, classes)))
        if len(classes) == 2:
            scores += [dict(dataset=name, resample=ri, model=c.model, y=int(t), score=float(v))
                       for t, v in zip(yte, dec)]
    return rows, scores


def comparisons(models):
    out = []
    for k in (8, 16, 24):
        out += [(f"q_pls_{k}", f"q_pca_{k}"), (f"q_pls_{k}", f"rbf_pls_{k}"), (f"q_pca_{k}", f"rbf_pca_{k}"),
                (f"rbf_pls_{k}", f"rbf_pca_{k}"), (f"q_pls_{k}", "rbf_pca4"), (f"q_pca_{k}", "rbf_pca4"),
                (f"q_pls_{k}", "rbf_all"), (f"q_pca_{k}", "rbf_all")]
    out += [("rbf_all", "rbf_pca4")]
    return [c for c in out if c[0] in models and c[1] in models]


def pooled(cells, metric):
    piv = cells.pivot_table(index=["resample", "dataset"], columns="model", values=metric)
    res = []
    for a, b in comparisons(set(piv.columns)):
        dd = (piv[a] - piv[b]).dropna()
        d = dd.groupby(level="resample").mean()
        if len(d) < 2:
            continue
        r = corrected(d.values, 1.0, 1.0 / 9.0)
        res.append(dict(metric=metric, model=a, reference=b, n_datasets=dd.index.get_level_values(1).nunique(),
                        mean=r["mean"], lo=r["lo"], hi=r["hi"], p=r["p"], noninferior=bool(r["lo"] > -0.02),
                        equivalent_95ci=r["equivalent_95ci"]))
    return pd.DataFrame(res)


def roc_figure(scores, models, labels, out, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sc = scores[scores.model.isin(models)]
    dsets = [d for d in sorted(sc.dataset.unique()) if set(models) <= set(sc[sc.dataset == d].model)]
    if not dsets:
        return
    cols = 3
    rows = int(np.ceil(len(dsets) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7.0, 2.3 * rows), dpi=150, squeeze=False)
    colors = ["#1f77b4", "#9ecae1", "#525252", "#bdbdbd", "#d62728", "#2ca02c"]
    for ax, ds in zip(axes.flat, dsets):
        for m, lab, col in zip(models, labels, colors):
            t = sc[(sc.dataset == ds) & (sc.model == m)]
            tprs, aucs = [], []
            for _, g in t.groupby("resample"):
                if g.y.nunique() < 2:
                    continue
                f, tp, _ = roc_curve(g.y, g.score)
                tprs.append(np.interp(FPR, f, tp))
                tprs[-1][0] = 0.0
                aucs.append(roc_auc_score(g.y, g.score))
            ax.plot(FPR, np.mean(tprs, 0), color=col, lw=1.0, label=f"{lab} ({np.mean(aucs):.3f})")
        ax.plot([0, 1], [0, 1], color="k", lw=0.5, ls=":")
        ax.set_title(ds, fontsize=8)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=4.5, frameon=False, loc="lower right")
    for ax in list(axes.flat)[len(dsets):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("True-positive rate", fontsize=7)
    for ax in axes[-1, :]:
        ax.set_xlabel("False-positive rate", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"pm_roc_{tag}.png")
    fig.savefig(out / f"pm_roc_{tag}.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results_pls_reupload")
    ap.add_argument("--out", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--cache", default="data_cache")
    a = ap.parse_args()
    res = Path(a.results)
    out = Path(a.out) if a.out else res
    out.mkdir(parents=True, exist_ok=True)
    stored = pd.read_csv(res / "pr_cells.csv")
    if a.datasets:
        stored = stored[stored.dataset.isin(a.datasets)]
    repeats = int(np.ceil((stored["resample"].max() + 1) / 10))
    jobs = []
    for name, g in stored.groupby("dataset"):
        try:
            X, y, _ = load_full(name, cache=a.cache, csv_dir=a.csv_dir)
        except DatasetSkip as e:
            print(f"skip {name}: {e}")
            continue
        rs = resamples(y, folds=10, repeats=repeats)
        for ri, gg in g.groupby("resample"):
            tr, te = rs[ri]
            jobs.append((name, ri, X[tr], X[te], y[tr], y[te], gg))
    print(f"{len(jobs)} resamples to refit", flush=True)
    t0 = time.time()
    res_ = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(refit)(*j) for j in jobs)
    elapsed = time.time() - t0
    cells = pd.DataFrame([r for rows, _ in res_ for r in rows])
    scores = pd.DataFrame([s for _, sc in res_ for s in sc])
    mismatch = float((np.abs(cells.test_acc - cells.stored_acc) > 1e-9).mean())
    cells.to_csv(out / "pm_cells.csv", index=False)
    scores.to_csv(out / "pm_scores.csv", index=False)
    tab = pd.concat([pooled(cells, m) for m in METRICS], ignore_index=True)
    tab.to_csv(out / "pm_paired.csv", index=False)
    order = ["rbf_pca4", "rbf_all"] + [f"{p}_{m}_{k}" for k in (8, 16, 24) for p in ("q", "rbf") for m in ("pls", "pca")]
    with open(out / "pm_report.txt", "w") as f:
        f.write(f"Extra metrics for {res}: refitted with the stored s*, C* (no re-tuning); {elapsed / 60:.1f} min\n")
        f.write(f"REPRODUCTION CHECK: refitted test accuracy differs from the stored one in {mismatch:.2%} of cells\n\n")
        for m in METRICS:
            piv = cells.pivot_table(index="dataset", columns="model", values=m, aggfunc="mean")
            piv = piv[[c for c in order if c in piv.columns]]
            f.write(f"MEAN {m.upper()} PER DATASET\n" + piv.to_string(float_format=lambda v: f"{v:.3f}") + "\n\n")
        f.write("POOLED PAIRED DIFFERENCES (corrected resampled t, 95% CI; margin 0.02)\n")
        for m in METRICS:
            f.write(tab[tab.metric == m].to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n\n")
    roc_figure(scores, ["q_pls_8", "q_pca_8", "rbf_pls_8", "rbf_pca_8", "rbf_pca4", "rbf_all"],
               ["Quantum, PLS-8", "Quantum, PCA-8", "RBF, PLS-8", "RBF, PCA-8", "RBF, PCA-4", "RBF, all"], out, "k8")
    roc_figure(scores, ["q_pls_24", "q_pca_24", "rbf_pls_24", "rbf_pca_24", "rbf_pca4", "rbf_all"],
               ["Quantum, PLS-24", "Quantum, PCA-24", "RBF, PLS-24", "RBF, PCA-24", "RBF, PCA-4", "RBF, all"],
               out, "k24")
    print(f"reproduction mismatch {mismatch:.2%}; done in {elapsed / 60:.1f} min -> {out / 'pm_report.txt'}")
    if mismatch > 0.01:
        raise SystemExit("more than 1% of cells did not reproduce - send pm_report.txt to Claude")


if __name__ == "__main__":
    main()
