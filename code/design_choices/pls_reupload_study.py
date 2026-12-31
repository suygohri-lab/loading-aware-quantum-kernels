"""PLS + re-uploading: load the label-relevant directions (PLS) instead of the high-variance ones (PCA) into the
re-uploading circuit G, at 4, 8 and 12 qubits; compare with the same circuit fed PCA features and with a classical
RBF on the same features.

PRE-SPECIFIED DESIGN (written to pr_design.txt at the start of every run, before any result is computed)
------------------------------------------------------------------------------------------------------
Datasets: pima, ilpd, wine, breast_cancer, ionosphere, sonar, spambase, digits17, digits38, digits49.
Resampling: datasets_cv.py (cap 500, repeated stratified 10-fold x 2 = 20 resamples; --pilot 1 repeat).
Circuit G(n, 1) of reupload_scaling_study.py: one dense block of k = 2n features (qubit q: RY(s x_q), RZ(s x_{q+n})),
  uploaded twice with a CZ chain in between; (n - 1) two-qubit gates.  Configurations n = 4, 8, 12 -> k = 8, 16, 24;
  a configuration runs on a dataset only if it has at least k features.
Reductions (train part only, after standardising and dropping constant columns), each to k features, then ONE common
  min-max to [0, pi] (keeps the relative scale of the components; the better scaling in reupload_scaling_study):
  pls   partial least squares, k components (one-hot labels for multiclass)
  pca   PCA, k components
Models per configuration: q_pls_k, q_pca_k (quantum, G(n,1)); rbf_pls_k, rbf_pca_k (classical RBF, same features).
References: rbf_pca4 (RBF on 4 PCA features, per-component min-max = main study), rbf_all (RBF on all features).
Tuning: grid S_WIDE (QK_S_GRID) x C grid, inner 3-fold CV, tie rule QK_TIE; RBF gamma = s^2.
Endpoints (pooled over the datasets of each configuration per resample; corrected resampled t, ratio 1/9; margin 0.02):
  primary   q_pls_k - q_pca_k    (does PLS beat PCA inside the same circuit?)
            q_pls_k - rbf_pls_k  (quantum vs classical on identical PLS features)
  secondary rbf_pls_k - rbf_pca_k; share of the reduction gap (rbf_all - rbf_pca4) recovered by every model;
            balanced accuracy, macro-F1.
Outputs (--out): pr_design.txt, pr_cells.csv, pr_paired.csv, pr_report.txt, pr_summary.png/.pdf
Usage: python design_choices/pls_reupload_study.py --selftest | --out results_pls_reupload --n-jobs 8 [--pilot | --quick]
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
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from datasets_cv import BASE_SEED, DatasetSkip, load_full, resamples
from extended_study import S_WIDE, corrected
from gram_spread import tie_rule, tune
from foldtune import tune_infold
from qkcommon import fidelity_gram
from reupload_scaling_study import reupload_states, twoq_gates

DATASETS = ["pima", "ilpd", "wine", "breast_cancer", "ionosphere", "sonar", "spambase",
            "digits17", "digits38", "digits49"]
PILOT = ["pima", "breast_cancer", "ionosphere", "sonar"]
QUBITS = [4, 8, 12]


def _common(a, b):
    lo, hi = a.min(), a.max()
    f = np.pi / (hi - lo) if hi > lo else 1.0
    return (a - lo) * f, (b - lo) * f


def reduce(method, Xtr, Xte, ytr, k, seed):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    keep = Xtr.std(0) > 1e-12
    Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    if method == "pca":
        p = PCA(n_components=k, random_state=seed).fit(Xtr)
        return _common(p.transform(Xtr), p.transform(Xte))
    if method == "pls":
        classes = np.unique(ytr)
        Y = (ytr[:, None] == classes[None, :]).astype(float) if len(classes) > 2 else ytr.astype(float)
        p = PLSRegression(n_components=k, scale=False).fit(Xtr, Y)
        return _common(p.transform(Xtr), p.transform(Xte))
    raise ValueError(method)


def rbf_grams(X):
    D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    return {s: np.exp(-s * s * D) for s in S_WIDE}


def evaluate_split(name, ri, Xtr_raw, Xte_raw, ytr, yte):
    seed = BASE_SEED + ri
    ntr = len(ytr)
    d = int((StandardScaler().fit(Xtr_raw).scale_ > 1e-12).sum())
    rows = []

    def run(model, method, n, k, G, g2, tuned=None):
        cv, s, C = tune(G, ytr, ntr, seed) if tuned is None else tuned
        Kmat = G[s]
        pred = SVC(kernel="precomputed", C=C).fit(Kmat[:ntr, :ntr], ytr).predict(Kmat[ntr:, :ntr])
        rows.append(dict(dataset=name, resample=ri, model=model, method=method, n_qubits=n, features=k,
                         twoq_gates=g2, s_star=s, C_star=C, cv_acc=cv, test_acc=float((pred == yte).mean()),
                         test_bacc=float(balanced_accuracy_score(yte, pred)),
                         test_f1=float(f1_score(yte, pred, average="macro"))))

    # references
    sc = StandardScaler().fit(Xtr_raw)
    a, b = sc.transform(Xtr_raw), sc.transform(Xte_raw)
    p = PCA(n_components=min(4, a.shape[1]), random_state=seed).fit(a)
    mm = MinMaxScaler(feature_range=(0.0, np.pi)).fit(p.transform(a))
    run("rbf_pca4", "pca4", 0, 4, rbf_grams(np.vstack([mm.transform(p.transform(a)), mm.transform(p.transform(b))])), 0)
    mm = MinMaxScaler(feature_range=(0.0, np.pi)).fit(a)
    run("rbf_all", "all", 0, a.shape[1], rbf_grams(np.vstack([mm.transform(a), mm.transform(b)])), 0)

    for n in QUBITS:
        k = 2 * n
        if d < k:
            continue
        for method in ("pls", "pca"):
            tr, te = reduce(method, Xtr_raw, Xte_raw, ytr, k, seed)
            X = np.vstack([tr, te])
            G = {}
            for s in S_WIDE:
                P = reupload_states(X, s, n, 1)
                G[s] = fidelity_gram(P, P)
            tq = tr_ = None
            if method == "pls":        # supervised: refit inside every inner fold (leak fix, 23 Dec 2026)
                feat = (lambda Xa, Xb, ya, k=k: reduce("pls", Xa, Xb, ya, k, seed))
                tq = tune_infold(feat, lambda F, n=n: {s: (lambda P: fidelity_gram(P, P))(reupload_states(F, s, n, 1))
                                                       for s in S_WIDE}, Xtr_raw, ytr, seed)
                tr_ = tune_infold(feat, rbf_grams, Xtr_raw, ytr, seed)
            run(f"q_{method}_{k}", method, n, k, G, twoq_gates(n, 1), tq)
            run(f"rbf_{method}_{k}", method, 0, k, rbf_grams(X), 0, tr_)
    return rows


def pooled(cells, metric):
    piv = cells.pivot_table(index=["resample", "dataset"], columns="model", values=metric)
    comps = []
    for n in QUBITS:
        k = 2 * n
        comps += [(f"q_pls_{k}", f"q_pca_{k}"), (f"q_pls_{k}", f"rbf_pls_{k}"), (f"q_pca_{k}", f"rbf_pca_{k}"),
                  (f"rbf_pls_{k}", f"rbf_pca_{k}"), (f"q_pls_{k}", "rbf_pca4"), (f"q_pls_{k}", "rbf_all")]
    comps += [("q_pls_16", "q_pls_8"), ("q_pls_24", "q_pls_16"), ("rbf_all", "rbf_pca4")]
    out = []
    for a, b in comps:
        if a not in piv or b not in piv:
            continue
        dd = (piv[a] - piv[b]).dropna()
        d = dd.groupby(level="resample").mean()
        if len(d) < 2:
            continue
        r = corrected(d.values, 1.0, 1.0 / 9.0)
        out.append(dict(metric=metric, model=a, reference=b,
                        n_datasets=dd.index.get_level_values("dataset").nunique(), mean=r["mean"], lo=r["lo"],
                        hi=r["hi"], p=r["p"], noninferior=bool(r["lo"] > -0.02),
                        equivalent_95ci=r["equivalent_95ci"]))
    return pd.DataFrame(out)


def summary(cells):
    per = cells.pivot_table(index="dataset", columns="model", values="test_acc", aggfunc="mean")
    rows = []
    for n in QUBITS:
        k = 2 * n
        if f"q_pls_{k}" not in per:
            continue
        sub = per[per[f"q_pls_{k}"].notna()]
        gap = (sub["rbf_all"] - sub["rbf_pca4"]).mean()
        row = dict(qubits=n, features=k, twoq_gates=twoq_gates(n, 1), n_datasets=len(sub),
                   rbf_pca4=sub["rbf_pca4"].mean(), rbf_all=sub["rbf_all"].mean())
        for m in ("q_pls", "q_pca", "rbf_pls", "rbf_pca"):
            row[m] = sub[f"{m}_{k}"].mean()
            row[f"{m}_share"] = (sub[f"{m}_{k}"] - sub["rbf_pca4"]).mean() / gap if gap > 1e-12 else np.nan
        rows.append(row)
    return pd.DataFrame(rows), per


def write_report(cells, out, info, elapsed):
    tab = pd.concat([pooled(cells, m) for m in ("test_acc", "test_bacc", "test_f1")], ignore_index=True)
    tab.to_csv(out / "pr_paired.csv", index=False)
    summ, per = summary(cells)
    with open(out / "pr_report.txt", "w") as f:
        f.write(f"PLS + re-uploading study. scaling = common; tie rule = {tie_rule()}; grid = {S_WIDE}\n")
        f.write(f"datasets: {', '.join(sorted(cells.dataset.unique()))}; run time {elapsed / 60:.1f} min\n\n")
        f.write("SUMMARY PER CONFIGURATION (means over the datasets each configuration ran on; share = share of the\n"
                "gap between RBF on 4 PCA features (0) and RBF on all features (1) that the model recovers)\n")
        f.write(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write("POOLED PAIRED DIFFERENCES (corrected resampled t, 95% CI; margin 0.02)\n")
        f.write(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write("MEAN TEST ACCURACY PER DATASET\n" + per.to_string(float_format=lambda v: f"{v:.3f}") + "\n\n")
        f.write("Dataset information\n" + pd.DataFrame(info).to_string(index=False) + "\n")
    return summ


def make_figure(summ, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 3.5), dpi=150)
    x = np.arange(len(summ))
    spec = [("q_pls", "Quantum G, PLS", "#1f77b4"), ("q_pca", "Quantum G, PCA", "#9ecae1"),
            ("rbf_pls", "Classical RBF, PLS", "#525252"), ("rbf_pca", "Classical RBF, PCA", "#bdbdbd")]
    for i, (m, lab, col) in enumerate(spec):
        ax.bar(x + (i - 1.5) * 0.2, summ[f"{m}_share"], 0.2, label=lab, color=col)
    ax.axhline(1, color="k", ls="--", lw=0.8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.qubits} qubits\n{r.features} feat." for r in summ.itertuples()], fontsize=7)
    ax.set_ylabel("Share of reduction gap recovered\n(0 = RBF on PCA-4, 1 = RBF on all)", fontsize=8)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "pr_summary.png")
    fig.savefig(out / "pr_summary.pdf")
    plt.close(fig)


def selftest():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 30))
    y = (X[:, :3].sum(1) + 0.3 * rng.normal(size=150) > 0).astype(int)
    ok = True
    for m in ("pls", "pca"):
        a, b = reduce(m, X[:120], X[120:], y[:120], 8, 0)
        if a.shape != (120, 8) or b.shape != (30, 8) or abs(a.min()) > 1e-9 or abs(a.max() - np.pi) > 1e-9:
            ok = False
            print(f"FAIL {m} shape/range")
    a, _ = reduce("pls", X[:120], X[120:], y[:120], 8, 0)
    if abs(np.corrcoef(a[:, 0], y[:120])[0, 1]) < 0.5:
        ok = False
        print("FAIL first PLS component should follow the label")
    P = reupload_states(a, 0.5, 4, 1)
    if np.abs(np.linalg.norm(P, axis=1) - 1).max() > 1e-10:
        ok = False
        print("FAIL state normalisation")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_pls_reupload")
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
    (out / "pr_design.txt").write_text(__doc__.split("Outputs")[0] + f"\nRUN: datasets = {names}, repeats = "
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
    cells.to_csv(out / "pr_cells.csv", index=False)
    summ = write_report(cells, out, info, elapsed)
    make_figure(summ, out)
    print(f"done in {elapsed / 60:.1f} min -> {out / 'pr_report.txt'}")


if __name__ == "__main__":
    main()
