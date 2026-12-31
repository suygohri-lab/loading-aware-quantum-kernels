"""Is the low accuracy of amplitude encoding an artefact of non-negative inputs?

PRE-SPECIFIED DESIGN (fixed on 2026-11-05, before any result of this script was seen; written to amp_design.txt)
Motivation: in the main study (multi_dataset_study.py) every model sees features min-max scaled to [0, pi].  Amplitude
encoding normalises this vector, so all amplitudes are non-negative: the encoded states lie in one orthant and the sign
of each centred feature is lost.  The amplitude kernel was 0.048 below the tuned RBF kernel.  This script tests how much of
that gap comes from the preprocessing.
Data and splits: exactly those of the main study (16 datasets, <= 500 points, stratified 10-fold x 2 = 20 resamples,
PCA to n = min(d, 4) fitted on the training part, seed 2026).
Models, all tuned with the same inner 3-fold CV over C in {0.1, 1, 10, 100} and the tie rule of QK_TIE:
  rbf            tuned RBF on the [0, pi] features of the main study (s on the shared 12-point grid), the reference
  amp_pos        amplitude kernel (x.x')^2 / (|x|^2 |x'|^2) on the [0, pi] features (as in the main study)
  amp_centred    the same kernel on the standardised PCA features (centred, signed), no min-max scaling
  amp_centred_c  amplitude encoding of the centred vector with one extra constant amplitude c (one more amplitude, at most
                 one extra qubit): kernel ((x.x' + c^2) / sqrt((|x|^2 + c^2)(|x'|^2 + c^2)))^2, c tuned over the shared
                 12-point grid (same budget as the bandwidth); keeps the norm information that normalisation discards
  rbf_centred    tuned RBF on the centred features (secondary reference)
Endpoints: pooled paired difference to rbf (corrected resampled t, 95% interval, equivalence margin 0.02), and
amp_centred - amp_pos, amp_centred_c - amp_pos.  Nothing else in the study is changed; the result is reported whatever it is.

Outputs (--out): amp_cells.csv, amp_paired.csv, amp_report.txt, amp_design.txt
Usage:  python common_encodings/amplitude_centred_check.py --out results_amp --n-jobs 10
        python common_encodings/amplitude_centred_check.py --out results_amp_test --quick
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
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score

from datasets_cv import ALL_DATASETS, BASE_SEED, DatasetSkip, load_full, preprocess, resamples
from extended_study import DELTA, S_WIDE, corrected
from gram_spread import tie_rule, tune


def centred(Xtr, Xte, n_max=4, seed=BASE_SEED):
    """Standardise and PCA to at most n_max components, train-fit only (preprocess() without the min-max step)."""
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if Xtr.shape[1] > n_max:
        p = PCA(n_components=n_max, random_state=seed).fit(Xtr)
        Xtr, Xte = p.transform(Xtr), p.transform(Xte)
    return Xtr, Xte


def amp_kernel(X, c=0.0):
    G = X @ X.T + c ** 2
    nrm = np.sqrt(np.maximum(np.diag(G), 1e-24))
    return (G / np.outer(nrm, nrm)) ** 2


def one(name, ri, Xtr_raw, Xte_raw, ytr, yte):
    ntr = len(ytr)
    seed = BASE_SEED + ri
    rows = []

    def rec(model, Kd):
        _, s, C = tune(Kd, ytr, ntr, seed)
        K = Kd[s]
        pred = SVC(kernel="precomputed", C=C).fit(K[:ntr, :ntr], ytr).predict(K[ntr:, :ntr])
        rows.append(dict(dataset=name, resample=ri, model=model, s_or_c=s, C=C, test_acc=float((pred == yte).mean()),
                         test_bacc=float(balanced_accuracy_score(yte, pred))))

    Ptr, Pte = preprocess(Xtr_raw, Xte_raw)
    Ctr, Cte = centred(Xtr_raw, Xte_raw)
    P, Z = np.vstack([Ptr, Pte]), np.vstack([Ctr, Cte])
    for tag, X in (("", P), ("_centred", Z)):
        d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
        rec("rbf" + tag, {s: np.exp(-(s ** 2) * d2) for s in S_WIDE})
    rec("amp_pos", {"none": amp_kernel(P)})
    rec("amp_centred", {"none": amp_kernel(Z)})
    rec("amp_centred_c", {c: amp_kernel(Z, c) for c in S_WIDE})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_amp")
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
    (out / "amp_design.txt").write_text(__doc__.split("Outputs")[0] + f"\nRUN: tie rule = {tie_rule()}, grid = {S_WIDE}, "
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
    cells.to_csv(out / "amp_cells.csv", index=False)
    from gram_spread import tune_metric
    metric = "test_bacc" if tune_metric() == "bacc" else "test_acc"
    piv = cells.pivot_table(index=["dataset", "resample"], columns="model", values=metric)
    ratio = 1.0 / (a.folds - 1)
    comps = [("amp_pos", "rbf"), ("amp_centred", "rbf"), ("amp_centred_c", "rbf"), ("rbf_centred", "rbf"),
             ("amp_centred", "amp_pos"), ("amp_centred_c", "amp_pos"), ("amp_centred_c", "rbf_centred")]
    st = []
    for m, ref in comps:
        d = (piv[m] - piv[ref]).unstack("dataset")
        st.append(dict(model=m, reference=ref, dataset="POOLED", **corrected(d.mean(axis=1).values, 1.0, ratio)))
        for ds in d.columns:
            st.append(dict(model=m, reference=ref, dataset=ds, **corrected(d[ds].values, 1.0, ratio)))
    st = pd.DataFrame(st)
    st.to_csv(out / "amp_paired.csv", index=False)
    mean_acc = cells.groupby("model")[metric].mean().round(4)
    pooled = st[st.dataset == "POOLED"][["model", "reference", "mean", "lo", "hi", "equivalent_95ci"]].round(4)
    c_med = cells[cells.model == "amp_centred_c"].s_or_c.astype(float).median()
    lines = [f"Amplitude encoding with centred inputs ({len(set(cells.dataset))} datasets, {a.folds}-fold x {a.repeats}; "
             f"time {time.time() - t0:.0f}s)", "", f"SELECTION METRIC {tune_metric()}; MEAN TEST {metric}", mean_acc.to_string(), "",
             f"POOLED PAIRED DIFFERENCES (corrected resampled t, 95% interval, margin {DELTA})", pooled.to_string(index=False),
             "", f"median tuned c of amp_centred_c: {c_med}"]
    (out / "amp_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
