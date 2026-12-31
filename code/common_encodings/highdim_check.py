"""Higher-dimensional task: quantum kernels on all features, without the reduction to a few principal components.

PRE-SPECIFIED DESIGN (fixed on 2026-11-12, before any result of this script was seen; written to highdim_design.txt)
Motivation: the main study reduces every dataset to n = min(d, 4) principal components, and headroom_check.py showed that
this reduction costs classical models 0.013 to 0.019 in accuracy.  This script asks whether quantum kernels computed on
ALL features close that gap, and what loading them would cost.
Data and splits: the 10 main-study datasets with more than four features (breast cancer, wine, digits 3/8, 1/7, 4/9,
ionosphere, sonar, pima, ILPD, spambase; d = 8 to 64), <= 500 points, the 20 resamples of the main study.
Preprocessing (training part only): standardise all d features; for the angle and the [0, pi]-amplitude kernels then
min-max scale them to [0, pi] (as in the main study, without PCA).
Kernels, all tuned on the shared 12-point grid and C in {0.1, 1, 10, 100} with the inner 3-fold CV and tie rule of the
main study (exact, closed forms valid at any d):
  angle_F      prod_q cos^2(s (x_q - x'_q) / 2)                                  (d qubits, no two-qubit gate)
  angle_P      projected angle kernel, Bloch vectors (sin s x_q, 0, cos s x_q), beta = 1/(3d Var(F)) from training F
  amp_pos      amplitude kernel (x.x')^2 / (|x|^2 |x'|^2) on the [0, pi] features (no bandwidth)
  amp_c        amplitude kernel of the standardised features with one extra constant amplitude c, c on the shared grid
  rbf_full     RBF exp(-(s^2 / d) |x - x'|^2) on the standardised features (reference; as in headroom_check.py)
  rbf_red      tuned RBF on the reduced features of the main study (preprocess(), n = 4)
IQP and ZZ cannot be simulated at d = 8 to 64 qubits here; for them, and for the others, the loading cost is given by
formula: qubits; two-qubit gates of one loading circuit before routing, L d(d-1) CNOT for IQP and ZZ (L = 2), none for
angle, and 2^m - m - 1 for exact amplitude preparation on m = ceil(log2(number of amplitudes)) qubits (the Qiskit count
of Online Resource 1, Sect. S1).
Endpoints: pooled paired accuracy difference (corrected resampled t, 95% interval, margin 0.02) of every kernel to
rbf_full and to rbf_red, and per dataset.  Nothing else in the study is changed; the result is reported whatever it is.

Outputs (--out): hd_cells.csv, hd_paired.csv, hd_cost.csv, hd_report.txt, highdim_design.txt
Usage:  python common_encodings/highdim_check.py --out results_highdim --n-jobs 10
        python common_encodings/highdim_check.py --out results_highdim_test --quick
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from datasets_cv import DatasetSkip, BASE_SEED, load_full, preprocess, resamples
from extended_study import DELTA, S_WIDE, corrected
from gram_spread import tie_rule, tune
from qkcommon import projected_gamma, projected_gram

HIGH = ["breast_cancer", "wine", "digits38", "digits17", "digits49", "ionosphere", "sonar", "pima", "ilpd", "spambase"]


def angle_fid(P, s):
    diff = P[:, None, :] - P[None, :, :]
    return np.prod(np.cos(s * diff / 2) ** 2, axis=-1)


def angle_bloch(P, s):
    th = s * P
    return np.concatenate([np.sin(th), np.zeros_like(th), np.cos(th)], axis=1)


def amp(X, c=0.0):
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
        acc = float(SVC(kernel="precomputed", C=C).fit(K[:ntr, :ntr], ytr).score(K[ntr:, :ntr], yte))
        rows.append(dict(dataset=name, resample=ri, model=model, s=s, C=C, test_acc=acc))

    sc = StandardScaler().fit(Xtr_raw)
    Ztr, Zte = sc.transform(Xtr_raw), sc.transform(Xte_raw)
    mm = MinMaxScaler(feature_range=(0.0, np.pi)).fit(Ztr)
    P = np.vstack([mm.transform(Ztr), mm.transform(Zte)])
    Z = np.vstack([Ztr, Zte])
    d = Z.shape[1]
    rec("angle_F", {s: angle_fid(P, s) for s in S_WIDE})
    Kp = {}
    for s in S_WIDE:
        F = angle_bloch(P, s)
        Kp[s] = projected_gram(F, F, projected_gamma(F[:ntr]))
    rec("angle_P", Kp)
    rec("amp_pos", {"none": amp(P)})
    rec("amp_c", {c: amp(Z, c) for c in S_WIDE})
    d2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    rec("rbf_full", {s: np.exp(-(s ** 2) / d * d2) for s in S_WIDE})
    Rtr, Rte = preprocess(Xtr_raw, Xte_raw)
    R = np.vstack([Rtr, Rte])
    r2 = ((R[:, None, :] - R[None, :, :]) ** 2).sum(-1)
    rec("rbf_red", {s: np.exp(-(s ** 2) * r2) for s in S_WIDE})
    return rows


def cost_rows(name, d):
    m_pos = max(1, math.ceil(math.log2(d)))
    m_c = max(1, math.ceil(math.log2(d + 1)))
    return [dict(dataset=name, d=d, kernel="angle", qubits=d, twoq_loading=0),
            dict(dataset=name, d=d, kernel="IQP/ZZ (L=2, before routing)", qubits=d, twoq_loading=2 * d * (d - 1)),
            dict(dataset=name, d=d, kernel="amplitude", qubits=m_pos, twoq_loading=2 ** m_pos - m_pos - 1),
            dict(dataset=name, d=d, kernel="amplitude + constant", qubits=m_c, twoq_loading=2 ** m_c - m_c - 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_highdim")
    ap.add_argument("--datasets", nargs="+", default=HIGH)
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
        a.datasets, a.folds, a.repeats = a.datasets[:2], 3, 1
    (out / "highdim_design.txt").write_text(__doc__.split("Outputs")[0] + f"\nRUN: tie rule = {tie_rule()}, grid = {S_WIDE}, "
                                            f"datasets = {a.datasets}, {a.folds}-fold x {a.repeats}\n")
    jobs, costs = [], []
    for name in a.datasets:
        try:
            X, y, _ = load_full(name, a.cap, a.cache, a.csv_dir)
        except DatasetSkip as e:
            print(f"SKIPPED {name}: {e}")
            continue
        costs += cost_rows(name, X.shape[1])
        for ri, (tr, te) in enumerate(resamples(y, a.folds, a.repeats)):
            jobs.append((name, ri, X[tr], X[te], y[tr], y[te]))
    pd.DataFrame(costs).to_csv(out / "hd_cost.csv", index=False)
    print(f"{len(jobs)} jobs, tie rule {tie_rule()}")
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5 if a.n_jobs != 1 else 0)(delayed(one)(*j) for j in jobs)
    cells = pd.DataFrame([r for rs in res for r in rs])
    cells.to_csv(out / "hd_cells.csv", index=False)
    piv = cells.pivot_table(index=["dataset", "resample"], columns="model", values="test_acc")
    ratio = 1.0 / (a.folds - 1)
    st = []
    for ref in ("rbf_full", "rbf_red"):
        for m in [c for c in piv.columns if c != ref]:
            dd = (piv[m] - piv[ref]).unstack("dataset")
            st.append(dict(model=m, reference=ref, dataset="POOLED", **corrected(dd.mean(axis=1).values, 1.0, ratio)))
            for ds in dd.columns:
                st.append(dict(model=m, reference=ref, dataset=ds, **corrected(dd[ds].values, 1.0, ratio)))
    st = pd.DataFrame(st)
    st.to_csv(out / "hd_paired.csv", index=False)
    pooled = st[st.dataset == "POOLED"][["model", "reference", "mean", "lo", "hi", "equivalent_95ci"]].round(4)
    cost = pd.DataFrame(costs).pivot_table(index=["dataset", "d"], columns="kernel", values="twoq_loading")
    lines = [f"Higher-dimensional task: all features ({len(set(cells.dataset))} datasets, {a.folds}-fold x {a.repeats}; "
             f"time {time.time() - t0:.0f}s)", "", "MEAN TEST ACCURACY", cells.groupby("model").test_acc.mean().round(4).to_string(), "",
             f"POOLED PAIRED DIFFERENCES (corrected resampled t, 95% interval, margin {DELTA})", pooled.to_string(index=False), "",
             "PER DATASET, MEAN ACCURACY", cells.groupby(["dataset", "model"]).test_acc.mean().unstack().round(4).to_string(), "",
             "TWO-QUBIT GATES OF ONE LOADING CIRCUIT (formula; IQP/ZZ before routing)", cost.to_string()]
    (out / "hd_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
