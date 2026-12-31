"""Bandwidth tuning on shot-noisy kernels: does tuning under finite shots change the accuracy-preserving picture?

PRE-SPECIFIED DESIGN (fixed on 2026-11-12, before any result of this script was seen; written to noisy_tuning_design.txt)
Motivation: in shots_device_study.py the bandwidth s and C are tuned on exact kernels and only the chosen Gram matrix is
then sampled with N shots, which treats tuning and shot noise as independent.  On a device the tuning itself sees noisy
kernels.  This script tunes on noisy kernels.
Data and splits: those of the finite-shot study (moons, circles, breast cancer, iris, wine, digits 3/8; first 10 of the
20 main-study resamples; preprocessing of the main study, n = min(d, 4)).
For every kernel (angle, IQP, ZZ; fidelity and projected) and N in {1000, 10000, 50000} shots per circuit:
  1. for every bandwidth s on the shared 12-point grid, sample the training and test blocks of the Gram matrix with N
     shots per circuit, as in shots_device_study.py (fidelity: binomial estimate of each entry, negative eigenvalues of
     the training block clipped to zero; projected: binomial estimate of each Pauli expectation, beta = 1/(3n Var(F))
     from the NOISY training features, Gaussian kernel);
  2. noisy_tuned: tune (s, C) on the noisy training blocks with the same inner 3-fold CV and tie rule; test on the noisy
     test block at the chosen s;
  3. exact_tuned_sampled: (s, C) tuned on exact kernels, tested on the same noisy blocks at that s (the protocol of
     the finite-shot study);
  exact: (s, C) tuned and tested on exact kernels.  rbf: tuned RBF kernel on the same splits (reference).
Endpoints (pooled over datasets, corrected resampled t, 95% interval, margin 0.02), per kernel and N:
  noisy_tuned - exact_tuned_sampled, noisy_tuned - exact, noisy_tuned - rbf (equivalent if the interval lies within
  +/- 0.02); and the share of cells in which the noisy search chose a different bandwidth than the exact one.
Nothing else in the study is changed; the result is reported whatever it is.

Outputs (--out): nt_cells.csv, nt_paired.csv, nt_report.txt, noisy_tuning_design.txt
Usage:  python common_encodings/noisy_tuning_check.py --out results_noisy_tuning --n-jobs 10
        python common_encodings/noisy_tuning_check.py --out results_noisy_tuning_test --quick
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from datasets_cv import BASE_SEED, preprocess
from extended_study import DELTA, S_WIDE, corrected
from gram_spread import tie_rule, tune
from qkcommon import KINDS, bloch, fidelity_gram, projected_gamma, projected_gram, states
from shots_device_study import SHOT_DATASETS, FOLDS, acc_of, get_splits, psd_clip, sym_from_triu

SHOTS = [1000, 10000, 50000]


def one(name, ri, Xtr_raw, Xte_raw, ytr, yte, shots=None):
    shots = shots or SHOTS
    Xtr, Xte = preprocess(Xtr_raw, Xte_raw)
    n = Xtr.shape[1]
    ntr = len(ytr)
    X = np.vstack([Xtr, Xte])
    seed = BASE_SEED + ri
    rng = np.random.default_rng(seed + 7331)
    rows = []

    def fit(Kd, label, kernel, N, s_exact=None):
        _, s, C = tune(Kd, ytr, ntr, seed)
        K = Kd[s]
        rows.append(dict(dataset=name, resample=ri, kernel=kernel, shots=N, model=label, s=s, C=C,
                         same_s=(None if s_exact is None else bool(s == s_exact)),
                         test_acc=acc_of(K[:ntr, :ntr], K[ntr:, :ntr], C, ytr, yte)))
        return s, C

    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    fit({s: np.exp(-(s ** 2) * d2) for s in S_WIDE}, "rbf", "rbf", 0)
    for kind in KINDS:
        Kf, Fd = {}, {}
        for s in S_WIDE:
            psi = states(X, s, kind, n)
            Kf[s] = fidelity_gram(psi, psi)
            Fd[s] = bloch(psi, n).reshape(len(X), -1)
        Kp = {s: projected_gram(Fd[s], Fd[s], projected_gamma(Fd[s][:ntr])) for s in S_WIDE}
        for cons, Kd in (("fidelity", Kf), ("projected", Kp)):
            kname = f"{kind}/{cons}"
            s0, C0 = fit(Kd, "exact", kname, 0)
            for N in shots:
                noisy = {}
                for s in S_WIDE:
                    if cons == "fidelity":
                        K = Kd[s]
                        Ktr = psd_clip(sym_from_triu(ntr, rng.binomial(N, np.clip(K[:ntr, :ntr][np.triu_indices(ntr, 1)], 0, 1)) / N))
                        Kte = rng.binomial(N, np.clip(K[ntr:, :ntr], 0, 1)) / N
                        Kn = np.zeros_like(K)
                        Kn[:ntr, :ntr], Kn[ntr:, :ntr] = Ktr, Kte
                    else:
                        Fh = 2.0 * rng.binomial(N, np.clip((1 + Fd[s]) / 2, 0, 1)) / N - 1.0
                        Kn = projected_gram(Fh, Fh, projected_gamma(Fh[:ntr]))
                    noisy[s] = Kn
                fit(noisy, "noisy_tuned", kname, N, s_exact=s0)
                K = noisy[s0]
                rows.append(dict(dataset=name, resample=ri, kernel=kname, shots=N, model="exact_tuned_sampled", s=s0, C=C0,
                                 same_s=None, test_acc=acc_of(K[:ntr, :ntr], K[ntr:, :ntr], C0, ytr, yte)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_noisy_tuning")
    ap.add_argument("--R", type=int, default=10, help="resamples per dataset (first R of the 20 main-study resamples)")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    datasets, shots = SHOT_DATASETS, SHOTS
    if a.quick:
        datasets, a.R, shots = SHOT_DATASETS[:2], 2, [1000]
    (out / "noisy_tuning_design.txt").write_text(__doc__.split("Outputs")[0] + f"\nRUN: tie rule = {tie_rule()}, grid = {S_WIDE}, "
                                                 f"datasets = {datasets}, R = {a.R}, shots = {shots}\n")
    jobs = [j for d in datasets for j in get_splits(d, a.R)]
    print(f"{len(jobs)} jobs, tie rule {tie_rule()}")
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5 if a.n_jobs != 1 else 0)(delayed(one)(*j, shots=shots) for j in jobs)
    cells = pd.DataFrame([r for rs in res for r in rs])
    cells.to_csv(out / "nt_cells.csv", index=False)
    ratio = 1.0 / (FOLDS - 1)
    base = cells[cells.model.isin(["exact", "rbf"])].pivot_table(index=["dataset", "resample"], columns="kernel", values="test_acc")
    st = []
    for (k, N), g in cells[cells.shots > 0].groupby(["kernel", "shots"]):
        p = g.pivot_table(index=["dataset", "resample"], columns="model", values="test_acc")
        p["exact"], p["rbf"] = base[k], base["rbf"]
        for ref in ("exact_tuned_sampled", "exact", "rbf"):
            d = (p["noisy_tuned"] - p[ref]).unstack("dataset")
            st.append(dict(kernel=k, shots=N, contrast=f"noisy_tuned - {ref}", **corrected(d.mean(axis=1).values, 1.0, ratio)))
        d = (p["exact_tuned_sampled"] - p["rbf"]).unstack("dataset")
        st.append(dict(kernel=k, shots=N, contrast="exact_tuned_sampled - rbf", **corrected(d.mean(axis=1).values, 1.0, ratio)))
        st.append(dict(kernel=k, shots=N, contrast="share of cells with a different s",
                       mean=float(1 - g[g.model == "noisy_tuned"].same_s.astype(bool).mean())))
    st = pd.DataFrame(st)
    st.to_csv(out / "nt_paired.csv", index=False)
    lines = [f"Bandwidth tuning on shot-noisy kernels ({len(datasets)} datasets x {a.R} resamples, N in {shots}; "
             f"time {time.time() - t0:.0f}s)", "", f"POOLED (corrected resampled t, 95% interval, margin {DELTA})",
             st.round(4).to_string(index=False)]
    (out / "nt_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
