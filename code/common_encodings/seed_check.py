"""Does the main result depend on which 500 points were subsampled?

PRE-SPECIFIED DESIGN (fixed on 2026-11-12, before any result of this script was seen; written to seed_design.txt)
Motivation: six of the 16 main-study datasets have more than 500 points (breast cancer, banknote, pima, blood, ILPD,
spambase) and are reduced to 500 by one stratified subsample drawn with seed 2026.  This script redraws that subsample
with seeds 2027, 2028 and 2029 and reruns the main study on those six datasets exactly as multi_dataset_study.py does
(same preprocessing, n = min(d, 4), shared grid, inner 3-fold CV, tie rule, 20 resamples from the same split seed);
the other ten datasets use all their points and are taken unchanged from the main study (mds_cells.csv).
Endpoints, for every seed (including 2026 from the main study): the pooled paired accuracy difference of each quantum
kernel to the tuned RBF kernel over the 16 datasets (corrected resampled t, 95% interval, margin 0.02), and the same
pooled over the six resubsampled datasets only.  Nothing else in the study is changed; the result is reported whatever
it is.

AMENDMENT (2026-11-12, before any full result was seen): the first full run stalled because the classical LINEAR
kernel, which none of the endpoints uses, did not converge in libsvm on one new banknote subsample (C = 100).  The rerun
therefore evaluates only the models the endpoints need (the six quantum kernels, the amplitude kernel and the tuned RBF
kernel), with the code of multi_dataset_study.evaluate_split for exactly those models; results are identical to it.

Outputs (--out): seed_cells.csv, seed_paired.csv, seed_report.txt, seed_design.txt
Usage:  python common_encodings/seed_check.py --results results_v2 --out results_seeds --n-jobs 10
        python common_encodings/seed_check.py --results results_v2 --out results_seeds_test --quick
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
import time
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from datasets_cv import load_full, resamples
from extended_study import DELTA, corrected
from gram_spread import tie_rule
import numpy as np

from datasets_cv import BASE_SEED, preprocess
from extended_study import S_WIDE
from gram_spread import tune
from multi_dataset_study import scores
from qkcommon import KINDS, bloch, fidelity_gram, projected_gamma, projected_gram, states

BIG = ["breast_cancer", "banknote", "pima", "blood", "ilpd", "spambase"]
SEEDS = [2027, 2028, 2029]
QK = ["angle/fidelity", "angle/projected", "iqp/fidelity", "iqp/projected", "zz/fidelity", "zz/projected",
      "amplitude/fidelity"]


def endpoint_models(name, ri, Xtr_raw, Xte_raw, ytr, yte):
    """The models the endpoints need, computed exactly as in multi_dataset_study.evaluate_split."""
    Xtr, Xte = preprocess(Xtr_raw, Xte_raw)
    n = Xtr.shape[1]
    ntr = len(ytr)
    X = np.vstack([Xtr, Xte])
    seed = BASE_SEED + ri
    rows = []

    def rec(kernel, K, s, C):
        acc, bacc, f1 = scores(K, ytr, yte, ntr, C)
        rows.append(dict(dataset=name, resample=ri, kernel=kernel, s_star=s, C_star=C,
                         test_acc=acc, test_bacc=bacc, test_f1=f1, n_qubits=n))

    for kind in KINDS:
        Kf, Kp = {}, {}
        for s in S_WIDE:
            psi = states(X, s, kind, n)
            Kf[s] = fidelity_gram(psi, psi)
            F = bloch(psi, n).reshape(len(X), -1)
            Kp[s] = projected_gram(F, F, projected_gamma(F[:ntr]))
        for cons, Kd in (("fidelity", Kf), ("projected", Kp)):
            _, s, C = tune(Kd, ytr, ntr, seed)
            rec(f"{kind}/{cons}", Kd[s], s, C)
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    Kr = {s: np.exp(-(s ** 2) * d2) for s in S_WIDE}
    _, s, C = tune(Kr, ytr, ntr, seed)
    rec("classical/rbf", Kr[s], s, C)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    G = Xn @ Xn.T
    _, _, C = tune({"amp": G ** 2}, ytr, ntr, seed)
    rec("amplitude/fidelity", G ** 2, np.nan, C)
    return rows


def job(seed, name, ri, Xtr, Xte, ytr, yte):
    rows = endpoint_models(name, ri, Xtr, Xte, ytr, yte)
    for r in rows:
        r["subsample_seed"] = seed
    return rows


def pooled(cells, ratio):
    piv = cells.pivot_table(index=["dataset", "resample"], columns="kernel", values="test_acc")
    out = []
    for k in QK:
        d = (piv[k] - piv["classical/rbf"]).unstack("dataset")
        out.append(dict(kernel=k, datasets=d.shape[1], **corrected(d.mean(axis=1).values, 1.0, ratio)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_v2", help="folder with the main-study mds_cells.csv")
    ap.add_argument("--out", default="results_seeds")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds, big, folds, repeats = SEEDS, BIG, 10, 2
    if a.quick:
        seeds, big, folds, repeats = SEEDS[:1], BIG[:2], 3, 1
    (out / "seed_design.txt").write_text(__doc__.split("Outputs")[0] + f"\nRUN: tie rule = {tie_rule()}, seeds = {seeds}, "
                                         f"datasets = {big}, {folds}-fold x {repeats}\n")
    jobs = []
    for seed in seeds:
        for name in big:
            X, y, _ = load_full(name, 500, a.cache, a.csv_dir, subsample_seed=seed)
            for ri, (tr, te) in enumerate(resamples(y, folds, repeats)):
                jobs.append((seed, name, ri, X[tr], X[te], y[tr], y[te]))
    print(f"{len(jobs)} jobs, tie rule {tie_rule()}")
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5 if a.n_jobs != 1 else 0)(delayed(job)(*j) for j in jobs)
    new = pd.DataFrame([r for rs in res for r in rs])
    new.to_csv(out / "seed_cells.csv", index=False)
    main_cells = pd.read_csv(Path(a.results) / "mds_cells.csv")
    main_cells = main_cells[main_cells.kernel.isin(QK + ["classical/rbf"])]
    ratio = 1.0 / (folds - 1)
    rows = []
    for seed in [2026] + seeds:
        if seed == 2026:
            all16 = main_cells
        else:
            all16 = pd.concat([main_cells[~main_cells.dataset.isin(big)], new[new.subsample_seed == seed]], ignore_index=True)
        six = all16[all16.dataset.isin(big)]
        for scope, c in (("all 16", all16), ("six resubsampled", six)):
            for r in pooled(c, ratio):
                rows.append(dict(seed=seed, scope=scope, **r))
    st = pd.DataFrame(rows)
    st.to_csv(out / "seed_paired.csv", index=False)
    lines = [f"Subsampling seeds ({len(big)} datasets x {len(seeds)} new seeds; time {time.time() - t0:.0f}s)", "",
             f"POOLED DIFFERENCE TO THE TUNED RBF KERNEL (corrected resampled t, 95% interval, margin {DELTA})",
             st[["seed", "scope", "kernel", "datasets", "mean", "lo", "hi", "equivalent_95ci"]].round(4).to_string(index=False)]
    (out / "seed_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
