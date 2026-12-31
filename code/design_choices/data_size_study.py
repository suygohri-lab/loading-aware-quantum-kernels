"""Lever 1: more training data at a fixed loading budget, via the Nystrom approximation.

Question: the main study caps every dataset at 500 points, because an exact fidelity kernel needs about N^2/2
circuits.  At the SAME number of loading circuits, is it better to build an exact kernel on few points or a Nystrom
kernel (m landmark points) on many points?  And how far does more data move the quantum and the classical kernel?

PRE-SPECIFIED DESIGN (written to ds_design.txt at the start of every run, before any result is computed)
------------------------------------------------------------------------------------------------------
Datasets: those with more than 500 points: spambase (4601), banknote (1372), pima (768), blood (748), ilpd (583),
  breast_cancer (569).  No 500-point cap here.
Splits: R = 5 repetitions (--repeats); in each, a stratified test set of 20% of the dataset (at most 500 points) and,
  from the rest, nested stratified training subsets of size N in {100, 200, 400, 800, 1600, 3200} (sizes larger than
  the available pool are skipped; the largest available pool is always added).
Features: standardise, PCA to 4 components, per-component min-max to [0, pi] (main-study convention), fitted on the
  training subset only.  Quantum encoding: angle fidelity kernel, 4 qubits (qkcommon.py).
Models at each N (all tuned on the bandwidth grid S_WIDE x C grid, inner 3-fold CV, tie rule QK_TIE):
  q_exact      exact quantum kernel on all N training points
  q_nys_m      Nystrom quantum kernel, m in {25, 50, 100, 200} landmarks (m < N), drawn stratified at random from
               the training subset; K ~ K_nm K_mm^+ K_mn, used as a precomputed SVM kernel
  rbf_exact    exact RBF on the same 4 features (classical reference; no loading cost)
Loading cost (fidelity circuits; shots and gates per circuit are the same for every quantum model here):
  exact   : |grid| * N(N-1)/2 (training block at every bandwidth) + N_test * N (test block, chosen bandwidth)
  Nystrom : |grid| * (N*m - m(m+1)/2) + N_test * m
Endpoints:
  (a) learning curves: accuracy against N for q_exact, best q_nys_m and rbf_exact;
  (b) matched budget: for each exact model q_exact(N0), the most accurate Nystrom model with N > N0 whose circuit
      count does not exceed that of q_exact(N0); paired difference over repetitions (and datasets, pooled), with the
      corrected resampled t (ratio n_test/n_train of the split);
  (c) q_exact - rbf_exact at every N (does the quantum-classical gap change with more data?).
Outputs (--out): ds_design.txt, ds_cells.csv, ds_matched.csv, ds_report.txt, ds_curves.png/.pdf
Usage: python design_choices/data_size_study.py --selftest | --out results_datasize --n-jobs 8 [--quick]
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
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from datasets_cv import BASE_SEED, DatasetSkip, load_full
from extended_study import S_WIDE, corrected
from gram_spread import tie_rule
from qkcommon import C_GRID, fidelity_gram
from qkcommon import states as qk_states

DATASETS = ["spambase", "banknote", "pima", "blood", "ilpd", "breast_cancer"]
SIZES = [100, 200, 400, 800, 1600, 3200]
LANDMARKS = [25, 50, 100, 200]


# --------------------------------------------------------------------------------------------- helpers
def prep(Xtr, Xte, seed):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if Xtr.shape[1] > 4:
        p = PCA(n_components=4, random_state=seed).fit(Xtr)
        Xtr, Xte = p.transform(Xtr), p.transform(Xte)
    mm = MinMaxScaler(feature_range=(0.0, np.pi)).fit(Xtr)
    return mm.transform(Xtr), mm.transform(Xte)


def nystrom_gram(Kxm, Kmm, eps=1e-10):
    """K ~ Kxm Kmm^+ Kxm^T via an eigen-decomposition of the landmark block."""
    w, V = np.linalg.eigh((Kmm + Kmm.T) / 2)
    keep = w > eps * w.max()
    F = Kxm @ (V[:, keep] / np.sqrt(w[keep]))
    return F @ F.T


def _cv_score(clf, K, y):
    """Inner-CV score: balanced accuracy when QK_METRIC=bacc (as gram_spread.tune), else plain accuracy."""
    from gram_spread import tune_metric
    if tune_metric() == "bacc":
        return float(balanced_accuracy_score(y, clf.predict(K)))
    return float(clf.score(K, y))


def stream_tune(build, ytr, ntr, seed, tie):
    """Same selection as gram_spread.tune (3-fold CV over grid x C; tie rule), but builds one Gram at a time."""
    folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(np.zeros(ntr), ytr))
    cands = []
    for i_s, s in enumerate(S_WIDE):
        Ktr = build(s)[:ntr, :ntr]
        for i_c, C in enumerate(C_GRID):
            acc = [_cv_score(SVC(kernel="precomputed", C=C).fit(Ktr[np.ix_(tr, tr)], ytr[tr]), Ktr[np.ix_(va, tr)],
                             ytr[va]) for tr, va in folds]
            cands.append((float(np.mean(acc)), i_s, i_c, s, C))
    top = max(c[0] for c in cands)
    ties = [c for c in cands if c[0] >= top - 1e-12]
    if tie == "first":
        m, _, _, s, C = ties[0]
    else:
        ms, mc = (len(S_WIDE) - 1) / 2.0, (len(C_GRID) - 1) / 2.0
        m, _, _, s, C = min(ties, key=lambda c: (abs(c[1] - ms) + abs(c[2] - mc), c[1], c[2]))
    return m, s, C


def circuits_exact(N, nte):
    return len(S_WIDE) * N * (N - 1) // 2 + nte * N


def circuits_nys(N, m, nte):
    return len(S_WIDE) * (N * m - m * (m + 1) // 2) + nte * m


# --------------------------------------------------------------------------------------------- one repetition
def evaluate(name, rep, X, y, tie):
    seed = BASE_SEED + 1000 * rep
    nte = min(500, int(round(0.2 * len(y))))
    idx = np.arange(len(y))
    pool, te = train_test_split(idx, test_size=nte, stratify=y, random_state=seed)
    sizes = [n for n in SIZES if n < len(pool)] + [len(pool)]
    sizes = sorted(set(sizes))
    rng = np.random.default_rng(seed)
    order = []  # nested subsets: a stratified permutation of the pool
    for c in np.unique(y[pool]):
        pc = pool[y[pool] == c]
        order.append(rng.permutation(pc))
    # interleave classes proportionally so that every prefix is (approximately) stratified
    frac = [len(o) / len(pool) for o in order]
    pos = [0] * len(order)
    perm = []
    for t in range(len(pool)):
        j = int(np.argmin([(pos[k] + 1) / (frac[k] * len(pool) + 1e-12) for k in range(len(order))]))
        while pos[j] >= len(order[j]):
            j = (j + 1) % len(order)
        perm.append(order[j][pos[j]])
        pos[j] += 1
    perm = np.array(perm)
    rows = []
    for N in sizes:
        tr = perm[:N]
        ytr, yte = y[tr], y[te]
        Xtr, Xte = prep(X[tr], X[te], seed)
        Xall = np.vstack([Xtr, Xte])
        ntr = len(tr)

        def fit_eval(model, build, m, circuits):
            cv, s, C = stream_tune(build, ytr, ntr, seed, tie)
            Kmat = build(s)
            pred = SVC(kernel="precomputed", C=C).fit(Kmat[:ntr, :ntr], ytr).predict(Kmat[ntr:, :ntr])
            rows.append(dict(dataset=name, rep=rep, N=N, n_test=nte, model=model, landmarks=m, circuits=circuits,
                             s_star=s, C_star=C, cv_acc=cv, test_acc=float((pred == yte).mean()),
                             test_bacc=float(balanced_accuracy_score(yte, pred))))

        def q_exact(s):
            P = qk_states(Xall, s, "angle", 4)
            return fidelity_gram(P, P)

        fit_eval("q_exact", q_exact, N, circuits_exact(N, nte))
        D = ((Xall[:, None, :] - Xall[None, :, :]) ** 2).sum(-1)
        fit_eval("rbf_exact", lambda s: np.exp(-s * s * D), N, 0)
        for m in LANDMARKS:
            if m >= N:
                continue
            lm_rel = train_test_split(np.arange(ntr), train_size=m, stratify=ytr, random_state=seed + m)[0]

            def q_nys(s, lm_rel=lm_rel):
                P = qk_states(Xall, s, "angle", 4)
                Kxm = fidelity_gram(P, P[lm_rel])
                return nystrom_gram(Kxm, Kxm[lm_rel])

            fit_eval(f"q_nys_{m}", q_nys, m, circuits_nys(N, m, nte))
    return rows


# --------------------------------------------------------------------------------------------- report
def matched(cells):
    """For each exact model (dataset, rep, N0): the best Nystrom model with N > N0 and circuits <= exact circuits."""
    out = []
    for (ds, rep), g in cells.groupby(["dataset", "rep"]):
        ex = g[g.model == "q_exact"]
        ny = g[g.model.str.startswith("q_nys")]
        for r in ex.itertuples():
            cand = ny[(ny.N > r.N) & (ny.circuits <= r.circuits)]
            if cand.empty:
                continue
            best = cand.sort_values(["cv_acc", "N"], ascending=[False, False]).iloc[0]  # chosen by CV, not test
            out.append(dict(dataset=ds, rep=rep, N_exact=r.N, circuits_exact=r.circuits, acc_exact=r.test_acc,
                            N_nys=best.N, m=best.landmarks, circuits_nys=best.circuits, acc_nys=best.test_acc,
                            diff=best.test_acc - r.test_acc))
    return pd.DataFrame(out)


def write_report(cells, out, elapsed):
    mt = matched(cells)
    mt.to_csv(out / "ds_matched.csv", index=False)
    lines = []
    for N0, g in mt.groupby("N_exact"):
        d = g.groupby("rep")["diff"].mean()
        ratio = float((g.circuits_exact * 0 + 1).mean())  # placeholder for readability
        r = corrected(d.values, 1.0, 0.25) if len(d) > 1 else dict(mean=d.mean(), lo=np.nan, hi=np.nan, p=np.nan)
        lines.append(dict(N_exact=N0, n_datasets=g.dataset.nunique(), mean_acc_exact=g.acc_exact.mean(),
                          mean_acc_nys=g.acc_nys.mean(), mean_N_nys=g.N_nys.mean(), mean=r["mean"], lo=r["lo"],
                          hi=r["hi"], p=r["p"]))
    mtab = pd.DataFrame(lines)
    curve = cells.groupby(["dataset", "N", "model"]).agg(acc=("test_acc", "mean"),
                                                         circuits=("circuits", "mean")).reset_index()
    best_nys = cells[cells.model.str.startswith("q_nys")].groupby(["dataset", "rep", "N"]).apply(
        lambda g: g.sort_values("cv_acc", ascending=False).iloc[0].test_acc).rename("q_nys_best").reset_index()
    piv = cells[cells.model.isin(["q_exact", "rbf_exact"])].pivot_table(index=["dataset", "rep", "N"],
                                                                        columns="model", values="test_acc")
    piv = piv.join(best_nys.set_index(["dataset", "rep", "N"]))
    lc = piv.groupby(["dataset", "N"]).mean()
    qr = (piv["q_exact"] - piv["rbf_exact"]).groupby(["dataset", "N"]).mean().rename("q_exact_minus_rbf")
    with open(out / "ds_report.txt", "w") as f:
        f.write(f"Data-size / Nystrom study (angle fidelity, 4 qubits). tie rule = {tie_rule()}, grid = {S_WIDE}\n")
        f.write(f"datasets: {', '.join(sorted(cells.dataset.unique()))}; repetitions: "
                f"{cells.rep.nunique()}; run time {elapsed / 60:.1f} min\n\n")
        f.write("MATCHED LOADING BUDGET: best Nystrom model (chosen by inner CV) with MORE points and NO MORE circuits\n"
                "than the exact kernel on N_exact points; diff = Nystrom - exact (pooled over datasets per "
                "repetition; corrected t)\n")
        f.write(mtab.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write("LEARNING CURVES (mean test accuracy over repetitions)\n")
        f.write(lc.join(qr).to_string(float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write("ALL MODELS: accuracy and loading circuits\n")
        f.write(curve.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n")
    return curve


def make_figure(curve, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ds = sorted(curve.dataset.unique())
    fig, axes = plt.subplots(1, len(ds), figsize=(3.0 * len(ds), 3.0), dpi=150, squeeze=False)
    for ax, d in zip(axes[0], ds):
        g = curve[curve.dataset == d]
        ex = g[g.model == "q_exact"].sort_values("circuits")
        ax.plot(ex.circuits, ex.acc, "o-", color="#d62728", label="exact quantum kernel")
        for m, col in zip(LANDMARKS, ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]):
            ny = g[g.model == f"q_nys_{m}"].sort_values("circuits")
            if len(ny):
                ax.plot(ny.circuits, ny.acc, "s-", color=col, ms=3, label=f"Nystrom m={m}")
        rb = g[g.model == "rbf_exact"]
        ax.axhline(rb.acc.max(), color="#7f7f7f", ls="--", lw=0.8, label="RBF, most data")
        ax.set_xscale("log")
        ax.set_title(d, fontsize=8)
        ax.set_xlabel("Loading circuits", fontsize=7)
        ax.tick_params(labelsize=6)
    axes[0][0].set_ylabel("Test accuracy", fontsize=7)
    axes[0][0].legend(fontsize=5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "ds_curves.png")
    fig.savefig(out / "ds_curves.pdf")
    plt.close(fig)


def selftest():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, np.pi, (60, 4))
    P = qk_states(X, 0.7, "angle", 4)
    K = fidelity_gram(P, P)
    lm = np.arange(60)
    ok = np.abs(nystrom_gram(K[:, lm], K[np.ix_(lm, lm)]) - K).max() < 1e-6
    if not ok:
        print("FAIL Nystrom with all points as landmarks should reproduce K")
    lm = np.arange(20)
    Kn = nystrom_gram(K[:, lm], K[np.ix_(lm, lm)])
    if np.abs(Kn[np.ix_(lm, lm)] - K[np.ix_(lm, lm)]).max() > 1e-6:
        ok = False
        print("FAIL Nystrom must be exact on the landmark block")
    if circuits_nys(100, 100, 0) != len(S_WIDE) * (100 * 100 - 100 * 101 // 2):
        ok = False
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_datasize")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    global SIZES, LANDMARKS
    names = a.datasets or (["breast_cancer"] if a.quick else DATASETS)
    reps = 1 if a.quick else a.repeats
    if a.quick:
        SIZES, LANDMARKS = [100, 200], [25, 50]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ds_design.txt").write_text(__doc__.split("Outputs")[0] + f"\nRUN: datasets = {names}, repetitions = "
                                       f"{reps}, sizes = {SIZES}, landmarks = {LANDMARKS}, tie rule = {tie_rule()}, "
                                       f"grid = {S_WIDE}\n")
    jobs = []
    for name in names:
        try:
            X, y, _ = load_full(name, cap=10 ** 9, cache=a.cache, csv_dir=a.csv_dir)
        except DatasetSkip as e:
            print(f"skip {name}: {e}")
            continue
        jobs += [(name, r, X, y, tie_rule()) for r in range(reps)]
    print(f"{len(jobs)} jobs (dataset x repetition); tie rule {tie_rule()}; grid {S_WIDE}", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(evaluate)(*j) for j in jobs)
    elapsed = time.time() - t0
    cells = pd.DataFrame([r for rows in res for r in rows])
    cells.to_csv(out / "ds_cells.csv", index=False)
    curve = write_report(cells, out, elapsed)
    make_figure(curve, out)
    print(f"done in {elapsed / 60:.1f} min -> {out / 'ds_report.txt'}")


if __name__ == "__main__":
    main()
