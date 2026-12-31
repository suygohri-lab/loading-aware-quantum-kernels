"""Loading-aware design of quantum kernel classifiers as a multi-objective optimization problem.

Decision variables x (the levers the lever audit found to matter):
  reduction r in {pca, pls};  circuit G(n, B) in {(4,1), (4,2), (8,1), (8,2), (12,1)} (k = 2nB features);
  landmarks m in {50, 100, 200, full} (Nystroem; full = exact kernel);  bandwidth s and SVM C (inner grid).
Fixed by the lever audit (no accuracy effect, lowest cost): CZ chain entanglement; one common min-max scaling.
Objectives:  f1(x) = inner-CV BALANCED accuracy (maximise; robust to class imbalance, e.g. ilpd, pima);  f2(x) = loading cost (minimise) = number of fidelity circuits
  needed to train (all bandwidths of the grid) and to predict, times the gates in one fidelity circuit
  (two embeddings: 4nB data rotations + (2B-1)(n-1) CZ each).  Two-qubit-gate executions and circuit counts are
  reported too.  Shots per circuit are taken as equal for every x and leave the ranking unchanged.

PRE-SPECIFIED DESIGN (written to ps_design.txt at the start of every run, before any result is computed)
------------------------------------------------------------------------------------------------------
Datasets: pima, ilpd, wine, breast_cancer, ionosphere, sonar, spambase, digits17, digits38, digits49.
Outer loop: datasets_cv.py (cap 500, repeated stratified 10-fold x 2 = 20 resamples).  Everything below happens on
  the outer training part only (nested); the outer test part is used once, to score the selected designs.
Every design x whose k fits the dataset (k <= number of features) is evaluated (inner 3-fold CV over the s x C
  grid scored by balanced accuracy, tie rule QK_TIE) and scored on the outer test part.  Landmarks: a seeded random subset of the training part.
Selection rules (applied per outer resample, using inner-CV balanced accuracy only; same for quantum and RBF):
  q_best   design with the highest inner-CV accuracy (ties -> lower cost)
  q_knee   cheapest design whose inner-CV accuracy is within EPS = 0.01 of q_best   (epsilon-constraint)
  q_sh     successive halving: rung 0 scores every circuit structure (r, n, B) on a stratified subsample of
           N0 = 150 training points; the better half (by rung-0 CV) goes on to rung 1 (full training part, all
           landmark settings); q_best rule among the survivors.  Its search cost (circuits it would need) is
           compared with the exhaustive search.
  q_default  the main study's hand-picked design: angle encoding on 4 PCA features (per-component min-max), exact.
Classical search with the same budget: RBF over r x k in {8, 16, 24, 32} x m in {50, 100, 200, full}, plus RBF on
  all features; rbf_best = highest inner-CV accuracy.  rbf_pca4 = RBF on 4 PCA features (main-study baseline).
Endpoints (pooled over datasets per resample; corrected resampled t, ratio 1/9; margin 0.02):
  primary   q_best - q_default          (what the optimization gains over the hand-picked design)
            q_knee - q_best             (same accuracy at lower cost?)  + median cost ratio q_knee / q_best
            q_best - rbf_best           (optimised quantum vs optimised classical)
  secondary q_knee - rbf_best; q_sh - q_best + share of search circuits saved; rbf_best - rbf_pca4;
            same comparisons for balanced accuracy (= macro recall), macro precision, macro F1 and ROC AUC;
            how often each design is selected; Pareto front of mean test accuracy vs loading cost.
Outputs (--out): ps_design.txt, ps_cells.csv, ps_selected.csv, ps_paired.csv, ps_report.txt, ps_pareto.png/.pdf
Usage: python design_search/pareto_search.py --selftest | --out results_pareto --n-jobs 8 [--quick]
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
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from datasets_cv import BASE_SEED, DatasetSkip, load_full, resamples
from extended_study import S_WIDE, corrected
from gram_spread import tie_rule
from qkcommon import C_GRID
from sklearn.model_selection import StratifiedKFold
from pls_reupload_study import reduce
from qkcommon import fidelity_gram
from qkcommon import states as qk_states
from reupload_scaling_study import reupload_states

DATASETS = ["pima", "ilpd", "wine", "breast_cancer", "ionosphere", "sonar", "spambase",
            "digits17", "digits38", "digits49"]
STRUCTS = [(4, 1), (4, 2), (8, 1), (8, 2), (12, 1)]
import os as _os
# Leak fix (pre-submission review, 23 Dec 2026): PLS is fitted on the whole outer training part before the inner CV
# splits it, so its labels leak into model selection.  QK_METHODS=pca restricts the search to the unsupervised
# reduction.  QK_NOCZ_ONLY=1 computes only the circuits without CZ gates (product states, zero two-qubit gates), to be
# merged with earlier cells by --reselect.  QK_COST=2q ranks cost by two-qubit-gate executions (ties: all gates).
METHODS = [m.strip() for m in _os.environ.get("QK_METHODS", "pca,pls").split(",") if m.strip()]
NOCZ_ONLY = _os.environ.get("QK_NOCZ_ONLY", "0").strip() == "1"
# Option 2 (keeps the pre-specified design space): supervised reductions are refitted inside every inner fold.
# QK_RECOMPUTE=pls computes only what the leak or the new no-CZ circuits change (designs of the methods listed, no-CZ
# designs of every method, RBF designs of the methods listed); --reselect merges them with the saved clean cells.
RECOMPUTE = [m.strip() for m in _os.environ.get("QK_RECOMPUTE", "").split(",") if m.strip()]
ADD_NOCZ = _os.environ.get("QK_ADD_NOCZ", "0").strip() == "1" or NOCZ_ONLY
SUPERVISED = {"pls"}
PARTIAL = bool(RECOMPUTE) or NOCZ_ONLY
COST_KEY = _os.environ.get("QK_COST", "all").strip().lower()
if COST_KEY not in ("all", "2q"):
    raise ValueError("QK_COST must be 'all' or '2q'")


def is_nocz(design):
    return str(design).endswith("_nocz")


# QK_DROP_NOCZ=1: --reselect leaves out the circuits without CZ gates (the v9 design space, leak fix only)
DROP_NOCZ = _os.environ.get("QK_DROP_NOCZ", "0").strip() == "1"
# QK_REFIT_COST=1: --reselect charges supervised (PLS) quantum designs for the circuits that refitting the reduction
# inside every inner fold requires (second referee report, 24 Dec 2026).  See refit_cost().
REFIT_COST = _os.environ.get("QK_REFIT_COST", "0").strip() == "1"


def _fold_sizes(N, k=3):
    return [N // k + (1 if i < N % k else 0) for i in range(k)]


def n_circuits_refit(N, nte, m, n_grid=None):
    """Circuits of a design whose reduction is refitted inside each of the 3 inner folds: every fold has its own
    features, so for every bandwidth each fold needs its own kernel entries (exact: training-training and
    validation-training block of that fold; Nystroem: all N points against the m landmarks).  The final model is then
    refitted on the whole training part at the selected bandwidth (one more training block), and the test points are
    evaluated once, as in n_circuits()."""
    g = len(S_WIDE) if n_grid is None else n_grid
    if m == "full" or m >= N:
        per = sum((N - b) * (N - b - 1) // 2 + b * (N - b) for b in _fold_sizes(N))
        return g * per + N * (N - 1) // 2 + nte * N
    one = N * m - m * (m + 1) // 2
    return g * 3 * one + one + nte * m


def _solve_split(circ_full):
    """(N, nte) of a split from the circuits of its exact-kernel cell (checked against every Nystroem cell)."""
    sols = []
    for N in range(20, 4000):
        base = len(S_WIDE) * N * (N - 1) // 2
        if base > circ_full:
            break
        rest = circ_full - base
        if rest % N == 0 and 0 < rest // N <= N // 5:      # outer test part of a 10-fold split (about N / 9)
            sols.append((N, rest // N))
    return min(sols, key=lambda t: abs(t[1] - t[0] / 9)) if sols else None


def refit_cost(cells, keys=("dataset", "resample")):
    """Recount circuits, cost and cost_2q of the quantum designs that use a supervised reduction."""
    cells = cells.copy()
    q = cells.family == "q"
    sup = q & cells.method.isin(SUPERVISED)
    full = cells[q & (cells.landmarks.astype(str) == "full")]
    split_n = {}
    for kk, g in full.groupby(list(keys)):
        row = g.iloc[0]
        sol = _solve_split(int(row.circuits))
        if sol is None:
            raise ValueError(f"cannot recover N for split {kk}")
        split_n[kk if isinstance(kk, tuple) else (kk,)] = sol
    new = []
    for i, r in cells[sup].iterrows():
        kk = tuple(r[k] for k in keys)
        N, nte = split_n[kk]
        m = "full" if str(r.landmarks) == "full" else int(float(r.landmarks))
        assert int(r.circuits) == n_circuits(N, nte, m), (kk, r.design, r.landmarks)
        c = n_circuits_refit(N, nte, m)
        f = c / r.circuits
        new.append((i, c, r.cost * f, r.cost_2q * f))
    for i, c, a, b in new:
        cells.at[i, "circuits"], cells.at[i, "cost"], cells.at[i, "cost_2q"] = c, a, b
    return cells
LANDMARKS = [50, 100, 200]          # plus "full" (exact kernel)
RBF_K = [8, 16, 24, 32]
EPS = 0.01
N0 = 150


# --------------------------------------------------------------------------------------------- tuning
def tune(Kfull, ytr, ntr, seed):
    """Same as gram_spread.tune (3-fold CV over the s grid x C grid, tie rule QK_TIE), but scored by BALANCED
    accuracy, so that designs which mostly predict the majority class are not preferred on imbalanced data."""
    tie = tie_rule()
    folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(np.zeros(ntr), ytr))
    cands = []
    for i_s, (s, K) in enumerate(Kfull.items()):
        Ktr = K[:ntr, :ntr]
        for i_c, C in enumerate(C_GRID):
            sc = []
            for tr, va in folds:
                clf = SVC(kernel="precomputed", C=C).fit(Ktr[np.ix_(tr, tr)], ytr[tr])
                sc.append(balanced_accuracy_score(ytr[va], clf.predict(Ktr[np.ix_(va, tr)])))
            cands.append((float(np.mean(sc)), i_s, i_c, s, C))
    top = max(c[0] for c in cands)
    ties = [c for c in cands if c[0] >= top - 1e-12]
    if tie == "first":
        m, _, _, s, C = ties[0]
    else:
        ms, mc = (len(Kfull) - 1) / 2.0, (len(C_GRID) - 1) / 2.0
        m, _, _, s, C = min(ties, key=lambda c: (abs(c[1] - ms) + abs(c[2] - mc), c[1], c[2]))
    return m, s, C


# --------------------------------------------------------------------------------------------- cost model
def gates_per_fidelity(n, B):
    """(all gates, two-qubit gates) in one fidelity circuit U(x')^dagger U(x) of G(n, B)."""
    return 2 * (4 * n * B + (2 * B - 1) * (n - 1)), 2 * (2 * B - 1) * (n - 1)


def n_circuits(N, nte, m, n_grid=None):
    """Fidelity circuits to train (every bandwidth of the grid) and to predict (selected bandwidth only)."""
    g = len(S_WIDE) if n_grid is None else n_grid
    if m == "full" or m >= N:
        return g * N * (N - 1) // 2 + nte * N
    return g * (N * m - m * (m + 1) // 2) + nte * m


def nystrom_gram(Kxm, Kmm, eps=1e-10):
    w, V = np.linalg.eigh((Kmm + Kmm.T) / 2)
    keep = w > eps * w.max()
    F = Kxm @ (V[:, keep] / np.sqrt(w[keep]))
    return F @ F.T


def auc(y, dec, classes):
    """ROC AUC from the SVM decision function (binary: class 1 positive; multiclass: mean one-vs-rest AUC)."""
    if len(classes) == 2:
        return float(roc_auc_score(y, dec))
    return float(np.mean([roc_auc_score(y == c, dec[:, j]) for j, c in enumerate(classes)
                          if 0 < (y == c).sum() < len(y)]))


def pareto_mask(acc, cost):
    """True for designs not dominated (higher-or-equal accuracy and lower-or-equal cost, one strictly)."""
    acc, cost = np.asarray(acc, float), np.asarray(cost, float)
    keep = np.ones(len(acc), bool)
    for i in range(len(acc)):
        dom = (acc >= acc[i]) & (cost <= cost[i]) & ((acc > acc[i]) | (cost < cost[i]))
        keep[i] = not dom.any()
    return keep


# --------------------------------------------------------------------------------------------- one resample
def evaluate_split(name, ri, Xtr_raw, Xte_raw, ytr, yte):
    seed = BASE_SEED + ri
    ntr, nte = len(ytr), len(yte)
    d = int((StandardScaler().fit(Xtr_raw).scale_ > 1e-12).sum())
    rng = np.random.default_rng(seed)
    sub = train_test_split(np.arange(ntr), train_size=min(N0, ntr - 1), stratify=ytr, random_state=seed)[0]
    land = {m: np.sort(rng.choice(ntr, m, replace=False)) for m in LANDMARKS if m < ntr}
    classes = np.unique(ytr)
    rows = []

    def score(grams, model_info, cv0=np.nan, tuned=None):
        cv, s, C = tune(grams, ytr, ntr, seed) if tuned is None else tuned
        K = grams[s]
        clf = SVC(kernel="precomputed", C=C).fit(K[:ntr, :ntr], ytr)
        pred = clf.predict(K[ntr:, :ntr])
        dec = clf.decision_function(K[ntr:, :ntr])
        rows.append(dict(dataset=name, resample=ri, **model_info, cv0=cv0, cv_bacc=cv, s_star=s, C_star=C,
                         test_acc=float((pred == yte).mean()), test_bacc=float(balanced_accuracy_score(yte, pred)),
                         test_prec=float(precision_score(yte, pred, average="macro", zero_division=0)),
                         test_f1=float(f1_score(yte, pred, average="macro")), test_auc=auc(yte, dec, classes),
                         infold=tuned is not None))

    def variants(grams, info, gates, cv0=np.nan, tuned=None):
        g_all, g_2q = gates
        for m in ["full"] + list(land):
            if m == "full":
                G = grams
            else:
                L = land[m]
                G = {s: nystrom_gram(K[:, L], K[np.ix_(L, L)]) for s, K in grams.items()}
            circ = n_circuits(ntr, nte, m)
            score(G, dict(info, landmarks=m, circuits=circ, cost=circ * g_all, cost_2q=circ * g_2q), cv0,
                  None if tuned is None else tuned[m])

    def rung0(grams):
        return tune({s: K[np.ix_(sub, sub)] for s, K in grams.items()}, ytr[sub], len(sub), seed)[0]

    def rbf(X):
        D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
        return {s: np.exp(-s * s * D) for s in S_WIDE}

    def infold(method, k, gram_fn, Ms, idx):
        """Inner 3-fold CV with the reduction refitted on the inner training part of every fold (leak fix).
        Same folds, metric, grids and tie rule as tune(); Nystroem landmarks as in variants().  -> {m: (cv, s, C)}"""
        yi = ytr[idx]
        folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(np.zeros(len(idx)), yi))
        acc = {m: np.zeros((len(S_WIDE), len(C_GRID))) for m in Ms}
        for tr, va in folds:
            a, b = idx[tr], idx[va]
            Fa, Fb = reduce(method, Xtr_raw[a], Xtr_raw[b], ytr[a], k, seed)
            G = gram_fn(np.vstack([Fa, Fb]))
            pos = np.empty(ntr, int)
            pos[np.concatenate([a, b])] = np.arange(len(a) + len(b))
            na = len(a)
            for m in Ms:
                for i_s, s_ in enumerate(S_WIDE):
                    K = G[s_]
                    if m != "full":
                        Lp = pos[land[m]]
                        K = nystrom_gram(K[:, Lp], K[np.ix_(Lp, Lp)])
                    for i_c, C in enumerate(C_GRID):
                        clf = SVC(kernel="precomputed", C=C).fit(K[:na, :na], ytr[a])
                        acc[m][i_s, i_c] += balanced_accuracy_score(ytr[b], clf.predict(K[na:, :na])) / len(folds)
        out = {}
        tie = tie_rule()
        for m in Ms:
            cands = [(float(acc[m][i, j]), i, j, S_WIDE[i], C_GRID[j]) for i in range(len(S_WIDE)) for j in range(len(C_GRID))]
            top = max(c[0] for c in cands)
            ties = [c for c in cands if c[0] >= top - 1e-12]
            if tie == "first":
                c = ties[0]
            else:
                ms, mc = (len(S_WIDE) - 1) / 2.0, (len(C_GRID) - 1) / 2.0
                c = min(ties, key=lambda c: (abs(c[1] - ms) + abs(c[2] - mc), c[1], c[2]))
            out[m] = (c[0], c[3], c[4])
        return out

    Ms = ["full"] + list(land)

    def q_gram_fn(n, B, cz):
        if cz:
            return lambda F: {s: (lambda P: fidelity_gram(P, P))(reupload_states(F, s, n, B)) for s in S_WIDE}
        return lambda F: {s: product_gram(F, s, n, B) for s in S_WIDE}

    if not PARTIAL:
        # main-study default and baselines
        sc = StandardScaler().fit(Xtr_raw)
        a, b = sc.transform(Xtr_raw), sc.transform(Xte_raw)
        p = PCA(n_components=min(4, a.shape[1]), random_state=seed).fit(a)
        mm = MinMaxScaler(feature_range=(0.0, np.pi)).fit(p.transform(a))
        X4 = np.vstack([mm.transform(p.transform(a)), mm.transform(p.transform(b))])
        grams = {}
        for s in S_WIDE:
            P = qk_states(X4, s, "angle", n=4)
            grams[s] = fidelity_gram(P, P)
        circ = n_circuits(ntr, nte, "full")
        score(grams, dict(family="q_default", design="angle_pca4", method="pca4", n=4, B=0, k=4, landmarks="full",
                          circuits=circ, cost=circ * 8, cost_2q=0))
        score(rbf(X4), dict(family="rbf_pca4", design="rbf_pca4", method="pca4", n=0, B=0, k=4, landmarks="full",
                            circuits=0, cost=0, cost_2q=0))
        mm = MinMaxScaler(feature_range=(0.0, np.pi)).fit(a)
        score(rbf(np.vstack([mm.transform(a), mm.transform(b)])),
              dict(family="rbf", design="rbf_all", method="all", n=0, B=0, k=d, landmarks="full", circuits=0, cost=0,
                   cost_2q=0))

    feats = {}
    for method in METHODS:
        for k in sorted({2 * n * B for n, B in STRUCTS} | set(RBF_K)):
            if k <= d:
                tr, te = reduce(method, Xtr_raw, Xte_raw, ytr, k, seed)
                feats[(method, k)] = np.vstack([tr, te])

    # quantum designs: with the CZ chain (the original circuits) and, with QK_ADD_NOCZ, without it
    for method in METHODS:
        for n, B in STRUCTS:
            k = 2 * n * B
            if (method, k) not in feats:
                continue
            X = feats[(method, k)]
            for cz in ([True, False] if ADD_NOCZ else [True]):
                if cz and (NOCZ_ONLY or (RECOMPUTE and method not in RECOMPUTE)):
                    continue                                   # saved cells are clean; not recomputed
                gfn = q_gram_fn(n, B, cz)
                grams = gfn(X)
                info = dict(family="q", design=f"{method}_n{n}_B{B}" + ("" if cz else "_nocz"), method=method, n=n, B=B, k=k)
                gates = gates_per_fidelity(n, B) if cz else (2 * 4 * n * B, 0)
                if method in SUPERVISED:
                    tuned = infold(method, k, gfn, Ms, np.arange(ntr))
                    cv0 = infold(method, k, gfn, ["full"], sub)["full"][0]
                    variants(grams, info, gates, cv0=cv0, tuned=tuned)
                else:
                    variants(grams, info, gates, cv0=rung0(grams))

    # classical designs, same search space shape
    for method in METHODS:
        if NOCZ_ONLY or (RECOMPUTE and method not in RECOMPUTE):
            continue
        for k in RBF_K:
            if (method, k) in feats:
                info = dict(family="rbf", design=f"rbf_{method}_k{k}", method=method, n=0, B=0, k=k)
                tuned = infold(method, k, rbf, Ms, np.arange(ntr)) if method in SUPERVISED else None
                variants(rbf(feats[(method, k)]), info, (0, 0), tuned=tuned)
    return rows


def product_gram(X, s, n, B):
    """Fidelity kernel of G(n, B) WITHOUT the CZ chains: a product state, so the fidelity is the product of the
    single-qubit fidelities (same gates and order as reupload_states(..., cz=False); checked in the self-test)."""
    X = np.atleast_2d(np.asarray(X, float))
    N = X.shape[0]
    K = np.ones((N, N))
    for q in range(n):
        psi = np.zeros((N, 2), complex)
        psi[:, 0] = 1.0
        for b in list(range(B)) * 2:
            th = s * X[:, 2 * n * b + q]
            ph = s * X[:, 2 * n * b + q + n]
            c, sn = np.cos(th / 2), np.sin(th / 2)
            psi = np.stack([c * psi[:, 0] - sn * psi[:, 1], sn * psi[:, 0] + c * psi[:, 1]], 1)
            psi = psi * np.stack([np.exp(-0.5j * ph), np.exp(0.5j * ph)], 1)
        K *= np.abs(psi.conj() @ psi.T) ** 2
    return K


# --------------------------------------------------------------------------------------------- selection
def _cost_cols():
    return ["cost_2q", "cost"] if COST_KEY == "2q" else ["cost"]


def select(cells):
    """One row per (dataset, resample, rule) with the selected design and its outer-test scores.
    Cost ranking: QK_COST=all -> gate executions (original); QK_COST=2q -> two-qubit-gate executions, ties by all gates."""
    out = []
    cc = _cost_cols()
    for (ds, ri), g in cells.groupby(["dataset", "resample"]):
        q = g[g.family == "q"].copy()
        q["key"] = q.design + "_m" + q.landmarks.astype(str)
        r = g[g.family == "rbf"]
        search = dict(search_circuits_exhaustive=float(q.circuits.sum()), search_cost=float(q.cost.sum()),
                      search_cost_2q=float(q.cost_2q.sum()))

        def pick(df, rule, extra=None):
            row = df.iloc[0]
            out.append(dict(dataset=ds, resample=ri, rule=rule, design=row.design, landmarks=row.landmarks,
                            cv_bacc=row.cv_bacc, test_acc=row.test_acc, test_bacc=row.test_bacc, test_prec=row.test_prec,
                            test_f1=row.test_f1, test_auc=row.test_auc, cost=row.cost,
                            cost_2q=row.cost_2q, circuits=row.circuits, **search, **(extra or {})))

        best = q.sort_values(["cv_bacc"] + cc, ascending=[False] + [True] * len(cc))
        pick(best, "q_best")
        ok = q[q.cv_bacc >= best.cv_bacc.iloc[0] - EPS - 1e-12]
        pick(ok.sort_values(cc + ["cv_bacc"], ascending=[True] * len(cc) + [False]), "q_knee")
        ex = q[q.landmarks.astype(str) == "full"].sort_values(["cv_bacc"] + cc, ascending=[False] + [True] * len(cc))
        pick(ex, "q_exact")
        st = q.drop_duplicates("design")[["design", "cv0", "n", "B"]].sort_values("cv0", ascending=False)
        keep = st.design.iloc[: int(np.ceil(len(st) / 2))]
        sh = q[q.design.isin(keep)].sort_values(["cv_bacc"] + cc, ascending=[False] + [True] * len(cc))
        full_search = q.circuits.sum()
        # successive-halving search circuits: rung 0 on N0 points for every structure + rung 1 for the survivors
        r0 = sum(len(S_WIDE) * N0 * (N0 - 1) // 2 for _ in range(len(st)))
        r1 = q[q.design.isin(keep)].circuits.sum()
        pick(sh, "q_sh", dict(search_circuits=r0 + r1))
        pick(g[g.family == "q_default"], "q_default")
        pick(r.sort_values(["cv_bacc", "k"], ascending=[False, True]), "rbf_best")
        pick(g[g.family == "rbf_pca4"], "rbf_pca4")
        pick(r[r.design == "rbf_all"], "rbf_all")
    return pd.DataFrame(out)


COMPS = [("q_best", "q_default"), ("q_knee", "q_best"), ("q_best", "rbf_best"), ("q_knee", "rbf_best"),
         ("q_sh", "q_best"), ("rbf_best", "rbf_pca4"), ("q_best", "rbf_all"), ("q_knee", "q_default"),
         ("q_knee", "q_exact"), ("q_knee", "rbf_all")]


def pooled(sel, metric):
    piv = sel.pivot_table(index=["resample", "dataset"], columns="rule", values=metric)
    res = []
    for a, b in COMPS:
        dd = (piv[a] - piv[b]).dropna()
        d = dd.groupby(level="resample").mean()
        if len(d) < 2:
            continue
        r = corrected(d.values, 1.0, 1.0 / 9.0)
        res.append(dict(metric=metric, model=a, reference=b, n_datasets=dd.index.get_level_values(1).nunique(),
                        mean=r["mean"], lo=r["lo"], hi=r["hi"], p=r["p"], noninferior=bool(r["lo"] > -0.02),
                        equivalent_95ci=r["equivalent_95ci"]))
    return pd.DataFrame(res)


def write_report(cells, sel, out, info, elapsed):
    tab = pd.concat([pooled(sel, m) for m in ("test_acc", "test_bacc", "test_prec", "test_f1", "test_auc")], ignore_index=True)
    tab.to_csv(out / "ps_paired.csv", index=False)
    piv = sel.pivot_table(index=["dataset", "resample"], columns="rule", values="cost")
    ratio_knee = (piv["q_knee"] / piv["q_best"]).median()
    ratio_def = (piv["q_best"] / piv["q_default"]).median()
    shs = sel[sel.rule == "q_sh"]
    saved = 1 - (shs.search_circuits / shs.search_circuits_exhaustive).median()
    agree = (sel[sel.rule == "q_sh"].set_index(["dataset", "resample"]).design ==
             sel[sel.rule == "q_best"].set_index(["dataset", "resample"]).design).mean()
    acc = sel.pivot_table(index="dataset", columns="rule", values="test_acc", aggfunc="mean")
    freq = (sel[sel.rule.isin(["q_best", "q_knee"])].assign(choice=lambda t: t.design + " m=" + t.landmarks.astype(str))
            .groupby(["rule", "choice"]).size().rename("times").reset_index()
            .sort_values(["rule", "times"], ascending=[True, False]))
    def gmean(x):
        x = np.asarray(x, float)
        x = x[np.isfinite(x) & (x > 0)]
        return float(np.exp(np.log(x).mean())) if len(x) else float("nan")

    pv = {u: sel.pivot_table(index=["dataset", "resample"], columns="rule", values=u) for u in ("cost", "cost_2q", "circuits")}
    kn = sel[sel.rule == "q_knee"].set_index(["dataset", "resample"])
    lines = []
    for a_, b_ in (("q_exact", "q_knee"), ("q_best", "q_knee")):
        for u in ("cost", "cost_2q"):
            r_ = pv[u][a_] / pv[u][b_]
            lines.append(f"  {u:8s} {a_} / {b_}: median {r_.replace(np.inf, np.nan).median():.3g}, geometric mean "
                         f"{gmean(r_):.3g}  (q_knee has zero two-qubit gates in {(pv['cost_2q'][b_] == 0).mean():.0%} of splits)")
    for u, col in (("cost", "search_cost"), ("cost_2q", "search_cost_2q"), ("circuits", "search_circuits_exhaustive")):
        lines.append(f"  exhaustive search / q_knee ({u}): median {(kn[col] / kn[u]).replace(np.inf, np.nan).median():.3g}; "
                     f"search / q_exact: median {(kn[col] / pv[u]['q_exact']).replace(np.inf, np.nan).median():.3g}")
    same = (sel[sel.rule == "q_knee"].set_index(["dataset", "resample"])[["design", "landmarks"]].astype(str).agg("|".join, axis=1) ==
            sel[sel.rule == "q_best"].set_index(["dataset", "resample"])[["design", "landmarks"]].astype(str).agg("|".join, axis=1)).mean()
    lines.append(f"  q_knee is the same design as q_best in {same:.0%} of splits")
    nocz_share = sel[sel.rule.isin(["q_knee", "q_best"])].assign(nz=lambda t: t.design.map(is_nocz)).groupby("rule").nz.mean()
    lines.append("  share of selections without CZ gates: " + ", ".join(f"{k} {v:.0%}" for k, v in nocz_share.items()))
    pdl = []
    pb = sel.pivot_table(index=["dataset", "resample"], columns="rule", values="test_bacc")
    for ds_, gg in pb.groupby(level="dataset"):
        for a_, b_ in (("q_best", "rbf_best"), ("q_knee", "rbf_best")):
            dd = (gg[a_] - gg[b_]).dropna().values
            if len(dd) > 1:
                rr = corrected(dd, 1.0, 1.0 / 9.0)
                pdl.append(dict(dataset=ds_, model=a_, reference=b_, mean=rr["mean"], lo=rr["lo"], hi=rr["hi"]))
    pdt = pd.DataFrame(pdl)
    pdt.to_csv(out / "ps_per_dataset.csv", index=False)
    with open(out / "ps_report.txt", "w") as f:
        f.write(f"Loading-aware multi-objective search, designs selected by inner-CV balanced accuracy. tie rule = {tie_rule()}; grid = {S_WIDE}; EPS = {EPS}; "
                f"N0 = {N0}; reductions = {sorted(cells[cells.family == 'q'].method.unique())}; cost ranking = {COST_KEY}\n"
                f"datasets: {', '.join(sorted(cells.dataset.unique()))}; run time {elapsed / 60:.1f} min\n\n")
        f.write("COST RATIOS (both units) AND SEARCH COST\n" + "\n".join(lines) + "\n\n")
        f.write("PER-DATASET BALANCED-ACCURACY DIFFERENCES (corrected resampled t, 95% CI)\n"
                + pdt.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write("HEADLINE NUMBERS\n")
        f.write(f"  median loading cost q_knee / q_best          = {ratio_knee:.3f}\n")
        f.write(f"  median loading cost q_best / q_default       = {ratio_def:.2f}\n")
        f.write(f"  successive halving: same design as q_best in {agree:.0%} of resamples; "
                f"median search circuits saved = {saved:.0%}\n\n")
        f.write("POOLED PAIRED DIFFERENCES (corrected resampled t, 95% CI; margin 0.02)\n")
        f.write(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write("MEAN OUTER-TEST ACCURACY PER DATASET AND RULE\n" + acc.to_string(float_format=lambda v: f"{v:.3f}")
                + "\n\n")
        f.write("MEAN LOADING COST (gate executions) PER DATASET AND RULE\n" +
                sel.pivot_table(index="dataset", columns="rule", values="cost", aggfunc="mean")
                .to_string(float_format=lambda v: f"{v:.3g}") + "\n\n")
        f.write("HOW OFTEN EACH DESIGN WAS SELECTED\n" + freq.to_string(index=False) + "\n\n")
        f.write("Dataset information\n" + pd.DataFrame(info).to_string(index=False) + "\n")


def make_figure(cells, sel, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q = cells[cells.family == "q"].copy()
    q["key"] = q.design + "|" + q.landmarks.astype(str)
    full = q.groupby("dataset").key.nunique()
    dsets = full[full == full.max()].index    # datasets on which every (design, landmarks) pair ran: same datasets
    q = q[q.dataset.isin(dsets)]              # behind every point, so no point is helped by leaving a hard dataset out
    agg = q.groupby("key").agg(acc=("test_acc", "mean"), cost=("cost", "mean"), method=("method", "first"),
                               m=("landmarks", "first")).reset_index()
    front = pareto_mask(agg.acc, agg.cost)
    ref = cells[cells.dataset.isin(dsets)]
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=150)
    for method, mk in (("pca", "o"), ("pls", "s")):
        t = agg[agg.method == method]
        ax.scatter(t.cost, t.acc, marker=mk, s=22, facecolors="none", edgecolors="#9e9e9e", label=f"design ({method})")
    f = agg[front].sort_values("cost")
    ax.plot(f.cost, f.acc, "-o", color="#1f77b4", ms=4, lw=1.2, label="Pareto front")
    for row in f.itertuples():
        ax.annotate(row.key.replace("|", " m="), (row.cost, row.acc), fontsize=5, xytext=(3, -6),
                    textcoords="offset points")
    for fam, design, col, lab in (("rbf", "rbf_all", "#2ca02c", "RBF, all features"),
                                  ("rbf_pca4", "rbf_pca4", "#7f7f7f", "RBF, 4 PCA features")):
        v = ref[(ref.family == fam) & (ref.design == design)].test_acc.mean()
        ax.axhline(v, color=col, ls="--", lw=0.8, label=lab)
    dflt = ref[ref.family == "q_default"]
    ax.scatter(dflt.cost.mean(), dflt.test_acc.mean(), marker="x", color="#d62728", s=30,
               label="hand-picked (angle, PCA-4)")
    ax.set_xscale("log")
    ax.set_xlabel("Loading cost (gate executions to train and predict)", fontsize=8)
    ax.set_ylabel(f"Mean outer-test accuracy\n({len(dsets)} datasets with every design)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "ps_pareto.png")
    fig.savefig(out / "ps_pareto.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- self-test
def selftest():
    ok = True
    if gates_per_fidelity(4, 1) != (2 * (16 + 3), 6) or gates_per_fidelity(8, 2) != (2 * (64 + 21), 42):
        ok = False
        print("FAIL gate count")
    if n_circuits(10, 2, "full", 1) != 45 + 20 or n_circuits(10, 2, 3, 1) != 30 - 6 + 6:
        ok = False
        print("FAIL circuit count")
    rng = np.random.default_rng(1)
    X = rng.uniform(0, np.pi, (40, 8))
    P = reupload_states(X, 0.5, 4, 1)
    K = fidelity_gram(P, P)
    L = np.arange(40)
    if np.abs(nystrom_gram(K[:, L], K) - K).max() > 1e-6:
        ok = False
        print("FAIL Nystroem with all landmarks should be exact")
    Xp = rng.uniform(0, np.pi, (15, 16))
    for n_, B_ in ((4, 1), (4, 2), (8, 1)):
        P = reupload_states(Xp[:, :2 * n_ * B_], 0.7, n_, B_, cz=False)
        if np.abs(product_gram(Xp[:, :2 * n_ * B_], 0.7, n_, B_) - fidelity_gram(P, P)).max() > 1e-9:
            ok = False
            print(f"FAIL product_gram ({n_},{B_})")
    if list(pareto_mask([0.9, 0.8, 0.95, 0.85], [10, 1, 100, 50])) != [True, True, True, False]:
        ok = False
        print("FAIL Pareto mask")
    # selection logic on a toy table
    rows = []
    for design, cv, cost, cv0 in (("a", 0.90, 100, 0.8), ("b", 0.895, 10, 0.7), ("c", 0.80, 1, 0.9)):
        rows.append(dict(dataset="t", resample=0, family="q", design=design, landmarks="full", n=4, B=1, k=8,
                         cv_bacc=cv, cv0=cv0, test_acc=cv, test_bacc=cv, test_prec=cv, test_f1=cv, test_auc=cv, cost=cost, cost_2q=cost, circuits=cost))
    for fam, design in (("q_default", "angle_pca4"), ("rbf", "rbf_all"), ("rbf", "rbf_pca_k8"),
                        ("rbf_pca4", "rbf_pca4")):
        rows.append(dict(dataset="t", resample=0, family=fam, design=design, landmarks="full", n=0, B=0, k=8,
                         cv_bacc=0.85, cv0=np.nan, test_acc=0.85, test_bacc=0.85, test_prec=0.85, test_f1=0.85, test_auc=0.85, cost=1, cost_2q=0, circuits=1))
    s = select(pd.DataFrame(rows)).set_index("rule").design
    if s["q_best"] != "a" or s["q_knee"] != "b" or s["q_sh"] not in ("a", "c"):
        ok = False
        print("FAIL selection rules", dict(s))
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_pareto")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--replot", action="store_true", help="redraw ps_pareto from ps_cells.csv in --out, no computing")
    ap.add_argument("--reselect", nargs="*", default=None,
                    help="merge ps_cells.csv of these folders, keep the reductions in QK_METHODS, select again, no computing")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if a.reselect:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        cells = pd.concat([pd.read_csv(Path(d) / "ps_cells.csv") for d in a.reselect], ignore_index=True)
        keep = (~cells.family.isin(["q", "rbf"])) | cells.method.isin(METHODS) | (cells.design == "rbf_all")
        # later folders replace earlier ones for the same design (the recomputed, leak-free cells win)
        cells = cells[keep].drop_duplicates(["dataset", "resample", "family", "design", "landmarks"], keep="last")
        if DROP_NOCZ:
            cells = cells[~cells.design.map(is_nocz)]
        if REFIT_COST:
            cells = refit_cost(cells)
        cells.to_csv(out / "ps_cells.csv", index=False)
        sel = select(cells)
        sel.to_csv(out / "ps_selected.csv", index=False)
        info = [dict(dataset=d_, status="used") for d_ in sorted(cells.dataset.unique())]
        write_report(cells, sel, out, info, 0.0)
        make_figure(cells, sel, out)
        (out / "ps_design.txt").write_text(f"RESELECT from {a.reselect}; reductions kept = {METHODS}; cost ranking = "
                                           f"{COST_KEY}; circuits without CZ dropped = {DROP_NOCZ}; PLS refit cost counted = {REFIT_COST}; no new computing\n")
        print(f"reselected {len(sel)} rows -> {out / 'ps_report.txt'}")
        return
    if a.replot:
        out = Path(a.out)
        cells = pd.read_csv(out / "ps_cells.csv")
        make_figure(cells, select(cells), out)
        print(f"redrawn -> {out / 'ps_pareto.png'}")
        return
    names = a.datasets or (["breast_cancer", "sonar"] if a.quick else DATASETS)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ps_design.txt").write_text(__doc__.split("Outputs")[0] + f"\nRUN: datasets = {names}, quick = {a.quick}, "
                                       f"tie rule = {tie_rule()}, grid = {S_WIDE}\n")
    jobs, info = [], []
    for name in names:
        try:
            X, y, inf = load_full(name, cache=a.cache, csv_dir=a.csv_dir)
        except DatasetSkip as e:
            info.append(dict(dataset=name, status=f"skipped: {e}"))
            continue
        info.append(dict(**inf, status="used"))
        rs = resamples(y, folds=10, repeats=2)
        if a.quick:
            rs = rs[:2]
        jobs += [(name, ri, X[tr], X[te], y[tr], y[te]) for ri, (tr, te) in enumerate(rs)]
    print(f"{len(jobs)} resamples; tie rule {tie_rule()}; grid {S_WIDE}", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(evaluate_split)(*j) for j in jobs)
    elapsed = time.time() - t0
    cells = pd.DataFrame([r for rows in res for r in rows])
    cells.to_csv(out / "ps_cells.csv", index=False)
    if PARTIAL:
        print(f"partial run (QK_RECOMPUTE={RECOMPUTE}, no-CZ={ADD_NOCZ}) only, {len(cells)} rows in {elapsed / 60:.1f} min -> {out / 'ps_cells.csv'} (merge with --reselect)")
        return
    sel = select(cells)
    sel.to_csv(out / "ps_selected.csv", index=False)
    write_report(cells, sel, out, info, elapsed)
    make_figure(cells, sel, out)
    print(f"done in {elapsed / 60:.1f} min -> {out / 'ps_report.txt'}")


if __name__ == "__main__":
    main()
