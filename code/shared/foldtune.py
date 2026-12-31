"""Inner cross-validation with the feature reduction refitted inside every inner fold.

Added after the pre-submission review (23 Dec 2026): supervised reductions (PLS, mutual-information selection) that
are fitted on the whole outer training part let the labels of the inner validation folds shape their own features,
which inflates the inner-CV score.  tune_infold() refits the reduction on the inner training part of every fold and
applies it to the inner validation part, then scores the SVM exactly as gram_spread.tune does (same folds, same
metric QK_METRIC, same grids, same tie rule QK_TIE).
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from gram_spread import tie_rule, tune_metric
from qkcommon import C_GRID


def tune_infold(feat_fn, gram_fn, Xtr_raw, ytr, seed):
    """feat_fn(Xa, Xb, ya) -> (Fa, Fb): reduction fitted on (Xa, ya), applied to Xa and Xb.
    gram_fn(F) -> dict s -> Gram matrix of the stacked rows F (grid order as in S_WIDE).
    Returns (cv, s, C) as gram_spread.tune."""
    tie, metric = tie_rule(), tune_metric()
    ntr = len(ytr)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(np.zeros(ntr), ytr))
    scores = None
    s_keys = None
    for tr, va in folds:
        Fa, Fb = feat_fn(Xtr_raw[tr], Xtr_raw[va], ytr[tr])
        G = gram_fn(np.vstack([Fa, Fb]))
        if s_keys is None:
            s_keys = list(G)
            scores = np.zeros((len(s_keys), len(C_GRID)))
        na = len(tr)
        for i_s, s in enumerate(s_keys):
            K = G[s]
            for i_c, C in enumerate(C_GRID):
                clf = SVC(kernel="precomputed", C=C).fit(K[:na, :na], ytr[tr])
                pred = clf.predict(K[na:, :na])
                scores[i_s, i_c] += (balanced_accuracy_score(ytr[va], pred) if metric == "bacc"
                                     else float((pred == ytr[va]).mean())) / len(folds)
    cands = [(float(scores[i_s, i_c]), i_s, i_c, s, C) for i_s, s in enumerate(s_keys) for i_c, C in enumerate(C_GRID)]
    top = max(c[0] for c in cands)
    ties = [c for c in cands if c[0] >= top - 1e-12]
    if tie == "first":
        m, _, _, s, C = ties[0]
    else:
        ms, mc = (len(s_keys) - 1) / 2.0, (len(C_GRID) - 1) / 2.0
        m, _, _, s, C = min(ties, key=lambda c: (abs(c[1] - ms) + abs(c[2] - mc), c[1], c[2]))
    return m, s, C


def tune_infold_subset(reduce_fn, gram_fn, Xtr_raw, ytr_full, itr, seed):
    """As tune_infold, for the device replays, which tune on a small subset itr of the outer training part.
    The reduction of each fold is fitted on the whole outer training part WITHOUT that fold's validation points.
    reduce_fn(Xa, Xb, ya) -> (Fa, Fb); gram_fn(F) -> dict s -> Gram matrix of the rows itr, in the order of itr."""
    tie, y = tie_rule(), ytr_full[itr]
    folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(np.zeros(len(itr)), y))
    s_keys = scores = None
    for tr, va in folds:
        fit = np.setdiff1d(np.arange(len(ytr_full)), itr[va])
        _, F = reduce_fn(Xtr_raw[fit], Xtr_raw[itr], ytr_full[fit])
        G = gram_fn(F)
        if s_keys is None:
            s_keys = list(G)
            scores = np.zeros((len(s_keys), len(C_GRID)))
        for i_s, s in enumerate(s_keys):
            for i_c, C in enumerate(C_GRID):
                clf = SVC(kernel="precomputed", C=C).fit(G[s][np.ix_(tr, tr)], y[tr])
                scores[i_s, i_c] += balanced_accuracy_score(y[va], clf.predict(G[s][np.ix_(va, tr)])) / len(folds)
    cands = [(float(scores[i, j]), i, j, s, C) for i, s in enumerate(s_keys) for j, C in enumerate(C_GRID)]
    top = max(c[0] for c in cands)
    ties = [c for c in cands if c[0] >= top - 1e-12]
    if tie == "first":
        m, _, _, s, C = ties[0]
    else:
        ms, mc = (len(s_keys) - 1) / 2.0, (len(C_GRID) - 1) / 2.0
        m, _, _, s, C = min(ties, key=lambda c: (abs(c[1] - ms) + abs(c[2] - mc), c[1], c[2]))
    return m, s, C


def selftest():
    """With an unsupervised reduction that does not depend on the fold, tune_infold must equal gram_spread.tune."""
    import os
    from gram_spread import tune
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5))
    y = (X[:, 0] + 0.3 * rng.normal(size=60) > 0).astype(int)
    grid = [0.1, 0.5, 1.0, 2.0]

    def gram(F):
        D = ((F[:, None, :] - F[None, :, :]) ** 2).sum(-1)
        return {s: np.exp(-s * s * D) for s in grid}

    a = tune_infold(lambda Xa, Xb, ya: (Xa, Xb), gram, X, y, 3)
    b = tune(gram(X), y, 60, 3)
    ok = abs(a[0] - b[0]) < 1e-12 and a[1] == b[1] and a[2] == b[2]
    print("foldtune SELFTEST", "PASSED" if ok else f"FAILED {a} {b}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if selftest() else 1)
