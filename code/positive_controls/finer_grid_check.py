"""Does a finer bandwidth search recover the engineered advantage that the shared 12-point grid misses?

PRE-SPECIFIED DESIGN (fixed on 2026-11-04, before any result of this script was seen; written to finer_grid_design.txt)
Motivation: bandwidth_labels.py showed that when the labelling bandwidth s_L lies between grid points, the grid-tuned
IQP/ZZ kernel can lose much of the advantage that the kernel at s_L (oracle) has, up to 0.19 for ZZ.  The paper then
recommends a finer search for the most sensitive encodings.  This script tests that recommendation and prices it.

Labels: exactly those of bandwidth_labels.py (same function, datasets, preprocessing, lam = 0.01, median threshold):
IQP and ZZ fidelity kernels with L = 2 at s_L in {0.15, 0.3, 0.7, 1.0}; n in {4, 6}; 20 resamples (10-fold x 2).
Searches, all with the same inner 3-fold CV over the bandwidth and C in {0.1, 1, 10, 100} and the tie rule of QK_TIE:
  coarse   the shared 12-point grid of the paper (QK_S_GRID)
  refine   coarse search, then 4 extra bandwidths s* x {0.64, 0.8, 1.25, 1.5625} around its choice s*; the final choice
           is re-tuned over s* and the 4 new points (16 bandwidths built in total)
  fine     36 bandwidths log-spaced from 0.002 to 8 (ratio about 1.27 between neighbours, against 2 to 2.5 on the grid)
  oracle   the labelling bandwidth s_L (C tuned), as in bandwidth_labels.py
The tuned RBF kernel gets the same three searches (rbf_coarse, rbf_refine, rbf_fine), so every advantage is measured
against an RBF kernel with the same search budget.
Endpoints (pooled over datasets, corrected resampled t, per setting = labeller x s_L x n):
  E1 fine - coarse and E2 refine - coarse          (does the finer search gain accuracy?)
  E3 oracle - fine and E4 oracle - refine           (how much is still missing?)
  E5 each quantum search - the RBF kernel with the same search (advantage detected if lo > 0)
  cost: circuits of one tuned fidelity model at M = 100 training and 50 test points, |S| x M(M-1)/2 + 50 M
A finer search is said to RECOVER the advantage in a setting where oracle - coarse has lo > 0 if (i) its gain over
coarse has lo > 0 and (ii) oracle minus it has lo > -0.02.  The recovered share (search - coarse) / (oracle - coarse)
is reported for those settings.  Nothing else in the study is changed; the result is reported whatever it is.

AMENDMENT (fixed on 2026-11-12, before the nested run): the 36 log-spaced points do not contain s = 1 (neighbours 0.948
and 1.202), so at s_L = 1, a coarse-grid point, the fine search cannot select the labelling bandwidth.  With --grid nested
the fine search uses the union of the shared 12-point grid and the 36 log-spaced points (48 bandwidths), so it contains
every coarse point; everything else is unchanged.  The loss of the fine search where the coarse grid already contained
s_L is attributed to the selection among many candidates only if it persists on the nested grid.

Outputs (--out): fg_cells.csv, fg_paired.csv, fg_cost.csv, fg_report.txt, finer_grid_design.txt
Usage:  python positive_controls/finer_grid_check.py --out results_v2 --n-jobs 10
        python positive_controls/finer_grid_check.py --out results_fg_nested --grid nested --n-jobs 10
        python positive_controls/finer_grid_check.py --out test_out --quick
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.svm import SVC

from bandwidth_labels import S_LABELS, labels
from datasets_cv import BASE_SEED, DatasetSkip, preprocess, resamples
from extended_study import DELTA, S_WIDE, corrected
from gram_spread import tie_rule, tune
from qkcommon import fidelity_gram, states
from relabel_study import REAL, SYNTH, global_features, raw_dataset

S_FINE = [float(x) for x in np.geomspace(0.002, 8.0, 36)]
REFINE = [0.64, 0.8, 1.25, 1.5625]
M_REF, NTE_REF = 100, 50
SETTINGS = [("iqp", S_LABELS), ("zz", S_LABELS)]


def circuits(n_bandwidths, M=M_REF, nte=NTE_REF):
    return n_bandwidths * M * (M - 1) // 2 + nte * M


def one(kind, s_lab, n, name, ri, Xtr_raw, Xte_raw, ytr, yte, fine_grid=None):
    fine_grid = fine_grid or S_FINE
    Xtr, Xte = preprocess(Xtr_raw, Xte_raw, n_max=n)
    ntr = len(ytr)
    X = np.vstack([Xtr, Xte])
    seed = BASE_SEED + ri
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    cache = {}

    def q(s):
        if s not in cache:
            psi = states(X, s, kind, n)
            cache[s] = fidelity_gram(psi, psi)
        return cache[s]

    def r(s):
        return np.exp(-(s ** 2) * d2)

    rows = []

    def rec(model, Kd):
        _, s, C = tune(Kd, ytr, ntr, seed)
        K = Kd[s]
        acc = float((SVC(kernel="precomputed", C=C).fit(K[:ntr, :ntr], ytr).predict(K[ntr:, :ntr]) == yte).mean())
        rows.append(dict(labeller=kind, s_label=s_lab, n_qubits=n, dataset=name, resample=ri, model=model, s_used=s,
                         bandwidths=len(Kd), test_acc=acc))
        return s

    for fam, f in (("q", q), ("rbf", r)):
        pre = "" if fam == "q" else "rbf_"
        s0 = rec(pre + "coarse", {s: f(s) for s in S_WIDE})
        rec(pre + "fine", {s: f(s) for s in fine_grid})
        rec(pre + "refine", {s: f(s) for s in sorted([s0] + [s0 * m for m in REFINE])})
    rec("oracle", {s_lab: q(s_lab)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--datasets", nargs="+", default=REAL + SYNTH)
    ap.add_argument("--n", nargs="+", type=int, default=[4, 6])
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--cap", type=int, default=500)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--grid", choices=["fine", "nested"], default="fine",
                    help="fine: 36 log-spaced points; nested: those plus the shared 12-point grid")
    a = ap.parse_args()
    fine_grid = S_FINE if a.grid == "fine" else sorted(set(S_WIDE) | set(S_FINE))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    settings = SETTINGS
    if a.quick:
        a.datasets, a.n, a.folds, a.repeats = ["breast_cancer", "synth_r16"], [4], 3, 1
        settings = [("zz", [0.7])]
    (out / "finer_grid_design.txt").write_text(
        __doc__.split("Outputs")[0] + f"\nRUN: tie rule = {tie_rule()}, coarse grid = {S_WIDE}, fine grid = "
        f"{[round(s, 4) for s in fine_grid]} ({a.grid}), refine factors = {REFINE}, datasets = {a.datasets}, n = {a.n}, "
        f"settings = {settings}, {a.folds}-fold x {a.repeats}\n")
    jobs = []
    for name in a.datasets:
        try:
            Xraw = raw_dataset(name, a.cap, a.cache, a.csv_dir)
        except DatasetSkip as e:
            print(f"SKIPPED {name}: {e}")
            continue
        for n in a.n:
            Z = global_features(Xraw, n)
            for kind, sl in settings:
                for s_lab in sl:
                    y, _ = labels(Z, kind, n, s_lab, 2)
                    for ri, (tr, te) in enumerate(resamples(y, a.folds, a.repeats)):
                        jobs.append((kind, s_lab, n, name, ri, Z[tr], Z[te], y[tr], y[te]))
    print(f"{len(jobs)} jobs, tie rule {tie_rule()}")
    res = Parallel(n_jobs=a.n_jobs, verbose=5 if a.n_jobs != 1 else 0)(delayed(one)(*j, fine_grid=fine_grid) for j in jobs)
    cells = pd.DataFrame([r for rs in res for r in rs])
    cells.to_csv(out / "fg_cells.csv", index=False)

    ratio = 1.0 / (a.folds - 1)
    comps = [("fine", "coarse"), ("refine", "coarse"), ("oracle", "coarse"), ("oracle", "fine"), ("oracle", "refine"),
             ("coarse", "rbf_coarse"), ("refine", "rbf_refine"), ("fine", "rbf_fine"), ("oracle", "rbf_fine"),
             ("rbf_fine", "rbf_coarse")]
    st = []
    for (lab, s_lab, n), g in cells.groupby(["labeller", "s_label", "n_qubits"]):
        piv = g.pivot_table(index=["dataset", "resample"], columns="model", values="test_acc")
        for m, ref in comps:
            diff = (piv[m] - piv[ref]).unstack("dataset")
            r = corrected(diff.mean(axis=1).values, 1.0, ratio)
            st.append(dict(labeller=lab, s_label=s_lab, n_qubits=n, model=m, reference=ref, **r,
                           gain=bool(r["lo"] > 0), noninferior=bool(r["lo"] > -DELTA)))
    st = pd.DataFrame(st)
    st.to_csv(out / "fg_paired.csv", index=False)
    key = st.set_index(["labeller", "s_label", "n_qubits", "model", "reference"])

    rec_rows = []
    for (lab, s_lab, n) in st[["labeller", "s_label", "n_qubits"]].drop_duplicates().itertuples(index=False):
        k = (lab, s_lab, n)
        gap = key.loc[k + ("oracle", "coarse")]
        row = dict(labeller=lab, s_label=s_lab, n_qubits=n, oracle_minus_coarse=round(gap["mean"], 3),
                   gap_detected=bool(gap["lo"] > 0))
        for srch in ("fine", "refine"):
            g1, g2 = key.loc[k + (srch, "coarse")], key.loc[k + ("oracle", srch)]
            row[f"{srch}_gain"] = round(g1["mean"], 3)
            row[f"{srch}_recovers"] = bool(gap["lo"] > 0 and g1["lo"] > 0 and g2["lo"] > -DELTA)
            row[f"{srch}_share"] = round(g1["mean"] / gap["mean"], 2) if gap["lo"] > 0 else np.nan
            adv = key.loc[k + (srch, "rbf_" + srch)]
            row[f"{srch}_adv_vs_rbf"] = round(adv["mean"], 3)
            row[f"{srch}_adv_detected"] = bool(adv["lo"] > 0)
        adv = key.loc[k + ("coarse", "rbf_coarse")]
        row["coarse_adv_vs_rbf"], row["coarse_adv_detected"] = round(adv["mean"], 3), bool(adv["lo"] > 0)
        rec_rows.append(row)
    summ = pd.DataFrame(rec_rows)
    cost = pd.DataFrame([dict(search=k, bandwidths=b, circuits=circuits(b), factor_vs_coarse=round(circuits(b) /
                              circuits(len(S_WIDE)), 2)) for k, b in (("coarse", len(S_WIDE)),
                                                                     ("refine", len(S_WIDE) + len(REFINE)),
                                                                     ("fine", len(fine_grid)), ("oracle", 1))])
    cost.to_csv(out / "fg_cost.csv", index=False)

    def cell(m, ref):
        r = key.xs((m, ref), level=("model", "reference"))
        return r["mean"].round(3).astype(str) + " [" + r.lo.round(3).astype(str) + ", " + r.hi.round(3).astype(str) + "]"
    table = pd.DataFrame({"oracle - coarse": cell("oracle", "coarse"), "fine - coarse": cell("fine", "coarse"),
                          "refine - coarse": cell("refine", "coarse"), "oracle - fine": cell("oracle", "fine"),
                          "oracle - refine": cell("oracle", "refine")})
    med = cells[cells.model.isin(["coarse", "fine", "refine"])].pivot_table(
        index=["labeller", "s_label", "n_qubits"], columns="model", values="s_used", aggfunc="median")
    lines = ["Finer bandwidth search on engineered labels (labels of bandwidth_labels.py)", "",
             "COST of one tuned fidelity model (M = 100, 50 test points)", cost.to_string(index=False), "",
             "PAIRED DIFFERENCES (pooled over datasets, 95% interval)", table.to_string(), "",
             "RECOVERY (pre-specified rule) AND ADVANTAGE AGAINST AN RBF KERNEL WITH THE SAME SEARCH",
             summ.to_string(index=False), "", "MEDIAN CHOSEN BANDWIDTH", med.round(3).to_string()]
    (out / "fg_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
