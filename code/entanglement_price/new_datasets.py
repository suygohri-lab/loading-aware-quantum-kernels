"""Validation of the fixed design on 12 datasets that played no role in choosing it.

The fixed design was written down after the results of the search on 14 datasets were known.  This script applies it,
unchanged, to new datasets.

PLAN, fixed on 2026-12-26 before any result on these datasets was seen
------------------------------------------------------------------------------------------------------
Fixed design: projected kernel, PCA, one block, no CZ gates, the most qubits of 4, 8 and 12 that the features allow; only
  s and C are tuned (cost_first_search.py, rule "fixed").
Datasets: public, numeric, no missing values, at least 8 features, at least 20 points per class after the cap at 500 points,
  not among the 20 datasets of the paper, at most two from one source family.  The list is in OPENML and UCR below.  Of
  climate-model-simulation-crashes the first two columns are dropped: they number the study and the run, and are no inputs.
  segment the pixel position and a constant count are left out, as its description on OpenML says (one column is removed by
  OpenML, two here), so 16 features remain.  Its size check first expected 19 columns and stopped the first start; corrected on
  2026-12-26 before any result was seen.
Protocol: that of the paper.  Stratified cap at 500 points, 20 outer resamples, the same grid of s and C, inner 3-fold CV by
  balanced accuracy, PLS refitted in every inner fold.
Designs: every quantum design of the search with an exact fidelity or a projected kernel, with and without CZ gates; the
  default design; the RBF search with all its candidates (also Nystroem).  Nystroem quantum kernels are left out to save time,
  so the published search itself is not repeated; "knee" is the epsilon rule on exact and projected kernels only.
Comparisons, 95% intervals with datasets as units (primary) and over splits (corrected resampled t):
  main       fixed - best exact fidelity design (equivalent if the interval lies within 2 points)
             fixed - searched RBF
             saving in all gates, best exact fidelity design / fixed
  secondary  fixed - default; fixed - fixed with CZ chain; fixed - knee; fixed - RBF on all features; width of the projected
             kernel beta x 0.25 to x 4 for the fixed design, everything re-tuned
All 12 datasets are reported, whatever the result.  A dataset that cannot be downloaded is named in the report.

Usage: run_newdata.bat 8   (or: python entanglement_price/new_datasets.py all --jobs 8; run again to resume)
Writes only to results_newdata; the datasets go to data_cache."""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ["QK_ADD_NOCZ"] = "1"
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC

import cost_first_search as c
import datasets_cv as D
import pareto_search as ps
import projected_search as m
from datasets_cv import BASE_SEED, load_full, resamples
from extended_study import corrected
from pls_reupload_study import reduce

OUT, K, R = Path("results_newdata"), c.K, 20
OPENML = {"qsar_biodeg": (1494, 1055, 41), "vehicle": (54, 846, 18), "segment": (40984, 2310, 18),       # id, points, features
          "climate_crashes": (1467, 540, 20), "ozone_8hr": (1487, 2534, 72), "madelon": (1485, 2600, 500),
          "kc1": (1067, 2109, 21), "pc4": (1049, 1458, 37)}
UCR = {"gunpoint": ("GunPoint", 200, 150), "italy_power": ("ItalyPowerDemand", 1096, 24),
       "ecg_fivedays": ("ECGFiveDays", 884, 136), "two_lead_ecg": ("TwoLeadECG", 1162, 82)}
NAMES = list(OPENML) + list(UCR)


def load(name):
    D.OPENML.update(OPENML)
    D.UCR_TS.update(UCR)
    X, y, info = load_full(name)
    if name in ("climate_crashes", "segment"):      # see the plan: columns that are no inputs
        X = X[:, 2:]
    if X.shape[1] < 8 or np.bincount(y).min() < 20:
        raise D.DatasetSkip(f"does not meet the conditions: {X.shape}, smallest class {np.bincount(y).min()}")
    return X, y, info


def cells(name, ri, X, y):
    """All cells of one split, with the published functions."""
    f = OUT / "splits" / f"{name}_{ri:02d}.csv"
    if f.exists():
        return
    tr, te = resamples(y)[ri]
    a = (name, ri, X[tr], X[te], y[tr], y[te])
    keep = ps.LANDMARKS, ps.STRUCTS
    try:
        ps.LANDMARKS = []                          # quantum designs with exact kernels, default design
        rows = [r for r in ps.evaluate_split(*a) if r["family"] != "rbf"]
        ps.LANDMARKS, ps.STRUCTS = keep[0], []     # RBF designs, exact and Nystroem
        rows += [r for r in ps.evaluate_split(*a) if r["family"] == "rbf"]
    finally:
        ps.LANDMARKS, ps.STRUCTS = keep
    rows += m.search_split(*a)
    tmp = f.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(f)


def fixed_beta(name, ri, X, y, factor):
    tr, te = resamples(y)[ri]
    seed, N = BASE_SEED + ri, len(tr)
    d = int((X[tr].std(0) > 1e-12).sum())
    n = max(q for q in c.CAPS if 2 * q <= d)
    Z, G = np.vstack(reduce("pca", X[tr], X[te], y[tr], 2 * n, seed)), {}
    for s in m.S_WIDE:
        F = m.coords(Z, s, n, 1, False)
        G[s] = m._gauss(F, factor * m.projected_gamma(F[:N]))
    cv, s, C = ps.tune(G, y[tr], N, seed)
    pred = SVC(kernel="precomputed", C=C).fit(G[s][:N, :N], y[tr]).predict(G[s][N:, :N])
    return dict(dataset=name, resample=ri, factor=factor, n=n, cv_bacc=cv, s_star=s, C_star=C,
                test_bacc=float(balanced_accuracy_score(y[te], pred)))


def beta(data, jobs, out):
    j = [(d, ri, *data[d][:2], f) for d in data for ri in range(R) for f in (0.25, 0.5, 1.0, 2.0, 4.0)]
    pd.DataFrame(Parallel(jobs)(delayed(fixed_beta)(*a) for a in j)).to_csv(out, index=False)


def select(q_all):
    """The rules of cost_first_search on exact and projected kernels, and the RBF search."""
    q = c.quantum(refit(q_all))
    F = c.fixed_rules(q)
    S = {"fixed": F["pca", 12, False], "fixed_cz": F["pca", 12, True],
         "exact": pd.DataFrame([c.best(g) for _, g in q[q.landmarks == "full"].groupby(K)]),
         "knee": pd.DataFrame([c.knee(g) for _, g in q.groupby(K)]),
         "default": q_all[q_all.family == "q_default"], "rbf_all": q_all[q_all.design == "rbf_all"]}
    S["rbf"] = pd.DataFrame([g.sort_values(["cv_bacc", "k"], ascending=[False, True]).iloc[0] for _, g in q_all[q_all.family == "rbf"].groupby(K)])
    return {k: v.set_index(K).sort_index() for k, v in S.items()}


def refit(t):
    """PLS designs with exact kernels priced with the refit in every fold, as in the paper (projected cells already are)."""
    p = t.landmarks.astype(str) == "proj"
    return pd.concat([ps.refit_cost(t[~p].reset_index(drop=True)), t[p]], ignore_index=True)


PAIRS = (("fixed", "exact"), ("fixed", "rbf"), ("fixed", "default"), ("fixed", "fixed_cz"), ("fixed", "knee"), ("fixed", "rbf_all"), ("exact", "rbf"),
         ("knee", "rbf"))


def report(failed=()):
    t = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted((OUT / "splits").glob("*.csv"))], ignore_index=True)
    t.to_csv(OUT / "cells.csv", index=False)
    S = select(t)
    pd.concat([v.reset_index().assign(rule=k) for k, v in S.items()]).to_csv(OUT / "selected.csv", index=False)
    b, per = {k: v.test_bacc for k, v in S.items()}, t.groupby("dataset")["resample"].nunique()
    L = [f"FIXED DESIGN ON NEW DATASETS: {len(per)} of {len(NAMES)} datasets, {per.min()} to {per.max()} splits each",
         "not available: " + (", ".join(failed) or "none"), "", "ACCURACY (points of balanced accuracy, 95% intervals over splits, then with datasets as units)"]
    L += [f"  {x:7s} - {y:8s} {c.pts(b[x] - b[y])}" for x, y in PAIRS]
    L += ["", "SAVING (all gates): exact / fixed " + c.times(S["exact"].cost / S["fixed"].cost), "   exact / knee " + c.times(S["exact"].cost / S["knee"].cost),
          "   exact / fixed with CZ " + c.times(S["exact"].cost / S["fixed_cz"].cost),
          f"knee: no CZ gates {S['knee'].nocz.mean():.0%}, projected {(S['knee'].landmarks == 'proj').mean():.0%}, one block {(S['knee'].B == 1).mean():.0%}",
          "", "PER DATASET: accuracy fixed, best exact, searched RBF, default; fixed - exact; fixed - RBF"]
    for d in per.index:
        ci = lambda y: "%5.1f [%5.1f, %5.1f]" % tuple(100 * corrected((b["fixed"] - b[y]).loc[d].values, 1.0, 1 / 9)[k] for k in ("mean", "lo", "hi"))
        L.append(f"  {d:16s} " + " ".join("%5.1f" % (100 * b[k].loc[d].mean()) for k in ("fixed", "exact", "rbf", "default")) + f"; {ci('exact')}; {ci('rbf')}")
    f = OUT / "beta_cells.csv"
    if f.exists():
        g = pd.read_csv(f).set_index(["factor"] + K).test_bacc
        L += ["", "WIDTH OF THE PROJECTED KERNEL, fixed design (minus published width; minus searched RBF)",
              f"  largest difference between factor 1 and the search cells: {(g.loc[1.0] - b['fixed']).abs().max():.1e}"]
        L += [f"  beta x {x:<4}: {c.pts(g.loc[x] - g.loc[1.0])}; {c.pts(g.loc[x] - b['rbf'])}" for x in (.25, .5, 2., 4.)]
    (OUT / "SUMMARY.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def do_all(jobs, only=None):
    from run_leakfix import keep_awake
    (OUT / "splits").mkdir(parents=True, exist_ok=True)
    data, failed = {}, []
    print("Step 1 of 3: datasets", flush=True)
    for name in only or NAMES:
        try:
            data[name] = load(name)
            i = data[name][2]
            print(f"  {name}: ok, {i['n_used']} of {i['n_full']} points, {data[name][0].shape[1]} features, {i['n_classes']} classes", flush=True)
        except Exception as e:
            failed.append(name)
            print(f"  {name}: FAILED ({e})", flush=True)
    if failed:
        raise SystemExit("Nothing was started, because these datasets are missing: " + ", ".join(failed) + "\nCheck the internet connection and start again.")
    (OUT / "datasets.csv").write_text(pd.DataFrame([dict(v[2], dataset=k, n_features=v[0].shape[1]) for k, v in data.items()]).to_csv(index=False), encoding="utf-8")
    todo = [(d, ri, *data[d][:2]) for ri in range(R) for d in data if not (OUT / "splits" / f"{d}_{ri:02d}.csv").exists()]
    print(f"Step 2 of 3: {len(todo)} splits to do, {jobs} at a time", flush=True)
    keep_awake(True)
    try:
        t0, done = time.time(), 0
        for _ in Parallel(jobs, return_as="generator_unordered")(delayed(cells)(*a) for a in todo):
            done += 1
            if done % 12 == 0 or done == len(todo):
                e = (time.time() - t0) / 60
                print(f"  [{time.strftime('%H:%M')}] {done} of {len(todo)} splits, about {e / done * (len(todo) - done):.0f} minutes left", flush=True)
        print("Step 3 of 3: width of the projected kernel, report", flush=True)
        beta(data, jobs, OUT / "beta_cells.csv")
    finally:
        keep_awake(False)
    report(failed)
    print("\nFINISHED. Results: results_newdata\\SUMMARY.txt")


if __name__ == "__main__":
    a = sys.argv[1:]
    n_jobs = int(a[a.index("--jobs") + 1]) if "--jobs" in a else 8
    if a[:1] == ["all"]:
        do_all(n_jobs)
    elif a[:1] == ["report"]:
        report()
    elif a[:1] == ["beta14"]:                       # the same check on the 14 datasets of the search
        beta({d: load_full(d) for d in m.D14}, n_jobs, OUT / "beta_cells_14.csv")
    else:
        raise SystemExit(__doc__)
