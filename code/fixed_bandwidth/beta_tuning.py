"""Load the training data once and tune only the kernel width beta, against tuning the bandwidth s (28 Dec 2026).

The plan is in PLAN_beta_tuning.md and was written before any result.  This script uses the published functions unchanged
(projected_search, pareto_search, pls_reupload_study) and the datasets already in data_cache.

Arms, all for the fixed design (projected kernel, PCA, one block, no CZ gates, largest n of 4, 8, 12 that the features allow):
  tune_s      12 bandwidths s, beta = 1/(3n Var F), 4 values of C          (the published fixed design)
  once_0.25   s = 0.25, beta = m x 1/(3n Var F) with m = 2^-5 ... 2^6, 4 values of C      (primary)
  once_0.1, once_0.5     the same at s = 0.1 and 0.5                                      (sensitivity)
  fixed_*     the same s, published beta, only C tuned                                    (control)
Shots: every Pauli expectation value is a binomial sample.  mode tuned_noisy: tuning and prediction both use the sampled
values (primary).  mode final_noisy: settings chosen without noise, final kernel sampled (the convention of the paper).

Usage: run_beta_tuning.bat 8   (or: python fixed_bandwidth/beta_tuning.py all --jobs 8; run again to resume)
Writes only to results_beta_tuning."""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC

import projected_search as m
import pareto_search as ps
from datasets_cv import BASE_SEED, load_full, resamples
from extended_study import corrected
from pls_reupload_study import reduce

OUT, R = Path("results_beta_tuning"), 20
D14 = ["pima", "ionosphere", "sonar", "ilpd", "spambase", "breast_cancer", "wine", "digits38", "digits17", "digits49",
       "pneumonia", "breast_us", "ecg200", "forda"]
MULT = [2.0 ** k for k in range(-5, 7)]
S0 = [0.25, 0.1, 0.5]
SHOTS = [100, 300, 1000, 2000, 5000, 10000, 20000, 50000, 100000]
MARGIN = 0.02


def score(K, C, ytr, yte):
    a = len(ytr)
    return float(balanced_accuracy_score(yte, SVC(kernel="precomputed", C=C).fit(K[:a, :a], ytr).predict(K[a:, :a])))


def arms(Fs, a, ytr, yte, seed, control):
    """Tune every arm on the training rows of Fs = {s: Pauli expectation values of all rows} and score the test rows."""
    rows = []

    def add(arm, grams):
        cv, key, C = ps.tune(grams, ytr, a, seed)
        rows.append(dict(arm=arm, cv=cv, key=key, C=C, test=score(grams[key], C, ytr, yte)))

    add("tune_s", {s: m._gauss(Fs[s], m.projected_gamma(Fs[s][:a])) for s in m.S_WIDE})
    for s in S0:
        g = m.projected_gamma(Fs[s][:a])
        add(f"once_{s}", {k: m._gauss(Fs[s], k * g) for k in MULT})
        if control:
            add(f"fixed_{s}", {1.0: m._gauss(Fs[s], g)})
    return rows


def split(name, ri, X, y):
    warnings.filterwarnings("ignore")
    f = OUT / "splits" / f"{name}_{ri:02d}.csv"
    if f.exists():
        return
    tr, te = resamples(y)[ri]
    seed, ytr, yte, a = BASE_SEED + ri, y[tr], y[te], len(tr)
    d = int((X[tr].std(0) > 1e-12).sum())
    n = max(q for q in (4, 8, 12) if 2 * q <= d)
    Z = np.vstack(reduce("pca", X[tr], X[te], ytr, 2 * n, seed))
    Fs = {s: m.coords(Z, s, n, 1, False) for s in m.S_WIDE}
    base = dict(dataset=name, resample=ri, n=n, ntr=a, nte=len(te))
    ex = arms(Fs, a, ytr, yte, seed, True)
    rows = [{**base, "shots": 0, "mode": "exact", **r} for r in ex]
    for S in SHOTS:
        rng = np.random.default_rng([BASE_SEED, 1228, ri, S, sum(map(ord, name))])
        N = {s: m.sample_coords(F, S, rng) for s, F in Fs.items()}
        rows += [{**base, "shots": S, "mode": "tuned_noisy", **r} for r in arms(N, a, ytr, yte, seed, False)]
        for r in ex:
            if r["arm"].startswith("fixed"):
                continue
            t = r["arm"] == "tune_s"
            s = r["key"] if t else float(r["arm"].split("_")[1])
            g = m.projected_gamma(Fs[s][:a]) * (1.0 if t else r["key"])
            rows.append({**base, "shots": S, "mode": "final_noisy", "arm": r["arm"], "cv": np.nan, "key": r["key"],
                         "C": r["C"], "test": score(m._gauss(N[s], g), r["C"], ytr, yte)})
    tmp = f.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(f)


# ------------------------------------------------------------------------------------------------ report
def ci(d):
    """d: Series indexed by (dataset, resample).  Mean over datasets per split, corrected resampled t, ratio 1/9."""
    r = corrected(d.groupby(level="resample").mean().values, 1.0, 1 / 9)
    return r["mean"], r["lo"], r["hi"]


def txt(t):
    return "%6.2f [%6.2f, %6.2f]" % tuple(100 * v for v in t)


def section(t, title):
    K = ["dataset", "resample"]
    ex = t[t["mode"] == "exact"].pivot_table(index=K, columns="arm", values="test")
    L = ["", "=" * 100, f"{title}: {ex.index.get_level_values(0).nunique()} datasets, {len(ex)} splits"]
    L += ["", "STEP 1, no shot noise: arm, balanced accuracy, minus tune_s (points, 95% interval)"]
    for a in ex.columns:
        c = ci(ex[a] - ex.tune_s)
        L.append(f"  {a:10s} {100 * ex[a].groupby(level=0).mean().mean():6.2f}   {txt(c)}  {'KEPT' if c[1] > -MARGIN else 'NOT KEPT'}")
    L.append(f"  once_0.25 - fixed_0.25 (effect of tuning beta) {txt(ci(ex['once_0.25'] - ex['fixed_0.25']))}")
    need = {}
    for mode in ("tuned_noisy", "final_noisy"):
        L += ["", f"STEP 2, {mode}: loss to tune_s without noise (points, 95% interval)",
              "  shots      " + "".join(f"{a:>30s}" for a in ["tune_s"] + [f"once_{s}" for s in S0])]
        ok = {}
        q = t[t["mode"] == mode]
        for S in SHOTS:
            p, line = q[q.shots == S].pivot_table(index=K, columns="arm", values="test"), f"  {S:7d}    "
            for a in ["tune_s"] + [f"once_{s}" for s in S0]:
                c = ci(p[a] - ex.tune_s)
                ok.setdefault(a, []).append(c[1] > -MARGIN)
                line += f"{txt(c):>30s}"
            L.append(line)
        for a, v in ok.items():
            need[mode, a] = next((SHOTS[i] for i in range(len(v)) if all(v[i:])), None)
        size = t.drop_duplicates(K)
        L += ["", f"  shots needed ({mode}) and loading cost, 3 x circuits x shots, geometric mean over splits"]
        cost = {}
        for a in ok:
            c = 3 * ((len(m.S_WIDE) if a == "tune_s" else 1) * size.ntr + size.nte)
            S = need[mode, a]
            cost[a] = np.exp(np.log(c * S).mean()) if S else np.nan
            r = cost["tune_s"] / cost[a]
            L.append(f"    {a:10s} shots needed {S or 'more than ' + str(SHOTS[-1])}; cost {cost[a]:.3g}; saving against tune_s {r:.2f}")
    return L


def report():
    t = pd.concat([pd.read_csv(f) for f in sorted((OUT / "splits").glob("*.csv"))], ignore_index=True)
    t.to_csv(OUT / "cells.csv", index=False)
    L = ["LOAD ONCE AND TUNE THE KERNEL WIDTH, against tuning the bandwidth (see PLAN_beta_tuning.md)", check(t)]
    for title, g in (("14 SEARCH DATASETS", t[t.dataset.isin(D14)]), ("12 NEW DATASETS", t[~t.dataset.isin(D14)])):
        if len(g):
            L += section(g, title)
    ex = t[t["mode"] == "exact"].pivot_table(index=["dataset", "resample"], columns="arm", values="test")
    L += ["", "PER DATASET, no shot noise: tune_s, once_0.25, difference [95% interval]"]
    for d, g in ex.groupby(level=0):
        c = corrected((g["once_0.25"] - g.tune_s).values, 1.0, 1 / 9)
        L.append(f"  {d:16s} {100 * g.tune_s.mean():6.1f} {100 * g['once_0.25'].mean():6.1f}  {txt((c['mean'], c['lo'], c['hi']))}")
    (OUT / "SUMMARY.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def check(t):
    """tune_s without noise must equal the fixed design of the paper, split by split (saved cells of both studies)."""
    p = []
    for f in ("results_projected/search/cells.csv", "results_newdata/cells.csv"):
        if Path(f).exists():
            c = pd.read_csv(f, low_memory=False)
            p.append(c[c.design.isin([f"pca_n{n}_B1_nocz" for n in (4, 8, 12)]) & (c.landmarks.astype(str) == "proj")])
    if not p:
        return "CHECK: no saved cells found, published scores not compared"
    k = ["dataset", "resample", "n"]
    p = pd.concat(p).drop_duplicates(k)[k + ["test_bacc"]]
    x = t[(t["mode"] == "exact") & (t.arm == "tune_s")].merge(p, on=k, how="left")
    d = (x.test - x.test_bacc).abs()
    bad = sorted(set(x.dataset[d > 1e-9]))
    return (f"CHECK: {int((d <= 1e-9).sum())} of {len(x)} splits equal the published fixed design exactly; "
            f"not compared {int(d.isna().sum())}; largest difference {d.max():.4f}" + (f"; differing: {', '.join(bad)}" if bad else ""))


def do_all(jobs, only=None):
    import new_datasets as nd
    from run_leakfix import keep_awake
    (OUT / "splits").mkdir(parents=True, exist_ok=True)
    data, failed = {}, []
    print("Step 1 of 3: datasets", flush=True)
    for name in only or D14 + nd.NAMES:
        try:
            data[name] = load_full(name) if name in D14 else nd.load(name)
            print(f"  {name}: ok, {len(data[name][1])} points, {data[name][0].shape[1]} features", flush=True)
        except Exception as e:
            failed.append(name)
            print(f"  {name}: FAILED ({e})", flush=True)
    if failed:
        raise SystemExit("Nothing was started, because these datasets are missing: " + ", ".join(failed))
    todo = [(d, ri, *data[d][:2]) for ri in range(R) for d in data if not (OUT / "splits" / f"{d}_{ri:02d}.csv").exists()]
    print(f"Step 2 of 3: {len(todo)} splits to do, {jobs} at a time", flush=True)
    keep_awake(True)
    try:
        t0, done = time.time(), 0
        for _ in Parallel(jobs, return_as="generator_unordered")(delayed(split)(*a) for a in todo):
            done += 1
            if done % 13 == 0 or done == len(todo):
                e = (time.time() - t0) / 60
                print(f"  [{time.strftime('%H:%M')}] {done} of {len(todo)} splits, about {e / done * (len(todo) - done):.0f} minutes left", flush=True)
    finally:
        keep_awake(False)
    print("Step 3 of 3: report", flush=True)
    report()
    print("\nFINISHED. Results: results_beta_tuning\\SUMMARY.txt and results_beta_tuning\\cells.csv")


if __name__ == "__main__":
    a = sys.argv[1:]
    n_jobs = int(a[a.index("--jobs") + 1]) if "--jobs" in a else 8
    if a[:1] == ["all"]:
        do_all(n_jobs)
    elif a[:1] == ["report"]:
        report()
    else:
        raise SystemExit(__doc__)
