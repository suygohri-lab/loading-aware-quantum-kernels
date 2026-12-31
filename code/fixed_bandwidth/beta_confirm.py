"""Confirmation run: load the training data once at s = 0.5 and tune only beta and C, on datasets not used before.

The plan is in PLAN_beta_confirm.md and was written before any result on these datasets.  Uses the published functions and
beta_tuning.py unchanged.
Usage: run_beta_confirm.bat 8   (or: python fixed_bandwidth/beta_confirm.py all --jobs 8; run again to resume)
       python fixed_bandwidth/beta_confirm.py data      only downloads and checks the datasets
Writes only to results_beta_confirm; the datasets go to data_cache."""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import sys
import time
import warnings
from pathlib import Path

import beta_tuning as b          # sets the one-thread limits before numpy is loaded
import numpy as np
import pandas as pd
from scipy.stats import t as student
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from joblib import Parallel, delayed

import datasets_cv as D

m, ps = b.m, b.ps
OUT, R, DRAWS, S_FIX, CAP = Path("results_beta_confirm"), 20, 3, 0.5, 500
OPENML = {"steel_plates": (1504, "steel-plates-fault"), "waveform": (60, "waveform-5000"), "satimage": (182, "satimage"),
          "mfeat_fourier": (14, "mfeat-fourier"), "texture": (40499, "texture"),
          "wall_robot": (1497, "wall-robot-navigation"), "theorem": (1475, "first-order-theorem-proving"),
          "eeg_eye": (1471, "eeg-eye-state"), "magic": (1120, "MagicTelescope"), "heart_statlog": (53, "heart-statlog"),
          "parkinsons": (1488, "parkinsons"), "har": (1478, "har"),
          "gesture": (4538, "GesturePhaseSegmentationProcessed")}
UCR = {"mote_strain": ("MoteStrain", 1272, 84), "strawberry": ("Strawberry", 983, 235)}


def load(name):
    """Raw features and labels of one dataset, capped at 500 points as in the paper.  Raises if a condition fails."""
    if name in UCR:
        D.UCR_TS.update(UCR)
        X, y, _ = D.load_full(name)
    else:
        did, title = OPENML[name]
        d = datasets.fetch_openml(data_id=did, as_frame=True, data_home="data_cache", parser="auto")
        if d.details["name"].lower() != title.lower():
            raise ValueError(f"OpenML {did} is {d.details['name']!r}, expected {title!r}")
        F = d.data[[c for c in d.data.columns if c.lower() != "id"]]
        if name == "steel_plates":
            if F.shape[1] != 33:
                raise ValueError(f"{F.shape[1]} features, expected 33")
            F = F.iloc[:, :27]
        if not all(pd.api.types.is_numeric_dtype(F[c]) for c in F.columns):
            raise ValueError("not all columns are numeric")
        if F.isna().any().any():
            raise ValueError("missing values")
        X, y = F.to_numpy(float), LabelEncoder().fit_transform(d.target.astype(str))
        if len(y) > CAP:
            if np.bincount(y).min() < 2:
                raise ValueError("a class with one point")
            X, _, y, _ = train_test_split(X, y, train_size=CAP, stratify=y, random_state=D.BASE_SEED)
    if X.shape[1] < 8 or np.bincount(y).min() < 20:
        raise ValueError(f"{X.shape[1]} features, smallest class {np.bincount(y).min()} points")
    return X, y


def arms(Fs, a, ytr, yte, seed):
    """Settings of the three arms, tuned on the training rows and scored on the test rows."""
    g = m.projected_gamma(Fs[S_FIX][:a])
    sets = {"tune_s": {s: m._gauss(Fs[s], m.projected_gamma(Fs[s][:a])) for s in m.S_WIDE},
            "once": {k: m._gauss(Fs[S_FIX], k * g) for k in b.MULT},
            "fixed": {1.0: m._gauss(Fs[S_FIX], g)}}
    rows = []
    for arm, grams in sets.items():
        cv, key, C = ps.tune(grams, ytr, a, seed)
        rows.append(dict(arm=arm, cv=cv, key=key, C=C, test=b.score(grams[key], C, ytr, yte)))
    return rows


def split(name, ri, X, y):
    warnings.filterwarnings("ignore")
    f = OUT / "splits" / f"{name}_{ri:02d}.csv"
    if f.exists():
        return
    tr, te = b.resamples(y)[ri]
    seed, ytr, yte, a = b.BASE_SEED + ri, y[tr], y[te], len(tr)
    d = int((X[tr].std(0) > 1e-12).sum())
    n = max(q for q in (4, 8, 12) if 2 * q <= d)
    Z = np.vstack(b.reduce("pca", X[tr], X[te], ytr, 2 * n, seed))
    Fs = {s: m.coords(Z, s, n, 1, False) for s in m.S_WIDE}
    base = dict(dataset=name, resample=ri, n=n, ntr=a, nte=len(te))
    rows = [{**base, "shots": 0, "draw": 0, **r} for r in arms(Fs, a, ytr, yte, seed)]
    for S in b.SHOTS:
        for k in range(DRAWS):
            rng = np.random.default_rng([b.BASE_SEED, 1229, ri, S, k, sum(map(ord, name))])
            N = {s: m.sample_coords(F, S, rng) for s, F in Fs.items()}
            rows += [{**base, "shots": S, "draw": k, **r} for r in arms(N, a, ytr, yte, seed)]
    tmp = f.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(f)


def by_dataset(d):
    v = d.groupby(level="dataset").mean()
    q = student.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - q, v.mean() + q


def report(left_out=None):
    t = pd.concat([pd.read_csv(f) for f in sorted((OUT / "splits").glob("*.csv"))], ignore_index=True)
    t.to_csv(OUT / "cells.csv", index=False)
    K = ["dataset", "resample"]
    W = t.groupby(K + ["shots", "arm"]).test.mean().unstack(["shots", "arm"])
    ex, names = W[0], ["tune_s", "once", "fixed"]
    L = ["CONFIRMATION RUN: load once at s = 0.5, tune beta and C (see PLAN_beta_confirm.md)",
         f"{t.dataset.nunique()} datasets, {len(W)} splits, {DRAWS} noise draws per split",
         (OUT / "datasets.txt").read_text(encoding="utf-8").strip() if (OUT / "datasets.txt").exists() else "", "",
         "NO SHOT NOISE: balanced accuracy, minus tune_s over splits, with datasets as units"]
    for a in names:
        L.append(f"  {a:7s} {100 * ex[a].groupby(level=0).mean().mean():6.2f}  {b.txt(b.ci(ex[a] - ex.tune_s))}  {b.txt(by_dataset(ex[a] - ex.tune_s))}")
    L += [f"  once - fixed {b.txt(b.ci(ex.once - ex.fixed))}", "",
          "SHOTS: loss to tune_s without noise, points, 95% interval over splits", "  shots  " + "".join(f"{a:>28s}" for a in names)]
    ok = {a: [] for a in names}
    for S in b.SHOTS:
        c = {a: b.ci(W[S][a] - ex.tune_s) for a in names}
        for a in names:
            ok[a].append(c[a][1] > -b.MARGIN)
        L.append(f"  {S:7d}" + "".join(f"{b.txt(c[a]):>28s}" for a in names))
    size, cost = t.drop_duplicates(K), {}
    L += ["", "SHOTS NEEDED AND LOADING COST (3 x circuits x shots, geometric mean over splits)"]
    for a in names:
        S = next((b.SHOTS[i] for i in range(len(b.SHOTS)) if all(ok[a][i:])), None)
        c = 3 * ((len(m.S_WIDE) if a == "tune_s" else 1) * size.ntr + size.nte)
        cost[a] = np.exp(np.log(c * S).mean()) if S else np.nan
        L.append(f"  {a:7s} shots needed {S or 'more than ' + str(b.SHOTS[-1])}; cost {cost[a]:.3g}; saving against tune_s {cost['tune_s'] / cost[a]:.2f}")
    L += ["", "NEARLY EQUAL LOADING COST: once at 10 S shots minus tune_s at S shots, over splits, with datasets as units"]
    for S in (1000, 2000):
        d = W[10 * S]["once"] - W[S]["tune_s"]
        L.append(f"  S = {S}: {b.txt(b.ci(d))}  {b.txt(by_dataset(d))}")
    A, B = b.ci(ex.once - ex.tune_s)[1] > -b.MARGIN, bool(cost["tune_s"] / cost["once"] > 1)
    L += ["", f"DECISION: A accuracy kept without noise: {'yes' if A else 'NO'}; B saving above 1 with shots counted: {'yes' if B else 'NO'}"
          f"  ->  {'CONFIRMED' if A and B else 'NOT CONFIRMED'}", "", "PER DATASET, no shot noise: n, tune_s, once, difference"]
    nq = t.groupby("dataset").n.first()
    for d, g in ex.groupby(level=0):
        c = b.corrected((g.once - g.tune_s).values, 1.0, 1 / 9)
        L.append(f"  {d:14s} {nq[d]:3d} {100 * g.tune_s.mean():6.1f} {100 * g.once.mean():6.1f}  {b.txt((c['mean'], c['lo'], c['hi']))}")
    (OUT / "SUMMARY.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def get_data(only=None):
    (OUT / "splits").mkdir(parents=True, exist_ok=True)
    data, L = {}, []
    print("Step 1 of 3: datasets", flush=True)
    for name in only or [*OPENML, *UCR]:
        try:
            X, y = data[name] = load(name)
            L.append(f"  {name}: used, {len(y)} points, {X.shape[1]} features, {len(np.unique(y))} classes")
        except Exception as e:
            data.pop(name, None)
            L.append(f"  {name}: LEFT OUT ({type(e).__name__}: {str(e)[:150]})")
        print(L[-1], flush=True)
    (OUT / "datasets.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"  {len(data)} datasets can be used", flush=True)
    return data


def do_all(jobs, only=None, least=10):
    from run_leakfix import keep_awake
    data = get_data(only)
    if len(data) < least:
        raise SystemExit(f"Nothing was started: the plan needs at least {least} datasets. Check the internet connection and start again.")
    todo = [(d, ri, *data[d]) for ri in range(R) for d in data if not (OUT / "splits" / f"{d}_{ri:02d}.csv").exists()]
    print(f"Step 2 of 3: {len(todo)} splits to do, {jobs} at a time", flush=True)
    keep_awake(True)
    try:
        t0, done = time.time(), 0
        for _ in Parallel(jobs, return_as="generator_unordered")(delayed(split)(*a) for a in todo):
            done += 1
            if done % 10 == 0 or done == len(todo):
                e = (time.time() - t0) / 60
                print(f"  [{time.strftime('%H:%M')}] {done} of {len(todo)} splits, about {e / done * (len(todo) - done):.0f} minutes left", flush=True)
    finally:
        keep_awake(False)
    print("Step 3 of 3: report", flush=True)
    report()
    print("\nFINISHED. Results: results_beta_confirm\\SUMMARY.txt and results_beta_confirm\\cells.csv")


if __name__ == "__main__":
    a = sys.argv[1:]
    n_jobs = int(a[a.index("--jobs") + 1]) if "--jobs" in a else 8
    if a[:1] == ["all"]:
        do_all(n_jobs)
    elif a[:1] == ["data"]:
        get_data()
    elif a[:1] == ["report"]:
        report()
    else:
        raise SystemExit(__doc__)
