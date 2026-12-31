"""Why does point-by-point noise cost less accuracy than pair-by-pair noise?  Exploratory; see PLAN_noise_structure.md.

Usage: run_noise_structure.bat 8      (or: python finite_shots/noise_structure.py all --jobs 8; run again to resume)
       python finite_shots/noise_structure.py summary        only writes SUMMARY.txt again
Run it in the code folder, next to cz_mechanism.py.  Uses the datasets saved by that run (results_cz_mechanism/data) and
loads them again if they are missing.  Writes only to results_noise_structure.  Simulation only."""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import cz_mechanism as m          # first: sets the one-thread limits before numpy is loaded
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

D, SHOTS, CS = m.D, m.SHOTS, m.CS
ARMS = ("point", "fresh", "indep", "scaled", "pair", "sized")


def measure(r, S, rng):
    return 2 * rng.binomial(S, ((1 + r) / 2).clip(0, 1)) / S - 1


def point_var(a, b, S):
    """Exact variance of each entry of the point-by-point estimate (independent Bloch components, product over qubits)."""
    second, K = 1.0, 1.0
    for q in range(a.shape[1]):
        x, y = a[:, q], b[:, q]
        dot = x @ y.T
        x2, y2 = x ** 2, y ** 2
        both = (x2 + (1 - x2).clip(0) / S) @ (y2 + (1 - y2).clip(0) / S).T
        second = second * (1 + 2 * dot + dot ** 2 - x2 @ y2.T + both) / 4
        K = K * (1 + dot) / 2
    return (second - K ** 2).clip(0)


def centred_rows(Ee, E):
    """Error of the prediction rows after centring with the training error (what an SVM decision can feel)."""
    return Ee - Ee.mean(1)[:, None] - E.mean(0) + E.mean()


def norm(E):
    return float(np.sqrt((E ** 2).sum()))


def repair(K):
    """Negative eigenvalues set to zero (as m.psd), and their share before the repair."""
    e, V = np.linalg.eigh(K)
    return (V * e.clip(0)) @ V.T, float(-e[e < 0].sum() / abs(e).sum())


def tuned(P, Kv, y, Ke, ye, folds):
    """C by 3-fold CV: fitted on P, validated on the rows of Kv; then the test score."""
    v = [np.mean([m.score(P[np.ix_(t, t)], y[t], Kv[np.ix_(u, t)], y[u], C) for t, u in folds]) for C in CS]
    C = CS[int(np.argmax(v))]
    return m.score(P, y, Ke, ye, C), C


def job(name, ri, c, names, out, data, draws):
    f = out / "parts" / f"{name}_{ri}.csv"
    if f.exists():
        return
    z = np.load(data / f"{name}.npz")
    X, y = z["X"], z["y"]
    tr, te = D.resamples(y)[ri]
    yt, ye = y[tr], y[te]
    g = c.set_index("design")
    order = sorted(g.index)
    folds = list(m.StratifiedKFold(3, shuffle=True, random_state=D.BASE_SEED + ri).split(yt, yt))
    rows = []
    for des in [d for d in order if d.endswith("_nocz")]:
        p = g.loc[des]
        n, B = int(p.n), int(p.B)
        A, E = m.reduce(p.method, X[tr], X[te], yt, int(p.k), D.BASE_SEED + ri)
        ba, be = m.bloch(A, p.s_star, n, B), m.bloch(E, p.s_star, n, B)
        K, Kt = m.pk(ba, ba), m.pk(be, ba)
        size = norm(m.centre(K))
        exact = m.score(K, yt, Kt, ye, p.C_star)
        row = dict(dataset=name, resample=ri, design=des[:-5], n=n, B=B, N=len(tr), saved=100 * p.test_bacc, exact=exact)
        got = {}
        plan = {S: (np.sqrt(point_var(ba, ba, S)), np.sqrt(point_var(be, ba, S))) for S in SHOTS}
        for dr in range(draws):
            rng = np.random.default_rng([41 + 100 * dr, names.index(name), ri, order.index(des)])
            for S in SHOTS:
                sd, sde = plan[S]
                qa, qe, qa2 = measure(ba, S, rng), measure(be, S, rng), measure(ba, S, rng)
                T, Te = m.unit(m.pk(qa, qa)), m.pk(qe, qa)
                u = np.triu(sd * rng.standard_normal(K.shape), 1)
                I, Ie = u + u.T, sde * rng.standard_normal(Kt.shape)
                f1 = norm(m.centre(T - K)) / norm(m.centre(I))
                f2 = norm(centred_rows(Te - Kt, T - K)) / norm(centred_rows(Ie, f1 * I))
                R, Re = m.sample_pairs(K, Kt, S, rng)
                Sm = max(10, int(round(S * (norm(m.centre(T - K)) / norm(m.centre(R - K))) ** 2)))
                pa, pe = measure(ba, Sm, rng), measure(be, Sm, rng)
                kernels = {"point": (T, None, Te), "fresh": (T, m.pk(qa, qa2), m.pk(qe, qa2)),
                           "indep": (m.unit(K + I), None, Kt + Ie), "scaled": (m.unit(K + f1 * I), None, Kt + f2 * Ie),
                           "pair": (R, None, Re), "sized": (m.unit(m.pk(pa, pa)), None, m.pk(pe, pa))}
                got.setdefault(f"matched_{S}", []).append(Sm)
                done = None
                for arm in ARMS:
                    R, Kv, Ke = kernels[arm]
                    if arm == "fresh":                       # same training matrix as point
                        P, neg, err = done
                    else:
                        P, neg = repair(R)
                        err = norm(m.centre(R - K)) / size
                        if arm == "point":
                            done = P, neg, err
                    acc, C = tuned(P, P if Kv is None else Kv, yt, Ke, ye, folds)
                    res = dict(acc=acc, logC=np.log10(C), fixC=m.score(P, yt, Ke, ye, p.C_star), neg=neg, err=err,
                               entry=float(np.sqrt(((R - K) ** 2).mean())),
                               errpred=norm(centred_rows(Ke - Kt, R - K)) / Kt.size ** .5)
                    for k, v in res.items():
                        got.setdefault(f"{k}_{arm}_{S}", []).append(v)
                    row[f"acc_{arm}_{S}_draw{dr}"] = acc
        row.update({k: float(np.mean(v)) for k, v in got.items()})
        rows.append(row)
    tmp = f.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, f)


def summary(out, total):
    files = sorted((out / "parts").glob("*.csv"))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d.to_csv(out / "cells.csv", index=False)
    for a in ARMS:
        for S in SHOTS:
            d[f"loss_{a}_{S}"] = d.exact - d[f"acc_{a}_{S}"]
            d[f"lossfix_{a}_{S}"] = d.exact - d[f"fixC_{a}_{S}"]

    def by(g):
        return g.drop(columns=["design"]).groupby([g.dataset, g.design]).mean(numeric_only=True).groupby("dataset").mean()

    w = by(d)
    w.to_csv(out / "by_dataset.csv")
    L = []
    say = L.append

    def diff(w, a, b, dec=2):
        x = w[a] - w[b]
        mean, lo, hi = m.ci(x)
        return f"{mean:7.{dec}f} [{lo:7.{dec}f},{hi:7.{dec}f}]  >0 on {(x > 0).sum()} of {len(x)}", lo, hi

    say("WHY DOES POINT-BY-POINT NOISE COST LESS ACCURACY?  Exploratory; circuit without CZ gates only.")
    say(f"{len(files)} of {total} dataset-splits done{'' if len(files) == total else '  *** NOT COMPLETE: run the .bat again ***'}; "
        f"{d.dataset.nunique()} datasets, {len(d)} rows")
    e = (d.exact - d.saved).abs()
    say(f"Check: {(e < 1e-6).sum()} of {len(e)} exact scores equal the saved ones; largest difference {e.max():.2f} points\n")
    say("A. ACCURACY LOST AGAINST THE EXACT KERNEL (balanced accuracy, points) and properties of the sampled matrices")
    for S in SHOTS:
        say(f" {S} shots (sized: {w[f'matched_{S}'].median():.0f} shots per circuit, median over datasets)")
        say(f"   {'arm':<8}{'lost, C tuned':>30}{'lost, saved C':>16}{'entry error':>13}{'centred error':>15}{'centred pred.':>15}{'neg. eig. share':>17}{'mean log10 C':>14}")
        for a in ARMS:
            q, lo, hi = m.ci(w[f"loss_{a}_{S}"])
            say(f"   {a:<8}{f'{q:.2f} [{lo:.2f},{hi:.2f}]':>30}{w[f'lossfix_{a}_{S}'].mean():16.2f}{w[f'entry_{a}_{S}'].mean():13.4f}{w[f'err_{a}_{S}'].mean():15.3f}"
                f"{w[f'errpred_{a}_{S}'].mean():15.4f}{w[f'neg_{a}_{S}'].mean():17.4f}{w[f'logC_{a}_{S}'].mean():14.2f}")
    pairs = [("scaled", "point", "consistency, equal centred error (Q1a)"), ("pair", "sized", "consistency, pair-sized error (Q1b)"),
             ("fresh", "point", "training-prediction link only (Q2)"), ("indep", "scaled", "row/column part made independent (Q3)"),
             ("point", "sized", "size, consistent errors"), ("scaled", "pair", "size, independent errors"),
             ("pair", "point", "as measured: pair - point")]
    ok = {}
    for title, pre, sub in (("B. DIFFERENCES IN ACCURACY LOST, C tuned again (positive = the first arm loses more)", "loss", SHOTS),
                            ("C. THE SAME AT THE SAVED C (descriptive)", "lossfix", SHOTS)):
        say("\n" + title)
        for S in sub:
            for a, b, lab in pairs:
                t, lo, hi = diff(w, f"{pre}_{a}_{S}", f"{pre}_{b}_{S}")
                if pre == "loss" and S == 1000:
                    ok[a, b] = lo > 0
                say(f"  {S:>6}  {a + ' - ' + b:<15}{lab:<40}{t}")
    say("\nD. BY NUMBER OF QUBITS, 1000 shots, C tuned (descriptive)")
    for n in (4, 8, 12):
        g = by(d[d.n == n])
        for a, b, lab in pairs[:3] + pairs[-1:]:
            if len(g) > 1:
                say(f"  {n:>2} qubits  {a + ' - ' + b:<15}{lab:<40}{diff(g, f'loss_{a}_1000', f'loss_{b}_1000')[0]}")
    say("\nE. SHARE OF NEGATIVE EIGENVALUES before repair, 1000 shots")
    for a, b in (("scaled", "point"), ("pair", "sized")):
        t, lo, hi = diff(w, f"neg_{a}_1000", f"neg_{b}_1000", 4)
        ok["neg", a] = lo > 0
        say(f"  {a + ' - ' + b:<15}{t}")
    say("\nF. PREDICTIONS WRITTEN BEFORE THE RUN (1000 shots)")
    v = lambda *k: "holds" if all(ok[i] for i in k) else "DOES NOT HOLD"
    say(f"  Q1 (main) consistent errors cost less at equal centred size {v(('scaled', 'point'), ('pair', 'sized'))}")
    say(f"      point-sized errors: {v(('scaled', 'point'))}; pair-sized errors: {v(('pair', 'sized'))}")
    say(f"  Q2 breaking the training-prediction link costs accuracy     {v(('fresh', 'point'))}")
    say(f"  Q3 the row and column part would cost more if independent   {v(('indep', 'scaled'))}")
    say(f"  Q4 fewer negative eigenvalues with consistent errors        {v(('neg', 'scaled'), ('neg', 'pair'))}")
    if len(files) < total or d.dataset.nunique() < 26:
        say("  *** Part of the data only: do not read these verdicts as results. ***")
    txt = "\n".join(L) + "\n"
    (out / "SUMMARY.txt").write_text(txt, encoding="utf-8")
    print(txt)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["all", "summary"])
    a.add_argument("--jobs", type=int, default=8)
    a.add_argument("--splits", type=int, default=20)
    a.add_argument("--draws", type=int, default=3)
    a.add_argument("--datasets", default="")
    a.add_argument("--out", default="results_noise_structure")
    a.add_argument("--data", default="results_cz_mechanism/data")
    a.add_argument("--old", default="results_projected/joint_nocz/ps_cells.csv")
    a.add_argument("--new", default="results_newdata/cells.csv")
    a.add_argument("--cache", default="data_cache")
    a = a.parse_args()
    out, data = Path(a.out), Path(a.data)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    c = m.saved_designs(a.old, a.new)
    names = sorted(c.dataset.unique())
    assert len(names) == 26 and len(c) == 8640, f"expected 26 datasets and 8640 rows, found {len(names)} and {len(c)}"
    use = a.datasets.split(",") if a.datasets else names
    todo = [(n, r) for r in range(a.splits) for n in use]
    mark, settings = out / "settings.txt", f"draws {a.draws}"
    if mark.exists() and mark.read_text() != settings:
        sys.exit(f"{out} was started with other settings ({mark.read_text()}). Use another --out folder.")
    mark.write_text(settings)
    if a.mode == "all":
        if any(not (data / f"{n}.npz").exists() for n in use):
            data = out / "data"
            data.mkdir(exist_ok=True)
            for n in use:
                if not (data / f"{n}.npz").exists():
                    X, y, _ = D.load_full(n, cache=a.cache)
                    if n in ("climate_crashes", "segment"):
                        X = X[:, 2:]
                    np.savez(data / f"{n}.npz", X=X, y=y)
        left = [(n, r) for n, r in todo if not (out / "parts" / f"{n}_{r}.csv").exists()]
        print(f"{len(todo) - len(left)} of {len(todo)} dataset-splits already done; {len(left)} to do with {a.jobs} processes", flush=True)
        t0 = time.time()
        run = Parallel(n_jobs=a.jobs, return_as="generator_unordered")(
            delayed(job)(n, r, c[(c.dataset == n) & (c["resample"] == r)], names, out, data, a.draws) for n, r in left)
        for i, _ in enumerate(run, 1):
            if i % 5 == 0 or i == len(left):
                t = (time.time() - t0) / 60
                print(f"  {i} of {len(left)} done, {t:.0f} min, about {t / i * (len(left) - i):.0f} min left", flush=True)
    summary(out, len(todo))


if __name__ == "__main__":
    main()
