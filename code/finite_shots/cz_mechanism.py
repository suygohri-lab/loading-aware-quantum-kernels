"""Why does the accuracy gain of the CZ gates disappear at finite shots?  Exploratory; see PLAN_cz_mechanism.md.

Usage: run_cz_mechanism.bat 8        (or: python finite_shots/cz_mechanism.py all --jobs 8; run again to resume)
       python finite_shots/cz_mechanism.py summary          only writes SUMMARY.txt again
       python finite_shots/cz_mechanism.py all --datasets wine,sonar --splits 2 --out results_cz_test     small test
Run it in the code folder.  Reads results_projected/joint_nocz/ps_cells.csv, results_newdata/cells.csv and data_cache.
Writes only to results_cz_mechanism.  Simulation only: no quantum hardware, no change to any saved result."""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"                       # before numpy; the processes share the cores
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse.linalg import eigsh
from scipy.stats import spearmanr, t as student
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

import datasets_cv as D
from pls_reupload_study import reduce
from reupload_scaling_study import reupload_states

warnings.filterwarnings("ignore")
D.OPENML.update({"qsar_biodeg": (1494, 1055, 41), "vehicle": (54, 846, 18), "segment": (40984, 2310, 18),
                 "climate_crashes": (1467, 540, 20), "ozone_8hr": (1487, 2534, 72), "madelon": (1485, 2600, 500),
                 "kc1": (1067, 2109, 21), "pc4": (1049, 1458, 37)})
D.UCR_TS.update({"gunpoint": ("GunPoint", 200, 150), "italy_power": ("ItalyPowerDemand", 1096, 24),
                 "ecg_fivedays": ("ECGFiveDays", 884, 136), "two_lead_ecg": ("TwoLeadECG", 1162, 82)})
SHOTS, CS, DRAWS, SPLITS = (1000, 10000, 100000), (.1, 1, 10, 100), 3, 20
ARMS = ("cz_pair", "no_point", "no_pair")


def saved_designs(old, new):
    c = pd.concat([pd.read_csv(old), pd.read_csv(new)])
    return c[(c.family == "q") & (c.landmarks.astype(str) == "full") & c.design.str.match(r"(pca|pls)_n\d+_B\d")]


# ------------------------------------------------------------------ kernels (as in equal_shots.py)
def bloch(X, s, n, B):
    out = []
    for q in range(n):
        p = reupload_states(X[:, sum([[2 * n * b + q, 2 * n * b + n + q] for b in range(B)], [])], s, 1, B, cz=False)
        z = p[:, 0].conj() * p[:, 1]
        out.append(np.stack([2 * z.real, 2 * z.imag, abs(p[:, 0]) ** 2 - abs(p[:, 1]) ** 2], 1))
    return np.stack(out, 1)


def pk(a, b):
    K = 1
    for q in range(a.shape[1]):
        K = K * (1 + a[:, q] @ b[:, q].T) / 2
    return K


def unit(K):
    K = (K + K.T) / 2
    np.fill_diagonal(K, 1)
    return K


def psd(K):
    e, V = np.linalg.eigh(K)
    return (V * e.clip(0)) @ V.T


def sample_pairs(K, Ke, S, rng):
    u = np.triu(rng.binomial(S, K.clip(0, 1)) / S, 1)
    return unit(u + u.T), rng.binomial(S, Ke.clip(0, 1)) / S


def sample_points(a, e, S, rng):
    q = lambda r: 2 * rng.binomial(S, ((1 + r) / 2).clip(0, 1)) / S - 1
    qa, qe = q(a), q(e)
    return unit(pk(qa, qa)), pk(qe, qa)


# ------------------------------------------------------------------ measures
def centre(K):
    return K - K.mean(0) - K.mean(1)[:, None] + K.mean()


def effdim(Kc):
    return float(np.trace(Kc) ** 2 / (Kc ** 2).sum())


def align(Kc, L):
    return float((Kc * L).sum() / np.sqrt((Kc ** 2).sum() * (L ** 2).sum()))


def score(K, y, Ke, ye, C):
    return 100 * balanced_accuracy_score(ye, SVC(kernel="precomputed", C=C).fit(K, y).predict(Ke))


def tuned_score(K, y, Ke, ye, folds):
    v = [np.mean([score(K[np.ix_(t, t)], y[t], K[np.ix_(v_, t)], y[v_], C) for t, v_ in folds]) for C in CS]
    return score(K, y, Ke, ye, CS[int(np.argmax(v))])


class Exact:
    """Exact training kernel with its centred spectrum."""
    def __init__(self, K, Y, L):
        self.K, self.Kc = K, centre(K)
        lam, V = np.linalg.eigh(self.Kc)
        self.lam, self.energy = lam, ((V.T @ Y) ** 2).sum(1) / (Y ** 2).sum()
        off = K[~np.eye(len(K), dtype=bool)]
        p = lam[::-1].clip(0) / lam.clip(0).sum()
        self.stats = dict(mean=off.mean(), sd=off.std(), effdim=effdim(self.Kc), kta=align(self.Kc, L),
                          top1=p[0], top5=p[:5].sum(), top20=p[:20].sum(), dims90=int((np.cumsum(p) < .9).sum()) + 1,
                          norm=float(np.sqrt((self.Kc ** 2).sum())))

    def noise(self, Kn):
        E = centre(Kn - self.K)
        edge = float(abs(eigsh(E, k=1, which="LM", return_eigenvectors=False, v0=np.ones(len(E)) + np.arange(len(E)) % 7,
                               tol=1e-4)[0]))
        return dict(err=float(np.sqrt((E ** 2).sum())) / self.stats["norm"], edge=edge,
                    hidden=float(self.energy[self.lam < edge].sum()), dims_above=int((self.lam >= edge).sum()))


# ------------------------------------------------------------------ one dataset and split
def job(name, ri, c, names, out, draws):
    f = out / "parts" / f"{name}_{ri}.csv"
    if f.exists():
        return
    z = np.load(out / "data" / f"{name}.npz")
    X, y = z["X"], z["y"]
    tr, te = D.resamples(y)[ri]
    yt, ye = y[tr], y[te]
    g = c.set_index("design")
    order = sorted(g.index)
    Y = (yt[:, None] == np.unique(yt)[None, :]).astype(float)
    Y -= Y.mean(0)
    L = Y @ Y.T
    folds = list(StratifiedKFold(3, shuffle=True, random_state=D.BASE_SEED + ri).split(yt, yt))
    rows = []
    for des in [d for d in order if not d.endswith("_nocz")]:
        p, q = g.loc[des], g.loc[des + "_nocz"]
        n, B = int(p.n), int(p.B)
        A, E = reduce(p.method, X[tr], X[te], yt, int(p.k), D.BASE_SEED + ri)
        a, e = reupload_states(A, p.s_star, n, B), reupload_states(E, p.s_star, n, B)
        ba, be = bloch(A, q.s_star, n, B), bloch(E, q.s_star, n, B)
        K = dict(cz=(abs(a.conj() @ a.T) ** 2, abs(e.conj() @ a.T) ** 2), no=(pk(ba, ba), pk(be, ba)))
        x = {k: Exact(v[0], Y, L) for k, v in K.items()}
        a = reupload_states(A, q.s_star, n, B)
        same = Exact(abs(a.conj() @ a.T) ** 2, Y, L)
        row = dict(dataset=name, resample=ri, design=des, n=n, B=B, N=len(tr), s_cz=p.s_star, s_no=q.s_star,
                   saved_cz=100 * p.test_bacc, saved_no=100 * q.test_bacc,
                   acc_cz=score(K["cz"][0], yt, K["cz"][1], ye, p.C_star),
                   acc_no=score(K["no"][0], yt, K["no"][1], ye, q.C_star))
        for k, v in (("cz", x["cz"]), ("no", x["no"]), ("czs", same)):
            row.update({f"{m}_{k}": u for m, u in v.stats.items()})
        got = {}
        for dr in range(draws):
            sd = [100 * dr, names.index(name), ri, order.index(des)]
            r1 = np.random.default_rng([21 + sd[0]] + sd[1:])        # the stream of equal_shots.py (Table S11)
            r2 = np.random.default_rng([31 + sd[0]] + sd[1:])
            S1 = [("cz_pair", S, sample_pairs(*K["cz"], S, r1)) for S in SHOTS]
            S1 += [("no_point", S, sample_points(ba, be, S, r1)) for S in SHOTS]
            S1 += [("no_pair", S, sample_pairs(*K["no"], S, r2)) for S in SHOTS]
            for arm, S, (Kn, Ke) in S1:
                P = psd(Kn)
                Pc = centre(P)
                res = dict(acc=tuned_score(P, yt, Ke, ye, folds), effdim=effdim(Pc), kta=align(Pc, L), **x[arm[:2]].noise(Kn))
                for m, u in res.items():
                    got.setdefault(f"{m}_{arm}_{S}", []).append(u)
                row[f"acc_{arm}_{S}_draw{dr}"] = res["acc"]
        row.update({k: float(np.mean(v)) for k, v in got.items()})
        rows.append(row)
    tmp = f.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, f)                          # a stopped run never leaves half a file


# ------------------------------------------------------------------ report
def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return x.mean(), np.nan, np.nan
    h = student.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    return x.mean(), x.mean() - h, x.mean() + h


def summary(out, total):
    files = sorted((out / "parts").glob("*.csv"))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d.to_csv(out / "cells.csv", index=False)
    for arm in ARMS:                                      # loss: exact minus sampled, positive = accuracy lost
        for S in SHOTS:
            d[f"loss_{arm}_{S}"] = d[f"acc_{arm[:2]}"] - d[f"acc_{arm}_{S}"]
            d[f"ktadrop_{arm}_{S}"] = d[f"kta_{arm[:2]}"] - d[f"kta_{arm}_{S}"]
    for arm in ARMS:
        d[f"slope_{arm}"] = np.log10(d[f"err_{arm}_{SHOTS[-1]}"] / d[f"err_{arm}_{SHOTS[0]}"]) / 2
    # designs averaged within a dataset (all splits), then datasets are the units, as in Table S11
    w = d.drop(columns=["design"]).groupby([d.dataset, d.design]).mean(numeric_only=True).groupby("dataset").mean()
    w.to_csv(out / "by_dataset.csv")
    lines, ok = [], {}
    say = lines.append

    def row(label, a, b=None, dec=3, tag=None, sign=0):
        x = w[a] - w[b] if b is not None else w[a]
        m, lo, hi = ci(x)
        if tag:
            ok[tag] = lo > 0 if sign > 0 else hi < 0
        left = f"{w[a].mean():9.{dec}f} {w[b].mean():9.{dec}f}" if b is not None else " " * 19
        say(f"  {label:<46}{left}  diff {m:8.{dec}f} [{lo:8.{dec}f},{hi:8.{dec}f}]  >0 on {(x > 0).sum()} of {len(x)}")

    say("WHY DOES THE CZ GAIN DISAPPEAR AT FINITE SHOTS?  Exploratory check, planned after the main results were known.")
    say(f"{len(files)} of {total} dataset-splits done{'' if len(files) == total else '  *** NOT COMPLETE: run the .bat again ***'}; "
        f"{d.dataset.nunique()} datasets, {d.groupby(['dataset', 'design']).ngroups} pairs of designs, {len(d)} rows")
    e = pd.concat([(d.acc_cz - d.saved_cz).abs(), (d.acc_no - d.saved_no).abs()])
    say(f"Check: {(e < 1e-6).sum()} of {len(e)} exact scores equal the saved ones; largest difference {e.max():.2f} points "
        "(paper: all but 9 of 8640)")
    say("Differences are with CZ minus without CZ, with 95% t intervals over datasets.\n")
    say("A. ACCURACY (balanced, points): with CZ, without CZ")
    row("exact kernels (paper: 0.9)", "acc_cz", "acc_no", 2)
    for S, ref in zip(SHOTS, ("-0.7", "-0.2", "0.4")):
        row(f"{S} shots, as in the paper ({ref})", f"acc_cz_pair_{S}", f"acc_no_point_{S}", 2)
    for S in SHOTS:
        row(f"{S} shots, SAME estimator (pairs)", f"acc_cz_pair_{S}", f"acc_no_pair_{S}", 2)
    say("\nB. WHERE THE EXTRA LOSS COMES FROM (points lost against the exact kernel)")
    for S in SHOTS:
        row(f"{S}: total, cz_pair - no_point", f"loss_cz_pair_{S}", f"loss_no_point_{S}", 2)
        row(f"{S}: circuit part, cz_pair - no_pair", f"loss_cz_pair_{S}", f"loss_no_pair_{S}", 2, "P5" if S == 1000 else None, 1)
        row(f"{S}: estimator part, no_pair - no_point", f"loss_no_pair_{S}", f"loss_no_point_{S}", 2,
            "estimator" if S == 1000 else None, 1)
    names = [("mean", "mean kernel value (off diagonal)"), ("sd", "SD of kernel values"),
             ("effdim", "centred effective dimension"), ("kta", "centred kernel-target alignment"),
             ("top1", "share of the largest eigenvalue"), ("top5", "share of the 5 largest"),
             ("top20", "share of the 20 largest"), ("dims90", "eigenvalues for 90% of the trace")]
    say("\nC. EXACT KERNELS, each at its own tuned bandwidth: with CZ, without CZ")
    tags = {"mean": ("P1a", -1), "sd": ("P1b", -1), "effdim": ("P2a", 1)}
    for m, lab in names:
        row(lab, f"{m}_cz", f"{m}_no", 3, *tags.get(m, (None, 0)))
    say("\nD. EXACT KERNELS, both at the bandwidth of the circuit without CZ (gates alone)")
    for m, lab in names:
        row(lab, f"{m}_czs", f"{m}_no")
    say("\nE. SAMPLED KERNELS")
    for S in SHOTS:
        say(f" {S} shots: with CZ, without CZ")
        for m, lab in (("err", "relative kernel error"), ("effdim", "centred effective dimension"),
                       ("kta", "alignment"), ("ktadrop", "alignment lost against exact"),
                       ("dims_above", "eigenvalues above the noise"), ("hidden", "hidden label share")):
            tg = {"err": "P3", "hidden": "P2b"}.get(m) if S == 1000 else None
            row(lab + ", paper's estimators", f"{m}_cz_pair_{S}", f"{m}_no_point_{S}", 3, tg, 1)
            row(lab + ", both pairs", f"{m}_cz_pair_{S}", f"{m}_no_pair_{S}")
    say(" slope of log error against log shots (-0.5 = shot noise)")
    for arm in ARMS:
        row(arm, f"slope_{arm}")
    slopes = [w[f"slope_{a}"].mean() for a in ("cz_pair", "no_point")]
    ok["P3"] = ok["P3"] and all(abs(s + .5) < .05 for s in slopes)

    def corr(x, y):
        if len(x) < 5:
            return np.nan, np.nan, np.nan
        rng = np.random.default_rng(2026)
        b = [spearmanr(x.iloc[i], y.iloc[i])[0] for i in rng.integers(0, len(x), (5000, len(x)))]
        return spearmanr(x, y)[0], *np.nanpercentile(b, [2.5, 97.5])

    say("\nF. WHICH DATASETS LOSE MORE WITH CZ?  Spearman correlation over datasets, bootstrap 95% interval")
    say("   (difference in each measure, with CZ minus without, against the difference in accuracy loss)")
    for S in SHOTS:
        for lab, o in (("paper's estimators", "no_point"), ("both pairs", "no_pair")):
            y = w[f"loss_cz_pair_{S}"] - w[f"loss_{o}_{S}"]
            P = {"hidden label share": w[f"hidden_cz_pair_{S}"] - w[f"hidden_{o}_{S}"],
                 "relative kernel error": w[f"err_cz_pair_{S}"] - w[f"err_{o}_{S}"],
                 "alignment lost": w[f"ktadrop_cz_pair_{S}"] - w[f"ktadrop_{o}_{S}"],
                 "exact effective dimension": w.effdim_cz - w.effdim_no, "exact SD of values": w.sd_cz - w.sd_no,
                 "exact alignment": w.kta_cz - w.kta_no}
            for k, x in P.items():
                r, lo, hi = corr(x, y)
                main = S == 1000 and o == "no_point" and k == "hidden label share"
                if main:
                    ok["P4"] = lo > 0
                say(f"  {S:>6} {lab:<19}{k:<27}{r:6.2f} [{lo:5.2f},{hi:5.2f}]{'   <- MAIN TEST (P4)' if main else ''}")
    say("\nG. PREDICTIONS WRITTEN BEFORE THE RUN")
    v = lambda *k: "holds" if all(ok.get(i, False) for i in k) else "DOES NOT HOLD"
    P = {"P1 CZ kernel values smaller and closer together": v("P1a", "P1b"),
         "P2 more dimensions, more label share hidden by noise": v("P2a", "P2b"),
         "P3 larger relative error with CZ, slope -0.5": v("P3"),
         "P4 hidden label share predicts the extra loss (main)": v("P4"),
         "P5 the circuit, not only the estimator, causes loss": v("P5")}
    for k, u in P.items():
        say(f"  {k:<56}{u}")
    say(f"  Estimator part of the extra loss at 1000 shots above zero: {'yes' if ok['estimator'] else 'no'}")
    say("  Explanation as a whole: " + ("supported (exploratory)" if all(u == "holds" for u in P.values())
                                        else "NOT supported as stated; see which parts fail"))
    if len(files) < total or d.dataset.nunique() < 26:
        say("  *** Part of the data only: do not read these verdicts as results. ***")
    txt = "\n".join(lines) + "\n"
    (out / "SUMMARY.txt").write_text(txt, encoding="utf-8")
    print(txt)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["all", "summary"])
    a.add_argument("--jobs", type=int, default=8)
    a.add_argument("--splits", type=int, default=SPLITS)
    a.add_argument("--draws", type=int, default=DRAWS)
    a.add_argument("--datasets", default="")
    a.add_argument("--out", default="results_cz_mechanism")
    a.add_argument("--old", default="results_projected/joint_nocz/ps_cells.csv")
    a.add_argument("--new", default="results_newdata/cells.csv")
    a.add_argument("--cache", default="data_cache")
    a = a.parse_args()
    out = Path(a.out)
    for s in ("parts", "data"):
        (out / s).mkdir(parents=True, exist_ok=True)
    c = saved_designs(a.old, a.new)
    names = sorted(c.dataset.unique())
    assert len(names) == 26 and len(c) == 8640, f"expected 26 datasets and 8640 rows, found {len(names)} and {len(c)}"
    use = a.datasets.split(",") if a.datasets else names
    todo = [(n, r) for r in range(a.splits) for n in use]
    settings = f"draws {a.draws}"
    mark = out / "settings.txt"
    if mark.exists() and mark.read_text() != settings:
        sys.exit(f"{out} was started with other settings ({mark.read_text()}). Use another --out folder.")
    mark.write_text(settings)
    if a.mode == "all":
        for n in use:                                     # load once here, so that the processes never download
            if not (out / "data" / f"{n}.npz").exists():
                X, y, _ = D.load_full(n, cache=a.cache)
                if n in ("climate_crashes", "segment"):
                    X = X[:, 2:]
                np.savez(out / "data" / f"{n}.npz", X=X, y=y)
        left = [(n, r) for n, r in todo if not (out / "parts" / f"{n}_{r}.csv").exists()]
        print(f"{len(todo) - len(left)} of {len(todo)} dataset-splits already done; {len(left)} to do with {a.jobs} processes", flush=True)
        t0 = time.time()
        run = Parallel(n_jobs=a.jobs, return_as="generator_unordered")(
            delayed(job)(n, r, c[(c.dataset == n) & (c["resample"] == r)], names, out, a.draws) for n, r in left)
        for i, _ in enumerate(run, 1):
            if i % 5 == 0 or i == len(left):
                m = (time.time() - t0) / 60
                print(f"  {i} of {len(left)} done, {m:.0f} min, about {m / i * (len(left) - i):.0f} min left", flush=True)
    summary(out, len(todo))


if __name__ == "__main__":
    main()
