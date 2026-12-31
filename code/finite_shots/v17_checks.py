"""Matrix repair, class weights and a description of the exact kernels. Plan: PLAN_v17_checks.md.
Run from the results folder: python ../code/finite_shots/v17_checks.py [jobs]"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import os, sys, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
import cz_mechanism as Z
import projected_search as m
from cz_mechanism import D, bloch, centre, align, effdim, ci, pk, reduce, reupload_states, unit
warnings.filterwarnings("ignore")
OUT = Path("results_v17_checks"); (OUT / "parts").mkdir(parents=True, exist_ok=True)
GRID, REP, SH = [.002, .005, .01, .02, .05, .1, .25, .5, 1, 2, 4, 8], ("clip", "none", "shift", "clip_unit", "clip_both"), (1000, 10000)


def score(K, y, Ke, ye, C, w=None):
    return 100 * BA(ye, SVC(kernel="precomputed", C=C, class_weight=w, max_iter=2000000).fit(K, y).predict(Ke))


def tuned(K, y, Ke, ye, folds, w=None):
    v = [np.mean([score(K[np.ix_(t, t)], y[t], K[np.ix_(u, t)], y[u], C, w) for t, u in folds]) for C in Z.CS]
    return score(K, y, Ke, ye, Z.CS[int(np.argmax(v))], w)


def repair(K, Ke):
    e, V = np.linalg.eigh(K)
    P = (V * e.clip(0)) @ V.T
    d = np.sqrt(np.diag(P))
    U = V[:, e > 0]
    return dict(clip=(P, Ke), none=(K, Ke), shift=(K + max(-e[0], 0) * np.eye(len(K)), Ke),
                clip_unit=(P / d / d[:, None], Ke / d), clip_both=(P, Ke @ U @ U.T))


def sqd(a, b):
    return ((a ** 2).sum(1)[:, None] + (b ** 2).sum(1) - 2 * a @ b.T).clip(0)


def job(name, ri, g, names):
    f = OUT / "parts" / f"{name}_{ri}.csv"
    if f.exists():
        return
    z = np.load(OUT / "data" / f"{name}.npz")
    X, y = z["X"], z["y"]
    tr, te = D.resamples(y)[ri]
    yt, ye = y[tr], y[te]
    seed = D.BASE_SEED + ri
    folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(yt, yt))
    Y = (yt[:, None] == np.unique(yt)[None]).astype(float); Y -= Y.mean(0); L = Y @ Y.T
    full = g[(g.family == "q") & (g.landmarks == "full")].set_index("design")
    order = sorted(full.index)
    cz = full[~full.index.str.endswith("_nocz")]
    best = cz.sort_values(["cv_bacc", "cost"], ascending=[False, True]).index[0]
    red, rows = {}, []
    get = lambda p: red.setdefault((p.method, int(p.k)), reduce(p.method, X[tr], X[te], yt, int(p.k), seed))
    two = lambda K, Ke: (tuned(K, yt, Ke, ye, folds), tuned(K, yt, Ke, ye, folds, "balanced"))
    base = dict(dataset=name, resample=ri, majority=np.unique(y, return_counts=True)[1].max() / len(y))
    for des in sorted(cz.index):
        p, q = full.loc[des], full.loc[des + "_nocz"]
        n, B = int(p.n), int(p.B)
        A, E = get(p)
        row = dict(base, design=des, best=des == best, s_cz=p.s_star, s_no=q.s_star)
        K = {}
        for s, t in ((p.s_star, "cz"), (q.s_star, "no")):                 # kernel <circuit>_<bandwidth of circuit>
            a, e = reupload_states(A, s, n, B), reupload_states(E, s, n, B)
            K["cz", t] = abs(a.conj() @ a.T) ** 2, abs(e.conj() @ a.T) ** 2
            ba, be = bloch(A, s, n, B), bloch(E, s, n, B)
            K["no", t] = pk(ba, ba), pk(be, ba)
        DD = sqd(A, A)
        R = [centre(np.exp(-s * s * DD)) for s in GRID]
        for (c, t), (Kt, Ke) in K.items():
            row[f"acc_{c}_{t}"], row[f"wacc_{c}_{t}"] = two(Kt, Ke) if c == t else (tuned(Kt, yt, Ke, ye, folds), np.nan)
            Kc = centre(Kt)
            row[f"kta_{c}_{t}"], row[f"effdim_{c}_{t}"], row[f"rbf_{c}_{t}"] = align(Kc, L), effdim(Kc), max(align(Kc, r) for r in R)
        sd = [0, names.index(name), ri, order.index(des)]
        r1, r2 = np.random.default_rng([21] + sd[1:]), np.random.default_rng([31] + sd[1:])
        N = [("cz_pair", S, Z.sample_pairs(*K["cz", "cz"], S, r1)) for S in Z.SHOTS]
        N += [("no_point", S, Z.sample_points(ba, be, S, r1)) for S in Z.SHOTS]
        N += [("no_pair", S, Z.sample_pairs(*K["no", "no"], S, r2)) for S in Z.SHOTS]
        for arm, S, (Kn, Ke) in N:
            if S in SH:
                for r, (P, Pe) in repair(Kn, Ke).items():
                    row[f"{r}_{arm}_{S}"] = tuned(P, yt, Pe, ye, folds)
        rows.append(row)
    fx = g[(g.landmarks == "proj") & g.design.str.match(r"pca_n\d+_B1_nocz")].sort_values("n").iloc[-1]
    rb = g[(g.family == "rbf") & (g.landmarks == "full")].sort_values(["cv_bacc", "k"], ascending=[False, True]).iloc[0]
    A, E = get(fx)
    Q = m.coords(np.vstack([A, E]), fx.s_star, int(fx.n), 1, False)
    G = m._gauss(Q, m.projected_gamma(Q[:len(yt)]))
    ex = {"fixed": (G[:len(yt), :len(yt)], G[len(yt):, :len(yt)], fx)}
    if rb.design == "rbf_all":
        sc = StandardScaler().fit(X[tr]); A, E = sc.transform(X[tr]), sc.transform(X[te])
        kp = A.std(0) > 1e-12; mm = MinMaxScaler(feature_range=(0., np.pi)).fit(A[:, kp]); A, E = mm.transform(A[:, kp]), mm.transform(E[:, kp])
    else:
        A, E = get(rb)
    ex["rbf"] = np.exp(-rb.s_star ** 2 * sqd(A, A)), np.exp(-rb.s_star ** 2 * sqd(E, A)), rb
    for k, (Kt, Ke, r) in ex.items():
        a, w = two(Kt, Ke)
        for o in rows:
            o.update({f"acc_{k}": a, f"wacc_{k}": w, f"check_{k}": score(Kt, yt, Ke, ye, r.C_star) - 100 * r.test_bacc})
    pd.DataFrame(rows).to_csv(f, index=False)


def report():
    d = pd.concat([pd.read_csv(f) for f in sorted((OUT / "parts").glob("*.csv"))], ignore_index=True)
    d.to_csv(OUT / "cells.csv", index=False)
    w = d.drop(columns=["design", "best"]).groupby([d.dataset, d.design]).mean(numeric_only=True).groupby("dataset").mean()
    b = d[d.best].drop(columns=["design", "best"]).groupby("dataset").mean(numeric_only=True)
    w.to_csv(OUT / "by_dataset.csv")
    T = []
    P = lambda t, x, k=2: T.append(f"  {t:<62}{ci(x)[0]:8.{k}f} [{ci(x)[1]:7.{k}f},{ci(x)[2]:7.{k}f}]  >0 on {(x > 0).sum()} of {len(x)}")
    T.append(f"{d.groupby(['dataset', 'resample']).ngroups} dataset-splits, {len(d)} rows; datasets as units, 95% t intervals")
    T.append(f"Check: fixed design and RBF with saved C against saved scores: largest difference {d.check_fixed.abs().max():.2g}, {d.check_rbf.abs().max():.2g}; share different {(d.check_fixed.abs() > 1e-6).mean():.2%}, {(d.check_rbf.abs() > 1e-6).mean():.2%}")
    for S in SH:
        T.append(f"A. REPAIR, {S} shots")
        for r in REP:
            P(f"{r}: CZ gain, own estimators", w[f"{r}_cz_pair_{S}"] - w[f"{r}_no_point_{S}"])
            P(f"{r}: CZ gain, both pairs", w[f"{r}_cz_pair_{S}"] - w[f"{r}_no_pair_{S}"])
            P(f"{r}: no CZ, point by point minus pairs", w[f"{r}_no_point_{S}"] - w[f"{r}_no_pair_{S}"])
        for r in REP[1:]:
            for a in Z.ARMS:
                P(f"{r} minus clip, {a} (accuracy {w[f'{r}_{a}_{S}'].mean():.2f})", w[f"{r}_{a}_{S}"] - w[f"clip_{a}_{S}"])
    im = w.majority >= .8
    T.append(f"B. CLASS WEIGHTS; imbalanced: {', '.join(f'{i} {v:.2f}' for i, v in w.majority[im].items())}")
    for lab, W, V in (("all 26", w, b), ("imbalanced", w[im], b[im]), ("others", w[~im], b[~im])):
        for c, t in (("acc", "no weights"), ("wacc", "weights")):
            P(f"{lab}, {t}: exact CZ gain, all designs", W[f"{c}_cz_cz"] - W[f"{c}_no_no"])
            P(f"{lab}, {t}: fixed minus best entangling", V[f"{c}_fixed"] - V[f"{c}_cz_cz"])
            P(f"{lab}, {t}: fixed minus RBF", V[f"{c}_fixed"] - V[f"{c}_rbf"])
        for k in ("cz_cz", "fixed", "rbf"):
            P(f"{lab}: weights minus none, {'best entangling' if k == 'cz_cz' else k}", V[f"wacc_{k}"] - V[f"acc_{k}"])
    T += ["   per imbalanced dataset: fixed, best entangling, RBF without and with weights"]
    T += [f"   {i:<16}" + " ".join(f"{b.loc[i, c + k]:6.1f}" for c in ("acc_", "wacc_") for k in ("fixed", "cz_cz", "rbf")) for i in w.index[im]]
    T.append("C. EXACT KERNELS")
    P("gain, each at its own bandwidth (C tuned here)", w.acc_cz_cz - w.acc_no_no)
    P("gain, both at the bandwidth selected without CZ", w.acc_cz_no - w.acc_no_no)
    P("gain, both at the bandwidth selected with CZ", w.acc_cz_cz - w.acc_no_cz)
    P("without CZ: bandwidth selected with CZ minus own", w.acc_no_cz - w.acc_no_no)
    for q in ("kta", "effdim", "rbf"):
        P(f"{q}: {w[q + '_cz_cz'].mean():.3f} with, {w[q + '_no_no'].mean():.3f} without, own bandwidths", w[q + "_cz_cz"] - w[q + "_no_no"], 4)
        P(f"{q}: same bandwidth (selected without CZ)", w[q + "_cz_no"] - w[q + "_no_no"], 4)
        rng, x, y = np.random.default_rng(2026), w[q + "_cz_cz"] - w[q + "_no_no"], w.acc_cz_cz - w.acc_no_no
        bs = [spearmanr(x.iloc[i], y.iloc[i])[0] for i in rng.integers(0, len(x), (5000, len(x)))]
        T.append(f"  rank correlation of the gain with this difference: {spearmanr(x, y)[0]:.2f} [{np.nanpercentile(bs, 2.5):.2f}, {np.nanpercentile(bs, 97.5):.2f}]")
    (OUT / "report.txt").write_text("\n".join(T) + "\n"); print("\n".join(T))


if __name__ == "__main__":
    c = pd.concat([pd.read_csv("results_projected/joint_nocz/ps_cells.csv", low_memory=False), pd.read_csv("results_newdata/cells.csv", low_memory=False)])
    c["landmarks"] = c.landmarks.astype(str)
    c = c[~((c.family == "q") & (c.landmarks == "full")) | c.design.str.match(r"(pca|pls)_n\d+_B\d")]
    names = sorted(c.dataset.unique())
    (OUT / "data").mkdir(exist_ok=True)
    for n in names:
        if not (OUT / "data" / f"{n}.npz").exists():
            X, y, _ = D.load_full(n, cache="data_cache")
            np.savez(OUT / "data" / f"{n}.npz", X=X[:, 2:] if n in ("climate_crashes", "segment") else X, y=y)
    R, t0 = int(os.environ.get("SPLITS", 20)), time.time()
    for i, _ in enumerate(Parallel(int(sys.argv[1]) if len(sys.argv) > 1 else -1, return_as="generator_unordered")(
            delayed(job)(n, r, c[(c.dataset == n) & (c["resample"] == r)], names) for r in range(R) for n in names), 1):
        if i % 13 == 0: print(i, f"{(time.time() - t0) / 60:.1f} min", flush=True)
    report()
