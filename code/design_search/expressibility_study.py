"""Expressibility of the designs searched in results_pareto: does the loading-aware search prefer expressive circuits?

Hybrid QML papers choose circuits by expressibility (KL divergence of the fidelity distribution to the Haar one;
Sim et al. 2019), on the rule "more expressive = better".  For kernels, theory points the other way (exponential
concentration).  This analysis measures expressibility for every design of the search, at the bandwidth the search
tuned for it, and relates it to accuracy and to what the search selected.  No new model is fitted: designs, s* and
accuracies are read from results_pareto/ps_cells.csv.

PRE-SPECIFIED DESIGN (written to ex_design.txt before any result is computed)
------------------------------------------------------------------------------------------------------
Expressibility of a design at bandwidth s: KL( P_design(F) || P_Haar(F) ), 75 equal bins on [0, 1] (Sim et al.), with
  P_Haar(F) = (2^n - 1)(1 - F)^(2^n - 2) integrated over each bin; LOWER KL = MORE expressive.
  data      F = |<psi(x)|psi(x')>|^2 over 3000 random pairs among 200 random points of the outer training part,
            features prepared exactly as in the search (same reduction, scaling and seed), at the design's tuned s* (primary)
  uniform   the same with inputs drawn uniformly from [0, pi]^k (Sim-style, data-free), at the same s*  (secondary)
  Also the mean off-diagonal fidelity (kernel concentration: small = concentrated).
Designs: every quantum design and landmark setting of results_pareto (its own s*), and the hand-picked angle design.
  Reference only (not in the search): IQP and ZZ at n = 4, s = 1, uniform inputs.
Analyses (per dataset and resample, then pooled):
  A1 Spearman correlation across designs between expressibility (KL, data) and outer-test balanced accuracy, and
     between KL and inner-CV balanced accuracy; mean over resamples with a corrected-t interval (ratio 1/9).
  A2 Expressibility percentile of the selected design among all candidates of the same resample
     (0 = most expressive, 1 = least expressive), for q_best and q_knee; mean with a corrected-t interval;
     0.5 = no preference.
  A3 Table per design: median KL (data, uniform), mean fidelity, mean test balanced accuracy, selection counts.
Outputs (--out): ex_design.txt, ex_cells.csv, ex_report.txt, ex_expressibility.png/.pdf
Usage: python design_search/expressibility_study.py --selftest | --pareto results_pareto --out results_expressibility --n-jobs 8
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from datasets_cv import BASE_SEED, DatasetSkip, load_full, resamples
from extended_study import corrected
from pls_reupload_study import reduce
from qkcommon import states as qk_states
from reupload_scaling_study import reupload_states

BINS = 75
PAIRS = 3000
SUBSET = 200          # states are computed for a random subset of points; the 3000 pairs are drawn from it


def haar_bins(n, bins=BINS):
    N = 2 ** n
    edges = np.linspace(0, 1, bins + 1)
    cdf = 1 - (1 - edges) ** (N - 1)
    return np.diff(cdf)


def kl_to_haar(F, n, bins=BINS):
    p, _ = np.histogram(np.clip(F, 0, 1), bins=bins, range=(0, 1))
    p = p / p.sum()
    q = haar_bins(n, bins)
    eps = 1e-12
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / np.maximum(q[m], eps))))


def pair_fidelities(P, rng, pairs=PAIRS):
    i = rng.integers(0, len(P), pairs)
    j = rng.integers(0, len(P), pairs)
    keep = i != j
    return np.abs(np.einsum("ij,ij->i", P[i[keep]].conj(), P[j[keep]])) ** 2


def design_states(row, X, s):
    if row["family"] == "q_default":
        return qk_states(X, s, "angle", n=4)
    return reupload_states(X, s, int(row["n"]), int(row["B"]))


def evaluate(name, ri, Xtr, Xte, ytr, rows):
    seed = BASE_SEED + ri
    rng = np.random.default_rng([BASE_SEED, ri, 7])
    out, feats = [], {}
    for row in rows:
        if row["family"] == "q_default":
            key = "pca4"
            if key not in feats:
                sc = StandardScaler().fit(Xtr)
                a = sc.transform(Xtr)
                p = PCA(n_components=min(4, a.shape[1]), random_state=seed).fit(a)
                feats[key] = MinMaxScaler(feature_range=(0.0, np.pi)).fit_transform(p.transform(a))
            n, k = 4, 4
        else:
            key = (row["method"], int(row["k"]))
            if key not in feats:
                feats[key] = reduce(row["method"], Xtr, Xte, ytr, int(row["k"]), seed)[0]
            n, k = int(row["n"]), int(row["k"])
        X = feats[key]
        X = X[np.random.default_rng([BASE_SEED, ri, 11]).choice(len(X), min(SUBSET, len(X)), replace=False)]
        s = float(row["s_star"])
        F = pair_fidelities(design_states(row, X, s), rng)
        U = rng.uniform(0, np.pi, (SUBSET, k))
        Fu = pair_fidelities(design_states(row, U, s), rng)
        out.append(dict(dataset=name, resample=ri, family=row["family"], design=row["design"],
                        landmarks=row["landmarks"], n=n, k=k, s_star=s, kl_data=kl_to_haar(F, n),
                        kl_uniform=kl_to_haar(Fu, n), mean_fid=float(F.mean()), cv_bacc=row["cv_bacc"],
                        test_bacc=row["test_bacc"]))
    return out


def references(rng):
    rows = []
    for kind in ("iqp", "zz", "angle"):
        U = rng.uniform(0, np.pi, (2000, 4))
        F = pair_fidelities(qk_states(U, 1.0, kind, n=4), rng)
        rows.append(dict(design=f"{kind}_n4_s1 (uniform inputs)", kl=kl_to_haar(F, 4), mean_fid=float(F.mean())))
    return pd.DataFrame(rows)


def ci(values):
    r = corrected(np.asarray(values, float), 1.0, 1.0 / 9.0)
    return r["mean"], r["lo"], r["hi"]


def report(ex, sel, refs, out, elapsed):
    q = ex[ex.family == "q"].copy()
    q["key"] = q.design + " m=" + q.landmarks.astype(str)
    # A1 correlations per (dataset, resample), averaged within resample then over resamples
    a1 = []
    for (ds, ri), g in q.groupby(["dataset", "resample"]):
        if g.kl_data.nunique() > 2:
            a1.append(dict(dataset=ds, resample=ri, rho_test=spearmanr(g.kl_data, g.test_bacc)[0],
                           rho_cv=spearmanr(g.kl_data, g.cv_bacc)[0], rho_fid_test=spearmanr(g.mean_fid, g.test_bacc)[0]))
    a1 = pd.DataFrame(a1)
    per_r = a1.groupby("resample")[["rho_test", "rho_cv", "rho_fid_test"]].mean()
    # A2 percentile of the selected design's expressibility (rank of its KL among candidates)
    a2 = []
    for rule in ("q_best", "q_knee"):
        s = sel[sel.rule == rule]
        for r in s.itertuples():
            g = q[(q.dataset == r.dataset) & (q["resample"] == r.resample)]
            me = g[(g.design == r.design) & (g.landmarks.astype(str) == str(r.landmarks))]
            if me.empty or len(g) < 2:
                continue
            kl = me.kl_data.iloc[0]
            pct = ((g.kl_data < kl).sum() + 0.5 * ((g.kl_data == kl).sum() - 1)) / (len(g) - 1)
            a2.append(dict(rule=rule, dataset=r.dataset, resample=r.resample, percentile=pct))
    a2 = pd.DataFrame(a2)
    tab = (q.groupby("key").agg(n=("n", "first"), kl_data=("kl_data", "median"), kl_uniform=("kl_uniform", "median"),
                                mean_fid=("mean_fid", "mean"), test_bacc=("test_bacc", "mean"),
                                datasets=("dataset", "nunique")).reset_index())
    cnt = sel[sel.rule.isin(["q_best", "q_knee"])].assign(key=lambda t: t.design + " m=" + t.landmarks.astype(str))
    tab = tab.merge(cnt.groupby(["key", "rule"]).size().unstack(fill_value=0).reset_index(), on="key", how="left").fillna(0)
    tab = tab.sort_values("kl_data")
    d = ex[ex.family == "q_default"]
    with open(out / "ex_report.txt", "w") as f:
        f.write(f"Expressibility of the searched designs (KL to Haar; lower = more expressive). run time {elapsed / 60:.1f} min\n\n")
        f.write("A1  SPEARMAN CORRELATION ACROSS DESIGNS (mean over resamples, corrected-t 95% CI)\n")
        for c, lab in (("rho_test", "KL(data) vs test balanced accuracy"), ("rho_cv", "KL(data) vs inner-CV balanced accuracy"),
                       ("rho_fid_test", "mean fidelity vs test balanced accuracy")):
            m, lo, hi = ci(per_r[c].dropna().values)
            f.write(f"  {lab:45s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]\n")
        f.write("  (positive rho with KL = LESS expressive designs are MORE accurate)\n\n")
        f.write("A2  EXPRESSIBILITY PERCENTILE OF THE SELECTED DESIGN (0 = most expressive candidate, 1 = least; 0.5 = no preference)\n")
        for rule in ("q_best", "q_knee"):
            v = a2[a2.rule == rule].groupby("resample").percentile.mean().values
            m, lo, hi = ci(v)
            f.write(f"  {rule:7s} {m:.3f} [{lo:.3f}, {hi:.3f}]\n")
        f.write("\nPer dataset (mean percentile)\n" + a2.pivot_table(index="dataset", columns="rule", values="percentile")
                .to_string(float_format=lambda v: f"{v:.2f}") + "\n\n")
        f.write("A3  DESIGNS (median KL over datasets x resamples; counts = times selected)\n")
        f.write(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}") + "\n\n")
        f.write(f"Hand-picked angle design (PCA-4, tuned s): median KL(data) {d.kl_data.median():.3f}, "
                f"KL(uniform) {d.kl_uniform.median():.3f}, mean fidelity {d.mean_fid.mean():.3f}, "
                f"test balanced accuracy {d.test_bacc.mean():.3f}\n\n")
        f.write("References at n = 4, s = 1, uniform inputs (not in the search)\n" +
                refs.to_string(index=False, float_format=lambda v: f"{v:.3f}") + "\n")
    return tab, a2, per_r


def make_figure(tab, refs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=150)
    t = tab.copy()
    t["selected"] = t.get("q_knee", 0) + t.get("q_best", 0)
    size = 12 + 4 * t.selected
    colors = {4: "#1f77b4", 8: "#ff7f0e", 12: "#2ca02c"}
    for n, g in t.groupby("n"):
        ax.scatter(g.kl_data, g.test_bacc, s=size[g.index], color=colors.get(int(n), "k"), alpha=0.7,
                   edgecolors="k", linewidths=0.4, label=f"{int(n)} qubits")
    ax.set_xscale("log")
    ax.set_xlabel("Expressibility, KL to Haar at the tuned bandwidth (log; left = more expressive)", fontsize=7.5)
    ax.set_ylabel("Mean outer-test balanced accuracy", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, frameon=False, title="Marker area = times selected", title_fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out / "ex_expressibility.png")
    fig.savefig(out / "ex_expressibility.pdf")
    plt.close(fig)


def selftest():
    ok = True
    rng = np.random.default_rng(0)
    for n in (2, 4):
        N = 2 ** n
        G = rng.normal(size=(4000, N)) + 1j * rng.normal(size=(4000, N))
        G /= np.linalg.norm(G, axis=1, keepdims=True)
        F = pair_fidelities(G, rng, 20000)
        if kl_to_haar(F, n) > 0.02:
            ok = False
            print(f"FAIL Haar states should give KL ~ 0 at n={n}: {kl_to_haar(F, n):.4f}")
    if abs(haar_bins(4).sum() - 1) > 1e-12:
        ok = False
        print("FAIL Haar bins do not sum to 1")
    X = np.zeros((50, 8))
    F = pair_fidelities(reupload_states(X, 1.0, 4, 1), rng)
    if kl_to_haar(F, 4) < 3:
        ok = False
        print("FAIL identical states should be far from Haar")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pareto", default="results_pareto")
    ap.add_argument("--out", default="results_expressibility")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ex_design.txt").write_text(__doc__.split("Outputs")[0] + f"\nRUN: pareto = {a.pareto}, quick = {a.quick}\n")
    cells = pd.read_csv(Path(a.pareto) / "ps_cells.csv")
    sel = pd.read_csv(Path(a.pareto) / "ps_selected.csv")
    cells = cells[cells.family.isin(["q", "q_default"])]
    names = a.datasets or (["breast_cancer", "wine"] if a.quick else sorted(cells.dataset.unique()))
    jobs = []
    for name in names:
        try:
            X, y, _ = load_full(name, cache=a.cache, csv_dir=a.csv_dir)
        except DatasetSkip as e:
            print(f"skip {name}: {e}")
            continue
        rs = resamples(y, folds=10, repeats=2)
        c = cells[cells.dataset == name]
        ris = sorted(c["resample"].unique())[:2] if a.quick else sorted(c["resample"].unique())
        for ri in ris:
            tr, te = rs[ri]
            rows = c[c["resample"] == ri].to_dict("records")
            jobs.append((name, ri, X[tr], X[te], y[tr], rows))
    print(f"{len(jobs)} resamples", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(evaluate)(*j) for j in jobs)
    elapsed = time.time() - t0
    ex = pd.DataFrame([r for rows in res for r in rows])
    ex.to_csv(out / "ex_cells.csv", index=False)
    refs = references(np.random.default_rng(BASE_SEED))
    done = ex[["dataset", "resample"]].drop_duplicates()
    sel = sel.merge(done, on=["dataset", "resample"])          # only the resamples analysed here
    tab, a2, per_r = report(ex, sel, refs, out, elapsed)
    make_figure(tab.reset_index(drop=True), refs, out)
    print(f"done in {elapsed / 60:.1f} min -> {out / 'ex_report.txt'}")


if __name__ == "__main__":
    main()
