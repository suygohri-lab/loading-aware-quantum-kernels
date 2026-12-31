"""Re-uploading (G) at more qubits and more features, each compared with a classical RBF on the SAME features.

PRE-SPECIFIED DESIGN (written to rs_design.txt at the start of every run, before any result is computed)
------------------------------------------------------------------------------------------------------
Encoding G(n, B) on n qubits: B distinct "dense blocks" of 2n features each (qubit q gets RY(s x) then RZ(s x') from
  the block), applied in the order block_1 .. block_B, then block_1 .. block_B again (re-upload), with a CZ chain on
  neighbouring qubits between consecutive blocks.  Features loaded k = 2nB; two-qubit gates per embedding
  = (2B - 1)(n - 1).  G(4, 1) is exactly the q_reup4 model of dense_encoding_study.py.
Configurations (n qubits, B blocks -> k features):  (4,1)->8  (4,2)->16  (8,1)->16  (8,2)->32  (12,1)->24
A configuration is run on a dataset only if the dataset has at least k features (PCA to k components).
Datasets: pima, ilpd, wine, breast_cancer, ionosphere, sonar, spambase, digits17, digits38, digits49.
Resampling: datasets_cv.py (cap 500, repeated stratified 10-fold, 2 repeats = 20 resamples; --pilot: 1 repeat).
Preprocessing (train part only): standardise; PCA to k components; scaling to [0, pi] by
  --scale minmax (default, main-study convention: each component separately) or
  --scale common (one common min-max over all components, so the variance ratios of PCA are kept).
Classical controls (same tuning): rbf_k = RBF on the same k PCA features (the fair match for every configuration),
  rbf4 = RBF on 4 PCA features (main-study baseline), rbf_all = RBF on all features (ceiling).
Tuning: bandwidth grid S_WIDE (QK_S_GRID) x C grid, inner 3-fold CV, tie rule QK_TIE; RBF gamma = s^2.
Endpoints (pooled over the datasets of each configuration, per resample; corrected resampled t, ratio 1/9;
  margin 0.02):
  primary   G(n,B) - rbf_k for every configuration        (quantum vs classical on identical information)
  secondary G(n,B) - rbf4, rbf_k - rbf4, share of the reduction gap (rbf_all - rbf4) recovered,
            balanced accuracy, macro-F1, qubits, features, two-qubit gates, Gram concentration.

Outputs (--out): rs_design.txt, rs_dataset_info.csv, rs_cells.csv, rs_paired.csv, rs_report.txt, rs_summary.png/.pdf
Usage:
  python design_choices/reupload_scaling_study.py --selftest
  python design_choices/reupload_scaling_study.py --out results_reupload --n-jobs 8
  python design_choices/reupload_scaling_study.py --out results_reupload_common --scale common --n-jobs 8
  python design_choices/reupload_scaling_study.py --out results_reupload_test --quick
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
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from datasets_cv import BASE_SEED, DatasetSkip, load_full, resamples
from dense_encoding_study import _apply_1q, _cz_chain_phase, _rz, _ry
from extended_study import S_WIDE, corrected
from gram_spread import offdiag, tie_rule, tune
from qkcommon import fidelity_gram

DATASETS = ["pima", "ilpd", "wine", "breast_cancer", "ionosphere", "sonar", "spambase",
            "digits17", "digits38", "digits49"]
PILOT = ["pima", "breast_cancer", "ionosphere", "sonar"]
CONFIGS = [(4, 1), (4, 2), (8, 1), (8, 2), (12, 1)]


def cname(n, B):
    return f"G_n{n}_k{2 * n * B}"


# --------------------------------------------------------------------------------------------- preprocessing
def prep(Xtr, Xte, k, seed, scale):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if k is not None and Xtr.shape[1] > k:
        p = PCA(n_components=k, random_state=seed).fit(Xtr)
        Xtr, Xte = p.transform(Xtr), p.transform(Xte)
    if scale == "common" and k is not None:
        lo, hi = Xtr.min(), Xtr.max()
        f = np.pi / (hi - lo) if hi > lo else 1.0
        return (Xtr - lo) * f, (Xte - lo) * f
    mm = MinMaxScaler(feature_range=(0.0, np.pi)).fit(Xtr)
    return mm.transform(Xtr), mm.transform(Xte)


# --------------------------------------------------------------------------------------------- encoding
def reupload_states(X, s, n, B, cz=True):
    """G(n, B): X has k = 2nB columns; blocks b = 0..B-1 use columns [2nb, 2n(b+1)); order blocks twice.
    cz=False drops the CZ chains (a product state; no two-qubit gates)."""
    X = np.atleast_2d(np.asarray(X, float))
    Bsz = X.shape[0]
    assert X.shape[1] == 2 * n * B
    psi = np.zeros((Bsz, 2 ** n), complex)
    psi[:, 0] = 1.0
    czp = _cz_chain_phase(n)
    seq = list(range(B)) * 2
    for j, b in enumerate(seq):
        if j > 0 and cz is not False:
            psi = psi * czp[None, :]
        blk = X[:, 2 * n * b: 2 * n * (b + 1)]
        for q in range(n):
            psi = _apply_1q(psi, n, q, _ry(s * blk[:, q]))
            psi = _apply_1q(psi, n, q, _rz(s * blk[:, q + n]))
    return psi


def twoq_gates(n, B):
    return (2 * B - 1) * (n - 1)


# --------------------------------------------------------------------------------------------- evaluation
def scores(K, ytr, yte, ntr, C):
    pred = SVC(kernel="precomputed", C=C).fit(K[:ntr, :ntr], ytr).predict(K[ntr:, :ntr])
    return (float((pred == yte).mean()), float(balanced_accuracy_score(yte, pred)),
            float(f1_score(yte, pred, average="macro")))


def evaluate_split(name, ri, Xtr_raw, Xte_raw, ytr, yte, scale):
    seed = BASE_SEED + ri
    ntr = len(ytr)
    d = Xtr_raw.shape[1]
    rows = []

    def run(model, config, grams, n, k, g2):
        cv, s, C = tune(grams, ytr, ntr, seed)
        K = grams[s]
        acc, bacc, f1 = scores(K, ytr, yte, ntr, C)
        o = offdiag(K[:ntr, :ntr])
        rows.append(dict(dataset=name, resample=ri, model=model, config=config, n_qubits=n, features=k,
                         twoq_gates=g2, s_star=s, C_star=C, cv_acc=cv, test_acc=acc, test_bacc=bacc,
                         test_f1=f1, at_lower_edge=bool(s == S_WIDE[0]), at_upper_edge=bool(s == S_WIDE[-1]),
                         offdiag_mean=float(o.mean()), offdiag_sd=float(o.std())))

    def rbf_grams(X):
        D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
        return {s: np.exp(-s * s * D) for s in S_WIDE}

    cache = {}

    def data(k):
        if k not in cache:
            a, b = prep(Xtr_raw, Xte_raw, k, seed, scale)
            cache[k] = np.vstack([a, b])
        return cache[k]

    run("rbf4", "baseline", rbf_grams(data(4)), 0, 4, 0)
    run("rbf_all", "ceiling", rbf_grams(data(None)), 0, d, 0)
    done_rbf = set()
    for n, B in CONFIGS:
        k = 2 * n * B
        if d < k:
            continue
        X = data(k)
        cfg = cname(n, B)
        grams = {}
        for s in S_WIDE:
            P = reupload_states(X, s, n, B)
            grams[s] = fidelity_gram(P, P)
        run(cfg, cfg, grams, n, k, twoq_gates(n, B))
        if k not in done_rbf:
            run(f"rbf_k{k}", f"rbf_k{k}", rbf_grams(X), 0, k, 0)
            done_rbf.add(k)
    return rows


# --------------------------------------------------------------------------------------------- report
def comp_list(cells):
    out = []
    for n, B in CONFIGS:
        k = 2 * n * B
        g = cname(n, B)
        if g in set(cells.model):
            out += [(g, f"rbf_k{k}"), (g, "rbf4"), (f"rbf_k{k}", "rbf4")]
    out += [(cname(8, 1), cname(4, 2)), (cname(4, 2), cname(4, 1)), (cname(8, 2), cname(8, 1)),
            ("rbf_all", "rbf4")]
    return [c for c in out if c[0] in set(cells.model) and c[1] in set(cells.model)]


def pooled(cells, metric):
    piv = cells.pivot_table(index=["resample", "dataset"], columns="model", values=metric)
    rows = []
    for a, b in comp_list(cells):
        dd = (piv[a] - piv[b]).dropna()
        dsets = sorted(dd.index.get_level_values("dataset").unique())
        d = dd.groupby(level="resample").mean()
        if len(d) < 2:
            continue
        r = corrected(d.values, 1.0, 1.0 / 9.0)
        rows.append(dict(metric=metric, model=a, reference=b, n_datasets=len(dsets), mean=r["mean"], lo=r["lo"],
                         hi=r["hi"], p=r["p"], noninferior=bool(r["lo"] > -0.02),
                         equivalent_95ci=r["equivalent_95ci"], datasets=" ".join(dsets)))
    return pd.DataFrame(rows)


def gap_table(cells):
    per = cells.pivot_table(index="dataset", columns="model", values="test_acc", aggfunc="mean")
    rows = []
    for n, B in CONFIGS:
        k = 2 * n * B
        g, r = cname(n, B), f"rbf_k{k}"
        if g not in per:
            continue
        sub = per[per[g].notna()]
        gap = (sub["rbf_all"] - sub["rbf4"]).mean()
        rows.append(dict(config=g, qubits=n, features=k, twoq_gates=twoq_gates(n, B), n_datasets=len(sub),
                         quantum_acc=sub[g].mean(), rbf_same_features=sub[r].mean(), rbf4=sub["rbf4"].mean(),
                         rbf_all=sub["rbf_all"].mean(),
                         quantum_share_of_gap=(sub[g] - sub["rbf4"]).mean() / gap if gap > 1e-12 else np.nan,
                         rbf_share_of_gap=(sub[r] - sub["rbf4"]).mean() / gap if gap > 1e-12 else np.nan))
    return pd.DataFrame(rows)


def write_report(cells, out, info, elapsed, scale):
    tab = pd.concat([pooled(cells, m) for m in ("test_acc", "test_bacc", "test_f1")], ignore_index=True)
    tab.to_csv(out / "rs_paired.csv", index=False)
    gt = gap_table(cells)
    per_ds = cells.pivot_table(index="dataset", columns="model", values="test_acc", aggfunc="mean")
    conc = cells.groupby("model")[["offdiag_mean", "offdiag_sd", "at_lower_edge", "at_upper_edge"]].mean()
    with open(out / "rs_report.txt", "w") as f:
        f.write(f"Re-uploading scaling study.  scale = {scale}, tie rule = {tie_rule()}, grid = {S_WIDE}\n")
        f.write(f"datasets: {', '.join(sorted(cells.dataset.unique()))}; run time {elapsed / 60:.1f} min\n\n")
        f.write("SUMMARY PER CONFIGURATION (means over the datasets each configuration ran on)\n")
        f.write(gt.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write("POOLED PAIRED DIFFERENCES (model - reference; corrected resampled t, 95% CI; margin 0.02)\n")
        f.write(tab.drop(columns="datasets").to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write("MEAN TEST ACCURACY PER DATASET\n" + per_ds.to_string(float_format=lambda v: f"{v:.3f}") + "\n\n")
        f.write("GRAM CONCENTRATION AND BANDWIDTH AT GRID EDGE\n"
                + conc.to_string(float_format=lambda v: f"{v:.3f}") + "\n\n")
        f.write("Datasets per comparison: see rs_paired.csv (column 'datasets').\n\n")
        f.write("Dataset information\n" + pd.DataFrame(info).to_string(index=False) + "\n")
    return gt


def make_figure(gt, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=150)
    x = np.arange(len(gt))
    ax.bar(x - 0.2, gt.quantum_share_of_gap, 0.4, label="Quantum re-uploading (G)", color="#1f77b4")
    ax.bar(x + 0.2, gt.rbf_share_of_gap, 0.4, label="Classical RBF, same features", color="#9e9e9e")
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.qubits} qubits\n{r.features} feat." for r in gt.itertuples()], fontsize=7)
    ax.set_ylabel("Share of reduction gap recovered\n(0 = RBF on 4 PCA features, 1 = RBF on all)", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "rs_summary.png")
    fig.savefig(out / "rs_summary.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- self test
def selftest():
    from dense_encoding_study import dense_states
    rng = np.random.default_rng(3)
    ok = True
    X = rng.uniform(0, np.pi, (5, 8))
    for s in (0.4, 1.3):
        A = fidelity_gram(reupload_states(X, s, 4, 1), reupload_states(X, s, 4, 1))
        Bm = fidelity_gram(dense_states(X, s, 2, True), dense_states(X, s, 2, True))
        if np.abs(A - Bm).max() > 1e-10:
            ok = False
            print("FAIL G(4,1) != q_reup4 of dense_encoding_study")
    X = rng.uniform(0, np.pi, (3, 16))
    P = reupload_states(X, 0.7, 4, 2)
    if np.abs(np.linalg.norm(P, axis=1) - 1).max() > 1e-10:
        ok = False
        print("FAIL normalisation")
    X = rng.uniform(0, np.pi, (2, 24))
    P = reupload_states(X, 0.7, 12, 1)
    if P.shape != (2, 4096) or np.abs(np.linalg.norm(P, axis=1) - 1).max() > 1e-10:
        ok = False
        print("FAIL 12-qubit shape/normalisation")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_reupload")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--scale", choices=["minmax", "common"], default="minmax")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    names = a.datasets or (["breast_cancer", "sonar"] if a.quick else PILOT if a.pilot else DATASETS)
    repeats = 1 if (a.pilot or a.quick) else 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rs_design.txt").write_text(__doc__.split("Outputs")[0] + f"\nRUN: datasets = {names}, repeats = "
                                       f"{repeats}, quick = {a.quick}, scale = {a.scale}, tie rule = {tie_rule()}, "
                                       f"grid = {S_WIDE}\n")
    jobs, info = [], []
    for name in names:
        try:
            X, y, inf = load_full(name, cache=a.cache, csv_dir=a.csv_dir)
        except DatasetSkip as e:
            info.append(dict(dataset=name, status=f"skipped: {e}"))
            continue
        cfgs = [cname(n, B) for n, B in CONFIGS if X.shape[1] >= 2 * n * B]
        info.append(dict(**inf, status="used", configurations=" ".join(cfgs)))
        rs = resamples(y, folds=10, repeats=repeats)
        if a.quick:
            rs = rs[:2]
        for ri, (tr, te) in enumerate(rs):
            jobs.append((name, ri, X[tr], X[te], y[tr], y[te], a.scale))
    pd.DataFrame(info).to_csv(out / "rs_dataset_info.csv", index=False)
    print(f"{len(jobs)} resamples; scale {a.scale}; tie rule {tie_rule()}; grid {S_WIDE}", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(evaluate_split)(*j) for j in jobs)
    elapsed = time.time() - t0
    cells = pd.DataFrame([r for rows in res for r in rows])
    cells.to_csv(out / "rs_cells.csv", index=False)
    gt = write_report(cells, out, info, elapsed, a.scale)
    make_figure(gt, out)
    print(f"done in {elapsed / 60:.1f} min -> {out / 'rs_report.txt'}")


if __name__ == "__main__":
    main()
