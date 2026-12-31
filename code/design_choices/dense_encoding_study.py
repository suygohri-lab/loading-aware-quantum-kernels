"""Loading more information into the same 4 qubits: dense angle encoding (F) and data re-uploading (G).

Question: the main study reduces every dataset to 4 PCA components (4 qubits), and the headroom / high-dimensional
checks show that this reduction costs accuracy.  Can more features be loaded into the SAME 4 qubits, and does the
quantum kernel then recover part of the lost accuracy?  The fair check is a classical RBF on the same 8 features.

PRE-SPECIFIED DESIGN (written to de_design.txt at the start of every run, before any result is computed)
------------------------------------------------------------------------------------------------------
Datasets: those with at least 8 features (where the reduction to 4 actually discards information): pima, ilpd,
  wine, breast_cancer, ionosphere, sonar, spambase, digits17, digits38, digits49 (10 datasets).
Resampling: datasets_cv.py (cap 500, repeated stratified 10-fold, 2 repeats = 20 resamples; --pilot: 4 datasets,
  1 repeat).
Preprocessing (train part only): standardise; PCA to k components if more than k features; min-max to [0, pi] per
  component (the main-study convention).  k = 4 for the 4-feature models, k = 8 for the 8-feature models.  "all":
  standardise + min-max on every feature (no reduction), used only by the classical ceiling rbf_all.
Encodings (angle convention of qkcommon.py: rotation angle = s * x):
  q_angle4      angle encoding, 4 qubits, PCA-4  (= main-study angle kernel; the baseline)
  q_dense4  (F) dense angle encoding, 4 qubits, PCA-8: qubit q gets RY(s x_q) then RZ(s x_{q+4})  [0 two-qubit gates]
  q_reup4_noent (G without entanglement) the dense layer applied twice (2 layers), no two-qubit gates
  q_reup4   (G) the dense layer, a CZ chain on (0,1),(1,2),(2,3), the dense layer again        [3 two-qubit gates]
  q_angle8      angle encoding, 8 qubits, PCA-8  (reference: spend qubits instead of packing them)
Classical controls (same tuning): rbf4 (PCA-4), rbf8 (PCA-8, same information as F and G), rbf_all (all features:
  the ceiling that the reduction is measured against).
Tuning: every model on the bandwidth grid S_WIDE (QK_S_GRID) x C grid, inner 3-fold CV, tie rule QK_TIE; for the RBF
  gamma = s^2, as in the main study.  Fidelity kernels from exact statevectors.
Endpoints (pooled over datasets per resample; corrected resampled t, n_test/n_train = 1/9; margin 0.02):
  primary   q_dense4 - q_angle4, q_reup4 - q_angle4      (does packing 8 features into 4 qubits help?)
            q_dense4 - rbf8,     q_reup4 - rbf8          (quantum vs classical on the SAME 8 features)
  secondary q_reup4 - q_reup4_noent (does the CZ chain add anything), q_angle8 - rbf8, rbf8 - rbf4, rbf_all - rbf4,
            share of the reduction gap recovered = (model - rbf4) / (rbf_all - rbf4) on pooled means,
            balanced accuracy, macro-F1, two-qubit gates per embedding.

Outputs (--out): de_design.txt, de_dataset_info.csv, de_cells.csv, de_paired.csv, de_report.txt, de_summary.png/.pdf

Usage:
  python design_choices/dense_encoding_study.py --selftest
  python design_choices/dense_encoding_study.py --out results_dense --n-jobs 8              # full (10 datasets x 20 resamples)
  python design_choices/dense_encoding_study.py --out results_dense_pilot --pilot --n-jobs 8
  python design_choices/dense_encoding_study.py --out results_dense_test --quick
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
from extended_study import S_WIDE, corrected
from gram_spread import offdiag, tie_rule, tune
from qkcommon import fidelity_gram
from qkcommon import states as qk_states

DATASETS = ["pima", "ilpd", "wine", "breast_cancer", "ionosphere", "sonar", "spambase",
            "digits17", "digits38", "digits49"]
PILOT = ["pima", "breast_cancer", "ionosphere", "wine"]
N_Q = 4
MODELS = ["q_angle4", "q_dense4", "q_reup4_noent", "q_reup4", "q_angle8", "rbf4", "rbf8", "rbf_all"]
INFO = {  # qubits, features loaded, two-qubit gates per embedding
    "q_angle4": (4, 4, 0), "q_dense4": (4, 8, 0), "q_reup4_noent": (4, 8, 0), "q_reup4": (4, 8, 3),
    "q_angle8": (8, 8, 0), "rbf4": (0, 4, 0), "rbf8": (0, 8, 0), "rbf_all": (0, -1, 0)}


# --------------------------------------------------------------------------------------------- preprocessing
def prep(Xtr, Xte, k, seed):
    """Standardise, PCA to k (if more features), per-component min-max to [0, pi]; fitted on train only."""
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if k is not None and Xtr.shape[1] > k:
        p = PCA(n_components=k, random_state=seed).fit(Xtr)
        Xtr, Xte = p.transform(Xtr), p.transform(Xte)
    mm = MinMaxScaler(feature_range=(0.0, np.pi)).fit(Xtr)
    return mm.transform(Xtr), mm.transform(Xte)


# --------------------------------------------------------------------------------------------- simulator
def _apply_1q(psi, n, q, U):
    """Apply per-sample 2x2 gates U (B,2,2) on qubit q (qubit 0 = most significant) of psi (B, 2^n)."""
    B = psi.shape[0]
    t = psi.reshape(B, 2 ** q, 2, 2 ** (n - q - 1))
    return np.einsum("bij,bajc->baic", U, t).reshape(B, -1)


def _ry(th):
    c, s = np.cos(th / 2), np.sin(th / 2)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2).astype(complex)


def _rz(th):
    z = np.zeros_like(th)
    e0, e1 = np.exp(-0.5j * th), np.exp(0.5j * th)
    return np.stack([np.stack([e0, z], -1), np.stack([z, e1], -1)], -2)


def _cz_chain_phase(n):
    bits = (np.arange(2 ** n)[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1
    par = np.zeros(2 ** n, int)
    for q in range(n - 1):
        par ^= bits[:, q] & bits[:, q + 1]
    return 1 - 2 * par  # (-1)^(sum b_q b_{q+1})


def dense_states(X8, s, layers=1, entangle=False, n=N_Q):
    """Dense angle layer: qubit q gets RY(s x_q) then RZ(s x_{q+n}); repeated `layers` times, optional CZ chain
    between layers.  X8 has 2n columns.  Returns (B, 2^n)."""
    X8 = np.atleast_2d(np.asarray(X8, float))
    B = X8.shape[0]
    psi = np.zeros((B, 2 ** n), complex)
    psi[:, 0] = 1.0
    cz = _cz_chain_phase(n)
    for layer in range(layers):
        if layer > 0 and entangle:
            psi = psi * cz[None, :]
        for q in range(n):
            psi = _apply_1q(psi, n, q, _ry(s * X8[:, q]))
            psi = _apply_1q(psi, n, q, _rz(s * X8[:, q + n]))
    return psi


# --------------------------------------------------------------------------------------------- evaluation
def scores(K, ytr, yte, ntr, C):
    pred = SVC(kernel="precomputed", C=C).fit(K[:ntr, :ntr], ytr).predict(K[ntr:, :ntr])
    return (float((pred == yte).mean()), float(balanced_accuracy_score(yte, pred)),
            float(f1_score(yte, pred, average="macro")))


def evaluate_split(name, ri, Xtr_raw, Xte_raw, ytr, yte):
    seed = BASE_SEED + ri
    ntr = len(ytr)
    data = {}
    for k in (4, 8, None):
        a, b = prep(Xtr_raw, Xte_raw, k, seed)
        data[k] = np.vstack([a, b])
    X4, X8, Xall = data[4], data[8], data[None]
    if X8.shape[1] < 2 * N_Q:
        raise DatasetSkip(f"{name}: fewer than 8 features after preprocessing")

    def d2(X):
        return ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)

    builders = {
        "q_angle4": lambda s: (lambda P: fidelity_gram(P, P))(qk_states(X4, s, "angle", 4)),
        "q_dense4": lambda s: (lambda P: fidelity_gram(P, P))(dense_states(X8, s, 1, False)),
        "q_reup4_noent": lambda s: (lambda P: fidelity_gram(P, P))(dense_states(X8, s, 2, False)),
        "q_reup4": lambda s: (lambda P: fidelity_gram(P, P))(dense_states(X8, s, 2, True)),
        "q_angle8": lambda s: (lambda P: fidelity_gram(P, P))(qk_states(X8, s, "angle", 8)),
    }
    D4, D8, Dall = d2(X4), d2(X8), d2(Xall)
    builders["rbf4"] = lambda s: np.exp(-s * s * D4)
    builders["rbf8"] = lambda s: np.exp(-s * s * D8)
    builders["rbf_all"] = lambda s: np.exp(-s * s * Dall)

    rows = []
    for m in MODELS:
        grams = {s: builders[m](s) for s in S_WIDE}
        cv, s, C = tune(grams, ytr, ntr, seed)
        K = grams[s]
        acc, bacc, f1 = scores(K, ytr, yte, ntr, C)
        nq, nf, g2 = INFO[m]
        o = offdiag(K[:ntr, :ntr])
        rows.append(dict(dataset=name, resample=ri, model=m, n_qubits=nq,
                         features_loaded=(Xall.shape[1] if nf < 0 else nf), twoq_gates=g2, s_star=s, C_star=C,
                         cv_acc=cv, test_acc=acc, test_bacc=bacc, test_f1=f1,
                         at_lower_edge=bool(s == S_WIDE[0]), at_upper_edge=bool(s == S_WIDE[-1]),
                         offdiag_mean=float(o.mean()), offdiag_sd=float(o.std())))
    return rows


# --------------------------------------------------------------------------------------------- report
COMPARISONS = [("q_dense4", "q_angle4"), ("q_reup4", "q_angle4"), ("q_reup4_noent", "q_angle4"),
               ("q_dense4", "rbf8"), ("q_reup4", "rbf8"), ("q_reup4_noent", "rbf8"),
               ("q_reup4", "q_reup4_noent"), ("q_reup4", "q_dense4"),
               ("q_angle8", "rbf8"), ("q_angle4", "rbf4"), ("rbf8", "rbf4"), ("rbf_all", "rbf4"),
               ("q_dense4", "q_angle8"), ("q_reup4", "q_angle8")]


def pooled(cells, metric):
    piv = cells.pivot_table(index=["resample", "dataset"], columns="model", values=metric)
    out = []
    for a, b in COMPARISONS:
        d = (piv[a] - piv[b]).groupby(level="resample").mean().dropna()
        if len(d) < 2:
            continue
        r = corrected(d.values, 1.0, 1.0 / 9.0)
        out.append(dict(metric=metric, model=a, reference=b, n_resamples=len(d), mean=r["mean"], lo=r["lo"],
                        hi=r["hi"], p=r["p"], noninferior=bool(r["lo"] > -0.02),
                        equivalent_95ci=r["equivalent_95ci"]))
    return pd.DataFrame(out)


def write_report(cells, out, info, elapsed):
    tab = pd.concat([pooled(cells, m) for m in ("test_acc", "test_bacc", "test_f1")], ignore_index=True)
    tab.to_csv(out / "de_paired.csv", index=False)
    per_ds = cells.pivot_table(index="dataset", columns="model", values="test_acc", aggfunc="mean")[MODELS]
    means = per_ds.mean()
    gap = means["rbf_all"] - means["rbf4"]
    rec = pd.DataFrame({"mean_acc": means, "minus_rbf4": means - means["rbf4"]})
    rec["share_of_gap_recovered"] = rec["minus_rbf4"] / gap if abs(gap) > 1e-12 else np.nan
    cost = cells.groupby("model")[["n_qubits", "features_loaded", "twoq_gates"]].mean().loc[MODELS]
    conc = cells.groupby("model")[["offdiag_mean", "offdiag_sd", "at_lower_edge", "at_upper_edge"]].mean().loc[MODELS]
    with open(out / "de_report.txt", "w") as f:
        f.write(f"Dense encoding / re-uploading study.  tie rule = {tie_rule()}, grid = {S_WIDE}\n")
        f.write(f"datasets: {', '.join(sorted(cells.dataset.unique()))}; resamples per dataset: "
                f"{cells.groupby('dataset')['resample'].nunique().to_dict()}; run time {elapsed / 60:.1f} min\n\n")
        f.write("POOLED PAIRED DIFFERENCES (model - reference; corrected resampled t, 95% CI; margin 0.02)\n")
        f.write(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write(f"REDUCTION GAP: rbf_all - rbf4 = {gap:.4f} (pooled mean accuracy).  Share recovered by each model:\n")
        f.write(rec.to_string(float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write("MEAN TEST ACCURACY PER DATASET\n" + per_ds.to_string(float_format=lambda v: f"{v:.3f}") + "\n\n")
        f.write("COST: qubits, features loaded, two-qubit gates per embedding (fidelity circuit = 2x)\n"
                + cost.to_string(float_format=lambda v: f"{v:.1f}") + "\n\n")
        f.write("GRAM CONCENTRATION (tuned training block) AND BANDWIDTH AT GRID EDGE (fraction of resamples)\n"
                + conc.to_string(float_format=lambda v: f"{v:.3f}") + "\n\n")
        f.write("Dataset information\n" + pd.DataFrame(info).to_string(index=False) + "\n")


def make_figure(cells, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per = cells.pivot_table(index=["resample", "dataset"], columns="model", values="test_acc")
    base = per["rbf4"]
    rows = []
    for m in MODELS:
        if m == "rbf4":
            continue
        d = (per[m] - base).groupby(level="resample").mean()
        r = corrected(d.values, 1.0, 1.0 / 9.0)
        rows.append((m, r["mean"], r["lo"], r["hi"]))
    labels = {"q_angle4": "Quantum angle, 4 qubits, 4 feat.", "q_dense4": "Quantum dense (F), 4 qubits, 8 feat.",
              "q_reup4_noent": "Quantum re-upload, no CZ, 4 qubits, 8 feat.",
              "q_reup4": "Quantum re-upload (G), 4 qubits, 8 feat.", "q_angle8": "Quantum angle, 8 qubits, 8 feat.",
              "rbf8": "Classical RBF, 8 feat.", "rbf_all": "Classical RBF, all features"}
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=150)
    for i, (m, mu, lo, hi) in enumerate(rows):
        col = "#1f77b4" if m.startswith("q_") else "#7f7f7f"
        ax.errorbar(mu, i, xerr=[[mu - lo], [hi - mu]], fmt="o", color=col, capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([labels[m] for m, *_ in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy minus classical RBF on 4 PCA features (pooled, 95% CI)")
    fig.tight_layout()
    fig.savefig(out / "de_summary.png")
    fig.savefig(out / "de_summary.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- self test
def selftest():
    rng = np.random.default_rng(1)
    ok = True
    I2 = np.eye(2)

    def kron_all(ms):
        out = np.array([[1.0 + 0j]])
        for m in ms:
            out = np.kron(out, m)
        return out

    def ry(t):
        return np.array([[np.cos(t / 2), -np.sin(t / 2)], [np.sin(t / 2), np.cos(t / 2)]], complex)

    def rz(t):
        return np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])

    n = 3
    x = rng.uniform(0, np.pi, 2 * n)
    for s in (0.3, 1.7):
        for layers, ent in ((1, False), (2, False), (2, True)):
            v = np.zeros(2 ** n, complex)
            v[0] = 1
            CZ = np.eye(2 ** n, dtype=complex)
            for q in range(n - 1):
                P = np.eye(2 ** n, dtype=complex)
                for b in range(2 ** n):
                    bq, bq1 = (b >> (n - 1 - q)) & 1, (b >> (n - 2 - q)) & 1
                    if bq and bq1:
                        P[b, b] = -1
                CZ = P @ CZ
            for layer in range(layers):
                if layer > 0 and ent:
                    v = CZ @ v
                for q in range(n):
                    ops = [I2] * n
                    ops[q] = rz(s * x[q + n]) @ ry(s * x[q])
                    v = kron_all(ops) @ v
            w = dense_states(x[None, :], s, layers, ent, n=n)[0]
            if abs(abs(np.vdot(v, w)) - 1) > 1e-10:
                ok = False
                print(f"FAIL dense layers={layers} ent={ent} s={s}: overlap {abs(np.vdot(v, w))}")
    # dense layer with x_b = 0 must equal the angle encoding of x_a
    xa = rng.uniform(0, np.pi, (5, 4))
    X8 = np.hstack([xa, np.zeros_like(xa)])
    A = fidelity_gram(dense_states(X8, 0.8, 1, False), dense_states(X8, 0.8, 1, False))
    Bm = fidelity_gram(qk_states(xa, 0.8, "angle", 4), qk_states(xa, 0.8, "angle", 4))
    if np.abs(A - Bm).max() > 1e-10:
        ok = False
        print("FAIL dense with zero second block != angle encoding")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_dense")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--pilot", action="store_true", help="4 datasets, 10 folds x 1 repeat")
    ap.add_argument("--quick", action="store_true", help="2 datasets, first 2 folds (setup check)")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)

    names = a.datasets or (["breast_cancer", "wine"] if a.quick else PILOT if a.pilot else DATASETS)
    repeats = 1 if (a.pilot or a.quick) else 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "de_design.txt").write_text(
        __doc__.split("Outputs")[0] + f"\nRUN: datasets = {names}, folds = 10, repeats = {repeats}, "
        f"quick = {a.quick}, tie rule = {tie_rule()}, grid = {S_WIDE}\n")

    jobs, info = [], []
    for name in names:
        try:
            X, y, inf = load_full(name, cache=a.cache, csv_dir=a.csv_dir)
        except DatasetSkip as e:
            info.append(dict(dataset=name, status=f"skipped: {e}"))
            print(f"skip {name}: {e}")
            continue
        if X.shape[1] < 2 * N_Q:
            info.append(dict(**inf, status="skipped: fewer than 8 features"))
            continue
        info.append(dict(**inf, status="used"))
        rs = resamples(y, folds=10, repeats=repeats)
        if a.quick:
            rs = rs[:2]
        for ri, (tr, te) in enumerate(rs):
            jobs.append((name, ri, X[tr], X[te], y[tr], y[te]))
    pd.DataFrame(info).to_csv(out / "de_dataset_info.csv", index=False)
    print(f"{len(jobs)} resamples x {len(MODELS)} models; tie rule {tie_rule()}; grid {S_WIDE}", flush=True)

    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(evaluate_split)(*j) for j in jobs)
    elapsed = time.time() - t0
    cells = pd.DataFrame([r for rows in res for r in rows])
    cells.to_csv(out / "de_cells.csv", index=False)
    write_report(cells, out, info, elapsed)
    make_figure(cells, out)
    print(f"done in {elapsed / 60:.1f} min -> {out / 'de_report.txt'}")


if __name__ == "__main__":
    main()
