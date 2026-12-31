"""Graph-guided entanglement for the ZZ feature map: does the CHOICE of entangled feature pairs matter?

Added experiment (pilot first, then optionally the full design).  Simulation only, no hardware.

PRE-SPECIFIED DESIGN (written to gg_design.txt at the start of every run, before any result is computed)
------------------------------------------------------------------------------------------------------
Data and resampling: datasets_cv.py (cap 500, repeated stratified 10-fold).  Pilot: pima, breast_cancer, ionosphere,
  wine, 10 folds x 1 repeat.  Full (--full): all 16 datasets, 10 folds x 2 repeats (same as the main study).
Preprocessing (fitted on the training part of each resample only): standardise; drop zero-variance columns; if more
  than n = 8 features remain, keep the n features with the largest mutual information with the label
  (sklearn mutual_info_classif, fixed seed) - FEATURE SELECTION, NOT PCA, so that the original features keep their
  correlations; min-max to [0, pi].  Datasets with <= 8 features use all of them (n = number of features).
Encoding: the ZZ feature map of qkcommon.py (L = 2 layers, H, RZ(2 s x_i), RZZ(2 (pi - s x_i)(pi - s x_j))), except
  that the RZZ terms are applied only on the edges E of a graph G.  With G = all pairs it equals qkcommon's ZZ
  exactly (checked by --selftest).
Graphs (k = n edges for the sparse data-driven graphs, at most n(n-1)/2):
  none        no edges (product state, 0 two-qubit gates)
  chain       (0,1), (1,2), ..., (n-2,n-1) in selected-feature order
  full        all n(n-1)/2 pairs (the standard ZZ map of the paper)
  corr_top    the k pairs with the largest |Spearman correlation| on the training part   <- the data-guided graph
  corr_bottom the k pairs with the smallest |Spearman correlation| (control: same size, "wrong" pairs)
  random      k pairs drawn uniformly at random, seed fixed per resample (control: same size, no information)
Models, all tuned identically (bandwidth grid S_WIDE from QK_S_GRID x C grid, inner 3-fold CV, tie rule QK_TIE):
  zz_<graph>  quantum fidelity kernel of the graph-ZZ encoding (statevector, exact Gram matrix)
  sur_<graph> matched classical surrogate exp(-s^2 (x-x')^T g_G (x-x')), where g_G is the small-bandwidth metric of
              the graph-ZZ encoding: 1 - K(x, x + d) = s^2 d^T g_G d + O(s^3), computed numerically at s x = 0
              (data-free).  It is the matrix version of the scalar kappa of surrogate_study.py.
  rbf         tuned isotropic RBF exp(-s^2 ||x - x'||^2) on the same selected features.
Cost: two-qubit gates per embedding = 2 L |E| (RZZ = 2 CNOT, as in gate_counts.py); per fidelity circuit 2x that.
  If Qiskit is installed, the CX count after routing the embedding to a LINE of n qubits (optimization_level 1) is
  also recorded (routing cost of non-neighbouring pairs).
Endpoints (pooled over datasets per resample, corrected resampled t with n_test/n_train = 1/9, 95% CI):
  primary   zz_corr_top - zz_full     (does the data-guided sparse graph keep the accuracy of the full map?)
            zz_corr_top - zz_random   (does the choice of pairs matter beyond their number?)
  secondary zz_<g> - rbf, zz_<g> - sur_<g> (quantum minus its own classical surrogate), zz_corr_top - zz_corr_bottom,
            balanced accuracy, macro-F1, two-qubit gate counts, Spearman correlation between data distances and
            kernel distances sqrt(2 - 2K) (structure preservation), off-diagonal SD of the Gram matrix (concentration).
Non-inferiority / equivalence margin: 0.02 (as in the main study).

Outputs (--out): gg_design.txt, gg_dataset_info.csv, gg_cells.csv, gg_paired.csv, gg_report.txt, gg_frontier.png/.pdf

Usage:
  python design_choices/graph_guided_study.py --selftest
  python design_choices/graph_guided_study.py --out results_graph_guided --n-jobs 4            # pilot (4 datasets, 10 folds)
  python design_choices/graph_guided_study.py --out results_graph_guided_full --full --n-jobs 4
  python design_choices/graph_guided_study.py --out results_graph_guided_test --quick           # 2 datasets, 2 folds, a minute
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from datasets_cv import ALL_DATASETS, BASE_SEED, DatasetSkip, load_full, resamples
from extended_study import S_WIDE, corrected
from gram_spread import offdiag, tie_rule, tune
from qkcommon import L_REPS, _hadamard_n, _zmat, fidelity_gram
from qkcommon import states as qk_states

PILOT_DATASETS = ["pima", "breast_cancer", "ionosphere", "wine"]
GRAPHS = ["none", "chain", "full", "corr_top", "corr_bottom", "random"]
N_QUBITS = 8
DIST_SUBSAMPLE = 150  # training points used for the distance-preservation correlation


# --------------------------------------------------------------------------------------------- preprocessing
def preprocess_select(Xtr, Xte, ytr, n_max, seed):
    """Standardise, drop constant columns, keep the n_max features with the largest mutual information with the
    label (train only), min-max to [0, pi].  Returns Xtr, Xte, selected column indices (in the raw data)."""
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    keep = np.where(Xtr.std(axis=0) > 1e-12)[0]
    if len(keep) > n_max:
        mi = mutual_info_classif(Xtr[:, keep], ytr, random_state=seed)
        keep = np.sort(keep[np.argsort(-mi, kind="stable")[:n_max]])
    Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    mm = MinMaxScaler(feature_range=(0.0, np.pi)).fit(Xtr)
    return mm.transform(Xtr), mm.transform(Xte), keep


# --------------------------------------------------------------------------------------------- graphs
def all_pairs(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def build_graph(kind, Xtr, k, seed):
    n = Xtr.shape[1]
    pairs = all_pairs(n)
    k = min(k, len(pairs))
    if kind == "none":
        return []
    if kind == "chain":
        return [(i, i + 1) for i in range(n - 1)]
    if kind == "full":
        return pairs
    if kind == "random":
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(pairs), size=k, replace=False))
        return [pairs[i] for i in idx]
    if kind in ("corr_top", "corr_bottom"):
        rho = stats.spearmanr(Xtr).correlation if n > 2 else np.array([[1, stats.spearmanr(Xtr).correlation]] * 2)
        rho = np.nan_to_num(np.atleast_2d(rho), nan=0.0)
        score = np.array([abs(rho[i, j]) for i, j in pairs])
        order = np.argsort(-score if kind == "corr_top" else score, kind="stable")[:k]
        return [pairs[i] for i in sorted(order)]
    raise ValueError(kind)


# --------------------------------------------------------------------------------------------- encoding
def zz_states(X, s, edges, L=L_REPS):
    """Graph-ZZ embedded states, shape (B, 2^n); same conventions as qkcommon.states(kind='zz')."""
    X = np.atleast_2d(np.asarray(X, float))
    B, n = X.shape
    Z = _zmat(n)
    Hn = _hadamard_n(n)
    u = np.pi - s * X
    phase = -(s * X @ Z.T)
    for i, j in edges:
        phase = phase - np.outer(u[:, i] * u[:, j], Z[:, i] * Z[:, j])
    ph = np.exp(1j * phase)
    psi = np.zeros((B, 2 ** n), complex)
    psi[:, 0] = 1.0
    for _ in range(L):
        psi = psi @ Hn.T
        psi = psi * ph
    return psi


def small_bw_metric(n, edges, eps=1e-4):
    """g with 1 - K(t, t + d) = d^T g d + O(|d|^3) at t = s x = 0 (data-free), via finite differences."""
    base = zz_states(np.zeros((1, n)), 1.0, edges)[0]

    def omk(d):
        return 1.0 - abs(np.vdot(base, zz_states(d[None, :], 1.0, edges)[0])) ** 2

    E = np.eye(n) * eps
    diag = np.array([omk(E[a]) for a in range(n)])
    g = np.diag(diag / eps ** 2)
    for a in range(n):
        for b in range(a + 1, n):
            g[a, b] = g[b, a] = (omk(E[a] + E[b]) - diag[a] - diag[b]) / (2 * eps ** 2)
    w, V = np.linalg.eigh((g + g.T) / 2)
    return (V * np.clip(w, 0, None)) @ V.T


def two_qubit_gates(n_edges, L=L_REPS):
    """Per embedding: 2 CNOT per RZZ, L layers (gate_counts.py convention)."""
    return 2 * L * n_edges


def routed_cx(n, edges, seed, L=L_REPS):
    """CX count of one embedding after routing to a line of n qubits; None if Qiskit is missing."""
    try:
        from qiskit import QuantumCircuit, transpile
        from qiskit.transpiler import CouplingMap
    except Exception:
        return None
    x = np.random.default_rng(seed).uniform(0.1, np.pi - 0.1, n)
    qc = QuantumCircuit(n)
    for _ in range(L):
        qc.h(range(n))
        for i in range(n):
            qc.rz(float(2 * x[i]), i)
        for i, j in edges:
            qc.rzz(float(2 * (np.pi - x[i]) * (np.pi - x[j])), i, j)
    if not edges:
        return 0
    t = transpile(qc, coupling_map=CouplingMap.from_line(n), basis_gates=["cx", "rz", "sx", "x"],
                  optimization_level=1, seed_transpiler=seed)
    return int(t.count_ops().get("cx", 0))


# --------------------------------------------------------------------------------------------- evaluation
def scores(K, ytr, yte, ntr, C):
    pred = SVC(kernel="precomputed", C=C).fit(K[:ntr, :ntr], ytr).predict(K[ntr:, :ntr])
    return (float((pred == yte).mean()), float(balanced_accuracy_score(yte, pred)),
            float(f1_score(yte, pred, average="macro")))


def dist_spearman(Xtr, Ktr, m=DIST_SUBSAMPLE):
    """Spearman correlation between Euclidean data distances and kernel distances sqrt(2 - 2K) (structure)."""
    m = min(m, len(Xtr))
    iu = np.triu_indices(m, 1)
    D = np.sqrt(((Xtr[:m, None, :] - Xtr[None, :m, :]) ** 2).sum(-1))[iu]
    Dk = np.sqrt(np.clip(2 - 2 * Ktr[:m, :m], 0, None))[iu]
    r = stats.spearmanr(D, Dk).correlation
    return float(r) if np.isfinite(r) else float("nan")


def evaluate_split(name, ri, Xtr_raw, Xte_raw, ytr, yte, n_max, k_edges):
    seed = BASE_SEED + ri
    Xtr, Xte, keep = preprocess_select(Xtr_raw, Xte_raw, ytr, n_max, seed)
    n = Xtr.shape[1]
    ntr = len(ytr)
    X = np.vstack([Xtr, Xte])
    k = n if k_edges is None else k_edges
    D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    diff = X[:, None, :] - X[None, :, :]
    rows = []

    def record(model, graph, edges, grams, extra):
        cv, s, C = tune(grams, ytr, ntr, seed)
        K = grams[s]
        acc, bacc, f1 = scores(K, ytr, yte, ntr, C)
        o = offdiag(K[:ntr, :ntr])
        rows.append(dict(dataset=name, resample=ri, model=model, graph=graph, n_qubits=n, n_edges=len(edges),
                         s_star=s, C_star=C, cv_acc=cv, test_acc=acc, test_bacc=bacc, test_f1=f1,
                         at_lower_edge=bool(s == S_WIDE[0]), at_upper_edge=bool(s == S_WIDE[-1]),
                         offdiag_sd=float(o.std()), dist_spearman=dist_spearman(Xtr, K[:ntr, :ntr]),
                         features=json.dumps([int(c) for c in keep]), edges=json.dumps(edges), **extra))

    for g in GRAPHS:
        edges = [(int(i), int(j)) for i, j in build_graph(g, Xtr, k, seed)]
        cost = dict(twoq_embed=two_qubit_gates(len(edges)), twoq_fidelity=2 * two_qubit_gates(len(edges)),
                    routed_cx_embed=routed_cx(n, edges, seed))
        grams = {s: fidelity_gram(zz_states(X, s, edges), zz_states(X, s, edges)) for s in S_WIDE}
        record(f"zz_{g}", g, edges, grams, cost)
        gm = small_bw_metric(n, edges)
        Dg = np.einsum("abi,ij,abj->ab", diff, gm, diff)
        record(f"sur_{g}", g, edges, {s: np.exp(-s * s * Dg) for s in S_WIDE},
               dict(twoq_embed=0, twoq_fidelity=0, routed_cx_embed=0, metric_trace=float(np.trace(gm))))
    record("rbf", "-", [], {s: np.exp(-s * s * D2) for s in S_WIDE},
           dict(twoq_embed=0, twoq_fidelity=0, routed_cx_embed=0))
    return rows


# --------------------------------------------------------------------------------------------- report
def pooled_table(cells, metric="test_acc"):
    """Paired differences pooled over datasets per resample (corrected resampled t, n_test/n_train = 1/9)."""
    piv = cells.pivot_table(index=["resample", "dataset"], columns="model", values=metric)
    comps = [("zz_corr_top", "zz_full"), ("zz_corr_top", "zz_random"), ("zz_corr_top", "zz_corr_bottom"),
             ("zz_chain", "zz_full"), ("zz_none", "zz_full")]
    comps += [(f"zz_{g}", "rbf") for g in GRAPHS] + [(f"sur_{g}", "rbf") for g in GRAPHS]
    comps += [(f"zz_{g}", f"sur_{g}") for g in GRAPHS]
    out = []
    for a, b in comps:
        if a not in piv or b not in piv:
            continue
        d = (piv[a] - piv[b]).groupby(level="resample").mean().dropna()
        if len(d) < 2:
            continue
        r = corrected(d.values, 1.0, 1.0 / 9.0)
        out.append(dict(metric=metric, model=a, reference=b, n_resamples=len(d), mean=r["mean"], lo=r["lo"],
                        hi=r["hi"], p=r["p"], noninferior=bool(r["lo"] > -0.02), equivalent_95ci=r["equivalent_95ci"]))
    return pd.DataFrame(out)


def make_figure(cells, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    zz = cells[cells.model.str.startswith("zz_")]
    per_ds = zz.groupby(["dataset", "graph"]).agg(acc=("test_acc", "mean"), gates=("twoq_fidelity", "mean"))
    summ = per_ds.groupby("graph").agg(acc=("acc", "mean"), gates=("gates", "mean"))
    rbf = cells[cells.model == "rbf"].groupby("dataset").test_acc.mean().mean()
    sur = cells[cells.model.str.startswith("sur_")].groupby(["dataset", "graph"]).test_acc.mean().groupby("graph").mean()
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=150)
    colours = {"none": "#7f7f7f", "chain": "#1f77b4", "full": "#d62728", "corr_top": "#2ca02c",
               "corr_bottom": "#9467bd", "random": "#ff7f0e"}
    for g, r in summ.iterrows():
        ax.scatter(r.gates, r.acc, s=40, color=colours.get(g, "k"), zorder=3, label=f"ZZ {g}")
        if g in sur:
            ax.scatter(r.gates, sur[g], s=40, facecolors="none", edgecolors=colours.get(g, "k"), zorder=3)
    ax.axhline(rbf, color="k", lw=1, ls="--", label="tuned RBF")
    ax.set_xlabel("Two-qubit gates per fidelity circuit")
    ax.set_ylabel("Test accuracy (mean over datasets)")
    ax.set_title("Filled: quantum ZZ; open: matched classical surrogate", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "gg_frontier.png")
    fig.savefig(out / "gg_frontier.pdf")
    plt.close(fig)


def write_report(cells, out, info, elapsed):
    tabs = pd.concat([pooled_table(cells, m) for m in ("test_acc", "test_bacc", "test_f1")], ignore_index=True)
    tabs.to_csv(out / "gg_paired.csv", index=False)
    per_ds = cells.pivot_table(index="dataset", columns="model", values="test_acc", aggfunc="mean")
    cost = cells[cells.model.str.startswith("zz_")].groupby("graph")[
        ["n_edges", "twoq_embed", "twoq_fidelity", "routed_cx_embed"]].mean()
    struct = cells.groupby("model")[["dist_spearman", "offdiag_sd"]].mean()
    edge = cells.groupby("model")[["at_lower_edge", "at_upper_edge"]].mean()
    with open(out / "gg_report.txt", "w") as f:
        f.write(f"Graph-guided ZZ study.  tie rule = {tie_rule()}, grid = {S_WIDE}\n")
        f.write(f"datasets: {', '.join(sorted(cells.dataset.unique()))};  resamples per dataset: "
                f"{cells.groupby('dataset')['resample'].nunique().to_dict()};  run time {elapsed / 60:.1f} min\n\n")
        f.write("POOLED PAIRED DIFFERENCES (model - reference; corrected resampled t, 95% CI; margin 0.02)\n")
        f.write(tabs.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write("MEAN TEST ACCURACY PER DATASET\n" + per_ds.to_string(float_format=lambda v: f"{v:.3f}") + "\n\n")
        f.write("COST PER GRAPH (mean over resamples): edges, two-qubit gates per embedding / per fidelity circuit, "
                "CX after routing to a line (NaN = Qiskit not installed)\n"
                + cost.to_string(float_format=lambda v: f"{v:.1f}") + "\n\n")
        f.write("STRUCTURE: Spearman(data distance, kernel distance) and off-diagonal SD of the tuned training Gram\n"
                + struct.to_string(float_format=lambda v: f"{v:.3f}") + "\n\n")
        f.write("FRACTION OF RESAMPLES WITH THE TUNED BANDWIDTH AT THE GRID EDGE\n"
                + edge.to_string(float_format=lambda v: f"{v:.2f}") + "\n\n")
        f.write("Dataset information\n" + pd.DataFrame(info).to_string(index=False) + "\n")


# --------------------------------------------------------------------------------------------- self test
def selftest():
    rng = np.random.default_rng(0)
    ok = True
    for n in (3, 4, 5):
        x = rng.uniform(0, np.pi, size=(6, n))
        for s in (0.05, 0.7, 2.0):
            A = fidelity_gram(zz_states(x, s, all_pairs(n)), zz_states(x, s, all_pairs(n)))
            B = fidelity_gram(qk_states(x, s, "zz", n), qk_states(x, s, "zz", n))
            if np.abs(A - B).max() > 1e-10:
                ok = False
                print(f"FAIL full graph != qkcommon zz (n={n}, s={s}): {np.abs(A - B).max():.2e}")
    n = 4
    edges = [(0, 2), (1, 3)]
    x = rng.uniform(0, np.pi, size=(2, n))
    try:
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector
        for s in (0.3, 1.1):
            qc = QuantumCircuit(n)
            for _ in range(L_REPS):
                qc.h(range(n))
                for i in range(n):
                    qc.rz(float(2 * s * x[0, i]), i)
                for i, j in edges:
                    qc.rzz(float(2 * (np.pi - s * x[0, i]) * (np.pi - s * x[0, j])), i, j)
            ov = abs(np.vdot(Statevector(qc).data, zz_states(x[:1], s, edges)[0]))
            if abs(ov - 1) > 1e-9:
                ok = False
                print(f"FAIL sparse graph vs Qiskit circuit (s={s}): overlap {ov}")
    except ImportError:
        print("note: Qiskit not installed, circuit check skipped")
    edges = [(0, 1), (1, 2)]
    g = small_bw_metric(3, edges)
    t = np.array([0.0, 0.0, 0.0])
    d = rng.normal(size=3) * 1e-4
    K = abs(np.vdot(zz_states(t[None], 1.0, edges)[0], zz_states((t + d)[None], 1.0, edges)[0])) ** 2
    if abs((1 - K) - d @ g @ d) > 1e-2 * abs(d @ g @ d):
        ok = False
        print(f"FAIL metric: 1-K = {1 - K:.3e}, d g d = {d @ g @ d:.3e}")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_graph_guided")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--full", action="store_true", help="all 16 datasets, 10 folds x 2 repeats")
    ap.add_argument("--quick", action="store_true", help="2 datasets, first 2 folds only (to test the setup)")
    ap.add_argument("--n-qubits", type=int, default=N_QUBITS)
    ap.add_argument("--k-edges", type=int, default=None, help="edges of the sparse graphs (default = n)")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)

    if a.datasets:
        names = a.datasets
    elif a.full:
        names = list(ALL_DATASETS)
    elif a.quick:
        names = ["breast_cancer", "wine"]
    else:
        names = list(PILOT_DATASETS)
    repeats = 2 if a.full else 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gg_design.txt").write_text(
        __doc__.split("Outputs")[0] + f"\nRUN: datasets = {names}, folds = 10, repeats = {repeats}, quick = {a.quick}, "
        f"n_qubits = {a.n_qubits}, k_edges = {a.k_edges or 'n'}, tie rule = {tie_rule()}, grid = {S_WIDE}\n")

    jobs, info = [], []
    for name in names:
        try:
            X, y, inf = load_full(name, cache=a.cache, csv_dir=a.csv_dir)
        except DatasetSkip as e:
            info.append(dict(dataset=name, status=f"skipped: {e}"))
            print(f"skip {name}: {e}")
            continue
        info.append(dict(**inf, status="used"))
        rs = resamples(y, folds=10, repeats=repeats)
        if a.quick:
            rs = rs[:2]
        for ri, (tr, te) in enumerate(rs):
            jobs.append((name, ri, X[tr], X[te], y[tr], y[te]))
    pd.DataFrame(info).to_csv(out / "gg_dataset_info.csv", index=False)
    print(f"{len(jobs)} resamples x {2 * len(GRAPHS) + 1} models; tie rule {tie_rule()}; grid {S_WIDE}", flush=True)

    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(evaluate_split)(name, ri, Xtr, Xte, ytr, yte, a.n_qubits, a.k_edges)
        for name, ri, Xtr, Xte, ytr, yte in jobs)
    elapsed = time.time() - t0
    cells = pd.DataFrame([r for rows in res for r in rows])
    cells.to_csv(out / "gg_cells.csv", index=False)
    write_report(cells, out, info, elapsed)
    make_figure(cells, out)
    print(f"done in {elapsed / 60:.1f} min -> {out / 'gg_report.txt'}")


if __name__ == "__main__":
    main()
