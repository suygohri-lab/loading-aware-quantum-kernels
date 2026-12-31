"""Device-model replay of graph-guided entanglement: does the entanglement graph, a pure cost lever in noise-free
simulation, become an accuracy lever under device noise?

PRE-SPECIFIED DESIGN (written to gd_design.txt before any result is computed)
------------------------------------------------------------------------------------------------------
Encoding and features: exactly graph_guided_study.py (ZZ map, L = 2, RZZ only on the edges of a graph; train-only
  standardisation, mutual-information selection of n = 8 features, min-max to [0, pi]).
Graphs: none (0 edges), chain (7), corr_top (8 edges with the largest |Spearman| on the training part), full (28).
Replay: the method of the Part-1 replay (shots_device_study.py --part device): Aer density-matrix simulation with the
  noise models of the stored calibration snapshots FakeFez (low-error Heron) and FakeSherbrooke (median Eagle) -
  replays, NOT hardware; fidelity circuit transpiled once per backend and graph (optimisation level 3, routed,
  initial layout on the first 8 qubits) and bound per pair; entry = frequency of the all-zero string; 1000 shots;
  stratified subset of 40 training and 20 test points; s*, C* re-tuned on the exact kernel of the same subset
  (gram_spread.tune, as in Part 1); training block PSD-clipped.
Datasets: breast_cancer, digits17, ionosphere, wine (Part-1 replay datasets with >= 8 features); 5 resamples each
  by default (fewer than Part 1's 10 because 8-qubit density matrices are slow: one resample x one backend took
  13 min in a timing test; --R sets the number).
Per cell: ideal, shot-only (same shots, no device noise) and device accuracy and balanced accuracy; routed two-qubit
  gates and depth of the transpiled fidelity circuit.
Endpoints per backend (pooled over datasets per resample; corrected resampled t, ratio n_test/n_train = 0.5):
  primary   device accuracy  full - chain        (does a dense graph lose more under noise?)
            device accuracy  corr_top - chain    (does the data-guided graph cost accuracy under noise?)
  secondary device accuracy  full - none, chain - none; noise part of the change (device - shot-only) per graph;
            Spearman correlation across graph x dataset x resample cells between routed two-qubit gates and the
            noise part of the change; balanced accuracy.
Outputs (--out): gd_design.txt, gd_cells.csv, gd_paired.csv, gd_report.txt
Usage: python design_choices/graph_device.py --selftest | --timing | --out results_graph_device --n-jobs 8 [--R 5]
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
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC

from datasets_cv import BASE_SEED, load_full, resamples
from extended_study import S_WIDE, corrected
from gram_spread import tune
from graph_guided_study import N_QUBITS, build_graph, preprocess_select, zz_states
from qkcommon import fidelity_gram
from shots_device_study import _subset, device_setup, p_zero, psd_clip, run_counts, sym_from_triu, twoq

DATASETS = ["breast_cancer", "digits17", "ionosphere", "wine"]
GRAPHS = ["none", "chain", "corr_top", "full"]
BACKENDS = ["FakeFez", "FakeSherbrooke"]
N_TRAIN, N_TEST, SHOTS = 40, 20, 1000
RATIO = N_TEST / N_TRAIN


def graph_template(n, edges, prefix):
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector

    a = ParameterVector(prefix, n)                 # a_i = s * x_i
    qc = QuantumCircuit(n)
    for _ in range(2):
        qc.h(range(n))
        for i in range(n):
            qc.rz(2 * a[i], i)
        for i, j in edges:
            qc.rzz(2 * (np.pi - a[i]) * (np.pi - a[j]), i, j)
    return qc, a


def fid_template(be, n, edges):
    from qiskit import transpile

    st, a1 = graph_template(n, edges, "p")
    st2, a2 = graph_template(n, edges, "q")
    fid = st.compose(st2.inverse())
    fid.measure_all()
    tf = transpile(fid, backend=be, optimization_level=3, seed_transpiler=0, initial_layout=list(range(n)))
    return dict(fid=tf, a1=a1, a2=a2)


def scores(Ktr, Kte, C, ytr, yte):
    pred = SVC(kernel="precomputed", C=C).fit(Ktr, ytr).predict(Kte)
    return float((pred == yte).mean()), float(balanced_accuracy_score(yte, pred))


def evaluate(name, ri, Xtr_raw, Xte_raw, ytr_full, yte_full, backends):
    seed = BASE_SEED + ri
    Xtr_f, Xte_f, keep = preprocess_select(Xtr_raw, Xte_raw, ytr_full, N_QUBITS, seed)
    itr, ite = _subset(ytr_full, N_TRAIN, seed), _subset(yte_full, N_TEST, seed)
    Xtr, Xte, ytr, yte = Xtr_f[itr], Xte_f[ite], ytr_full[itr], yte_full[ite]
    ntr, nte = len(ytr), len(yte)
    n = Xtr.shape[1]
    X = np.vstack([Xtr, Xte])
    sims = {b: device_setup(b) for b in backends}
    for _, sim in sims.values():
        sim.set_options(max_parallel_threads=1)      # one thread per job: parallel jobs do not compete
    rng = np.random.default_rng([seed, 31])
    pairs = [(i, j) for i in range(ntr) for j in range(i + 1, ntr)] + \
            [(i, j) for i in range(ntr, ntr + nte) for j in range(ntr)]
    rows = []
    for g in GRAPHS:
        edges = [(int(i), int(j)) for i, j in build_graph(g, Xtr_f, n, seed)]   # graph from the full training part
        K = {s: fidelity_gram(zz_states(X, s, edges), zz_states(X, s, edges)) for s in S_WIDE}
        _, s, C = tune(K, ytr, ntr, seed)
        Ki = K[s]
        acc_i, bacc_i = scores(Ki[:ntr, :ntr], Ki[ntr:, :ntr], C, ytr, yte)
        Ks = sym_from_triu(ntr, rng.binomial(SHOTS, np.clip(Ki[:ntr, :ntr][np.triu_indices(ntr, 1)], 0, 1)) / SHOTS)
        acc_s, bacc_s = scores(psd_clip(Ks), rng.binomial(SHOTS, np.clip(Ki[ntr:, :ntr], 0, 1)) / SHOTS, C, ytr, yte)
        A = s * X
        for bname in backends:
            be, sim = sims[bname]
            T = fid_template(be, n, edges)
            circs = [T["fid"].assign_parameters({**dict(zip(T["a1"], A[i])), **dict(zip(T["a2"], A[j]))})
                     for i, j in pairs]
            cnts = []
            for k in range(0, len(circs), 200):
                cnts += run_counts(sim, circs[k:k + 200], SHOTS, seed + k)
            Kd = np.eye(ntr + nte)
            for (i, j), c in zip(pairs, cnts):
                Kd[i, j] = Kd[j, i] = p_zero(c, SHOTS, n)
            acc_d, bacc_d = scores(psd_clip(Kd[:ntr, :ntr]), Kd[ntr:, :ntr], C, ytr, yte)
            rows.append(dict(backend=bname, dataset=name, resample=ri, graph=g, n_edges=len(edges), s_star=s,
                             C_star=C, acc_ideal=acc_i, acc_shotonly=acc_s, acc_device=acc_d, bacc_ideal=bacc_i,
                             bacc_shotonly=bacc_s, bacc_device=bacc_d, twoq_routed=twoq(T["fid"]),
                             depth=T["fid"].depth(), circuits=len(pairs),
                             gram_bias=float((Kd[:ntr, :ntr] - Ki[:ntr, :ntr])[~np.eye(ntr, dtype=bool)].mean())))
    return rows


def report(cells, out, elapsed):
    for m in ("acc", "bacc"):
        cells[f"{m}_change"] = cells[f"{m}_device"] - cells[f"{m}_ideal"]
        cells[f"{m}_noise"] = cells[f"{m}_device"] - cells[f"{m}_shotonly"]
    rows = []
    for bname, c in cells.groupby("backend"):
        for m in ("acc", "bacc"):
            for g in GRAPHS:
                t = c[c.graph == g]
                for col in (f"{m}_change", f"{m}_noise"):
                    r = corrected(t.groupby("resample")[col].mean().values, 1.0, RATIO)
                    rows.append(dict(backend=bname, metric=m, comparison=f"{g}: {col}", mean=r["mean"], lo=r["lo"],
                                     hi=r["hi"], p=r["p"], twoq_routed=t.twoq_routed.median()))
            piv = c.pivot_table(index=["resample", "dataset"], columns="graph", values=f"{m}_device")
            for a_, b_ in (("full", "chain"), ("corr_top", "chain"), ("full", "none"), ("chain", "none"),
                           ("full", "corr_top")):
                d = (piv[a_] - piv[b_]).dropna().groupby(level="resample").mean().values
                r = corrected(d, 1.0, RATIO)
                rows.append(dict(backend=bname, metric=m, comparison=f"device {a_} - {b_}", mean=r["mean"],
                                 lo=r["lo"], hi=r["hi"], p=r["p"]))
        rho = spearmanr(c.twoq_routed, c.acc_noise)
        rows.append(dict(backend=bname, metric="acc", comparison="Spearman(routed 2q gates, noise part)",
                         mean=rho.correlation, p=rho.pvalue))
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "gd_paired.csv", index=False)
    with open(out / "gd_report.txt", "w") as f:
        f.write(f"Device-model replay of graph-guided ZZ (stored calibration snapshots, NOT hardware). "
                f"{cells.dataset.nunique()} datasets x {cells['resample'].nunique()} resamples x "
                f"{cells.backend.nunique()} backends; {N_TRAIN}/{N_TEST} points, {SHOTS} shots. run time {elapsed / 60:.1f} min\n\n")
        f.write("ROUTED TWO-QUBIT GATES AND DEPTH PER FIDELITY CIRCUIT (median)\n" +
                cells.groupby(["backend", "graph"])[["n_edges", "twoq_routed", "depth"]].median().to_string() + "\n\n")
        f.write("MEAN ACCURACY: ideal / shot-only / device\n" +
                cells.groupby(["backend", "graph"])[["acc_ideal", "acc_shotonly", "acc_device", "bacc_ideal",
                                                      "bacc_device", "gram_bias"]].mean()
                .to_string(float_format=lambda v: f"{v:.3f}") + "\n\n")
        f.write("PAIRED RESULTS (corrected t, ratio 0.5, 95% CI)\n" +
                tab.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n")


def selftest():
    from qiskit.quantum_info import Statevector

    ok = True
    rng = np.random.default_rng(2)
    n = 5
    for edges in ([], [(0, 1), (1, 2)], [(i, j) for i in range(n) for j in range(i + 1, n)]):
        x1, x2, s = rng.uniform(0, np.pi, n), rng.uniform(0, np.pi, n), 0.7
        q1, a = graph_template(n, edges, "a")
        q2, b = graph_template(n, edges, "b")
        f_q = abs(Statevector(q1.assign_parameters(dict(zip(a, s * x1))).compose(
            q2.assign_parameters(dict(zip(b, s * x2))).inverse())).data[0]) ** 2
        p = zz_states(np.vstack([x1, x2]), s, edges)
        if abs(f_q - abs(np.vdot(p[0], p[1])) ** 2) > 1e-9:
            ok = False
            print(f"FAIL template for edges {edges}")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_graph_device")
    ap.add_argument("--R", type=int, default=5)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--backends", nargs="*", default=BACKENDS)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--timing", action="store_true", help="one resample of one dataset on one backend, then stop")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = ["breast_cancer"] if a.timing else (a.datasets or DATASETS)
    backends = a.backends[:1] if a.timing else a.backends
    R = 1 if a.timing else a.R
    (out / "gd_design.txt").write_text(__doc__.split("Outputs")[0] + f"\nRUN: datasets = {names}, R = {R}, "
                                       f"backends = {backends}, timing = {a.timing}\n")
    jobs = []
    for name in names:
        X, y, _ = load_full(name)
        for ri, (tr, te) in enumerate(resamples(y, folds=10, repeats=2)[:R]):
            jobs.append((name, ri, X[tr], X[te], y[tr], y[te], backends))
    print(f"{len(jobs)} resamples x {len(backends)} backends", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=1 if a.timing else a.n_jobs, verbose=5)(delayed(evaluate)(*j) for j in jobs)
    elapsed = time.time() - t0
    cells = pd.DataFrame([r for rows in res for r in rows])
    cells.to_csv(out / "gd_cells.csv", index=False)
    if a.timing:
        full_jobs = len(DATASETS) * a.R
        est = elapsed * full_jobs * len(BACKENDS) / max(a.n_jobs, 1) / 60
        msg = (f"TIMING: one resample x one backend took {elapsed / 60:.1f} min on one thread. Full run ({len(DATASETS)} datasets x "
               f"{a.R} resamples x {len(BACKENDS)} backends on {a.n_jobs} cores): about {est:.0f} min "
               f"(slowest dataset may add up to 50%).")
        (out / "gd_timing.txt").write_text(msg + "\n")
        print(msg)
        print(cells[["graph", "n_edges", "twoq_routed", "depth", "acc_ideal", "acc_shotonly", "acc_device"]].to_string())
        return
    report(cells, out, elapsed)
    print(f"done in {elapsed / 60:.1f} min -> {out / 'gd_report.txt'}")


if __name__ == "__main__":
    main()
