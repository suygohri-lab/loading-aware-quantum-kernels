"""Finite shots and routed gate counts for the designs selected by the loading-aware search (results_pareto).

Same rule as the finite-shot study of Part 1: the bandwidth s* and C* are those chosen on exact kernels (here: read
from results_pareto/ps_cells.csv, so the exact models are exactly the ones already reported), and only the chosen
kernel is sampled.  A fidelity entry K is estimated from the all-zero outcome of the compute-uncompute circuit:
K_hat = Binomial(shots, K) / shots, diagonal = 1, symmetric training block.

PRE-SPECIFIED DESIGN (written to fs_design.txt before any result is computed)
------------------------------------------------------------------------------------------------------
Rules (per dataset and outer resample, as selected in results_pareto):
  q_knee     cheapest design within 0.01 of the best inner-CV balanced accuracy     (the recommended design)
  q_best     design with the best inner-CV balanced accuracy
  q_exact    best design among those with the exact kernel (no landmarks)            (cost reference)
  q_default  angle encoding on 4 PCA features, exact kernel                         (hand-picked design of Part 1)
Shots per circuit: 1000, 2000, 5000, 10000, 20000, 50000, and exact (no sampling; must reproduce the stored test accuracy).
Exact kernel: sampled training block, negative eigenvalues clipped to zero (as in Part 1); sampled test block.
Nystroem (m landmarks, the same landmarks as results_pareto): sampled K_mm (symmetric) and K_xm, then
  plain      K ~ K_xm K_mm^+ K_xm^T, eigenvalues of K_mm below 1e-10 * max dropped (as in the search)
  threshold  eigenvalues of K_mm below tau = sqrt(m / shots) dropped (about the spectral norm of the shot noise;
             secondary, pre-specified in case the plain inverse amplifies the noise)
Endpoints (pooled over datasets per resample; corrected resampled t, ratio 1/9; margin 0.02):
  primary   noisy - exact of the same rule, at each shot count           (noise penalty; non-inferior if lo > -0.02)
            noisy - rbf_best (classical, from results_pareto)            (equivalence, as in Part 1)
            accuracy-preserving shots: smallest count at which this and every larger tested count are equivalent to
            rbf_best (95% CI within +-0.02)
  secondary threshold vs plain Nystroem; balanced accuracy, accuracy and AUC.
Loading cost in the unit of Part 1: circuit executions = circuits (tuning on the 12-value grid + test) x shots;
  two-qubit-gate executions = circuit executions x routed two-qubit gates per fidelity circuit (FakeSherbrooke,
  optimisation level 3, median over 5 transpiler seeds; gate_counts.py's method).  Angle: no two-qubit gate.
Outputs (--out): fs_design.txt, fs_gates.csv, fs_cells.csv, fs_paired.csv, fs_cost.csv, fs_report.txt, fs_shots.png/.pdf
Usage: python design_search/pareto_shots.py --selftest | --pareto results_pareto --out results_pareto_shots --n-jobs 8 [--quick]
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
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from datasets_cv import BASE_SEED, DatasetSkip, load_full, resamples
from extended_study import corrected
from pareto_search import LANDMARKS, STRUCTS
from pls_reupload_study import reduce
from qkcommon import fidelity_gram
from qkcommon import states as qk_states
from reupload_scaling_study import reupload_states

SHOTS = [1000, 2000, 5000, 10000, 20000, 50000]
RULES = ["q_knee", "q_best", "q_exact", "q_default"]
DELTA = 0.02


# --------------------------------------------------------------------------------------------- routed gate counts
def reupload_circuit(x, s, n, B, inverse=False):
    """G(n, B) as a Qiskit circuit; qubit q of reupload_states is Qiskit qubit q (fidelities do not depend on order)."""
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(n)
    seq = list(range(B)) * 2
    for j, b in enumerate(seq):
        if j > 0:
            for q in range(n - 1):
                qc.cz(q, q + 1)
        blk = x[2 * n * b: 2 * n * (b + 1)]
        for q in range(n):
            qc.ry(s * blk[q], q)
            qc.rz(s * blk[q + n], q)
    return qc.inverse() if inverse else qc


def routed_gates(seeds=5, levels=(1, 3)):
    from qiskit import transpile
    from qiskit.transpiler import CouplingMap
    from qiskit_ibm_runtime.fake_provider import FakeSherbrooke

    b = FakeSherbrooke()
    native = [g for g in b.operation_names if g in {"cx", "ecr", "cz", "rz", "sx", "x", "rx", "ry", "id"}]
    cmap = CouplingMap(list(b.coupling_map.get_edges()))
    rng = np.random.default_rng(BASE_SEED)
    rows = []
    for n, B in STRUCTS:
        x1, x2 = rng.uniform(0.2, np.pi - 0.2, 2 * n * B), rng.uniform(0.2, np.pi - 0.2, 2 * n * B)
        qc = reupload_circuit(x1, 1.0, n, B).compose(reupload_circuit(x2, 1.0, n, B, inverse=True))
        for lv in levels:
            cnt = [transpile(qc, basis_gates=native, coupling_map=cmap, optimization_level=lv,
                             seed_transpiler=sd).num_nonlocal_gates() for sd in range(seeds)]
            rows.append(dict(n=n, B=B, opt_level=lv, unrouted_2q=2 * (2 * B - 1) * (n - 1),
                             routed_2q_median=float(np.median(cnt)), routed_2q_min=min(cnt), routed_2q_max=max(cnt)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- sampling
def sample_sym(K, shots, rng):
    """Symmetric shot estimate of a square fidelity block, diagonal 1."""
    iu = np.triu_indices(K.shape[0], 1)
    H = np.eye(K.shape[0])
    v = rng.binomial(shots, np.clip(K[iu], 0, 1)) / shots
    H[iu] = v
    H[(iu[1], iu[0])] = v
    return H


def sample_rect(K, shots, rng):
    return rng.binomial(shots, np.clip(K, 0, 1)) / shots


def clip_psd(K):
    w, V = np.linalg.eigh((K + K.T) / 2)
    return (V * np.clip(w, 0, None)) @ V.T


def nystrom_from(Kxm, Kmm, cut):
    w, V = np.linalg.eigh((Kmm + Kmm.T) / 2)
    keep = w > cut
    if not keep.any():
        return np.zeros((Kxm.shape[0], Kxm.shape[0]))
    F = Kxm @ (V[:, keep] / np.sqrt(w[keep]))
    return F @ F.T


def noisy_gram(Kfull, ntr, landmarks, shots, rng, variant):
    """Full (train+test) Gram matrix as used by the SVM, estimated with `shots` shots per circuit."""
    N = Kfull.shape[0]
    if landmarks is None:
        G = np.empty_like(Kfull)
        G[:ntr, :ntr] = clip_psd(sample_sym(Kfull[:ntr, :ntr], shots, rng))
        G[ntr:, :ntr] = sample_rect(Kfull[ntr:, :ntr], shots, rng)
        return G
    L = landmarks
    m = len(L)
    Kmm = sample_sym(Kfull[np.ix_(L, L)], shots, rng)
    others = np.setdiff1d(np.arange(N), L)
    Kxm = np.empty((N, m))
    Kxm[L] = Kmm
    Kxm[others] = sample_rect(Kfull[np.ix_(others, L)], shots, rng)
    w_max = np.linalg.eigvalsh(Kmm).max()
    cut = 1e-10 * w_max if variant == "plain" else np.sqrt(m / shots)
    return nystrom_from(Kxm, Kmm, cut)


def exact_gram(Kfull, landmarks):
    if landmarks is None:
        return Kfull
    L = landmarks
    w, V = np.linalg.eigh((Kfull[np.ix_(L, L)] + Kfull[np.ix_(L, L)].T) / 2)
    return nystrom_from(Kfull[:, L], Kfull[np.ix_(L, L)], 1e-10 * w.max())


# --------------------------------------------------------------------------------------------- one resample
def design_states(row, Xtr, Xte, ytr, seed):
    s = float(row.s_star)
    if row.family == "q_default":
        sc = StandardScaler().fit(Xtr)
        a, b = sc.transform(Xtr), sc.transform(Xte)
        p = PCA(n_components=min(4, a.shape[1]), random_state=seed).fit(a)
        mm = MinMaxScaler(feature_range=(0.0, np.pi)).fit(p.transform(a))
        X = np.vstack([mm.transform(p.transform(a)), mm.transform(p.transform(b))])
        return qk_states(X, s, "angle", n=4)
    tr, te = reduce(row.method, Xtr, Xte, ytr, int(row.k), seed)
    return reupload_states(np.vstack([tr, te]), s, int(row.n), int(row.B), cz=not str(row.design).endswith("_nocz"))


def evaluate(name, ri, Xtr, Xte, ytr, yte, chosen):
    seed = BASE_SEED + ri
    ntr = len(ytr)
    rng_l = np.random.default_rng(seed)                      # same landmark draw as pareto_search.evaluate_split
    land = {m: np.sort(rng_l.choice(ntr, m, replace=False)) for m in LANDMARKS if m < ntr}
    out, cache = [], {}
    for rule, row in chosen.items():
        key = (row.design, row.landmarks)
        if key not in cache:
            P = design_states(row, Xtr, Xte, ytr, seed)
            cache[key] = fidelity_gram(P, P)
        Kfull = cache[key]
        L = None if str(row.landmarks) == "full" else land[int(row.landmarks)]

        def score(G, shots, variant):
            clf = SVC(kernel="precomputed", C=float(row.C_star)).fit(G[:ntr, :ntr], ytr)
            pred = clf.predict(G[ntr:, :ntr])
            dec = clf.decision_function(G[ntr:, :ntr])
            auc = roc_auc_score(yte, dec) if len(np.unique(ytr)) == 2 else np.nan
            out.append(dict(dataset=name, resample=ri, rule=rule, design=row.design, landmarks=row.landmarks,
                            shots=shots, variant=variant, stored_bacc=row.test_bacc,
                            test_acc=float((pred == yte).mean()), test_bacc=float(balanced_accuracy_score(yte, pred)),
                            test_auc=auc))

        score(exact_gram(Kfull, L), 0, "exact")
        for shots in SHOTS:
            for variant in (["plain", "threshold"] if L is not None else ["plain"]):
                rng = np.random.default_rng([BASE_SEED, ri, RULES.index(rule), shots, variant == "threshold"])
                score(noisy_gram(Kfull, ntr, L, shots, rng, variant), shots, variant)
    return out


def chosen_designs(cells, sel):
    """rule -> row of ps_cells (with s*, C*) for every (dataset, resample)."""
    q = cells[cells.family == "q"]
    out = {}
    for (ds, ri), g in cells.groupby(["dataset", "resample"]):
        gq = q[(q.dataset == ds) & (q["resample"] == ri)]
        sg = sel[(sel.dataset == ds) & (sel["resample"] == ri)].set_index("rule")
        d = {}
        for rule in ("q_knee", "q_best"):
            r = gq[(gq.design == sg.loc[rule, "design"]) & (gq.landmarks.astype(str) == str(sg.loc[rule, "landmarks"]))]
            d[rule] = r.iloc[0]
        ex = gq[gq.landmarks.astype(str) == "full"].sort_values(["cv_bacc", "cost"], ascending=[False, True])
        d["q_exact"] = ex.iloc[0]
        d["q_default"] = g[g.family == "q_default"].iloc[0]
        out[(ds, ri)] = d
    return out


# --------------------------------------------------------------------------------------------- report
def pooled(df, a_mask, b_mask, metric):
    A = df[a_mask].set_index(["resample", "dataset"])[metric]
    Bv = df[b_mask].set_index(["resample", "dataset"])[metric]
    dd = (A - Bv).dropna()
    d = dd.groupby(level="resample").mean()
    r = corrected(d.values, 1.0, 1.0 / 9.0)
    return r


def write_report(cells, sel, gates, out, elapsed, mismatch):
    rbf = sel[sel.rule == "rbf_best"][["dataset", "resample", "test_bacc", "test_acc", "test_auc"]]
    rows = []
    for rule in RULES:
        c = cells[cells.rule == rule]
        ex = c[c.variant == "exact"]
        for shots in SHOTS:
            for variant in sorted(c[c.shots == shots].variant.unique()):
                nz = c[(c.shots == shots) & (c.variant == variant)]
                for metric in ("test_bacc", "test_acc"):
                    j = nz.merge(ex, on=["dataset", "resample"], suffixes=("", "_ex"))
                    j2 = nz.merge(rbf, on=["dataset", "resample"], suffixes=("", "_rbf"))
                    r1 = corrected((j.groupby("resample")[metric].mean() - j.groupby("resample")[metric + "_ex"].mean()).values, 1.0, 1 / 9)
                    r2 = corrected((j2.groupby("resample")[metric].mean() - j2.groupby("resample")[metric + "_rbf"].mean()).values, 1.0, 1 / 9)
                    rows.append(dict(rule=rule, shots=shots, variant=variant, metric=metric,
                                     noisy=nz[metric].mean(), exact=ex[metric].mean(),
                                     penalty=r1["mean"], pen_lo=r1["lo"], pen_hi=r1["hi"], noninferior=r1["lo"] > -DELTA,
                                     vs_rbf=r2["mean"], rbf_lo=r2["lo"], rbf_hi=r2["hi"],
                                     equiv_rbf=bool(r2["lo"] > -DELTA and r2["hi"] < DELTA)))
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "fs_paired.csv", index=False)

    # accuracy-preserving shots (balanced accuracy): smallest tested count at which it and every larger one
    # are equivalent to the optimized RBF; the circuits and gates are attached in main
    cost_rows = []
    for rule in RULES:
        for variant in sorted(tab[tab.rule == rule].variant.unique()):
            t = tab[(tab.rule == rule) & (tab.variant == variant) & (tab.metric == "test_bacc")].sort_values("shots")
            ok = t.equiv_rbf.values
            pres = next((int(t.shots.values[i]) for i in range(len(ok)) if ok[i:].all()), None)
            cost_rows.append(dict(rule=rule, variant=variant, accuracy_preserving_shots=pres))
    return tab, pd.DataFrame(cost_rows)


def make_figure(tab, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = tab[tab.metric == "test_bacc"]
    fig, ax = plt.subplots(figsize=(6.0, 3.4), dpi=150)
    style = {"q_knee": ("#1f77b4", "Selected (cheapest within 0.01)"), "q_best": ("#9ecae1", "Selected (best)"),
             "q_exact": ("#525252", "Best exact-kernel design"), "q_default": ("#d62728", "Hand-picked (angle, PCA-4)")}
    for rule, (col, lab) in style.items():
        for variant, ls in (("plain", "-"), ("threshold", "--")):
            s = t[(t.rule == rule) & (t.variant == variant)].sort_values("shots")
            if s.empty:
                continue
            ax.errorbar(s.shots * (1.04 if variant == "threshold" else 1.0), s.vs_rbf,
                        yerr=[s.vs_rbf - s.rbf_lo, s.rbf_hi - s.vs_rbf], color=col, ls=ls, marker="o", ms=3, lw=1,
                        capsize=2, label=lab + (" (Nystroem, threshold)" if variant == "threshold" else ""))
    ax.axhspan(-DELTA, DELTA, color="0.9", zorder=0)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("Shots per circuit", fontsize=8)
    ax.set_ylabel("Balanced accuracy minus\noptimized RBF (95% CI)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=5.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fs_shots.png")
    fig.savefig(out / "fs_shots.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- self-test
def selftest():
    ok = True
    rng = np.random.default_rng(0)
    X = rng.uniform(0, np.pi, (30, 8))
    P = reupload_states(X, 0.6, 4, 1)
    K = fidelity_gram(P, P)
    H = sample_sym(K, 10 ** 7, rng)
    if np.abs(H - K).max() > 2e-3 or not np.allclose(H, H.T) or not np.allclose(np.diag(H), 1):
        ok = False
        print("FAIL symmetric sampling")
    L = np.arange(30)
    if np.abs(exact_gram(K, L) - K).max() > 1e-6:
        ok = False
        print("FAIL Nystroem with all landmarks")
    try:
        from qiskit.quantum_info import Statevector

        for n, B in ((4, 1), (4, 2)):
            x1, x2 = rng.uniform(0, np.pi, 2 * n * B), rng.uniform(0, np.pi, 2 * n * B)
            f_q = abs(Statevector(reupload_circuit(x1, 0.7, n, B).compose(
                reupload_circuit(x2, 0.7, n, B, inverse=True))).data[0]) ** 2
            p = reupload_states(np.vstack([x1, x2]), 0.7, n, B)
            f_np = abs(np.vdot(p[0], p[1])) ** 2
            if abs(f_q - f_np) > 1e-9:
                ok = False
                print(f"FAIL Qiskit circuit differs from simulator for n={n}, B={B}: {f_q} vs {f_np}")
    except ImportError:
        print("note: Qiskit not installed - circuit check and routed gate counts skipped")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pareto", default="results_pareto")
    ap.add_argument("--out", default="results_pareto_shots")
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
    (out / "fs_design.txt").write_text(__doc__.split("Outputs")[0] + f"\nRUN: pareto = {a.pareto}, quick = {a.quick}\n")
    try:
        gates = routed_gates()
        gates.to_csv(out / "fs_gates.csv", index=False)
    except ImportError:
        gates = None
        print("Qiskit not installed: routed gate counts skipped (unrouted counts used in the cost table)")
    pc = Path(a.pareto)
    cells = pd.read_csv(pc / "ps_cells.csv")
    sel = pd.read_csv(pc / "ps_selected.csv")
    names = a.datasets or (["breast_cancer", "wine"] if a.quick else sorted(cells.dataset.unique()))
    chosen = chosen_designs(cells[cells.dataset.isin(names)], sel)
    jobs = []
    for name in names:
        try:
            X, y, _ = load_full(name, cache=a.cache, csv_dir=a.csv_dir)
        except DatasetSkip as e:
            print(f"skip {name}: {e}")
            continue
        rs = resamples(y, folds=10, repeats=2)
        ris = sorted(cells[cells.dataset == name]["resample"].unique())
        if a.quick:
            ris = ris[:2]
        jobs += [(name, ri, X[rs[ri][0]], X[rs[ri][1]], y[rs[ri][0]], y[rs[ri][1]], chosen[(name, ri)]) for ri in ris]
    print(f"{len(jobs)} resamples", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(evaluate)(*j) for j in jobs)
    elapsed = time.time() - t0
    fs = pd.DataFrame([r for rows in res for r in rows])
    fs.to_csv(out / "fs_cells.csv", index=False)
    ex = fs[fs.variant == "exact"]
    mismatch = float((np.abs(ex.test_bacc - ex.stored_bacc) > 1e-9).mean())
    tab, cost = write_report(fs, sel, gates, out, elapsed, mismatch)

    # loading cost of one tuned model in the Part-1 unit, per rule (medians over datasets x resamples)
    crow = []
    g3 = gates[gates.opt_level == 3].set_index(["n", "B"]).routed_2q_median if gates is not None else None
    for rule in RULES:
        rws = [chosen[k][rule] for k in chosen if k[0] in names]
        circ = np.array([float(r.circuits) for r in rws])
        twoq = np.array([0.0 if r.family == "q_default" else
                         (float(g3[(int(r.n), int(r.B))]) if g3 is not None else 2 * (2 * int(r.B) - 1) * (int(r.n) - 1))
                         for r in rws])
        for c in cost[cost.rule == rule].itertuples():
            shots = c.accuracy_preserving_shots
            crow.append(dict(rule=rule, variant=c.variant, accuracy_preserving_shots=shots,
                             median_circuits=float(np.median(circ)), median_twoq_per_circuit=float(np.median(twoq)),
                             median_circuit_executions=float(np.median(circ * shots)) if shots else np.nan,
                             median_twoq_executions=float(np.median(circ * shots * twoq)) if shots else np.nan,
                             twoq_unit="routed, FakeSherbrooke, opt 3" if g3 is not None else "unrouted"))
    cost = pd.DataFrame(crow)
    cost.to_csv(out / "fs_cost.csv", index=False)
    with open(out / "fs_report.txt", "w") as f:
        f.write(f"Finite shots for the designs selected in {a.pareto}; run time {elapsed / 60:.1f} min\n")
        f.write(f"REPRODUCTION CHECK: exact balanced accuracy differs from results_pareto in {mismatch:.2%} of cells\n\n")
        if gates is not None:
            f.write("ROUTED TWO-QUBIT GATES PER FIDELITY CIRCUIT (FakeSherbrooke, median of 5 seeds)\n")
            f.write(gates.to_string(index=False) + "\n\n")
        f.write("NOISY vs EXACT (penalty) and NOISY vs OPTIMIZED RBF, pooled (corrected t, 95% CI; margin 0.02)\n")
        f.write(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write("ACCURACY-PRESERVING SHOTS AND LOADING COST OF ONE TUNED MODEL (balanced accuracy, Part-1 unit)\n")
        f.write(cost.to_string(index=False, float_format=lambda v: f"{v:.3g}") + "\n")
    make_figure(tab, out)
    print(f"reproduction mismatch {mismatch:.2%}; done in {elapsed / 60:.1f} min -> {out / 'fs_report.txt'}")
    if mismatch > 0.01:
        raise SystemExit("more than 1% of exact cells did not reproduce - send fs_report.txt to Claude")


if __name__ == "__main__":
    main()
