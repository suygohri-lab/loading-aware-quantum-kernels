"""Device-model replay for the designs selected by the loading-aware search (Part 2), with the method of the Part-1
replay (shots_device_study.py --part device).

PRE-SPECIFIED DESIGN (written to pd_design.txt before any result is computed)
------------------------------------------------------------------------------------------------------
Same as Part 1: Aer density-matrix simulation with the noise models of the stored calibration snapshots shipped with
  qiskit-ibm-runtime (FakeFez = low-error Heron, FakeSherbrooke = median Eagle, FakeCusco = high-error Eagle; replays,
  NOT hardware).  Fidelity circuit U(x) U(x')^dagger, transpiled once per backend and design (optimisation level 3,
  routed, initial layout on the first n qubits) and bound per data pair; kernel entry = frequency of the all-zero
  string; 1000 shots per circuit; stratified subset of 40 training and 20 test points of each outer resample; s* and
  C* re-tuned on exact kernels of the same subset; training block PSD-clipped.  10 resamples per dataset.
Datasets: breast_cancer, digits17, ionosphere, wine (the Part-1 replay datasets that are also in Part 2).
Features: exactly as in the search (reduction and scaling fitted on the full outer training part), then subset.
Designs per resample (from results_pareto):
  knee_nys    the selected cheap design (q_knee) with Nystroem; landmarks = 10 of the 40 training points (25%, the
              landmark share of the Part-1 Nystroem lever; the search's 50 landmarks do not fit 40 points)
  knee_exact  the same circuit with the exact kernel                              (isolates the effect of Nystroem)
  best_exact  the best exact-kernel design of the search (q_exact)
  angle_pca4  the hand-picked design (angle, PCA-4, exact)
  Designs with 12 qubits are skipped (a 12-qubit density matrix is too large); the count is reported.
Bias correction (added after the first replay, pre-specified before this run): one extra identity circuit per point
  (x against itself, ideal fidelity 1) gives d_i; the measured entries are then used as
    raw   as measured (reproduces the first replay exactly: same circuits and seeds)
    dep   global-depolarizing inversion: lam_i = (d_i - 2^-n)/(1 - 2^-n), lam_ij = sqrt(lam_i lam_j),
          F = (F_meas - (1 - lam_ij) 2^-n) / lam_ij, clipped to [0, 1]                       (primary)
    norm  F = F_meas / sqrt(d_i d_j), clipped to [0, 1]
  for every design (exact and Nystroem).  Endpoints as below, for each variant; the identity circuits are counted.
Per cell: ideal accuracy, device accuracy, shot-only accuracy (same 1000 shots, no device noise); change = device -
  ideal = (shot-only - ideal) + (device - shot-only).  Balanced accuracy (primary) and accuracy.
Endpoints per backend (pooled over datasets per resample; corrected resampled t with ratio n_test/n_train = 0.5, as in
  the Part-1 replay): total change and noise part for each design; knee_nys - knee_exact and knee_nys - best_exact in
  device balanced accuracy.  Two-qubit gates and depth of each transpiled fidelity circuit.
Outputs (--out): pd_design.txt (variant column in pd_cells.csv),, pd_cells.csv, pd_gates.csv, pd_paired.csv, pd_report.txt
Usage: python design_search/pareto_device.py --selftest | --pareto results_pareto --out results_pareto_device --n-jobs 8 [--quick]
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
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from datasets_cv import BASE_SEED, load_full, resamples
from extended_study import S_WIDE, corrected
from pareto_search import SUPERVISED, tune
from foldtune import tune_infold_subset
from pareto_shots import chosen_designs, exact_gram, nystrom_from, sample_rect, sample_sym, clip_psd
from pls_reupload_study import reduce
from qkcommon import fidelity_gram
from qkcommon import states as qk_states
from reupload_scaling_study import reupload_states
from shots_device_study import BACKENDS, _subset, device_setup, p_zero, run_counts, template, twoq

DATASETS = ["breast_cancer", "digits17", "ionosphere", "wine"]
N_TRAIN, N_TEST, SHOTS, M_LAND, R_DEVICE = 40, 20, 1000, 10, 10
RATIO = N_TEST / N_TRAIN


def reupload_template(n, B, prefix, cz=True):
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector

    a = ParameterVector(prefix, 2 * n * B)            # a_i = s * x_i
    qc = QuantumCircuit(n)
    for j, b in enumerate(list(range(B)) * 2):
        if j > 0 and cz:
            for q in range(n - 1):
                qc.cz(q, q + 1)
        for q in range(n):
            qc.ry(a[2 * n * b + q], q)
            qc.rz(a[2 * n * b + q + n], q)
    return qc, a


def fid_template(be, kind, n, B, cz=True):
    from qiskit import transpile

    if kind == "angle":
        st, a1 = template("angle", n, "p")
        st2, a2 = template("angle", n, "q")
    else:
        st, a1 = reupload_template(n, B, "p", cz)
        st2, a2 = reupload_template(n, B, "q", cz)
    fid = st.compose(st2.inverse())
    fid.measure_all()
    tf = transpile(fid, backend=be, optimization_level=3, seed_transpiler=0, initial_layout=list(range(n)))
    return dict(fid=tf, a1=a1, a2=a2, n=n)


def device_block(sim, T, A, pairs, seed):
    circs = [T["fid"].assign_parameters({**dict(zip(T["a1"], A[i])), **dict(zip(T["a2"], A[j]))}) for i, j in pairs]
    cnts = []
    for k in range(0, len(circs), 400):
        cnts += run_counts(sim, circs[k:k + 400], SHOTS, seed + k)
    return np.array([p_zero(c, SHOTS, T["n"]) for c in cnts])


def correct(v, pairs, d, n, mode):
    """Bias-correct measured fidelities v of the given point pairs with the identity-circuit values d."""
    if mode == "raw":
        return v
    i = np.array([p[0] for p in pairs])
    j = np.array([p[1] for p in pairs])
    if mode == "norm":
        out = v / np.sqrt(np.maximum(d[i] * d[j], 1e-9))
    else:
        u = 2.0 ** -n
        lam = np.clip((d - u) / (1 - u), 1e-3, 1)
        lij = np.sqrt(lam[i] * lam[j])
        out = (v - (1 - lij) * u) / lij
    return np.clip(out, 0, 1)


def design_features(row, Xtr_raw, Xte_raw, ytr, seed):
    if row is None:                                   # angle on PCA-4, per-component min-max (Part 1)
        sc = StandardScaler().fit(Xtr_raw)
        a, b = sc.transform(Xtr_raw), sc.transform(Xte_raw)
        p = PCA(n_components=min(4, a.shape[1]), random_state=seed).fit(a)
        mm = MinMaxScaler(feature_range=(0.0, np.pi)).fit(p.transform(a))
        return mm.transform(p.transform(a)), mm.transform(p.transform(b))
    return reduce(row.method, Xtr_raw, Xte_raw, ytr, int(row.k), seed)


def score(Ktr, Kte, C, ytr, yte):
    pred = SVC(kernel="precomputed", C=C).fit(Ktr, ytr).predict(Kte)
    return float(balanced_accuracy_score(yte, pred)), float((pred == yte).mean())


def evaluate(name, ri, Xtr_raw, Xte_raw, ytr_full, yte_full, chosen, backends):
    seed = BASE_SEED + ri
    itr, ite = _subset(ytr_full, N_TRAIN, seed), _subset(yte_full, N_TEST, seed)
    ytr, yte = ytr_full[itr], yte_full[ite]
    ntr, nte = len(ytr), len(yte)
    rng_l = np.random.default_rng([seed, 99])
    L = np.sort(rng_l.choice(ntr, M_LAND, replace=False))
    specs = [("knee_nys", chosen["q_knee"], True), ("knee_exact", chosen["q_knee"], False),
             ("best_exact", chosen["q_exact"], False), ("angle_pca4", None, False)]
    rows, gates, skipped = [], [], []
    sims = {b: device_setup(b) for b in backends}
    templates = {}
    for label, row, nys in specs:
        n, B = (4, 0) if row is None else (int(row.n), int(row.B))
        design = "angle_pca4" if row is None else row.design
        if n > 8:
            skipped.append(dict(dataset=name, resample=ri, design_rule=label, design=design))
            continue
        a, b = design_features(row, Xtr_raw, Xte_raw, ytr_full, seed)
        X = np.vstack([a[itr], b[ite]])
        cz = True if row is None else not str(row.design).endswith("_nocz")
        P = {s: (qk_states(X, s, "angle", n=4) if row is None else reupload_states(X, s, n, B, cz=cz)) for s in S_WIDE}
        K = {s: fidelity_gram(p, p) for s, p in P.items()}
        G = {s: exact_gram(k, L if nys else None) for s, k in K.items()}
        if row is not None and row.method in SUPERVISED:       # leak fix: refit without the fold's validation points
            def gram_fn(F):
                Pf = {s_: reupload_states(F, s_, n, B, cz=cz) for s_ in S_WIDE}
                return {s_: exact_gram(fidelity_gram(p, p), L if nys else None) for s_, p in Pf.items()}

            _, s, C = tune_infold_subset(lambda Xa, Xb, ya: reduce(row.method, Xa, Xb, ya, int(row.k), seed),
                                         gram_fn, Xtr_raw, ytr_full, itr, seed)
        else:
            _, s, C = tune(G, ytr, ntr, seed)
        Kid, Gid = K[s], G[s]
        bacc_i, acc_i = score(Gid[:ntr, :ntr], Gid[ntr:, :ntr], C, ytr, yte)
        rng_s = np.random.default_rng([seed, 5, len(rows)])
        # shot-only control (ideal kernel, binomial sampling of the circuits that are run)
        if nys:
            Kmm = sample_sym(Kid[np.ix_(L, L)], SHOTS, rng_s)
            oth = np.setdiff1d(np.arange(ntr + nte), L)
            Kxm = np.empty((ntr + nte, M_LAND))
            Kxm[L] = Kmm
            Kxm[oth] = sample_rect(Kid[np.ix_(oth, L)], SHOTS, rng_s)
            Gs = nystrom_from(Kxm, Kmm, 1e-10 * np.linalg.eigvalsh(Kmm).max())
            bacc_s, acc_s = score(Gs[:ntr, :ntr], Gs[ntr:, :ntr], C, ytr, yte)
        else:
            Ks = sample_sym(Kid[:ntr, :ntr], SHOTS, rng_s)
            bacc_s, acc_s = score(clip_psd(Ks), sample_rect(Kid[ntr:, :ntr], SHOTS, rng_s), C, ytr, yte)
        A = s * X
        for bname in backends:
            be, sim = sims[bname]
            key = (bname, "angle" if row is None else "reupload", n, B, cz)
            if key not in templates:
                templates[key] = fid_template(be, key[1], n, B, cz)
            T = templates[key]
            diag = device_block(sim, T, A, [(i, i) for i in range(ntr + nte)], seed + 777777)
            if nys:
                pairs = [(L[i], L[j]) for i in range(M_LAND) for j in range(i + 1, M_LAND)]
                oth = [i for i in range(ntr + nte) if i not in set(L)]
                pairs2 = [(i, l) for i in oth for l in L]
                allp = pairs + pairs2
                v_raw = device_block(sim, T, A, allp, seed)
            else:
                allp = [(i, j) for i in range(ntr) for j in range(i + 1, ntr)] + \
                       [(i, j) for i in range(ntr, ntr + nte) for j in range(ntr)]
                v_raw = device_block(sim, T, A, allp, seed)
            for variant in ("raw", "dep", "norm"):
                v = correct(v_raw, allp, diag, n, variant)
                if nys:
                    Kmm = np.eye(M_LAND)
                    iu = np.triu_indices(M_LAND, 1)
                    Kmm[iu] = v[:len(pairs)]
                    Kmm[(iu[1], iu[0])] = v[:len(pairs)]
                    Kxm = np.empty((ntr + nte, M_LAND))
                    Kxm[L] = Kmm
                    Kxm[oth] = v[len(pairs):].reshape(len(oth), M_LAND)
                    Gd = nystrom_from(Kxm, Kmm, 1e-10 * np.linalg.eigvalsh(Kmm).max())
                    Gtr, Gte = Gd[:ntr, :ntr], Gd[ntr:, :ntr]
                else:
                    Kd = np.eye(ntr + nte)
                    for (i, j), x in zip(allp, v):
                        Kd[i, j] = Kd[j, i] = x
                    Gtr, Gte = clip_psd(Kd[:ntr, :ntr]), Kd[ntr:, :ntr]
                ncirc = len(allp) + (0 if variant == "raw" else ntr + nte)
                bacc_d, acc_d = score(Gtr, Gte, C, ytr, yte)
                rows.append(dict(backend=bname, dataset=name, resample=ri, rule=label, design=design, n=n, B=B,
                                 variant=variant, landmarks=M_LAND if nys else "full", s_star=s, C_star=C,
                                 bacc_ideal=bacc_i, bacc_shotonly=bacc_s, bacc_device=bacc_d,
                                 acc_ideal=acc_i, acc_shotonly=acc_s, acc_device=acc_d, circuits=ncirc,
                                 diag_mean=float(diag.mean()), twoq_per_circuit=twoq(T["fid"]), depth=T["fid"].depth()))
            gates.append(dict(backend=bname, rule=label, design=design, n=n, B=B, twoq=twoq(T["fid"]),
                              depth=T["fid"].depth()))
    return rows, gates, skipped


def report(cells, gates, skipped, out, elapsed, backends):
    for m in ("bacc", "acc"):
        cells[f"{m}_change"] = cells[f"{m}_device"] - cells[f"{m}_ideal"]
        cells[f"{m}_change_shot"] = cells[f"{m}_shotonly"] - cells[f"{m}_ideal"]
        cells[f"{m}_change_noise"] = cells[f"{m}_device"] - cells[f"{m}_shotonly"]
    rows = []
    for (bname, variant) in [(b, v) for b in backends for v in ("raw", "dep", "norm")]:
        c = cells[(cells.backend == bname) & (cells.variant == variant)]
        for rule in ("knee_nys", "knee_exact", "best_exact", "angle_pca4"):
            g = c[c.rule == rule]
            if g.empty:
                continue
            for col in ("bacc_change", "bacc_change_shot", "bacc_change_noise", "acc_change"):
                d = g.groupby("resample")[col].mean().values
                r = corrected(d, 1.0, RATIO) if len(d) > 1 else dict(mean=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
                rows.append(dict(backend=bname, variant=variant, design=rule, quantity=col, mean=r["mean"], lo=r["lo"], hi=r["hi"],
                                 p=r["p"], ideal=g[col.split("_")[0] + "_ideal"].mean(),
                                 device=g[col.split("_")[0] + "_device"].mean()))
        piv = c.pivot_table(index=["resample", "dataset"], columns="rule", values="bacc_device")
        for a_, b_ in (("knee_nys", "knee_exact"), ("knee_nys", "best_exact"), ("knee_nys", "angle_pca4")):
            if a_ in piv and b_ in piv:
                d = (piv[a_] - piv[b_]).dropna().groupby(level="resample").mean().values
                r = corrected(d, 1.0, RATIO) if len(d) > 1 else dict(mean=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
                rows.append(dict(backend=bname, variant=variant, design=f"{a_} - {b_}", quantity="bacc_device", mean=r["mean"],
                                 lo=r["lo"], hi=r["hi"], p=r["p"]))
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "pd_paired.csv", index=False)
    g = gates.groupby(["backend", "rule"]).agg(twoq_median=("twoq", "median"), depth_median=("depth", "median"))
    circ = cells.groupby(["rule", "variant"]).circuits.median()
    diag = cells.groupby(["backend", "rule"]).diag_mean.mean()
    with open(out / "pd_report.txt", "w") as f:
        f.write(f"Device-model replay of the Part-2 designs (stored calibration snapshots, NOT hardware). "
                f"{cells.dataset.nunique()} datasets x {cells['resample'].nunique()} resamples x {len(backends)} backends; "
                f"{N_TRAIN} train / {N_TEST} test points, {SHOTS} shots, {M_LAND} landmarks. run time {elapsed / 60:.1f} min\n")
        f.write(f"Skipped (12 qubits): {len(skipped)} design-resample pairs\n\n")
        f.write("CHANGE FROM THE IDEAL KERNEL (device - ideal = shot part + noise part); pooled, corrected t (ratio 0.5)\n")
        f.write(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write("TRANSPILED FIDELITY CIRCUITS (median two-qubit gates and depth)\n" + g.to_string() + "\n\n")
        f.write("CIRCUITS PER GRAM MATRIX (median; corrected variants include the identity circuits)\n" + circ.to_string() + "\n\n")
        f.write("MEAN IDENTITY-CIRCUIT FIDELITY d (ideal 1)\n" + diag.to_string(float_format=lambda v: f"{v:.3f}") + "\n\n")
        f.write("MEAN BALANCED ACCURACY PER BACKEND, DATASET AND DESIGN (ideal -> device)\n")
        f.write(cells.pivot_table(index=["backend", "variant"], columns="rule", values="bacc_device")
                .to_string(float_format=lambda v: f"{v:.3f}") + "\n")


def selftest():
    from qiskit.quantum_info import Statevector

    ok = True
    rng = np.random.default_rng(3)
    for n, B in ((4, 1), (4, 2)):
        qc, a = reupload_template(n, B, "a")
        x, s = rng.uniform(0, np.pi, 2 * n * B), 0.7
        x2 = rng.uniform(0, np.pi, 2 * n * B)
        qc2, b = reupload_template(n, B, "b")
        f_q = abs(Statevector(qc.assign_parameters(dict(zip(a, s * x))).compose(
            qc2.assign_parameters(dict(zip(b, s * x2))).inverse())).data[0]) ** 2
        p = reupload_states(np.vstack([x, x2]), s, n, B)
        if abs(f_q - abs(np.vdot(p[0], p[1])) ** 2) > 1e-9:
            ok = False
            print(f"FAIL template for n={n}, B={B}")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pareto", default="results_pareto")
    ap.add_argument("--out", default="results_pareto_device_bc")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--backends", nargs="*", default=BACKENDS)
    ap.add_argument("--R", type=int, default=R_DEVICE)
    ap.add_argument("--previous", default="results_pareto_device", help="first replay, for the reproduction check")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = a.datasets or (["breast_cancer"] if a.quick else DATASETS)
    R = 1 if a.quick else a.R
    backends = a.backends[:1] if a.quick else a.backends
    (out / "pd_design.txt").write_text(__doc__.split("Outputs")[0] + f"\nRUN: datasets = {names}, R = {R}, "
                                       f"backends = {backends}, quick = {a.quick}\n")
    cells = pd.read_csv(Path(a.pareto) / "ps_cells.csv")
    sel = pd.read_csv(Path(a.pareto) / "ps_selected.csv")
    chosen = chosen_designs(cells[cells.dataset.isin(names)], sel)
    jobs = []
    for name in names:
        X, y, _ = load_full(name)
        rs = resamples(y, folds=10, repeats=2)[:R]
        jobs += [(name, ri, X[tr], X[te], y[tr], y[te], chosen[(name, ri)], backends) for ri, (tr, te) in enumerate(rs)]
    print(f"{len(jobs)} resamples x {len(backends)} backends", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(evaluate)(*j) for j in jobs)
    elapsed = time.time() - t0
    cells_d = pd.DataFrame([r for rows, _, _ in res for r in rows])
    gates = pd.DataFrame([g for _, gs, _ in res for g in gs])
    skipped = [s for _, _, sk in res for s in sk]
    cells_d.to_csv(out / "pd_cells.csv", index=False)
    gates.to_csv(out / "pd_gates.csv", index=False)
    report(cells_d, gates, skipped, out, elapsed, backends)
    prev = Path(a.previous) / "pd_cells.csv"
    if prev.exists():
        o = pd.read_csv(prev)
        m = cells_d[cells_d.variant == "raw"].merge(o, on=["backend", "dataset", "resample", "rule"], suffixes=("", "_prev"))
        mism = float((abs(m.bacc_device - m.bacc_device_prev) > 1e-9).mean()) if len(m) else float("nan")
        with open(out / "pd_report.txt", "a") as f:
            f.write(f"\nREPRODUCTION CHECK: raw device balanced accuracy differs from {prev} in {mism:.2%} of "
                    f"{len(m)} matched cells\n")
        print(f"reproduction mismatch {mism:.2%} of {len(m)} cells")
    print(f"done in {elapsed / 60:.1f} min -> {out / 'pd_report.txt'}")


if __name__ == "__main__":
    main()
