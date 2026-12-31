"""Small real-hardware check of the design selected by the loading-aware search (IBM Quantum).

Steps (each a separate command, so free runtime is never spent by surprise):
  1  --prepare    builds every circuit offline, simulates the expected result; no account needed
  2  --pilot      submits PILOT circuits to the chosen backend and measures the runtime they used; prints the
                  estimated runtime of the full run for several shot counts; spends well under a minute
  3  --run        submits the full run with --shots S (only after you have read the pilot estimate); job ids are
                  saved, so a closed window loses nothing
  4  --collect    fetches the results, builds the kernels, fits the SVM and writes the report
  (--simulate     runs step 4 on simulated shot noise instead of hardware, to check the whole pipeline)

PRE-SPECIFIED DESIGN (written to hw_design.txt by --prepare)
------------------------------------------------------------------------------------------------------
Dataset breast_cancer, outer resample 0 of results_pareto; design = the one q_knee selected there (with its s*, C*).
Reduced to fit the free plan: training subset of 100 points (stratified, seeded) of that resample's training part,
  m = 20 landmarks (seeded) from it, the resample's 50 test points.  Circuits: K_mm (190) + K_xm for the 80 other
  training points (1600) + test x landmarks (1000) = 2790 compute-uncompute circuits; K = P(all zeros); diagonal 1.
Models on the same points: exact Nystroem (statevector), Nystroem with simulated shot noise at S shots, Nystroem from
  hardware; exact full kernel for reference.  Same C*.  No error mitigation (raw counts), transpiler optimisation 3.
Noise-versus-gates check: K_mm at s = 1 for the selected design and for IQP (n = 4, Part 1), 190 circuits each,
  on the same landmark points (PCA-4 features for IQP): kernel error of each against the exact values.
Reported: kernel agreement (mean absolute error, bias, Pearson r against exact), test balanced accuracy and accuracy
  of each model, routed two-qubit gates per circuit, runtime used.  With 50 test points one point is 2%, so the
  accuracy is indicative only; the kernel agreement is the main result.
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from datasets_cv import BASE_SEED, load_full, resamples
from pareto_shots import exact_gram, nystrom_from, reupload_circuit
from pls_reupload_study import reduce
from qkcommon import fidelity_circuit, fidelity_gram
from qkcommon import states as qk_states
from reupload_scaling_study import reupload_states

N_TRAIN, M, PILOT, BATCH = 100, 20, 40, 300


def load_design(pareto, dataset, ri):
    cells = pd.read_csv(Path(pareto) / "ps_cells.csv")
    sel = pd.read_csv(Path(pareto) / "ps_selected.csv")
    s = sel[(sel.dataset == dataset) & (sel["resample"] == ri) & (sel.rule == "q_knee")].iloc[0]
    q = cells[(cells.dataset == dataset) & (cells["resample"] == ri) & (cells.family == "q")]
    row = q[(q.design == s.design) & (q.landmarks.astype(str) == str(s.landmarks))].iloc[0]
    return row


def setup(a):
    X, y, _ = load_full(a.dataset, cache=a.cache, csv_dir=a.csv_dir)
    tr, te = resamples(y, folds=10, repeats=2)[a.resample]
    seed = BASE_SEED + a.resample
    row = load_design(a.pareto, a.dataset, a.resample)
    feats_tr, feats_te = reduce(row.method, X[tr], X[te], y[tr], int(row.k), seed)
    sub = train_test_split(np.arange(len(tr)), train_size=N_TRAIN, stratify=y[tr], random_state=seed)[0]
    sub = np.sort(sub)
    L = np.sort(np.random.default_rng(seed).choice(N_TRAIN, M, replace=False))
    Xs = np.vstack([feats_tr[sub], feats_te])                      # 100 training + test points
    ys, yt = y[tr][sub], y[te]
    sc = StandardScaler().fit(X[tr])
    p = PCA(n_components=4, random_state=seed).fit(sc.transform(X[tr]))
    Z = MinMaxScaler((0, np.pi)).fit(p.transform(sc.transform(X[tr]))).transform(p.transform(sc.transform(X[tr])))
    return dict(row=row, X=Xs, ytr=ys, yte=yt, L=L, Z_land=Z[sub][L], ntr=N_TRAIN)


def pairs(ntr, nte, L):
    """(i, j, block) for every circuit: landmark pairs, other-train x landmark, test x landmark."""
    out = [(L[a], L[b], "mm") for a in range(len(L)) for b in range(a + 1, len(L))]
    others = [i for i in range(ntr) if i not in set(L)]
    out += [(i, l, "xm") for i in others for l in L]
    out += [(ntr + t, l, "tm") for t in range(nte) for l in L]
    return out


def build_circuits(d):
    row = d["row"]
    n, B, s = int(row.n), int(row.B), float(row.s_star)
    P = pairs(d["ntr"], len(d["yte"]), d["L"])
    circs, meta = [], []
    for i, j, blk in P:
        qc = reupload_circuit(d["X"][i], s, n, B).compose(reupload_circuit(d["X"][j], s, n, B, inverse=True))
        qc.measure_all()
        circs.append(qc)
        meta.append(dict(i=int(i), j=int(j), block=blk, kernel="selected"))
    Lp = [(a, b) for a in range(M) for b in range(a + 1, M)]
    XL = d["X"][d["L"]]
    for a, b in Lp:                                                 # noise-versus-gates check at s = 1
        qc = reupload_circuit(XL[a], 1.0, n, B).compose(reupload_circuit(XL[b], 1.0, n, B, inverse=True))
        qc.measure_all()
        circs.append(qc)
        meta.append(dict(i=a, j=b, block="mm_s1", kernel="selected_s1"))
        circs.append(fidelity_circuit(d["Z_land"][a], d["Z_land"][b], 1.0, "iqp", measure=True))
        meta.append(dict(i=a, j=b, block="mm_s1", kernel="iqp_s1"))
    return circs, pd.DataFrame(meta)


def exact_values(d, meta):
    row = d["row"]
    n, B, s = int(row.n), int(row.B), float(row.s_star)
    K = fidelity_gram(*(2 * [reupload_states(d["X"], s, n, B)]))
    XL = d["X"][d["L"]]
    K1 = fidelity_gram(*(2 * [reupload_states(XL, 1.0, n, B)]))
    KI = fidelity_gram(*(2 * [qk_states(d["Z_land"], 1.0, "iqp", 4)]))
    v = []
    for r in meta.itertuples():
        v.append(K[r.i, r.j] if r.kernel == "selected" else K1[r.i, r.j] if r.kernel == "selected_s1" else KI[r.i, r.j])
    return np.array(v), K


def assemble(d, meta, values):
    ntr, nte, L = d["ntr"], len(d["yte"]), d["L"]
    N = ntr + nte
    m = meta[meta.kernel == "selected"].reset_index(drop=True)
    v = values[: len(m)]
    Kmm = np.eye(M)
    pos = {l: k for k, l in enumerate(L)}
    Kxm = np.zeros((N, M))
    for r, val in zip(m.itertuples(), v):
        if r.block == "mm":
            a, b = pos[r.i], pos[r.j]
            Kmm[a, b] = Kmm[b, a] = val
        else:
            Kxm[r.i, pos[r.j]] = val
    Kxm[L] = Kmm
    w = np.linalg.eigvalsh(Kmm)
    return nystrom_from(Kxm, Kmm, 1e-10 * w.max())


def score(G, d, C):
    ntr = d["ntr"]
    clf = SVC(kernel="precomputed", C=C).fit(G[:ntr, :ntr], d["ytr"])
    pred = clf.predict(G[ntr:, :ntr])
    return float(balanced_accuracy_score(d["yte"], pred)), float((pred == d["yte"]).mean())


def agreement(est, ex):
    return dict(mae=float(np.abs(est - ex).mean()), bias=float((est - ex).mean()), r=float(np.corrcoef(est, ex)[0, 1]))


def get_backend(a):
    from qiskit_ibm_runtime import QiskitRuntimeService

    svc = QiskitRuntimeService()
    return svc.backend(a.backend) if a.backend else svc.least_busy(operational=True, simulator=False, min_num_qubits=12)


def transpiled(circs, backend):
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    pm = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=BASE_SEED)
    return pm.run(circs)


def submit(circs, backend, shots, out, tag):
    from qiskit_ibm_runtime import SamplerV2

    sampler = SamplerV2(mode=backend)
    ids = []
    for k in range(0, len(circs), BATCH):
        job = sampler.run(circs[k: k + BATCH], shots=shots)
        ids.append(job.job_id())
        print(f"submitted {tag} batch {k // BATCH + 1}: job {job.job_id()}", flush=True)
    (out / f"hw_jobs_{tag}.json").write_text(json.dumps(dict(backend=backend.name, shots=shots, jobs=ids)))
    return ids


def job_seconds(job):
    """Quantum seconds a finished job used (as IBM bills it); NaN if the service does not report it."""
    for get in (lambda: job.usage(), lambda: job.metrics()["usage"]["quantum_seconds"],
                lambda: job.metrics()["usage"]["seconds"]):
        try:
            v = float(get())
            if np.isfinite(v):
                return v
        except Exception:
            pass
    return float("nan")


def p_zero(result, n_bits):
    vals = []
    for pub in result:
        counts = pub.data.meas.get_counts()
        tot = sum(counts.values())
        vals.append(counts.get("0" * n_bits, 0) / tot)
    return vals


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pareto", default="results_pareto")
    ap.add_argument("--out", default="results_ibm")
    ap.add_argument("--dataset", default="breast_cancer")
    ap.add_argument("--resample", type=int, default=0)
    ap.add_argument("--backend", default=None, help="e.g. ibm_kingston; default: least busy")
    ap.add_argument("--shots", type=int, default=500)
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--csv-dir", default=None)
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("prepare", "pilot", "run", "collect", "simulate"):
        g.add_argument(f"--{f}", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = setup(a)
    circs, meta = build_circuits(d)
    ex, Kfull = exact_values(d, meta)
    n_bits = int(d["row"].n)

    if a.prepare:
        (out / "hw_design.txt").write_text(__doc__.split("PRE-SPECIFIED")[1] +
                                           f"\nRUN: design {d['row'].design}, s* {d['row'].s_star}, C* {d['row'].C_star}\n")
        meta.to_csv(out / "hw_meta.csv", index=False)
        from pareto_shots import exact_gram as _eg  # noqa: F401
        print(f"design {d['row'].design}  s*={d['row'].s_star}  C*={d['row'].C_star}")
        print(f"circuits: {len(circs)} ({(meta.kernel == 'selected').sum()} for the classifier, "
              f"{(meta.kernel != 'selected').sum()} for the noise-versus-gates check)")
        G = assemble(d, meta, ex)
        print("expected (exact Nystroem) test balanced accuracy %.3f, accuracy %.3f" % score(G, d, float(d["row"].C_star)))
        print("next step: run_ibm_check.bat pilot")
        return

    if a.simulate:
        rng = np.random.default_rng(BASE_SEED)
        vals = rng.binomial(a.shots, np.clip(ex, 0, 1)) / a.shots
        report(a, d, meta, ex, vals, Kfull, out, "simulated shot noise", None)
        return

    backend = get_backend(a)
    print(f"backend: {backend.name}")
    if a.pilot:
        from qiskit_ibm_runtime import SamplerV2

        tc = transpiled(circs[:PILOT], backend)
        twoq = [c.num_nonlocal_gates() for c in tc]
        job = SamplerV2(mode=backend).run(tc, shots=a.shots)
        print(f"pilot job {job.job_id()} submitted ({PILOT} circuits, {a.shots} shots); waiting ...", flush=True)
        job.result()
        used = job_seconds(job)
        if not np.isfinite(used):
            print("IBM did not report the runtime of the pilot; read it on the IBM Quantum Platform (Workloads) and "
                  "scale it yourself: full run = pilot time x %d / %d at the same shots." % (len(circs), PILOT))
            return
        per = used / (PILOT * a.shots)
        lines = [f"pilot: {PILOT} circuits x {a.shots} shots used {used:.1f} quantum seconds on {backend.name}",
                 f"two-qubit gates per circuit after routing: median {np.median(twoq):.0f}"]
        for S in (250, 500, 1000, 2000):
            lines.append(f"  full run ({len(circs)} circuits) at {S:5d} shots: about {per * len(circs) * S / 60:.1f} minutes")
        lines.append("Pick the shot count that fits your remaining free minutes, then: run_ibm_check.bat run SHOTS")
        (out / "hw_pilot.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return

    if a.run:
        tc = transpiled(circs, backend)
        pd.DataFrame(dict(twoq=[c.num_nonlocal_gates() for c in tc], kernel=meta.kernel)).to_csv(out / "hw_gates.csv", index=False)
        submit(tc, backend, a.shots, out, "full")
        print("All batches submitted. When IBM shows them as completed: run_ibm_check.bat collect")
        return

    if a.collect:
        from qiskit_ibm_runtime import QiskitRuntimeService

        info = json.loads((out / "hw_jobs_full.json").read_text())
        svc = QiskitRuntimeService()
        vals, used = [], 0.0
        for jid in info["jobs"]:
            job = svc.job(jid)
            vals += p_zero(job.result(), n_bits)
            used += job_seconds(job)
        a.shots = info["shots"]
        report(a, d, meta, ex, np.array(vals), Kfull, out, f"hardware {info['backend']}", used)


def report(a, d, meta, ex, vals, Kfull, out, label, used):
    C = float(d["row"].C_star)
    rng = np.random.default_rng(BASE_SEED + 1)
    sim = rng.binomial(a.shots, np.clip(ex, 0, 1)) / a.shots
    rows = [dict(model="exact full kernel (reference)", **dict(zip(("test_bacc", "test_acc"), score(Kfull, d, C)))),
            dict(model="Nystroem, exact", **dict(zip(("test_bacc", "test_acc"), score(assemble(d, meta, ex), d, C)))),
            dict(model=f"Nystroem, simulated {a.shots} shots", **dict(zip(("test_bacc", "test_acc"), score(assemble(d, meta, sim), d, C)))),
            dict(model=f"Nystroem, {label}", **dict(zip(("test_bacc", "test_acc"), score(assemble(d, meta, vals), d, C))))]
    acc = pd.DataFrame(rows)
    agr = []
    for k, lab in (("selected", f"selected design at s* ({d['row'].design})"), ("selected_s1", "selected design at s = 1"),
                   ("iqp_s1", "IQP n = 4 at s = 1")):
        msk = (meta.kernel == k).values
        agr.append(dict(kernel=lab, circuits=int(msk.sum()), **agreement(vals[msk], ex[msk])))
    agr = pd.DataFrame(agr)
    gates = pd.read_csv(out / "hw_gates.csv") if (out / "hw_gates.csv").exists() else None
    with open(out / "hw_report.txt", "w") as f:
        f.write(f"Hardware check: {a.dataset}, resample {a.resample}, {label}, {a.shots} shots per circuit\n")
        if used:
            f.write(f"quantum runtime used: {used / 60:.1f} minutes\n")
        if gates is not None:
            f.write("routed two-qubit gates per circuit (median): " +
                    ", ".join(f"{k} {v:.0f}" for k, v in gates.groupby("kernel").twoq.median().items()) + "\n")
        f.write("\nKERNEL AGREEMENT WITH EXACT VALUES (main result)\n" + agr.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n")
        f.write("\nTEST ACCURACY (50 test points: one point = 2%, indicative only)\n" + acc.to_string(index=False, float_format=lambda v: f"{v:.3f}") + "\n")
    pd.DataFrame(dict(block=meta.block, kernel=meta.kernel, exact=ex, estimate=vals)).to_csv(out / "hw_values.csv", index=False)
    print(open(out / "hw_report.txt").read())


if __name__ == "__main__":
    main()
