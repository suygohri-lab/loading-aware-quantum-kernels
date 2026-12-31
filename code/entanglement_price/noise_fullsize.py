"""Fixed design (projected kernel, one block, no CZ gates, up to 12 qubits) under the device noise models at the full
training size of the search, 14 datasets x 20 splits.

Without CZ gates the qubits never interact, and the noise models of cost_first_search.device_split act on one qubit at a
time.  Each qubit is therefore followed exactly by its Bloch vector: the compiled gates (rz, sx, x), the error channel of
every sx and x gate, and the readout error are those that Qiskit Aer applies.  Shots are drawn as binomial counts.

Usage (from the results folder):  python ../code/entanglement_price/noise_fullsize.py selftest | run    -> results_noise_fullsize/"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import cost_first_search as c
import projected_search as m
from datasets_cv import BASE_SEED, load_full, resamples

OUT, BACKENDS, SHOTS = Path("results_noise_fullsize"), ("FakeFez", "FakeSherbrooke", "FakeCusco"), (1000, 10000)


def programs(name, n):
    """{basis: per qubit the compiled gates as ("rz", w, b) with angle w . a + b, or ("m", 4x4 Pauli transfer matrix)}, readout"""
    import qiskit_ibm_runtime.fake_provider as fp
    from qiskit.quantum_info import PTM, Operator
    from qiskit_aer.noise import NoiseModel
    be = getattr(fp, name)()
    nm = NoiseModel.from_backend(be)
    err, out = nm._local_quantum_errors, {}
    for basis, (T, par) in c.templates(be, n, 1, False, 0).items():
        prog = [[] for _ in range(n)]
        for ins in T.data:
            g = ins.operation.name
            if g in ("measure", "barrier"):
                continue
            q = T.find_bit(ins.qubits[0]).index
            if g == "rz":
                p, w = ins.operation.params[0], np.zeros(len(par))
                free = getattr(p, "parameters", set())
                b = float(p.bind({x: 0.0 for x in free})) if free else float(p)
                for x in free:
                    w[x.index] = float(p.bind({y: float(y == x) for y in free})) - b
                prog[q].append(("rz", w, b))
            elif g in ("sx", "x"):
                E = PTM(err[g][(q,)]).data.real if (q,) in err.get(g, {}) else np.eye(4)
                prog[q].append(("m", E @ PTM(Operator(ins.operation)).data.real))
            else:
                raise ValueError(g)
        out[basis] = prog
    ro = np.array([nm._local_readout_errors[(q,)].probabilities for q in range(n)])      # ro[q][true][read]
    return out, ro


def noisy_expectations(prog, ro, A):
    """Exact <Z> after noise and readout error, points x qubits x 3 bases; A holds the rotation angles s * x."""
    n = len(ro)
    F = np.zeros((len(A), n, 3))
    for i, b in enumerate("XYZ"):
        for q in range(n):
            v = np.tile([1.0, 0.0, 0.0, 1.0], (len(A), 1))
            for g in prog[b][q]:
                if g[0] == "rz":
                    t = A @ g[1] + g[2]
                    v = np.stack([v[:, 0], v[:, 1] * np.cos(t) - v[:, 2] * np.sin(t), v[:, 1] * np.sin(t) + v[:, 2] * np.cos(t), v[:, 3]], 1)
                else:
                    v = v @ g[1].T
            p0 = (1 + v[:, 3]) / 2
            p0 = p0 * ro[q, 0, 0] + (1 - p0) * ro[q, 1, 0]
            F[:, q, i] = 2 * p0 - 1
    return F


def one(name, ri, X, y, r, P):
    from pls_reupload_study import reduce
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.svm import SVC
    tr, te = resamples(y)[ri]
    n, N, s = int(r.n), len(tr), float(r.s_star)
    Z = np.vstack(reduce("pca", X[tr], X[te], y[tr], 2 * n, BASE_SEED + ri))

    def score(F):
        F = F.reshape(len(Z), -1)
        g = m.projected_gamma(F[:N])
        clf = SVC(kernel="precomputed", C=float(r.C_star)).fit(m._gauss(F[:N], g), y[tr])
        return float(balanced_accuracy_score(y[te], clf.predict(m._gauss(F[N:], g, F[:N]))))

    ideal = m.coords(Z, s, n, 1, False)
    rows, rng = [], np.random.default_rng([BASE_SEED + ri, 91])
    draw = lambda F, S: 2 * rng.binomial(S, np.clip((1 + F) / 2, 0, 1)) / S - 1
    base = dict(dataset=name, resample=ri, n=n, N=N, stored=float(r.test_bacc), ideal=score(ideal))
    for S in SHOTS:
        rows.append(dict(base, backend="none", shots=S, bacc=score(draw(ideal, S))))
        for b in BACKENDS:
            rows.append(dict(base, backend=b, shots=S, bacc=score(draw(noisy_expectations(*P[b, n], s * Z), S))))
    return rows


def run():
    OUT.mkdir(exist_ok=True)
    sel = pd.read_csv("results_costfirst/selected.csv", low_memory=False)
    fx, rbf = sel[sel.rule == "fixed"].set_index(c.K), sel[sel.rule == "rbf_best"].set_index(c.K).test_bacc
    P = {(b, n): programs(b, n) for b in BACKENDS for n in c.CAPS}
    data = {d: load_full(d)[:2] for d in m.D14}
    df = pd.DataFrame(sum(Parallel(-1)(delayed(one)(d, ri, *data[d], fx.loc[(d, ri)], P) for d in data for ri in range(20)), []))
    df.to_csv(OUT / "cells.csv", index=False)
    L = ["FIXED DESIGN UNDER DEVICE NOISE MODELS AT FULL TRAINING SIZE (144 to 450 points), 14 datasets x 20 splits",
         f"largest difference between the noise-free cells and the search: {(df.ideal - df.stored).abs().max():.1e}",
         "readout error of the first 12 qubits (mean of both directions, %): "
         + "; ".join(f"{b} " + " ".join("%.1f" % (50 * (r[0, 1] + r[1, 0])) for r in P[b, 12][1]) for b in BACKENDS),
         "points of balanced accuracy: loss against the noise-free design | difference to the noise-free searched RBF kernel"]
    for S in SHOTS:
        for b in ("none",) + BACKENDS:
            t = df[(df.backend == b) & (df.shots == S)].set_index(c.K)
            L.append(f"  {S:6d} shots, {b:15s} {100 * t.bacc.mean():.1f}  {c.pts(t.bacc - t.ideal)} | {c.pts(t.bacc - rbf)}")
    L += ["", "loss by dataset, 1000 shots: " + ", ".join(BACKENDS)]
    for d in m.D14:
        t = df[(df.dataset == d) & (df.shots == 1000)]
        L.append(f"  {d:14s} " + " ".join("%6.1f" % (100 * (g.bacc - g.ideal).mean()) for b in BACKENDS for g in [t[t.backend == b]]))
    (OUT / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def selftest():
    """Against Qiskit Aer (density matrix of four qubits with the full noise model), 20000 shots."""
    import qiskit_ibm_runtime.fake_provider as fp
    from qiskit_aer import AerSimulator
    from shots_device_study import exp_z, run_counts
    n, S, A, ok = 4, 20000, np.random.default_rng(0).uniform(0, np.pi, (12, 8)), True
    for b in BACKENDS:
        F, be = noisy_expectations(*programs(b, n), A), getattr(fp, b)()
        sim = AerSimulator.from_backend(be, method="density_matrix")
        G = np.stack([[exp_z(k, S, n) for k in run_counts(sim, [T.assign_parameters(dict(zip(p, a))) for a in A], S, 5 + i)]
                      for i, (T, p) in enumerate(c.templates(be, n, 1, False, 0).values())], 2)
        z = (G - F) / np.sqrt(np.maximum(1 - F ** 2, 1e-4) / S)
        good = abs(z.mean()) < 0.3 and 0.85 < z.std() < 1.15
        ok &= good
        print(f"{b}: difference to Aer in units of the shot noise: mean {z.mean():.2f}, sd {z.std():.2f} (0 and 1 expected)")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    steps = dict(run=run, selftest=selftest)
    if sys.argv[1:2] and sys.argv[1] in steps:
        steps[sys.argv[1]]()
    else:
        raise SystemExit(__doc__)
