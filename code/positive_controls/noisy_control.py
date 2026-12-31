"""Noisy positive control: does an engineered quantum advantage survive device noise?

PRE-SPECIFIED DESIGN (written to nc_design.txt before any result is computed)
------------------------------------------------------------------------------------------------------
Labels: the G41 label set of pareto_control.py (re-uploading G(4, 1) at s_L = 4 on global PCA-8 features; the
  largest engineered advantage in simulation, +18 balanced-accuracy points for the labelling kernel).
Datasets: breast_cancer, ionosphere, sonar, spambase (the control datasets); 10 resamples each.
Replay: the method of pareto_device.py / the Part-1 replay: Aer density-matrix simulation with the stored calibration
  snapshots FakeFez (low-error Heron) and FakeSherbrooke (median Eagle) - replays, NOT hardware; fidelity circuits
  transpiled at optimisation level 3 onto the first 4 qubits; 1000 shots; stratified subset of 40 training and 20 test
  points of each outer resample (the whole fold when fewer than one point per class would be left out, e.g.
  sonar's 21-point test folds); s* and C* re-tuned on exact kernels of the subset (balanced accuracy, as in the
  search); training block PSD-clipped.
Models per resample:
  oracle      the labelling kernel G(4, 1) on the label features Z at s_L = 4 (C tuned)     device
  knee_nys    the search's selected cheap design for this resample (results_pareto_control, q_knee), with
              Nystroem on 10 of the 40 training points (25%, as in pareto_device.py)          device
  knee_exact  the same circuit with the exact kernel                                          device
  rbf_best    the search's optimized RBF design for this resample (rbf_best), re-tuned on the subset, NO noise
Endpoints (balanced accuracy; pooled over datasets per resample; corrected t, ratio n_test/n_train = 0.5):
  primary   device(q) - rbf_best for oracle, knee_nys, knee_exact, per backend: the advantage SURVIVES if the lower
            95% bound > 0
  secondary ideal(q) - rbf_best on the same subsets (the advantage before noise); the noise part device - shot-only;
            share of the ideal advantage that survives.
Outputs (--out): nc_design.txt, nc_cells.csv, nc_paired.csv, nc_report.txt
Usage: python positive_controls/noisy_control.py --selftest | --out results_noisy_control --n-jobs 8 [--quick]
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from datasets_cv import BASE_SEED, load_full, resamples
from extended_study import S_WIDE, corrected
from pareto_control import LABEL_KIND, S_LABEL, engineered_labels, global_features
from pareto_device import device_block, fid_template, score
from pareto_search import SUPERVISED, tune
from foldtune import tune_infold_subset
from pareto_shots import clip_psd, exact_gram, nystrom_from, sample_rect, sample_sym
from pls_reupload_study import reduce
from qkcommon import fidelity_gram
from reupload_scaling_study import reupload_states
from shots_device_study import _subset, device_setup

DATASETS = ["breast_cancer", "ionosphere", "sonar", "spambase"]
BACKENDS = ["FakeFez", "FakeSherbrooke"]
LABEL = "G41"
N_TRAIN, N_TEST, SHOTS, M_LAND, R = 40, 20, 1000, 10, 10
RATIO = N_TEST / N_TRAIN


def subset(y, k, seed):
    """Stratified subset of k indices; the whole fold if fewer than 2 points per class would be left out
    (sonar's 21-point test folds), else shots_device_study._subset."""
    if len(y) - k < len(np.unique(y)):
        return np.arange(len(y))
    return _subset(y, k, seed)


def parse_design(d):
    method, n, B = d.split("_")[:3]
    return method, int(n[1:]), int(B[1:])


def rbf_features(design, Xtr, Xte, ytr, seed):
    if design == "rbf_all":
        sc = StandardScaler().fit(Xtr)
        a, b = sc.transform(Xtr), sc.transform(Xte)
        mm = MinMaxScaler(feature_range=(0.0, np.pi)).fit(a)
        return mm.transform(a), mm.transform(b)
    _, method, k = design.split("_")
    return reduce(method, Xtr, Xte, ytr, int(k[1:]), seed)


def evaluate(name, ri, Xtr_raw, Xte_raw, Ztr, Zte, ytr_full, yte_full, knee_design, rbf_design, backends):
    seed = BASE_SEED + ri
    itr, ite = subset(ytr_full, N_TRAIN, seed), subset(yte_full, N_TEST, seed)
    ytr, yte = ytr_full[itr], yte_full[ite]
    ntr, nte = len(ytr), len(yte)
    L = np.sort(np.random.default_rng([seed, 99]).choice(ntr, M_LAND, replace=False))
    sims = {b: device_setup(b) for b in backends}
    rows = []

    # classical reference, no noise
    a, b = rbf_features(rbf_design, Xtr_raw, Xte_raw, ytr_full, seed)
    X = np.vstack([a[itr], b[ite]])
    D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    G = {s: np.exp(-s * s * D) for s in S_WIDE}
    rm = rbf_design.split("_")[1]
    if rm in SUPERVISED:                                       # leak fix: refit without the fold's validation points
        def rbf_fn(F):
            Df = ((F[:, None, :] - F[None, :, :]) ** 2).sum(-1)
            return {s_: np.exp(-s_ * s_ * Df) for s_ in S_WIDE}

        rk = int(rbf_design.split("_")[2][1:])
        _, s, C = tune_infold_subset(lambda Xa, Xb, ya: reduce(rm, Xa, Xb, ya, rk, seed), rbf_fn, Xtr_raw, ytr_full,
                                     itr, seed)
    else:
        _, s, C = tune(G, ytr, ntr, seed)
    bacc_r, acc_r = score(G[s][:ntr, :ntr], G[s][ntr:, :ntr], C, ytr, yte)
    rows.append(dict(dataset=name, resample=ri, model="rbf_best", design=rbf_design, backend="none",
                     bacc_ideal=bacc_r, bacc_shotonly=bacc_r, bacc_device=bacc_r, acc_ideal=acc_r, acc_device=acc_r))

    method, n, B = parse_design(knee_design)
    a, b = reduce(method, Xtr_raw, Xte_raw, ytr_full, 2 * n * B, seed)
    Xk = np.vstack([a[itr], b[ite]])
    Xo = np.vstack([Ztr[itr], Zte[ite]])
    kcz = not str(knee_design).endswith("_nocz")
    specs = [("oracle", Xo, 4, 1, False, [S_LABEL[LABEL]], True), ("knee_nys", Xk, n, B, True, S_WIDE, kcz),
             ("knee_exact", Xk, n, B, False, S_WIDE, kcz)]
    rng = np.random.default_rng([seed, 17])
    for model, Xm, n_, B_, nys, grid, cz_ in specs:
        if model != "oracle" and n_ > MAX_DEVICE_QUBITS:
            # a 12-qubit density matrix is too large to simulate in reasonable time (as in pareto_device.py)
            print(f"skip {model} {knee_design} on {name} resample {ri}: {n_} qubits > {MAX_DEVICE_QUBITS}", flush=True)
            continue
        K = {s: fidelity_gram(reupload_states(Xm, s, n_, B_, cz=cz_), reupload_states(Xm, s, n_, B_, cz=cz_)) for s in grid}
        G = {s: exact_gram(k, L if nys else None) for s, k in K.items()}
        if model != "oracle" and method in SUPERVISED:         # leak fix, as in pareto_device.py
            def gram_fn(F):
                Pf = {s_: reupload_states(F, s_, n_, B_, cz=cz_) for s_ in grid}
                return {s_: exact_gram(fidelity_gram(p, p), L if nys else None) for s_, p in Pf.items()}

            _, s, C = tune_infold_subset(lambda Xa, Xb, ya: reduce(method, Xa, Xb, ya, 2 * n * B, seed),
                                         gram_fn, Xtr_raw, ytr_full, itr, seed)
        else:
            _, s, C = tune(G, ytr, ntr, seed)
        Ki = K[s]
        bacc_i, acc_i = score(G[s][:ntr, :ntr], G[s][ntr:, :ntr], C, ytr, yte)
        if nys:
            Kmm = sample_sym(Ki[np.ix_(L, L)], SHOTS, rng)
            oth = np.setdiff1d(np.arange(ntr + nte), L)
            Kxm = np.empty((ntr + nte, M_LAND))
            Kxm[L] = Kmm
            Kxm[oth] = sample_rect(Ki[np.ix_(oth, L)], SHOTS, rng)
            Gs = nystrom_from(Kxm, Kmm, 1e-10 * np.linalg.eigvalsh(Kmm).max())
            bacc_s, _ = score(Gs[:ntr, :ntr], Gs[ntr:, :ntr], C, ytr, yte)
        else:
            bacc_s, _ = score(clip_psd(sample_sym(Ki[:ntr, :ntr], SHOTS, rng)),
                              sample_rect(Ki[ntr:, :ntr], SHOTS, rng), C, ytr, yte)
        A = s * Xm
        for bname in backends:
            be, sim = sims[bname]
            sim.set_options(max_parallel_threads=1)
            T = fid_template(be, "reupload", n_, B_, cz_)
            if nys:
                pairs = [(L[i], L[j]) for i in range(M_LAND) for j in range(i + 1, M_LAND)]
                oth = [i for i in range(ntr + nte) if i not in set(L)]
                v = device_block(sim, T, A, pairs + [(i, l) for i in oth for l in L], seed)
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
                pairs = [(i, j) for i in range(ntr) for j in range(i + 1, ntr)] + \
                        [(i, j) for i in range(ntr, ntr + nte) for j in range(ntr)]
                v = device_block(sim, T, A, pairs, seed)
                Kd = np.eye(ntr + nte)
                for (i, j), x in zip(pairs, v):
                    Kd[i, j] = Kd[j, i] = x
                Gtr, Gte = clip_psd(Kd[:ntr, :ntr]), Kd[ntr:, :ntr]
            bacc_d, acc_d = score(Gtr, Gte, C, ytr, yte)
            rows.append(dict(dataset=name, resample=ri, model=model, design=knee_design if model != "oracle" else
                             "G(4,1) on Z", backend=bname, s_star=s, C_star=C, bacc_ideal=bacc_i,
                             bacc_shotonly=bacc_s, bacc_device=bacc_d, acc_ideal=acc_i, acc_device=acc_d))
    return rows


MAX_DEVICE_QUBITS = 8


def report(cells, out, elapsed):
    rbf = cells[cells.model == "rbf_best"].set_index(["resample", "dataset"]).bacc_device
    rows = []
    for bname in sorted(set(cells.backend) - {"none"}):
        for model in ("oracle", "knee_nys", "knee_exact"):
            c = cells[(cells.backend == bname) & (cells.model == model)].set_index(["resample", "dataset"])
            for col, lab in (("bacc_ideal", "ideal - rbf_best"), ("bacc_shotonly", "shot-only - rbf_best"),
                             ("bacc_device", "DEVICE - rbf_best")):
                d = (c[col] - rbf).dropna().groupby(level="resample").mean().values
                r = corrected(d, 1.0, RATIO)
                rows.append(dict(backend=bname, model=model, comparison=lab, mean=r["mean"], lo=r["lo"], hi=r["hi"],
                                 p=r["p"], survives=bool(r["lo"] > 0) if col == "bacc_device" else None))
            ideal_gain = (c.bacc_ideal - rbf).mean()
            dev_gain = (c.bacc_device - rbf).mean()
            rows.append(dict(backend=bname, model=model, comparison="share of ideal advantage left on device",
                             mean=float(dev_gain / ideal_gain) if abs(ideal_gain) > 1e-9 else np.nan))
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "nc_paired.csv", index=False)
    with open(out / "nc_report.txt", "w") as f:
        f.write(f"Noisy positive control ({LABEL} labels; stored calibration replays, NOT hardware). "
                f"{cells.dataset.nunique()} datasets x {cells['resample'].nunique()} resamples; {N_TRAIN}/{N_TEST} points, "
                f"{SHOTS} shots, {M_LAND} landmarks. run time {elapsed / 60:.1f} min\n")
        orc = cells[cells.model == "oracle"][["dataset", "resample"]].drop_duplicates()
        kn = cells[cells.model == "knee_exact"][["dataset", "resample"]].drop_duplicates()
        f.write(f"Selected designs skipped on device (more than {MAX_DEVICE_QUBITS} qubits): "
                f"{len(orc) - len(kn)} of {len(orc)} dataset x resample cells; their oracle rows are kept.\n\n")
        f.write("MEAN BALANCED ACCURACY (rbf_best: no noise)\n" +
                cells.groupby(["backend", "model"])[["bacc_ideal", "bacc_shotonly", "bacc_device"]].mean()
                .to_string(float_format=lambda v: f"{v:.3f}") + "\n\n")
        f.write("ADVANTAGE OVER THE OPTIMIZED RBF (pooled; corrected t, ratio 0.5, 95% CI)\n" +
                tab.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write("PER DATASET (device balanced accuracy)\n" +
                cells.pivot_table(index=["backend", "dataset"], columns="model", values="bacc_device")
                .to_string(float_format=lambda v: f"{v:.3f}") + "\n")


def selftest():
    ok = parse_design("pca_n4_B1") == ("pca", 4, 1) and parse_design("pls_n8_B2") == ("pls", 8, 2)
    y = np.array([0] * 10 + [1] * 11)
    ok = ok and len(subset(y, 20, 0)) == 21 and len(subset(np.array([0] * 30 + [1] * 30), 20, 0)) == 20
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--control", default="results_pareto_control")
    ap.add_argument("--out", default="results_noisy_control")
    ap.add_argument("--R", type=int, default=R)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = ["breast_cancer"] if a.quick else DATASETS
    Rn = 1 if a.quick else a.R
    backends = BACKENDS[:1] if a.quick else BACKENDS
    (out / "nc_design.txt").write_text(__doc__.split("Outputs")[0] + f"\nRUN: label construction (QK_LABELS) = {LABEL_KIND}, datasets = {names}, R = {Rn}, "
                                       f"backends = {backends}\n")
    sel = pd.read_csv(Path(a.control) / "pc_selected.csv")
    sel = sel[sel.label == LABEL]
    jobs = []
    for name in names:
        X, _, _ = load_full(name)
        Z = global_features(X, LABEL)
        y, _ = engineered_labels(Z, LABEL)
        for ri, (tr, te) in enumerate(resamples(y, folds=10, repeats=2)[:Rn]):
            s = sel[(sel.dataset == name) & (sel["resample"] == ri)].set_index("rule")
            jobs.append((name, ri, X[tr], X[te], Z[tr], Z[te], y[tr], y[te], s.loc["q_knee", "design"],
                         s.loc["rbf_best", "design"], backends))
    print(f"{len(jobs)} resamples x {len(backends)} backends", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(evaluate)(*j) for j in jobs)
    elapsed = time.time() - t0
    cells = pd.DataFrame([r for rows in res for r in rows])
    cells.to_csv(out / "nc_cells.csv", index=False)
    report(cells, out, elapsed)
    print(f"done in {elapsed / 60:.1f} min -> {out / 'nc_report.txt'}")


if __name__ == "__main__":
    main()
