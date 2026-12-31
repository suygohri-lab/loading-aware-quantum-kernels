"""Three reanalyses of existing result files (no new simulations).

DESIGN (fixed on 2026-11-12, before this script was run)
1. Margin sensitivity: equivalence of each kernel to the tuned RBF kernel at delta = 0.01 instead of 0.02, (a) for the
   pooled 95% interval of the main study (mds_paired_vs_rbf.csv, accuracy) and (b) for the 90% interval with the dataset
   as the unit (deq_table.csv, accuracy).
2. Qubit sweep on a fixed dataset pool: the pooled paired accuracy difference to the tuned RBF kernel at n = 4, 6, 8, 10
   and 12 (qs_cells.csv), recomputed on only the datasets present at every n, so that n is not confounded with the
   dataset mix (corrected resampled t, ratio 1/9, 95% interval).
3. Noise estimate: for the routed fidelity circuits (optimisation level 3, median over transpiler seeds; gate_counts.csv)
   and the median two-qubit error eps of each stored device snapshot (device_backends.csv), the probability that no
   two-qubit gate fails, F = (1 - eps)^G, and the factor 1/F^2 by which the shots for a fixed standard error grow when
   the kernel signal is damped by F (global-depolarising approximation; single-qubit and readout errors ignored).

Inputs: --results (mds_paired_vs_rbf.csv, deq_table.csv, qs_cells.csv, gate_counts.csv, device_backends.csv)
Outputs (--out): r3_margin.csv, r3_qubits_fixed_pool.csv, r3_noise.csv, r3_report.txt
Usage:  python common_encodings/review3_analyses.py --results results_v2 --out results_review3
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
from pathlib import Path

import pandas as pd

from extended_study import corrected

QK = ["angle/fidelity", "angle/projected", "iqp/fidelity", "iqp/projected", "zz/fidelity", "zz/projected"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_v2")
    ap.add_argument("--out", default="results_review3")
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    p = pd.read_csv(res / "mds_paired_vs_rbf.csv")
    p = p[(p.metric == "test_acc") & (p.dataset == "POOLED") & p.kernel.isin(QK)]
    dq = pd.read_csv(res / "deq_table.csv")
    dq = dq[(dq.metric == "test_acc") & dq.kernel.isin(QK)].set_index("kernel")
    m = []
    for _, r in p.iterrows():
        q = dq.loc[r.kernel]
        m.append(dict(kernel=r.kernel, pooled_lo=r.lo, pooled_hi=r.hi,
                      pooled_equiv_002=bool(r.lo > -0.02 and r.hi < 0.02), pooled_equiv_001=bool(r.lo > -0.01 and r.hi < 0.01),
                      datasets_lo90=q.lo90, datasets_hi90=q.hi90,
                      datasets_equiv_002=bool(q.lo90 > -0.02 and q.hi90 < 0.02), datasets_equiv_001=bool(q.lo90 > -0.01 and q.hi90 < 0.01)))
    m = pd.DataFrame(m)
    m.to_csv(out / "r3_margin.csv", index=False)

    q = pd.read_csv(res / "qs_cells.csv")
    sets = [set(g.dataset) for _, g in q.groupby("n_max")]
    pool = sorted(set.intersection(*sets))
    q = q[q.dataset.isin(pool)]
    rows = []
    for n, g in q.groupby("n_max"):
        piv = g.pivot_table(index=["dataset", "resample"], columns="kernel", values="test_acc")
        for k in QK + ["amplitude/fidelity"]:
            d = (piv[k] - piv["classical/rbf"]).unstack("dataset")
            rows.append(dict(n=n, kernel=k, datasets=d.shape[1], **corrected(d.mean(axis=1).values, 1.0, 1.0 / 9)))
    qp = pd.DataFrame(rows)
    qp.to_csv(out / "r3_qubits_fixed_pool.csv", index=False)

    gc = pd.read_csv(res / "gate_counts.csv")
    gc = gc[(gc["mode"] == "routed") & (gc.opt_level == 3) & (gc.circuit == "fidelity") & (gc.embedding != "angle")]
    be = pd.read_csv(res / "device_backends.csv")
    nz = []
    for _, b in be.iterrows():
        for _, r in gc.iterrows():
            F = (1 - b.median_2q_err) ** r.twoq_median
            nz.append(dict(backend=b.backend, eps_2q=b.median_2q_err, embedding=r.embedding, n=int(r.n),
                           twoq_fidelity_circuit=r.twoq_median, survival=F, shot_factor=1 / F ** 2))
    nz = pd.DataFrame(nz)
    nz.to_csv(out / "r3_noise.csv", index=False)

    sel = nz[nz.n.isin([4, 8, 12]) & (nz.embedding == "iqp")]
    lines = ["Reanalyses of existing result files", "", "1. MARGIN SENSITIVITY (accuracy; pooled 95% and dataset-unit 90% intervals)",
             m.round(4).to_string(index=False), "", f"2. QUBIT SWEEP ON A FIXED POOL ({len(pool)} datasets present at every n: {pool})",
             qp[["n", "kernel", "datasets", "mean", "lo", "hi", "equivalent_95ci"]].round(4).to_string(index=False), "",
             "3. NOISE ESTIMATE (IQP = ZZ gate counts; F = (1 - eps)^G, shot factor 1/F^2)",
             sel[["backend", "eps_2q", "n", "twoq_fidelity_circuit", "survival", "shot_factor"]].to_string(index=False)]
    (out / "r3_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
