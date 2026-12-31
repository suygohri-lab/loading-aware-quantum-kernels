"""Analyse the raw shot data from hw_snapshot.py.

Question: do the hardware shots behave like the Binomial(N, k) model the paper uses for finite-shot kernels?

For every distinct circuit c (repeated K times with N shots each) let n_r be the number of all-zeros outcomes
in repeat r (the compute-uncompute estimate of the kernel entry is n_r / N).

  bias_c        = mean_r(n_r/N) - k_ideal          (readout/gate errors push the estimate down)
  dispersion_c  = sum_r (n_r - N p)^2 / (N p (1-p)) / (K-1),  p = mean_r(n_r/N)
                  ~ 1 if repeats are Binomial(N, p) with constant p; > 1 means extra run-to-run variation (drift,
                  correlated errors).  A chi-square p-value with K-1 degrees of freedom is also reported.
  floor         = 1 - mean(n_r/N) on self-pair circuits (ideal value 1): the hardware noise floor.

Usage:
  python hardware/hw_randomness_analysis.py results/hw_raw_<backend>_<UTC>.json
Outputs (next to the raw file): *_per_circuit.csv, *_summary.csv, *_report.txt
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def main(path):
    path = Path(path)
    raw = json.loads(path.read_text())
    n = len(next(iter(raw["runs"][0]["counts"])))
    zero = "0" * n
    circ = raw["circuits"]
    shots = int(raw["config"]["shots"])
    rows = []
    for ci, it in enumerate(circ):
        ns = np.array([r["counts"].get(zero, 0) for r in raw["runs"] if r["circuit"] == ci], float)
        K = len(ns)
        p = ns.mean() / shots
        if 0 < p < 1 and K > 1:
            x2 = float(((ns - shots * p) ** 2).sum() / (shots * p * (1 - p)))
            disp, pv = x2 / (K - 1), float(stats.chi2.sf(x2, K - 1))
        else:
            disp, pv = np.nan, np.nan
        rows.append(dict(circuit=ci, embedding=it["embedding"], s=it["s"], self_pair=it["self_pair"],
                         k_ideal=it["k_ideal"], p_hat=p, bias=p - it["k_ideal"],
                         binom_sd_pred=float(np.sqrt(max(p * (1 - p), 0) / shots)),
                         sd_observed=float(ns.std(ddof=1) / shots) if K > 1 else np.nan,
                         dispersion=disp, chi2_p=pv, repeats=K, twoq_gates=it.get("twoq_gates")))
    df = pd.DataFrame(rows)
    stem = path.with_suffix("")
    df.to_csv(str(stem) + "_per_circuit.csv", index=False)
    df["self_pair"] = df["self_pair"].map(lambda v: v is True or str(v).lower() == "true")
    srows = []
    for (emb, s), d in df.groupby(["embedding", "s"]):
        sp_ = d[d["self_pair"]]
        srows.append(dict(embedding=emb, s=s, circuits=len(d), mean_bias=d.bias.mean(),
                          mean_abs_bias=d.bias.abs().mean(),
                          floor_self_pair=(1 - sp_.p_hat.mean()) if len(sp_) else np.nan,
                          median_dispersion=d.dispersion.median(),
                          share_chi2_p_below_0_05=(d.chi2_p < 0.05).mean(),
                          twoq_gates=d.twoq_gates.median()))
    summ = pd.DataFrame(srows)
    summ.to_csv(str(stem) + "_summary.csv", index=False)
    lines = [f"File: {path.name}", f"Source: {raw['source']}  backend: {raw['backend_name']}  job: {raw['job_id']}"]
    if raw.get("warning"):
        lines.append("*** " + raw["warning"] + " ***")
    lines += ["", summ.round(4).to_string(index=False), "",
              "Reading guide: dispersion near 1 and a small share of chi-square p < 0.05 support the Binomial model "
              "given each circuit's own p; a large negative bias (esp. on self pairs) is the readout/gate-error floor "
              "that the paper's shot-only simulation omits. With K repeats the dispersion estimate is noisy; "
              "do not over-read a single circuit."]
    (Path(str(stem) + "_report.txt")).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
