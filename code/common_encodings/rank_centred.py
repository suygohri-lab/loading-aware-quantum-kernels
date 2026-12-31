"""Centred effective dimension of the main-study Gram matrices (companion to rank_check.py).

DESIGN (fixed on 2026-11-05, before this script was run)
Motivation: rank_check.py reports the participation ratio (sum lambda)^2 / sum lambda^2 of the UNCENTRED fidelity Gram
matrix, whose constant mode can dominate it.  This script recomputes it after centring, K_c = H K H with
H = I - 11^T / M, on exactly the same training blocks (first resample of each main-study dataset, preprocessing of the
main study, tuned s from mds_cells.csv and s = 1), and adds the tuned RBF kernel for comparison.  The uncentred values are
recomputed as a check against rank_data.csv.  Nothing else in the study is changed.

Inputs: --results (mds_cells.csv, rank_data.csv)
Outputs: rank_centred.csv, rank_centred_report.txt (in --results)
Usage:  python common_encodings/rank_centred.py --results results_v2
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from datasets_cv import DatasetSkip, load_full, preprocess, resamples
from qkcommon import fidelity_gram, states


def eff_dim(K, centre):
    K = (K + K.T) / 2
    if centre:
        M = len(K)
        H = np.eye(M) - np.ones((M, M)) / M
        K = H @ K @ H
    w = np.clip(np.linalg.eigvalsh(K), 0, None)
    return float(w.sum() ** 2 / (w ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_v2")
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--csv-dir", default=None)
    a = ap.parse_args()
    res = Path(a.results)
    mds = pd.read_csv(res / "mds_cells.csv")
    mds = mds[(mds["resample"] == 0) & (mds.kernel.isin(["angle/fidelity", "iqp/fidelity", "zz/fidelity", "classical/rbf"]))]
    rows = []
    for name in sorted(mds.dataset.unique()):
        try:
            X, y, _ = load_full(name, 500, a.cache, a.csv_dir)
        except DatasetSkip:
            continue
        tr, te = resamples(y)[0]
        Xtr, _ = preprocess(X[tr], X[te])
        d2 = ((Xtr[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
        for _, r in mds[mds.dataset == name].iterrows():
            row = dict(dataset=name, kernel=r.kernel, s_star=r.s_star, n_train=len(Xtr))
            for tag, s in (("", r.s_star), ("_s1", 1.0)):
                if r.kernel == "classical/rbf":
                    K = np.exp(-(s ** 2) * d2)
                else:
                    kind = r.kernel.split("/")[0]
                    psi = states(Xtr, s, kind, Xtr.shape[1])
                    K = fidelity_gram(psi, psi)
                row[f"eff_dim{tag}"] = eff_dim(K, False)
                row[f"eff_dim_centred{tag}"] = eff_dim(K, True)
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(res / "rank_centred.csv", index=False)
    lines = ["Effective dimension (sum lambda)^2 / sum lambda^2, uncentred and centred, main-study training blocks (first resample)",
             "", "MEDIAN OVER DATASETS",
             d.groupby("kernel")[["n_train", "s_star", "eff_dim", "eff_dim_centred", "eff_dim_s1", "eff_dim_centred_s1"]]
             .median().round(2).to_string()]
    rd = res / "rank_data.csv"
    if rd.exists():
        old = pd.read_csv(rd)[["dataset", "kernel", "eff_dim", "eff_dim_s1"]]
        chk = d.merge(old, on=["dataset", "kernel"], suffixes=("", "_rank_check"))
        dev = max((chk.eff_dim - chk.eff_dim_rank_check).abs().max(), (chk.eff_dim_s1 - chk.eff_dim_s1_rank_check).abs().max())
        lines += ["", f"check against rank_data.csv (uncentred, {len(chk)} rows): max |difference| = {dev:.2e}"]
    (res / "rank_centred_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
