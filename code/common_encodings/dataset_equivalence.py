"""Equivalence to the tuned RBF kernel with datasets treated as a sample (companion to multi_dataset_study.py).

DESIGN (fixed on 2026-11-05, before this script was run)
Motivation: the pooled interval of the main study averages over the 16 datasets within each resample, so it treats the
datasets as fixed.  Friedman and Wilcoxon tests across datasets can only fail to find a difference; they do not show
equivalence.  This script tests equivalence with the dataset as the unit: for each model, the mean paired accuracy
difference to the tuned RBF kernel is computed per dataset (over its 20 resamples), and two one-sided one-sample t tests
(TOST, alpha = 0.05 each, margin delta = 0.02) are applied to the 16 dataset means; equivalently, the 90% t interval lies
within +/- delta.  As a check, a percentile bootstrap over datasets (10 000 draws, seed 2026) gives a second 90% interval.
The same is done for balanced accuracy and macro-F1.  Nothing else in the study is changed.

Inputs: --results (mds_cells.csv)
Outputs: deq_table.csv, deq_report.txt (in --results)
Usage:  python common_encodings/dataset_equivalence.py --results results_v2
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from datasets_cv import BASE_SEED
from extended_study import DELTA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_v2")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    res = Path(a.results)
    c = pd.read_csv(res / "mds_cells.csv")
    rng = np.random.default_rng(BASE_SEED)
    rows = []
    for metric in ("test_acc", "test_bacc", "test_f1"):
        piv = c.pivot_table(index=["dataset", "resample"], columns="kernel", values=metric)
        for k in [x for x in piv.columns if x != "classical/rbf"]:
            d = (piv[k] - piv["classical/rbf"]).groupby("dataset").mean().dropna()
            n, m, sd = len(d), d.mean(), d.std(ddof=1)
            se = sd / np.sqrt(n)
            t90 = stats.t.ppf(0.95, n - 1)
            p_low = stats.t.sf((m + DELTA) / se, n - 1)
            p_high = stats.t.sf((DELTA - m) / se, n - 1)
            boot = rng.choice(d.values, size=(a.boot, n), replace=True).mean(axis=1)
            b_lo, b_hi = np.percentile(boot, [5, 95])
            rows.append(dict(metric=metric, kernel=k, datasets=n, mean=m, sd_between=sd, lo90=m - t90 * se, hi90=m + t90 * se,
                             tost_p=max(p_low, p_high), equivalent=bool(m - t90 * se > -DELTA and m + t90 * se < DELTA),
                             boot_lo90=b_lo, boot_hi90=b_hi, boot_equivalent=bool(b_lo > -DELTA and b_hi < DELTA)))
    t = pd.DataFrame(rows)
    t.to_csv(res / "deq_table.csv", index=False)
    lines = [f"Equivalence to the tuned RBF kernel across datasets (unit = dataset, TOST margin {DELTA}, 90% intervals)", ""]
    for metric, g in t.groupby("metric", sort=False):
        lines += [metric.upper(), g.drop(columns="metric").round(4).to_string(index=False), ""]
    (res / "deq_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
