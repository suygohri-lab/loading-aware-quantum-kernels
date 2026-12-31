"""Part 1 re-tuned by balanced accuracy: reproduction check and comparison report.

--check DIR : compares DIR/mds_cells.csv (run with QK_METRIC=acc) with results_v2/mds_cells.csv on the same
              datasets; s*, C* and test accuracy must match exactly (shows the QK_METRIC switch changes nothing
              when set to 'acc').
--report DIR: compares the pooled equivalence tests vs tuned RBF (corrected resampled t, 95% CI, margin 0.02)
              for models tuned by accuracy (results_v2, as published) and by balanced accuracy (DIR).
"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import argparse, sys
from pathlib import Path
import pandas as pd

REF = Path("results_v2")
ap = argparse.ArgumentParser()
ap.add_argument("--check"); ap.add_argument("--report")
a = ap.parse_args()

if a.check:
    new = pd.read_csv(Path(a.check) / "mds_cells.csv")
    old = pd.read_csv(REF / "mds_cells.csv")
    key = ["dataset", "resample", "kernel"]
    m = new.merge(old, on=key, suffixes=("_new", "_old"))
    m = m[~m.kernel.isin(["classical/knn", "classical/gbm", "classical/rf", "classical/mlp"]) | True]
    bad = 0
    for c in ["s_star", "C_star", "test_acc", "test_bacc"]:
        x, y = m[c + "_new"], m[c + "_old"]
        diff = ~((x - y).abs().fillna(0) < 1e-9)
        bad += int(diff.sum())
        print(f"{c}: {int(diff.sum())} of {len(m)} cells differ")
    print("REPRODUCTION", "OK" if bad == 0 and len(m) > 0 else "FAILED", f"({len(m)} cells compared)")
    sys.exit(0 if bad == 0 and len(m) > 0 else 1)

if a.report:
    out = Path(a.report)
    rows = []
    for label, d in [("tuned by accuracy (published)", REF), ("tuned by balanced accuracy", out)]:
        st = pd.read_csv(d / "mds_paired_vs_rbf.csv")
        st = st[(st.dataset == "POOLED") & st.metric.isin(["test_acc", "test_bacc"])].copy()
        st["tuning"] = label
        rows.append(st)
    st = pd.concat(rows)
    st[["mean", "lo", "hi"]] = (st[["mean", "lo", "hi"]] * 100).round(2)
    tab = st[["tuning", "metric", "kernel", "mean", "lo", "hi", "equivalent_95ci"]].sort_values(["metric", "kernel", "tuning"])
    tab.to_csv(out / "part1_bacc_comparison.csv", index=False)
    cells = pd.read_csv(out / "mds_cells.csv")
    means = cells.groupby("kernel")[["test_acc", "test_bacc"]].mean().mul(100).round(1)
    with open(out / "part1_bacc_report.txt", "w") as f:
        f.write("Pooled difference to tuned RBF, percentage points, 95% CI (corrected resampled t), equivalent = CI inside +-2\n\n")
        f.write(tab.to_string(index=False) + "\n\nMean test metrics, balanced-accuracy tuning:\n" + means.to_string() + "\n")
    print(open(out / "part1_bacc_report.txt").read())
