"""Data file of Fig. 3: accuracy gain of the CZ chain per dataset, from the saved runs of equal_shots.py.
Columns all_*: mode A (all designs), averaged over three noise draws, designs and splits.  Columns best_*: mode B (best entangling design).
Usage (from the results folder):  python ../code/finite_shots/gain_by_dataset.py [output file]"""
import glob
import sys
import pandas as pd

SHOTS, KEY = ("1000", "10000", "100000"), ["dataset", "resample", "design"]


def read(pattern):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pattern))])


def gain(d, prefix):
    pairs = {"exact": ("exact_cz", "exact_no"), **{s: (f"cz_{s}", f"no_{s}") for s in SHOTS}}
    return pd.DataFrame({f"{prefix}_{k}": d[a] - d[b] for k, (a, b) in pairs.items()})


draws = [read(f"{p}A_*.csv").set_index(KEY).sort_index() for p in
         ("results_equal_shots/", "results_later_checks/equal_shots_draw1_", "results_later_checks/equal_shots_draw2_")]
a = sum(gain(d, "all") for d in draws) / len(draws)
a = a.groupby(["dataset", "design"]).mean().groupby("dataset").mean()
b = gain(read("results_equal_shots/B_*.csv").set_index("dataset"), "best").groupby("dataset").mean()
out = a.join(b)
out.to_csv(sys.argv[1] if len(sys.argv) > 1 else "results_equal_shots/gain_by_dataset.csv")
print(out.mean().round(2).to_string())
