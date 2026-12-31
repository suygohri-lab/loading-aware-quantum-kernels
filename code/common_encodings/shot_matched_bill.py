"""Loading bill at an accuracy-preserving shot count.

DESIGN
Motivation: Table 2 would otherwise price each tuned model at the precision rule of the main study (standard error of
a Gram entry = half the spread of the off-diagonal entries, c = 2), which gives 14 to 400 shots per circuit.  The
finite-shot study (shots_device_study.py: 6 datasets x 10 resamples, s* and C* fixed from the tuning on exact kernels,
only the chosen Gram matrix sampled with N shots per circuit) shows that at such shot counts a model does not reach the
exact-simulation accuracy it is compared on.  This script prices each kernel at the smallest tested N that keeps it
accurate.

Rule A (primary; fixed on 2026-11-05 after rule B had been run, so that two margins are not stacked):
  d = acc_shots - acc_rbf per cell, where acc_rbf is the tuned RBF kernel of the main study on the same dataset and
  resample (mds_cells.csv; the exact accuracies of the finite-shot study equal those of the main study cell by cell);
  average over datasets within each resample; corrected resampled t (Nadeau-Bengio, ratio 1/(folds-1)), 95% interval.
  N is ACCURACY-PRESERVING if that interval lies within +/- delta = 0.02, i.e. the finite-shot model is itself
  equivalent to the tuned RBF kernel.
Rule B (secondary, the first version of this script): loss = acc_ideal - acc_shots; N preserves accuracy if the upper
  95% bound of the pooled loss is below delta.
For either rule, N* = the smallest tested N such that it and every larger tested N qualify (a single noisy pass at a
small N does not count).  N* is an UPPER bound on the smallest qualifying shot count, which lies between the next lower
tested N and N*.  If no tested N qualifies, N* is reported as "> max N" and the bill is computed at max N as a LOWER
bound.  Circuits per tuned model and gates per circuit are taken unchanged from lever_bill.csv (M = 100 training and 50
test points, optimisation level 3).  Circuit executions = circuits x N*; 2q gate executions = circuit executions x 2q
gates per circuit.  With --check-dir, both rules are also evaluated on an independent run at larger N (confirmation).

Inputs: --results (lever_bill.csv, mds_cells.csv), --shots-dir (shots_cells.csv), optional --check-dir (shots_cells.csv)
Outputs (in --shots-dir unless --out): shotbill_loss.csv, shotbill.csv, shotbill_check.csv, shotbill_report.txt
Usage:  python common_encodings/shot_matched_bill.py --results results_v2 --shots-dir results_shots_fine --check-dir results_shots_check
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
from pathlib import Path

import pandas as pd

from extended_study import DELTA, corrected

FOLDS = 10
MAP = {"angle/fidelity": "Angle-F", "angle/projected": "Angle-P", "iqp/fidelity": "IQP-F", "iqp/projected": "IQP-P",
       "zz/fidelity": "ZZ-F", "zz/projected": "ZZ-P"}
ORDER = ["Angle-F", "Angle-P", "IQP-F", "IQP-P", "ZZ-F", "ZZ-P"]


def pooled_stats(cells, rbf):
    """Per kernel and N: pooled loss (rule B) and pooled difference to the tuned RBF kernel (rule A)."""
    c = cells.merge(rbf, on=["dataset", "resample"], how="left")
    if c.acc_rbf.isna().any():
        raise SystemExit("some finite-shot cells have no matching tuned-RBF cell in the main-study cells")
    c["loss"] = c.acc_ideal - c.acc_shots
    c["d_rbf"] = c.acc_shots - c.acc_rbf
    ratio = 1.0 / (FOLDS - 1)
    rows = []
    for (k, N), g in c.groupby(["kernel", "shots"]):
        L = corrected(g.pivot_table(index="resample", columns="dataset", values="loss").mean(axis=1).values, 1.0, ratio)
        R = corrected(g.pivot_table(index="resample", columns="dataset", values="d_rbf").mean(axis=1).values, 1.0, ratio)
        rows.append(dict(kernel=MAP[k], shots=int(N), datasets=g["dataset"].nunique(), resamples=g["resample"].nunique(),
                         loss_mean=L["mean"], loss_lo=L["lo"], loss_hi=L["hi"], ok_loss=bool(L["hi"] < DELTA),
                         rbf_mean=R["mean"], rbf_lo=R["lo"], rbf_hi=R["hi"], ok_rbf=bool(R["equivalent_95ci"])))
    return pd.DataFrame(rows).sort_values(["kernel", "shots"])


def n_star(L, col):
    """Smallest N such that it and every larger tested N qualify; returns (N*, lower tested N or None, is_lower_bound)."""
    Ls = L.sort_values("shots")
    tail = Ls[col][::-1].cummin()[::-1].values
    ok = Ls[tail]
    if len(ok):
        n = int(ok.shots.min())
        lower = Ls[Ls.shots < n].shots.max()
        return n, (int(lower) if pd.notna(lower) else None), False
    return int(Ls.shots.max()), None, True


def bound_text(n, lower, is_lb):
    if is_lb:
        return f"lower bound (> {n})"
    return f"upper bound (between {lower} and {n})" if lower is not None else f"at most {n}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_v2")
    ap.add_argument("--shots-dir", default=None, help="folder with shots_cells.csv (default: --results)")
    ap.add_argument("--check-dir", default=None, help="independent finite-shot run at larger N (optional)")
    ap.add_argument("--out", default=None, help="output folder (default: --shots-dir or --results)")
    ap.add_argument("--rbf-cells", nargs="+", default=None,
                    help="mds_cells.csv files of the main study to take the tuned RBF kernel from (default: --results/mds_cells.csv)")
    ap.add_argument("--metric", default=None, choices=["acc", "bacc"],
                    help="score column of the main study: acc -> test_acc, bacc -> test_bacc (default: QK_METRIC or acc)")
    a = ap.parse_args()
    import os
    metric = a.metric or os.environ.get("QK_METRIC", "acc").strip().lower()
    col = {"acc": "test_acc", "bacc": "test_bacc"}[metric]
    res = Path(a.results)
    sdir = Path(a.shots_dir) if a.shots_dir else res
    res_out = Path(a.out) if a.out else sdir
    bill = pd.read_csv(res / "lever_bill.csv").set_index("kernel")
    files = [Path(p) for p in a.rbf_cells] if a.rbf_cells else [res / "mds_cells.csv"]
    m = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    rbf = m[m.kernel == "classical/rbf"][["dataset", "resample", col]].rename(columns={col: "acc_rbf"})
    shots_cells = pd.read_csv(sdir / "shots_cells.csv")

    # reproduction check: the exact (unsampled) score of each quantum kernel should equal the main study's cell
    q = m[m.kernel.isin(MAP.keys())][["dataset", "resample", "kernel", col]].rename(columns={col: "main"})
    ex = shots_cells.drop_duplicates(["dataset", "resample", "kernel"])[["dataset", "resample", "kernel", "acc_ideal"]]
    rep = ex.merge(q, on=["dataset", "resample", "kernel"], how="left")
    n_match = int((abs(rep.acc_ideal - rep.main) < 1e-9).sum())
    repro = (f"Reproduction check ({metric}): exact score equals the main-study cell in {n_match} of {len(rep)} cells "
             f"(mean |difference| {abs(rep.acc_ideal - rep.main).mean():.4f}; {int(rep.main.isna().sum())} cells without a main-study match)")

    stats = pooled_stats(shots_cells, rbf)
    stats.to_csv(res_out / "shotbill_loss.csv", index=False)

    rows = []
    for k in ORDER:
        b, L = bill.loc[k], stats[stats.kernel == k]
        nA, lowA, lbA = n_star(L, "ok_rbf")
        nB, lowB, lbB = n_star(L, "ok_loss")
        execs = b.circuits_model * nA
        rows.append(dict(kernel=k, shots_rule=b.shots_per_circuit, shots_matched=nA, shots_lower=lowA,
                         bound=bound_text(nA, lowA, lbA), shots_loss_rule=nB, bound_loss_rule=bound_text(nB, lowB, lbB),
                         shot_factor=nA / b.shots_per_circuit, circuits_model=b.circuits_model,
                         twoq_per_circuit=b.twoq_per_circuit, circuit_executions_rule=b.loads,
                         circuit_executions_matched=execs, twoq_executions_rule=b.twoq_gate_executions,
                         twoq_executions_matched=execs * b.twoq_per_circuit))
    out = pd.DataFrame(rows)
    out.to_csv(res_out / "shotbill.csv", index=False)

    lines = [repro, "", f"Loading bill at an accuracy-preserving shot count (rule A: finite-shot model equivalent to the tuned RBF "
             f"kernel within +/-{DELTA}; rule B: pooled loss upper bound < {DELTA})", "",
             "POOLED STATISTICS (corrected resampled t, 95% intervals)", stats.round(4).to_string(index=False), "",
             "BILL AT RULE A (M = 100, 50 test points, 12 bandwidths)", out.to_string(index=False)]
    if a.check_dir:
        chk = pooled_stats(pd.read_csv(Path(a.check_dir) / "shots_cells.csv"), rbf)
        chk.to_csv(res_out / "shotbill_check.csv", index=False)
        lines += ["", f"CONFIRMATION RUN ({a.check_dir}, independent shot noise)", chk.round(4).to_string(index=False)]
    (res_out / "shotbill_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
