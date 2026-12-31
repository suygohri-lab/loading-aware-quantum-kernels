"""Numbers that are new in manuscript v12, computed from saved results only (no kernel is computed again).

Usage (from the results folder):  python ../code/entanglement_price/extra_numbers_v12.py [folder with results_part1_bacc and results_modalities_main]"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import sys
from pathlib import Path
import numpy as np, pandas as pd
import cost_first_search as c, fair_costs as f
from entanglement_price import ci, gm
K = c.K


def paired(q):
    q = q[q.landmarks.astype(str) == "full"]
    a = q[~q.nocz.astype(bool)].set_index(K + ["design"])
    b = q[q.nocz.astype(bool)].assign(design=lambda t: t.design.str.replace("_nocz", "")).set_index(K + ["design"]).reindex(a.index)
    return 100 * (a.test_bacc - b.test_bacc), a


print("PLANTED PROBLEMS, exact fidelity kernel, with minus without CZ gates (points)")
cells = pd.read_csv("results_leakfix/control_teacher/pc_cells.csv", low_memory=False)
for lab, g in cells.groupby("label"):
    d, a = paired(c.quantum(f.recost(g[g.family == "q"], f.sizes_of(g))))
    print(f"  {lab} original data, mean of all designs    ", c.pts(d.groupby(level=[0, 1]).mean() / 100))
    e = a.reset_index().sort_values(["cv_bacc", "cost"], ascending=[False, True]).drop_duplicates(K).set_index(K + ["design"])
    print(f"  {lab} original data, best entangling design ", c.pts(d.loc[e.index].droplevel(2) / 100))
x = pd.read_csv("results_costfirst/features_cells.csv")
for lab, g in x[x.model == "full"].groupby("label"):
    n = g.nocz.astype(str) == "True"
    print(f"  {lab} teacher's features, circuit of its size", c.pts(g[~n].set_index(K).test_bacc - g[n].set_index(K).test_bacc))

print("LEAVE ONE OUT, 12 new datasets, datasets as units")
s = pd.read_csv("results_faircost/selected_new.csv", low_memory=False)
b = {r: g.set_index(K).test_bacc for r, g in s.groupby("rule")}
new = pd.read_csv("results_newdata/cells.csv", low_memory=False)
gain, _ = paired(c.quantum(f.recost(new[new.family == "q"], f.sizes_of(new))))
for name, d in (("fixed - best entangling", 100 * (b["fixed"] - b["cz_q_exact"])), ("fixed - best of any circuit", 100 * (b["fixed"] - b["q_exact"])),
                ("fixed - RBF", 100 * (b["fixed"] - b["rbf_best"])), ("CZ gain, fidelity", gain)):
    m = d.groupby(level=[0, 1]).mean().groupby(level=0).mean()
    print(f"  {name:28s} all 12 {ci(m)}\n  {'':28s} without Ozone {ci(m.drop('ozone_8hr'))}")
old = pd.read_csv("results_projected/joint_nocz/ps_cells.csv", low_memory=False)
m = pd.concat([paired(c.quantum(f.recost(x[x.family == "q"], f.sizes_of(x))))[0].groupby(level=[0, 1]).mean().groupby(level=0).mean() for x in (old, new)])
print(f"  CZ gain, fidelity, all 26    {ci(m)}\n  {'':28s} without Ozone {ci(m.drop('ozone_8hr'))}")
if len(sys.argv) > 1:
    print("LEAVE ILPD OUT, fixed encodings, 20 datasets")
    t = pd.concat([pd.read_csv(Path(sys.argv[1]) / d / "mds_cells.csv") for d in ("results_part1_bacc", "results_modalities_main")])
    p = t.pivot_table(index=["dataset", "resample"], columns="kernel", values="test_bacc")
    for k in p.columns:
        d = 100 * (p[k] - p["classical/rbf"]).groupby(level=0).mean()
        print(f"  {k:28s} minus tuned RBF, {len(d)} datasets {d.mean():6.2f}, without ILPD {d.drop('ilpd').mean():6.2f}")
