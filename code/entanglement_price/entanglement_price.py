"""What entangling gates cost and what they add: the numbers of the main claim, computed from saved results only.

Every fidelity design with a CZ chain is paired with the same design without the CZ gates (same features, qubits and blocks;
the bandwidth s and C are tuned for each).  Costs are those of fair_costs.py: a circuit without CZ gates needs three circuits
per point, a circuit with CZ gates one circuit per pair of points for the fidelity kernel.

Usage (from the results folder, after fair_costs.py):  python ../code/entanglement_price/entanglement_price.py"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import numpy as np
import pandas as pd
from scipy import stats

import cost_first_search as c
import fair_costs as f

K = c.K


def tost(d, delta=2.0):
    """two one-sided one-sample t tests with the datasets as units (percentage points)"""
    m, se, n = d.mean(), d.std(ddof=1) / len(d) ** 0.5, len(d)
    return max(stats.t.sf((m + delta) / se, n - 1), stats.t.cdf((m - delta) / se, n - 1))


def ci(d):
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    return f"{d.mean():6.2f} [{d.mean() - h:6.2f}, {d.mean() + h:6.2f}] p {stats.ttest_1samp(d, 0).pvalue:.3g} within 2 points p {tost(d):.2g} (n {len(d)})"


def gm(r):
    v = np.log(r).groupby(level=0).mean()
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / len(v) ** 0.5
    return f"{np.exp(v.mean()):.3g} [{np.exp(v.mean() - h):.3g}, {np.exp(v.mean() + h):.3g}]"


def load(new):
    cells = pd.read_csv("results_newdata/cells.csv" if new else "results_projected/joint_nocz/ps_cells.csv", low_memory=False)
    if new:                                           # charge the PLS refits, as on the 14 search datasets
        cells = f.refit_pairs(cells)
    q = c.quantum(f.recost(cells[cells.family == "q"], f.sizes_of(cells)))
    s = pd.read_csv(f.OUT / ("selected_new.csv" if new else "selected.csv"), low_memory=False)
    return q, {r: v.set_index(K).sort_index() for r, v in s.groupby("rule")}


if __name__ == "__main__":
    L, D, R = [], {}, {}
    for new in (False, True):
        q, S = load(new)
        cell = q.set_index(K + ["design", "landmarks"]).sort_index()
        ref = S["cz_q_exact"]
        same = cell.loc[[(d, r, v.design + "_nocz", "full") for (d, r), v in ref.iterrows()]].reset_index().set_index(K).sort_index()
        proj = cell.loc[[(d, r, v.design, "proj") for (d, r), v in ref.iterrows()]].reset_index().set_index(K).sort_index()
        full = q[q.landmarks.astype(str) == "full"]
        a = full[~full.nocz.astype(bool)].set_index(K + ["design"])
        b = full[full.nocz.astype(bool)].assign(design=lambda t: t.design.str.replace("_nocz", "")).set_index(K + ["design"]).reindex(a.index)
        gain = 100 * (a.test_bacc - b.test_bacc)
        half = q[q.landmarks.astype(str) == "proj"]
        pa = half[~half.nocz.astype(bool)].set_index(K + ["design"])
        pb = half[half.nocz.astype(bool)].assign(design=lambda t: t.design.str.replace("_nocz", "")).set_index(K + ["design"]).reindex(pa.index)
        x = {"entangling best minus the same without CZ": 100 * (ref.test_bacc - same.test_bacc),
             "all designs, with minus without CZ": gain.groupby(level=[0, 1]).mean(),
             "all designs, projected kernel, with minus without CZ": 100 * (pa.test_bacc - pb.test_bacc).groupby(level=[0, 1]).mean(),
             "all designs without CZ, projected minus fidelity": 100 * (pb.test_bacc - b.test_bacc).groupby(level=[0, 1]).mean(),
             "all designs with CZ, projected minus fidelity": 100 * (pa.test_bacc - a.test_bacc).groupby(level=[0, 1]).mean(),
             "fixed minus entangling best": 100 * (S["fixed"].test_bacc - ref.test_bacc),
             "fixed minus best of any circuit": 100 * (S["fixed"].test_bacc - S["q_exact"].test_bacc),
             "eps-optimal minus entangling best": 100 * (S["q_knee"].test_bacc - ref.test_bacc),
             "maximum accuracy minus entangling best": 100 * (S["q_best"].test_bacc - ref.test_bacc),
             "projected of the same circuit minus entangling best": 100 * (proj.test_bacc - ref.test_bacc),
             "entangling best minus RBF": 100 * (ref.test_bacc - S["rbf_best"].test_bacc),
             "same without CZ minus RBF": 100 * (same.test_bacc - S["rbf_best"].test_bacc),
             "fixed minus RBF": 100 * (S["fixed"].test_bacc - S["rbf_best"].test_bacc),
             "eps-optimal minus RBF": 100 * (S["q_knee"].test_bacc - S["rbf_best"].test_bacc),
             "maximum accuracy minus RBF": 100 * (S["q_best"].test_bacc - S["rbf_best"].test_bacc)}
        y = {"entangling best / the same without CZ": ref.cost / same.cost, "  of which circuits": ref.circuits / same.circuits,
             "all designs, with / without CZ": a.cost / b.cost,
             "all designs, projected kernel, with / without CZ": pa.cost / pb.cost,
             "entangling best / fixed": ref.cost / S["fixed"].cost, "entangling best / its projected kernel": ref.cost / proj.cost,
             "fidelity best of any circuit / fixed": S["q_exact"].cost / S["fixed"].cost}
        L += ["", "12 NEW DATASETS" if new else "14 DATASETS"]
        L += [f"  {k}: {ci(v.groupby(level=0).mean())}; over splits {c.pts(v / 100)}" for k, v in x.items()]
        L += [f"  {k}: {gm(v)}" for k, v in y.items()]
        L.append(f"  gates per shot (geometric mean): entangling best {np.exp(np.log(ref.cost).mean()):.3g}, two-qubit {np.exp(np.log(ref.cost_2q).mean()):.3g}, same without CZ {np.exp(np.log(same.cost).mean()):.3g}, fixed {np.exp(np.log(S['fixed'].cost).mean()):.3g}, eps-optimal {np.exp(np.log(S['q_knee'].cost).mean()):.3g}")
        L.append(f"  median s: entangling best {ref.s_star.median():g}, same without CZ {same.s_star.median():g}, fixed {S['fixed'].s_star.median():g}; share of fixed with s <= 0.1: {(S['fixed'].s_star <= .1).mean():.0%}, <= 0.25: {(S['fixed'].s_star <= .25).mean():.0%}")
        g = gain.groupby(level=[0, 2]).mean()
        L.append(f"  design by design: {len(g)} dataset-design pairs, mean gain of CZ above 1 point in {(g > 1).mean():.0%}, below -1 in {(g < -1).mean():.0%}; range {g.min():.1f} to {g.max():.1f}")
        for k, v in x.items():
            D.setdefault(k, []).append(v)
        for k, v in y.items():
            R.setdefault(k, []).append(v)
        if not new:
            p = {}
            for r, n in (("eps-optimal", "eps-optimal"), ("maximum accuracy", "maximum accuracy"), ("fixed", "fixed")):
                p[r + " equivalent to entangling best"] = tost(x[n + " minus entangling best"].groupby(level=0).mean())
                p[r + " differs from RBF"] = stats.ttest_1samp(x[n + " minus RBF"].groupby(level=0).mean(), 0).pvalue
            o, run = sorted(p, key=p.get), 0
            for i, k in enumerate(o):
                run = max(run, min(1, p[k] * (len(o) - i)))
                L.append(f"  Holm: {k}: p {p[k]:.3g}, corrected {run:.3g}")
    L += ["", "26 DATASETS (combination not planned)"]
    L += [f"  {k}: {ci(pd.concat(v).groupby(level=0).mean())}" for k, v in D.items()]
    L += [f"  {k}: {gm(pd.concat([w.droplevel(list(range(2, w.index.nlevels))) if w.index.nlevels > 2 else w for w in v]))}" for k, v in R.items()]
    (f.OUT / "price_of_entanglement.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
