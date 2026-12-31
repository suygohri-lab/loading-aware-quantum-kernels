"""Extra statistics on saved cells (no kernel is computed): main tests with datasets as the unit, Holm correction, a
hierarchical estimate, cheaper quantum baselines, and the device table on common pairs.
Usage (from the results folder):  python ../code/entanglement_price/review_checks.py    -> results_review/report.txt, per_dataset_main.csv"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

import cost_first_search as c

OUT, DELTA = Path("results_review"), 2.0


def units(d):
    """Dataset means of a paired difference (points): mean, half width, standard error, degrees of freedom."""
    u = 100 * d.groupby(level="dataset").mean()
    se, df = u.std(ddof=1) / len(u) ** 0.5, len(u) - 1
    return u.mean(), student.ppf(0.975, df) * se, se, df


def p_equiv(d):
    m, _, se, df = units(d)
    return max(student.sf((m + DELTA) / se, df), student.cdf((m - DELTA) / se, df))


def p_diff(d):
    m, _, se, df = units(d)
    return 2 * student.sf(abs(m) / se, df)


def hierarchical(d):
    """Random-effects estimate: splits within datasets (variance with the resampling correction), datasets as random
    effect (DerSimonian-Laird), Hartung-Knapp interval."""
    g = (100 * d).groupby(level="dataset")
    y, n = g.mean(), g.size()
    v = g.var(ddof=1) * (1 / n + 1 / 9)
    v = v.clip(lower=v[v > 0].min())
    w = 1 / v
    Q, k = (w * (y - (w * y).sum() / w.sum()) ** 2).sum(), len(y)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    w = 1 / (v + tau2)
    mu = (w * y).sum() / w.sum()
    se = max(1.0, ((w * (y - mu) ** 2).sum() / (k - 1)) ** 0.5) * (1 / w.sum()) ** 0.5        # never narrower than fixed weights
    h = student.ppf(0.975, k - 1) * se
    return mu, mu - h, mu + h, tau2 ** 0.5


def holm(p):
    o = np.argsort(p)
    a = np.maximum.accumulate(np.minimum(1, np.array(p)[o] * np.arange(len(p), 0, -1)))
    r = np.empty(len(p))
    r[o] = a
    return r


def main():
    OUT.mkdir(exist_ok=True)
    sel = pd.read_csv("results_costfirst/selected.csv", low_memory=False)
    S = {r: g.set_index(c.K).sort_index() for r, g in sel.groupby("rule")}
    b = {r: g.test_bacc for r, g in S.items()}
    names = {"q_knee": "eps-optimal", "q_best": "maximum accuracy", "fixed": "fixed design"}
    tests = [("equivalence", r, "q_exact") for r in names] + [("difference", r, "rbf_best") for r in names]
    p = [p_equiv(b[a] - b[z]) if k == "equivalence" else p_diff(b[a] - b[z]) for k, a, z in tests]
    L = ["MAIN TESTS, datasets as units (14), Holm correction over the six tests; points of balanced accuracy"]
    for (k, a, z), q, h in zip(tests, p, holm(p)):
        d = b[a] - b[z]
        m, w, _, _ = units(d)
        L.append(f"  {names[a]:17s} - {z:9s} {m:5.2f} [{m - w:5.2f}, {m + w:5.2f}]; {k}: p {q:.2g}, Holm {h:.2g}; "
                 "hierarchical %.2f [%.2f, %.2f], sd between datasets %.2f; splits %.2f [%.2f, %.2f]" % (*hierarchical(d), *c.pooled(d)[:3]))
    L += [f"  equivalence to RBF within 2 points, uncorrected: {names[r]} p {p_equiv(b[r] - b['rbf_best']):.2g}" for r in names]
    L += ["", "ALL ROWS OF THE DESIGN TABLE, datasets as units: minus best exact; minus RBF"]
    for r in ("q_exact", "f_knee", "q_knee", "q_best", "fixed", "fixed_cz", "q_default"):
        f = lambda z: "%5.2f [%5.2f, %5.2f]" % (units(b[r] - b[z])[0], *(units(b[r] - b[z])[0] + s * units(b[r] - b[z])[1] for s in (-1, 1)))
        L.append(f"  {r:10s} {f('q_exact')}; {f('rbf_best')}")

    q = c.quantum(pd.read_csv("results_projected/joint_nocz/ps_cells.csv", low_memory=False))
    pr = q[q.landmarks == "proj"]
    B = {"best projected design with CZ gates": pr[~pr.nocz], "best projected design": pr, "best Nystroem design": q[~q.landmarks.isin(["proj", "full"])]}
    B = {k: pd.DataFrame([c.best(g) for _, g in v.groupby(c.K)]).set_index(c.K).sort_index() for k, v in B.items()}
    L += ["", "SAVING OF THE FIXED DESIGN (all gates) AGAINST OTHER QUANTUM BASELINES; accuracy fixed - baseline"]
    L += [f"  {k}: {c.times(v.cost / S['fixed'].cost)}; {c.pts(b['fixed'] - v.test_bacc)}" for k, v in B.items()]
    x = S["fixed_cz"]
    L.append(f"  fixed design with CZ chain: all gates {c.times(x.cost / S['fixed'].cost)}; two-qubit gates {np.exp(np.log(x.cost_2q).groupby(level=0).mean().mean()):.3g} against 0")
    e = S["q_exact"]
    L.append(f"  gates per shot, geometric mean: best exact {np.exp(np.log(e.cost).groupby(level=0).mean().mean()):.3g}, fixed {np.exp(np.log(S['fixed'].cost).groupby(level=0).mean().mean()):.3g}; "
             f"best exact design without two-qubit gates in {(e.cost_2q == 0).mean():.0%} of splits; two-qubit gates where present, median {e.cost_2q[e.cost_2q > 0].median():.3g}")
    r = c.pooled(np.log(e.cost / S["fixed"].cost) / 100)
    circ = e.circuits / S["fixed"].circuits
    L.append(f"  split of the saving {np.exp(r[0]):.0f}: circuits {c.times(circ)}; gates per circuit {c.times((e.cost / e.circuits) / (S['fixed'].cost / S['fixed'].circuits))}")
    al = pd.read_csv("results_projected/joint_nocz/ps_cells.csv", low_memory=False)
    n = al[al.family.isin(["q", "rbf"])].groupby(["family", "dataset", "resample"]).size().groupby(level=[0, 1]).first()
    L.append("  settings tried per split (designs x 12 bandwidths x 4 C): quantum %d to %d, RBF %d to %d" % tuple(48 * v for f in ("q", "rbf") for v in (n[f].min(), n[f].max())))

    L += ["", "WIDTH OF THE PROJECTED KERNEL (fixed design, everything re-tuned): minus published width; minus RBF; minus best exact"]
    g = pd.read_csv("results_newdata/beta_cells_14.csv").set_index(["factor"] + c.K).test_bacc
    L += [f"  beta x {f:<4}: {c.pts(g.loc[f] - g.loc[1.0])} | {c.pts(g.loc[f] - b['rbf_best'])} | {c.pts(g.loc[f] - b['q_exact'])}" for f in (.25, .5, 2., 4.)]

    new = pd.read_csv("results_costfirst/device_cells.csv")
    new = new[(new.labels == "natural") & (new.backend != "skipped")]
    old = pd.read_csv(c.PUB / "device" / "pd_cells.csv").rename(columns={"model": "rule"})
    old = old[old.variant == "raw"] if "variant" in old else old
    al = pd.concat([new, old[old.rule.isin(["angle_pca4", "best_exact", "knee_nys", "knee_exact"])]])
    al["backend"] = al.backend.astype(str)
    L += ["", "DEVICE TABLE ON THE COMMON PAIRS (40 training points): noise-free, shots, then the devices; %"]
    w = al.pivot_table(index=c.K, columns=["rule", "backend"], values="bacc_device").dropna()
    L.append(f"  {len(w)} pairs; per dataset {w.groupby(level=0).size().to_dict()}")
    for rule in ("fixed", "q_knee", "knee_nys", "knee_exact", "best_exact", "angle_pca4"):
        t = al[al.rule == rule].set_index(c.K)
        t = t[t.index.isin(w.index)]
        one = t[t.backend == t.backend.iloc[0]]
        L.append(f"  {rule:11s} {100 * one.bacc_ideal.mean():.1f} {100 * one.bacc_shotonly.mean():.1f} " + " ".join(f"{k} {100 * v.bacc_device.mean():.1f}" for k, v in t.groupby("backend")))

    cells = pd.read_csv("results_part1_bacc/mds_cells.csv", low_memory=False)
    L += ["", "MAIN COMPARISON: " + ", ".join(cells.columns[:14])]
    (OUT / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
