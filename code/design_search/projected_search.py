"""Projected kernels in the joint design search (added after the referee report of 25 Dec 2026).

The published search (results_leakfix/lfo_refit) offers only fidelity kernels, exact or with Nystroem landmarks.  This
script adds the projected kernel of every circuit to the same search and selects again.  It imports the published code
and changes none of it; the saved fidelity cells are read, never recomputed or overwritten.

PRE-SPECIFIED DESIGN (written to design.txt before any result is computed)
------------------------------------------------------------------------------------------------------
Kernel: Gaussian kernel of the 3n one-qubit Pauli expectation values of the embedded state, with
  beta = 1 / (3 n Var F) and F the training rows, as in Part 1 of the paper (qkcommon.projected_gram).
Design space added: reduction {pca, pls} x circuits G(n, B) of pareto_search.STRUCTS.  No landmarks: the circuits
  already grow linearly with the number of points.  Circuits without CZ gates are computed too and analysed separately.
Everything else is the published search: datasets, 20 outer resamples, inner 3-fold CV over 12 bandwidths x 4 values
  of C by balanced accuracy, middle tie rule, PLS refitted in every inner fold, EPS = 0.01, margin 0.02.
Cost: 3 circuits (X, Y, Z settings) per point and bandwidth, one embedding per circuit (4nB rotations + (2B-1)(n-1) CZ).
    pca  3 g N + 3 n_te            pls  3 g (3 N) + 3 N + 3 n_te       (g = 12 bandwidths)
  Equal shots per circuit in the search, as published; the shots step then prices each rule at its own shot count.
Rules (selection by inner-CV balanced accuracy only):
  q_best, q_knee, q_sh   joint search: fidelity exact + Nystroem + projected
  q_exact                best exact fidelity design (the published baseline of the 4.5 times saving)
  f_best, f_knee         fidelity designs only  (must reproduce the published selection)
  p_best, p_knee         projected designs only
Endpoints (pooled over datasets per resample; corrected resampled t, ratio 1/9):
  primary   q_knee - rbf_best;  q_knee - f_knee;  cost q_exact / q_knee and f_knee / q_knee (geometric means)
  secondary p_best - f_best; q_best - rbf_best; cost q_best / q_knee; the same at EPS 0, 0.005, 0.02, 0.03
Shots:   selected designs with sampled expectation values (binomial, as in Part 1) or sampled fidelities (plain
         inversion).  Shots needed = smallest tested count from which the loss to the design's own exact kernel stays
         non-inferior (lower 95% bound > -0.02) at every larger tested count.
Device:  p_knee, and q_knee where it is projected, on the subsets, seeds and noise models of the published device
         replay (stored calibration snapshots, NOT hardware); raw expectation values.  RBF (rbf_best of the search,
         re-tuned on the same 40 points, no noise) is added as reference.  Designs above 8 qubits are skipped, counted.
Control: the same extension for both label constructions, plus an RBF kernel on the labelling kernel's own features Z
         (rbf_teacher; bandwidth grid of the search and extended grid), which separates kernel from features.
Noisy control: q_knee where projected, and p_knee, on the G41 labels, as noisy_control.py.

Usage (run_projected.py calls these):
  python design_search/projected_search.py selftest
  python design_search/projected_search.py search  --out DIR [--datasets ...] [--quick] [--n-jobs 8]
  python design_search/projected_search.py control --kind teacher|huang --out DIR ...      (QK_LABELS must match)
  python design_search/projected_search.py select  --cells DIR --base results_leakfix/lfo_refit/search --out DIR
  python design_search/projected_search.py shots | device | noisy ...
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
import os
import time
from pathlib import Path

# the settings of the published run; fail loudly instead of silently using others
_NEED = dict(QK_METRIC="bacc", QK_TIE="middle", QK_METHODS="pca,pls", QK_COST="all",
             QK_S_GRID="0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8")
for _k, _v in _NEED.items():
    if os.environ.setdefault(_k, _v) != _v:
        raise SystemExit(f"{_k} is {os.environ[_k]!r}, but this script needs {_v!r}")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import pareto_search as ps
from datasets_cv import BASE_SEED, DatasetSkip, load_full, resamples
from extended_study import S_WIDE, corrected
from foldtune import tune_infold, tune_infold_subset
from pls_reupload_study import reduce
from qkcommon import bloch, fidelity_gram, projected_gamma, projected_gram
from reupload_scaling_study import reupload_states

METHODS = ("pca", "pls")
G = len(S_WIDE)
SHOTS_P = [100, 300, 1000, 2000, 5000, 10000, 20000, 50000, 100000]
MARGIN = 0.02


# ------------------------------------------------------------------------------------------------ kernel and cost
def coords_sim(X, s, n, B, cz=True):
    """3n Pauli expectation values per row from the simulated state (the published simulator)."""
    # reupload_states stores qubit 0 as the most significant bit, bloch reads it as the least significant one
    return bloch(reupload_states(X, s, n, B, cz=cz), n)[:, ::-1].reshape(len(X), -1)


def coords(X, s, n, B, cz=True):
    """As coords_sim, but in closed form where one exists (checked in the self-test; about 1000 times faster at 12
    qubits).  A layer rotates every one-qubit Bloch vector.  With one block there is a single CZ chain between two
    layers of rotations, and CZ turns X_q into X_q times the Z of the chain neighbours of q (Y_q alike, Z_q unchanged),
    so on the product state in front of the chain the expectation values multiply."""
    if cz and B > 1:
        return coords_sim(X, s, n, B, cz)
    x, y, z = np.zeros((len(X), n)), np.zeros((len(X), n)), np.ones((len(X), n))
    for j, b in enumerate(list(range(B)) * 2):
        if j > 0 and cz:
            nb = np.ones_like(z)
            nb[:, 1:] *= z[:, :-1]
            nb[:, :-1] *= z[:, 1:]
            x, y = x * nb, y * nb
        th, ph = s * X[:, 2 * n * b: 2 * n * b + n], s * X[:, 2 * n * b + n: 2 * n * (b + 1)]
        x, z = x * np.cos(th) + z * np.sin(th), z * np.cos(th) - x * np.sin(th)
        x, y = x * np.cos(ph) - y * np.sin(ph), x * np.sin(ph) + y * np.cos(ph)
    return np.stack([x, y, z], 2).reshape(len(X), -1)


def _gauss(F, gamma, Fb=None):
    Fb = F if Fb is None else Fb
    d2 = (F ** 2).sum(1)[:, None] + (Fb ** 2).sum(1)[None, :] - 2 * F @ Fb.T
    return np.exp(-gamma * np.maximum(d2, 0))


def proj_grams(X, na, n, B, cz=True):
    """{s: Gram matrix of all rows}; beta from the first na (training) rows."""
    out = {}
    for s in S_WIDE:
        F = coords(X, s, n, B, cz)
        out[s] = _gauss(F, projected_gamma(F[:na]))
    return out


def proj_circuits(N, nte, supervised):
    return 3 * (G * 3 * N + N + nte) if supervised else 3 * (G * N + nte)


def proj_gates(n, B, cz=True):
    """(all gates, two-qubit gates) of one state-preparation circuit; measurement rotations are not loading gates."""
    g2 = (2 * B - 1) * (n - 1) if cz else 0
    return 4 * n * B + g2, g2


def tune_pls(X, y, k, n, B, cz, seed):
    na = [0]

    def feat(Xa, Xb, ya):
        na[0] = len(Xa)
        return reduce("pls", Xa, Xb, ya, k, seed)

    return tune_infold(feat, lambda F: proj_grams(F, na[0], n, B, cz), X, y, seed)


# ------------------------------------------------------------------------------------------------ search cells
def search_split(name, ri, Xtr, Xte, ytr, yte, label=None):
    seed, ntr, nte = BASE_SEED + ri, len(ytr), len(yte)
    d = int((StandardScaler().fit(Xtr).scale_ > 1e-12).sum())
    sub = train_test_split(np.arange(ntr), train_size=min(ps.N0, ntr - 1), stratify=ytr, random_state=seed)[0]
    classes, rows = np.unique(ytr), []
    for method in METHODS:
        for n, B in ps.STRUCTS:
            k = 2 * n * B
            if k > d:
                continue
            X = np.vstack(reduce(method, Xtr, Xte, ytr, k, seed))
            for cz in (True, False):
                grams = proj_grams(X, ntr, n, B, cz)
                if method == "pls":
                    cv, s, C = tune_pls(Xtr, ytr, k, n, B, cz, seed)
                    cv0 = tune_pls(Xtr[sub], ytr[sub], k, n, B, cz, seed)[0]
                else:
                    cv, s, C = ps.tune(grams, ytr, ntr, seed)
                    cv0 = ps.tune({s_: K[np.ix_(sub, sub)] for s_, K in grams.items()}, ytr[sub], len(sub), seed)[0]
                K = grams[s]
                clf = SVC(kernel="precomputed", C=C).fit(K[:ntr, :ntr], ytr)
                pred, dec = clf.predict(K[ntr:, :ntr]), clf.decision_function(K[ntr:, :ntr])
                circ = proj_circuits(ntr, nte, method == "pls")
                ga, g2 = proj_gates(n, B, cz)
                r = dict(dataset=name, resample=ri, family="q",
                         design=f"{method}_n{n}_B{B}" + ("" if cz else "_nocz"), method=method, n=n, B=B, k=k,
                         landmarks="proj", circuits=circ, cost=float(circ * ga), cost_2q=float(circ * g2), cv0=cv0,
                         cv_bacc=cv, s_star=s, C_star=C, test_acc=float((pred == yte).mean()),
                         test_bacc=float(balanced_accuracy_score(yte, pred)),
                         test_prec=float(precision_score(yte, pred, average="macro", zero_division=0)),
                         test_f1=float(f1_score(yte, pred, average="macro")), test_auc=ps.auc(yte, dec, classes),
                         infold=method == "pls")
                if label is not None:
                    r["label"] = label
                rows.append(r)
    return rows


def control_split(label, name, ri, Xtr, Xte, ytr, yte, Ztr, Zte):
    import pareto_control as pc
    rows = search_split(name, ri, Xtr, Xte, ytr, yte, label)
    Z, ntr = np.vstack([Ztr, Zte]), len(ytr)
    D = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    for fam, grid in (("rbf_teacher", S_WIDE), ("rbf_teacher_ext", pc.S_EXT)):
        Gm = {s: np.exp(-s * s * D) for s in grid}
        cv, s, C = ps.tune(Gm, ytr, ntr, BASE_SEED + ri)
        pred = SVC(kernel="precomputed", C=C).fit(Gm[s][:ntr, :ntr], ytr).predict(Gm[s][ntr:, :ntr])
        rows.append(dict(label=label, dataset=name, resample=ri, family=fam, design=f"{fam}_{label}", landmarks="full",
                         cv_bacc=cv, s_star=s, C_star=C, test_acc=float((pred == yte).mean()),
                         test_bacc=float(balanced_accuracy_score(yte, pred))))
    return rows


# ------------------------------------------------------------------------------------------------ selection
def select_all(cells, eps=None):
    """Published rules on the joint space (q_*), on fidelity designs (f_*) and on projected designs (p_*)."""
    old, ps.EPS = ps.EPS, ps.EPS if eps is None else eps
    try:
        isp = (cells.family == "q") & (cells.landmarks.astype(str) == "proj")
        J = ps.select(cells)
        F = ps.select(cells[~isp])
        out = [J, F[F.rule.isin(["q_best", "q_knee"])].assign(rule=lambda t: t.rule.str.replace("q_", "f_"))]
        for (ds, ri), g in cells[isp].groupby(["dataset", "resample"]):
            b = g.sort_values(["cv_bacc", "cost"], ascending=[False, True]).iloc[0]
            k = g[g.cv_bacc >= b.cv_bacc - ps.EPS - 1e-12].sort_values(["cost", "cv_bacc"], ascending=[True, False]).iloc[0]
            cols = [c for c in J.columns if c in g.columns]
            out.append(pd.DataFrame([{**b[cols].to_dict(), "rule": "p_best"}, {**k[cols].to_dict(), "rule": "p_knee"}]))
        # Successive halving: ps.select treats a circuit's fidelity and projected kernels as one structure and prices
        # rung 0 as fidelity circuits.  Selecting jointly needs its own rule, so the q_sh rows are dropped here.
        s = pd.concat(out, ignore_index=True)
        return s[s.rule != "q_sh"].reset_index(drop=True)
    finally:
        ps.EPS = old


def diff(sel, a, b, metric="test_bacc", ratio=1 / 9):
    p = sel.pivot_table(index=["resample", "dataset"], columns="rule", values=metric)
    if a not in p or b not in p:
        return None
    d = (p[a] - p[b]).dropna().groupby(level="resample").mean().values
    if len(d) < 2:
        return None
    r = corrected(d, 1.0, ratio)
    return r["mean"], r["lo"], r["hi"]


def cost_ratio(sel, a, b, unit):
    p = sel.pivot_table(index=["resample", "dataset"], columns="rule", values=unit)
    r = p[a] / p[b]
    ok = np.isfinite(r) & (r > 0)
    if ok.sum() < 2 or ok.mean() < 1:
        return dict(gm=np.nan, lo=np.nan, hi=np.nan, median=np.nan, undefined=float(1 - ok.mean()))
    d = np.log(r).groupby(level="resample").mean().values
    if len(d) < 2:
        return dict(gm=float(np.exp(d.mean())), lo=np.nan, hi=np.nan, median=float(r.median()), undefined=0.0)
    c = corrected(d, 1.0, 1 / 9)
    return dict(gm=float(np.exp(c["mean"])), lo=float(np.exp(c["lo"])), hi=float(np.exp(c["hi"])),
                median=float(r.median()), undefined=0.0)


def pts(t):
    if t is None:
        return "not available"
    m, lo, hi = (100 * v for v in t)
    tag = "equivalent" if lo > -2 and hi < 2 else ("lower" if hi < 0 else "higher" if lo > 0 else "not equivalent")
    return f"{m:6.2f} [{lo:6.2f}, {hi:6.2f}]  {tag}"


COMPS = [("q_knee", "rbf_best"), ("q_knee", "f_knee"), ("q_knee", "q_best"), ("q_knee", "q_exact"),
         ("q_best", "rbf_best"), ("q_best", "f_best"), ("p_best", "rbf_best"), ("p_best", "f_best"),
         ("p_knee", "rbf_best"), ("p_knee", "f_knee"), ("f_knee", "rbf_best"), ("f_best", "rbf_best"),
         ("q_best", "q_default"), ("q_knee", "q_default")]


def share_line(sel, rule):
    t = sel[sel.rule == rule]
    top = (t.design + " " + t.landmarks.astype(str)).value_counts().head(5)
    return (f"  {rule}: projected in {(t.landmarks.astype(str) == 'proj').mean():.0%} of splits; most frequent: "
            + ", ".join(f"{k} x{v}" for k, v in top.items()))


def do_select(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    new = pd.read_csv(Path(a.cells) / "cells.csv")
    base = pd.read_csv(Path(a.base) / "ps_cells.csv")
    new = new if a.nocz else new[~new.design.map(ps.is_nocz)]
    keys = new[["dataset", "resample"]].drop_duplicates()
    base = base.merge(keys, on=["dataset", "resample"])
    cells = pd.concat([base, new], ignore_index=True)
    cells.to_csv(out / "ps_cells.csv", index=False)
    sel = select_all(cells)
    sel.to_csv(out / "ps_selected.csv", index=False)
    L = [f"PROJECTED KERNELS IN THE JOINT SEARCH; circuits without CZ {'included' if a.nocz else 'left out'}",
         f"{cells.dataset.nunique()} datasets, {cells['resample'].nunique()} resamples; balanced accuracy, points, 95% CI", ""]
    pub = pd.read_csv(Path(a.base) / "ps_selected.csv").merge(keys, on=["dataset", "resample"])
    bad = 0
    for r in ("q_best", "q_knee"):
        x = sel[sel.rule == r.replace("q_", "f_")].set_index(["dataset", "resample"]).sort_index()
        y = pub[pub.rule == r].set_index(["dataset", "resample"]).sort_index()
        bad += int((x.design + x.landmarks.astype(str) != y.design + y.landmarks.astype(str)).sum())
    L.append(f"CHECK: fidelity-only selection differs from the published one in {bad} cases (must be 0)")
    if bad:
        print("\n".join(L))
        raise SystemExit("published selection not reproduced")
    L += ["", "ACCURACY"] + [f"  {x:7s} - {y:9s} {pts(diff(sel, x, y))}" for x, y in COMPS]
    L += ["", "COST AT EQUAL SHOTS (geometric mean [95% CI], median)"]
    for u, nm in (("cost_2q", "two-qubit gates"), ("cost", "all gates")):
        for x, y in (("q_exact", "q_knee"), ("f_knee", "q_knee"), ("q_best", "q_knee"), ("q_exact", "f_knee"),
                     ("f_knee", "p_knee")):
            r = cost_ratio(sel, x, y, u)
            L.append(f"  {nm:16s} {x} / {y}: " + (f"{r['gm']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}], median {r['median']:.2f}"
                     if np.isfinite(r["gm"]) else f"undefined, zero cost in {r['undefined']:.0%} of splits"))
    L += ["", "WHAT WAS SELECTED"] + [share_line(sel, r) for r in ("q_best", "q_knee", "p_best", "p_knee")]
    L += ["", "SENSITIVITY TO EPS (q_knee)"]
    for e in (0.0, 0.005, 0.01, 0.02, 0.03):
        s = select_all(cells, e)
        r = cost_ratio(s, "q_exact", "q_knee", "cost")
        L.append(f"  EPS {e:5.3f}: against RBF {pts(diff(s, 'q_knee', 'rbf_best'))}; saving (all gates) {r['gm']:.2f}")
    pd_rows = []
    for ds, g in sel.groupby("dataset"):
        for x, y in (("q_best", "rbf_best"), ("q_knee", "rbf_best"), ("p_best", "f_best")):
            t = diff(g, x, y)
            if t:
                pd_rows.append(dict(dataset=ds, model=x, reference=y, mean=t[0], lo=t[1], hi=t[2]))
    pd.DataFrame(pd_rows).to_csv(out / "per_dataset.csv", index=False)
    (out / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def do_select_control(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    new = pd.read_csv(Path(a.cells) / "cells.csv")
    base = pd.read_csv(Path(a.base) / "pc_cells.csv")
    new = new[~new.design.map(ps.is_nocz)]
    base = base.merge(new[["label", "dataset", "resample"]].drop_duplicates(), on=["label", "dataset", "resample"])
    cells = pd.concat([base, new], ignore_index=True)
    cells.to_csv(out / "pc_cells.csv", index=False)
    sels, L = [], ["POSITIVE CONTROL WITH PROJECTED KERNELS (balanced accuracy, points, 95% CI)", ""]
    for label, g in cells.groupby("label"):
        s = select_all(g.drop(columns="label"))
        for fam in ("oracle", "rbf_ext", "rbf_teacher", "rbf_teacher_ext"):
            s = pd.concat([s, g[g.family == fam][["dataset", "resample", "design", "test_acc", "test_bacc"]].assign(rule=fam)],
                          ignore_index=True)
        sels.append(s.assign(label=label))
        L.append(f"LABELS {label}")
        for x, y in (("oracle", "rbf_best"), ("oracle", "rbf_teacher"), ("oracle", "rbf_teacher_ext"),
                     ("rbf_teacher", "rbf_best"), ("q_best", "rbf_best"), ("q_knee", "rbf_best"), ("p_best", "rbf_best"),
                     ("p_best", "f_best")):
            L.append(f"  {x:11s} - {y:15s} {pts(diff(s, x, y))}")
        L += [share_line(s, "q_knee"), ""]
    pd.concat(sels, ignore_index=True).to_csv(out / "pc_selected.csv", index=False)
    (out / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ------------------------------------------------------------------------------------------------ shots
def row_of(cells, sel, ds, ri, rule):
    s = sel[(sel.dataset == ds) & (sel["resample"] == ri) & (sel.rule == rule)].iloc[0]
    c = cells[(cells.dataset == ds) & (cells["resample"] == ri) & (cells.family == "q") & (cells.design == s.design)
              & (cells.landmarks.astype(str) == str(s.landmarks))]
    return c.iloc[0]


def sample_coords(F, shots, rng):
    return 2 * rng.binomial(shots, np.clip((1 + F) / 2, 0, 1)) / shots - 1


def shots_split(name, ri, Xtr, Xte, ytr, yte, chosen):
    import pareto_shots as psh
    seed, ntr, out = BASE_SEED + ri, len(ytr), []
    rng_l = np.random.default_rng(seed)
    land = {m: np.sort(rng_l.choice(ntr, m, replace=False)) for m in ps.LANDMARKS if m < ntr}
    for i_r, (rule, row) in enumerate(chosen.items()):
        n, B, cz = int(row.n), int(row.B), not ps.is_nocz(row.design)
        X = np.vstack(reduce(row.method, Xtr, Xte, ytr, int(row.k), seed))
        s = float(row.s_star)
        proj = str(row.landmarks) == "proj"
        if proj:
            F = coords(X, s, n, B, cz)
            gam = projected_gamma(F[:ntr])
        else:
            P = reupload_states(X, s, n, B, cz=cz)
            K = fidelity_gram(P, P)
            Lm = None if str(row.landmarks) == "full" else land[int(row.landmarks)]
        for shots in [0] + SHOTS_P:
            rng = np.random.default_rng([BASE_SEED, 71, ri, i_r, shots])
            if proj:
                Gm = _gauss(F if shots == 0 else sample_coords(F, shots, rng), gam)
            else:
                Gm = psh.exact_gram(K, Lm) if shots == 0 else psh.noisy_gram(K, ntr, Lm, shots, rng, "plain")
            pred = SVC(kernel="precomputed", C=float(row.C_star)).fit(Gm[:ntr, :ntr], ytr).predict(Gm[ntr:, :ntr])
            out.append(dict(dataset=name, resample=ri, rule=rule, design=row.design, landmarks=row.landmarks, shots=shots,
                            stored_bacc=row.test_bacc, test_bacc=float(balanced_accuracy_score(yte, pred)),
                            circuits=row.circuits, cost_2q=row.cost_2q, cost=row.cost))
    return out


SHOT_RULES = ["q_knee", "q_best", "p_knee", "p_best", "f_knee", "q_exact"]


def do_shots(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(Path(a.sel) / "ps_cells.csv")
    sel = pd.read_csv(Path(a.sel) / "ps_selected.csv")
    jobs = []
    for name, ri, tr, te, X, y in iter_splits(a, sorted(cells.dataset.unique())):
        if not ((cells.dataset == name) & (cells["resample"] == ri)).any():
            continue
        jobs.append((name, ri, X[tr], X[te], y[tr], y[te], {r: row_of(cells, sel, name, ri, r) for r in SHOT_RULES}))
    df = run(shots_split, jobs, a.n_jobs)
    df.to_csv(out / "shots_cells.csv", index=False)
    ex = df[df.shots == 0]
    mism = float((abs(ex.test_bacc - ex.stored_bacc) > 1e-9).mean())
    rbf = sel[sel.rule == "rbf_best"].set_index(["resample", "dataset"]).test_bacc
    L = [f"SHOTS; exact cells that do not reproduce the search: {mism:.1%} (should be about 0)", "",
         "loss = sampled minus own exact kernel; points, 95% CI"]
    need, tab = {}, []
    for rule in SHOT_RULES:
        d = df[df.rule == rule].pivot_table(index=["resample", "dataset"], columns="shots", values="test_bacc")
        ok = []
        for S in SHOTS_P:
            v = (d[S] - d[0]).groupby(level="resample").mean().values
            w = (d[S] - rbf.reindex(d.index)).groupby(level="resample").mean().values
            if len(v) < 2:
                continue
            r, q = corrected(v, 1.0, 1 / 9), corrected(w, 1.0, 1 / 9)
            ok.append(r["lo"] > -MARGIN)
            tab.append(dict(rule=rule, shots=S, loss=r["mean"], lo=r["lo"], hi=r["hi"], vs_rbf=q["mean"], rbf_lo=q["lo"], rbf_hi=q["hi"]))
            L.append(f"  {rule:7s} {S:7d} shots: {pts((r['mean'], r['lo'], r['hi']))};  against RBF {pts((q['mean'], q['lo'], q['hi']))}")
        need[rule] = next((SHOTS_P[i] for i in range(len(ok)) if all(ok[i:])), None)
    pd.DataFrame(tab).to_csv(out / "shots_paired.csv", index=False)
    L += ["", "TWO-QUBIT GATES INCLUDING SHOTS (each rule at the shots it needs)"]
    for rule in SHOT_RULES:
        c = ex[ex.rule == rule].cost_2q
        gm = float(np.exp(np.log(c[c > 0]).mean())) if (c > 0).any() else 0.0
        L.append(f"  {rule:7s} shots needed: {need[rule] or 'more than ' + str(SHOTS_P[-1])}; gates per shot {gm:.3g}; "
                 f"gate executions {'not reached' if need[rule] is None else format(gm * need[rule], '.3g')}")
    (out / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    if mism > 0.01:
        raise SystemExit("exact cells did not reproduce the search")


# ------------------------------------------------------------------------------------------------ device noise
MAX_QUBITS = 8


def basis_templates(be, n, B, cz):
    from qiskit import transpile
    from pareto_device import reupload_template
    out = {}
    for b in "XYZ":
        qc, a = reupload_template(n, B, "a", cz)
        if b == "Y":
            qc.sdg(range(n))
        if b != "Z":
            qc.h(range(n))
        qc.measure_all()
        out[b] = (transpile(qc, backend=be, optimization_level=3, seed_transpiler=0, initial_layout=list(range(n))), a)
    return out


def device_split(name, ri, Xtr, Xte, ytr_f, yte_f, chosen, rbf_design, backends, control):
    import noisy_control as nc
    from pareto_device import score
    from shots_device_study import _subset, device_setup, exp_z, run_counts, twoq
    seed = BASE_SEED + ri
    pick = nc.subset if control else _subset                   # the subsets of the published replays
    itr, ite = pick(ytr_f, 40, seed), pick(yte_f, 20, seed)
    ytr, yte, ntr = ytr_f[itr], yte_f[ite], 40
    ntr = len(ytr)
    rows = []

    # RBF of the search, re-tuned on the subset, no noise (as in noisy_control.py)
    a, b = nc.rbf_features(rbf_design, Xtr, Xte, ytr_f, seed)
    X = np.vstack([a[itr], b[ite]])

    def rbf_fn(F):
        D = ((F[:, None, :] - F[None, :, :]) ** 2).sum(-1)
        return {s_: np.exp(-s_ * s_ * D) for s_ in S_WIDE}

    Gm = rbf_fn(X)
    rm = rbf_design.split("_")[1]
    if rm == "pls":
        rk = int(rbf_design.split("_")[2][1:])
        _, s, C = tune_infold_subset(lambda Xa, Xb, ya: reduce("pls", Xa, Xb, ya, rk, seed), rbf_fn, Xtr, ytr_f, itr, seed)
    else:
        _, s, C = ps.tune(Gm, ytr, ntr, seed)
    v = score(Gm[s][:ntr, :ntr], Gm[s][ntr:, :ntr], C, ytr, yte)[0]
    rows.append(dict(dataset=name, resample=ri, rule="rbf_best", design=rbf_design, backend="none", bacc_ideal=v,
                     bacc_shotonly=v, bacc_device=v))
    done, sims = {}, {}
    for rule, row in chosen.items():
        if str(row.landmarks) != "proj":
            rows.append(dict(dataset=name, resample=ri, rule=rule, design=row.design, backend="skipped: fidelity kernel"))
            continue
        n, B, k, cz = int(row.n), int(row.B), int(row.k), not ps.is_nocz(row.design)
        if n > MAX_QUBITS:
            rows.append(dict(dataset=name, resample=ri, rule=rule, design=row.design, backend="skipped: qubits"))
            continue
        if row.design not in done:
            a, b = reduce(row.method, Xtr, Xte, ytr_f, k, seed)
            X = np.vstack([a[itr], b[ite]])
            Gm = proj_grams(X, ntr, n, B, cz)
            if row.method == "pls":
                _, s, C = tune_infold_subset(lambda Xa, Xb, ya: reduce("pls", Xa, Xb, ya, k, seed),
                                             lambda F: proj_grams(F, len(F), n, B, cz), Xtr, ytr_f, itr, seed)
            else:
                _, s, C = ps.tune(Gm, ytr, ntr, seed)
            F = coords(X, s, n, B, cz)
            gam = projected_gamma(F[:ntr])
            sc = lambda Q: score(_gauss(Q[:ntr], gam), _gauss(Q[ntr:], gam, Q[:ntr]), C, ytr, yte)[0]
            ideal, shot = sc(F), sc(sample_coords(F, 1000, np.random.default_rng([seed, 72])))
            res = []
            for bn in backends:
                if bn not in sims:
                    sims[bn] = device_setup(bn)
                    sims[bn][1].set_options(max_parallel_threads=1)
                be, sim = sims[bn]
                Fh = np.zeros((len(X), n, 3))
                g2 = 0
                for i_b, (T, par) in enumerate(basis_templates(be, n, B, cz).values()):
                    cn = run_counts(sim, [T.assign_parameters(dict(zip(par, s * x))) for x in X], 1000, seed + 7 * i_b)
                    Fh[:, :, i_b] = [exp_z(c, 1000, n) for c in cn]
                    g2 = max(g2, twoq(T))
                res.append(dict(backend=bn, s_star=s, C_star=C, bacc_ideal=ideal, bacc_shotonly=shot,
                                bacc_device=sc(Fh.reshape(len(X), -1)), twoq_per_circuit=g2, circuits=3 * len(X)))
            done[row.design] = res
        rows += [dict(dataset=name, resample=ri, rule=rule, design=row.design, **r) for r in done[row.design]]
    return rows


def do_device(a, control=False):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if control:
        import noisy_control as nc
        from pareto_control import engineered_labels, global_features
        names, back, lab = nc.DATASETS, nc.BACKENDS, nc.LABEL
        cells = pd.read_csv(Path(a.sel) / "pc_cells.csv")
        sel = pd.read_csv(Path(a.sel) / "pc_selected.csv")
        cells, sel = cells[cells.label == lab], sel[sel.label == lab]
    else:
        import pareto_device as pdv
        names, back = pdv.DATASETS, pdv.BACKENDS
        cells = pd.read_csv(Path(a.sel) / "ps_cells.csv")
        sel = pd.read_csv(Path(a.sel) / "ps_selected.csv")
    if a.quick:
        back = back[:1]
    jobs = []
    for name, ri, tr, te, X, y in iter_splits(a, [n for n in names if n in set(cells.dataset)], 1 if a.quick else 10,
                                              labels=(lambda X_: engineered_labels(global_features(X_, lab), lab)[0]) if control else None):
        ch = {r: row_of(cells, sel, name, ri, r) for r in ("q_knee", "p_knee")}
        rb = sel[(sel.dataset == name) & (sel["resample"] == ri) & (sel.rule == "rbf_best")].iloc[0].design
        jobs.append((name, ri, X[tr], X[te], y[tr], y[te], ch, rb, back, control))
    df = run(device_split, jobs, a.n_jobs)
    df.to_csv(out / "device_cells.csv", index=False)
    old = None
    if a.published and Path(a.published).exists():
        old = pd.read_csv(a.published)
        if "variant" in old:
            old = old[old.variant == "raw"]
        old = old.rename(columns={"model": "rule"})
        old = old[old.backend != "none"][["backend", "dataset", "resample", "rule", "bacc_ideal", "bacc_shotonly", "bacc_device"]]
    L = ["DEVICE NOISE, projected designs (stored snapshots, NOT hardware); 1000 shots; points, 95% CI", ""]
    sk = df[df.backend.str.startswith("skipped")].groupby(["rule", "backend"]).size()
    L += [f"  {r}: {b}, {v} cells" for (r, b), v in sk.items()]
    rbf = df[df.rule == "rbf_best"].set_index(["resample", "dataset"]).bacc_device
    for bn in back:
        d = df[df.backend == bn]
        allc = d if old is None else pd.concat([d, old[old.backend == bn]], ignore_index=True)
        common = set(map(tuple, d[["resample", "dataset"]].values))
        allc = allc[[t in common for t in map(tuple, allc[["resample", "dataset"]].values)]]
        p = allc.pivot_table(index=["resample", "dataset"], columns="rule", values="bacc_device")
        p["rbf_best"] = rbf.reindex(p.index)
        L += ["", bn, "  mean accuracy (ideal -> device), cells: " + "; ".join(
            f"{r} {100 * g.bacc_ideal.mean():.1f} -> {100 * g.bacc_device.mean():.1f} ({len(g)})" for r, g in allc.groupby("rule"))
            + f"; rbf_best {100 * p.rbf_best.mean():.1f}"]
        for x in [c for c in p if c != "rbf_best"]:
            for y in ("rbf_best", "knee_nys", "angle_pca4") if x in ("q_knee", "p_knee") else ("rbf_best",):
                if y in p:
                    v = (p[x] - p[y]).dropna().groupby(level="resample").mean().values
                    r = corrected(v, 1.0, 0.5) if len(v) > 1 else None
                    L.append(f"  {x:10s} - {y:10s} {pts(None if r is None else (r['mean'], r['lo'], r['hi']))}")
    (out / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ------------------------------------------------------------------------------------------------ driver helpers
def iter_splits(a, names, R=None, labels=None):
    for name in (a.datasets or names):
        try:
            X, y, _ = load_full(name)
        except DatasetSkip as e:
            raise SystemExit(f"{name}: {e}")               # the published run used every dataset
        y = y if labels is None else labels(X)
        rs = resamples(y, folds=10, repeats=2)
        for ri, (tr, te) in enumerate(rs[:R] if R else rs):
            if a.quick and ri >= 2:
                break
            yield name, ri, tr, te, X, y


def run(fn, jobs, nj):
    print(f"{len(jobs)} resamples", flush=True)
    t = time.time()
    res = Parallel(n_jobs=nj, verbose=5)(delayed(fn)(*j) for j in jobs)
    print(f"{(time.time() - t) / 60:.1f} min", flush=True)
    return pd.DataFrame([r for rows in res for r in rows])


def do_search(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "design.txt").write_text(__doc__, encoding="utf-8")
    jobs = [(n, ri, X[tr], X[te], y[tr], y[te]) for n, ri, tr, te, X, y in iter_splits(a, D14)]
    run(search_split, jobs, a.n_jobs).to_csv(out / "cells.csv", index=False)


def do_control(a):
    import pareto_control as pc
    if pc.LABEL_KIND != a.kind:
        raise SystemExit(f"set QK_LABELS={a.kind}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "design.txt").write_text(__doc__, encoding="utf-8")
    jobs = []
    for label in (["G41"] if a.quick else list(pc.LABELS)):
        for name in (a.datasets or pc.DATASETS):
            X, _, _ = load_full(name)
            Z = pc.global_features(X, label)
            y, _ = pc.engineered_labels(Z, label)
            for ri, (tr, te) in enumerate(resamples(y, folds=10, repeats=2)):
                if a.quick and ri >= 2:
                    break
                jobs.append((label, name, ri, X[tr], X[te], y[tr], y[te], Z[tr], Z[te]))
    run(control_split, jobs, a.n_jobs).to_csv(out / "cells.csv", index=False)


D14 = ["pima", "ilpd", "wine", "breast_cancer", "ionosphere", "sonar", "spambase", "digits17", "digits38", "digits49",
       "pneumonia", "breast_us", "ecg200", "forda"]


def selftest():
    rng, bad = np.random.default_rng(0), []
    X = rng.uniform(0, np.pi, (30, 16))
    # expectation values and Gram matrix against the published functions, and against Qiskit circuits
    F = coords(X[:, :8], 0.7, 4, 1)
    g = projected_gamma(F[:20])
    if abs(proj_grams(X[:, :8], 20, 4, 1)[0.5] - (lambda Q: projected_gram(Q, Q, projected_gamma(Q[:20])))(coords(X[:, :8], 0.5, 4, 1))).max() > 1e-10:
        bad.append("Gram matrix")
    from qiskit.quantum_info import Pauli, Statevector
    from pareto_shots import reupload_circuit
    for n, B in ((4, 1), (4, 2)):
        x = X[0, :2 * n * B]
        sv = Statevector(reupload_circuit(x, 0.7, n, B))
        f = coords(x[None], 0.7, n, B)[0].reshape(n, 3)
        for q in range(n):
            for j, P in enumerate("XYZ"):
                lab = ["I"] * n
                lab[n - 1 - q] = P
                if abs(sv.expectation_value(Pauli("".join(lab))).real - f[q, j]) > 1e-9:
                    bad.append(f"Bloch G({n},{B}) q{q} {P}")
    for n, B, cz in ((4, 1, True), (8, 1, True), (12, 1, True), (4, 2, False), (8, 1, False)):
        XX = rng.uniform(0, np.pi, (5, 2 * n * B))
        if abs(coords(XX, 0.9, n, B, cz) - coords_sim(XX, 0.9, n, B, cz)).max() > 1e-10:
            bad.append(f"closed form G({n},{B}) cz={cz}")
    # measured circuits (X, Y, Z settings) on a noiseless simulator
    from qiskit_aer import AerSimulator
    from shots_device_study import exp_z, run_counts
    sim = AerSimulator()
    for i_b, (T, par) in enumerate(basis_templates(sim, 4, 1, True).values()):
        c = run_counts(sim, [T.assign_parameters(dict(zip(par, 0.7 * X[0, :8])))], 400000, 1)[0]
        if abs(exp_z(c, 400000, 4) - F[0].reshape(4, 3)[:, i_b]).max() > 0.01:
            bad.append(f"measured setting {'XYZ'[i_b]}")
    if abs(sample_coords(F, 10 ** 8, rng) - F).max() > 1e-3:
        bad.append("sampling")
    # cost: 10 training + 2 test points
    if proj_circuits(10, 2, False) != 3 * (G * 10 + 2) or proj_circuits(10, 2, True) != 3 * (G * 30 + 10 + 2):
        bad.append("circuit count")
    if proj_gates(4, 1) != (19, 3) or tuple(2 * v for v in proj_gates(8, 2)) != ps.gates_per_fidelity(8, 2):
        bad.append("gate count")
    print("SELFTEST", "PASSED" if not bad else f"FAILED: {bad}")
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["selftest", "search", "control", "select", "select_control", "shots", "device", "noisy"])
    ap.add_argument("--out")
    ap.add_argument("--cells", help="folder with cells.csv of the search or control step")
    ap.add_argument("--base", help="published folder to merge with")
    ap.add_argument("--sel", help="output folder of the select step")
    ap.add_argument("--published", help="published device cells to compare with")
    ap.add_argument("--kind", choices=["teacher", "huang"])
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--nocz", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    if a.step == "selftest":
        raise SystemExit(0 if selftest() else 1)
    dict(search=do_search, control=do_control, select=do_select, select_control=do_select_control, shots=do_shots,
         device=do_device, noisy=lambda x: do_device(x, True))[a.step](a)


if __name__ == "__main__":
    main()
