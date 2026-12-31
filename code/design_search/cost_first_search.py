"""Main selection of version 2.4.0: every circuit with and without CZ gates, two-qubit gates counted first.

The loading cost of the paper is the number of two-qubit gates.  Circuits without CZ gates need none, so designs are
ranked by two-qubit gates and, where these are equal, by the total number of gates.  No kernel is recomputed here: the
cells come from results_projected/joint_nocz (search over PCA or PLS, five circuit sizes, CZ chain or no CZ gates, and
exact, Nystroem or projected kernels; nested in 20 outer resamples of 14 datasets, see projected_search.py).

Rules (inner-CV balanced accuracy only)
  q_best, q_knee   highest accuracy (ties: lower cost); lowest cost within EPS = 0.01 of it
  q_exact          best exact fidelity design;  f_best, f_knee: fidelity designs only (exact or Nystroem)
  cz_*             the same rules without the CZ-free circuits, as published in version 2.3.0
  fixed            no search over designs: projected kernel, PCA, one block, no CZ gates, the most qubits of 4, 8 and 12
                   that the features of the dataset allow; only s and C are tuned.  fixed_cz: the same with CZ gates.
The fixed rule is one of 12 (PCA or PLS; at most 4, 8 or 12 qubits; CZ chain or none).  These 12 were written down after
the search results were known.  "loo" chooses among them for each dataset by the inner-CV accuracy on the other 13.

Usage (from the results folder):
  python ../code/design_search/cost_first_search.py select          -> results_costfirst/selected.csv, report.txt        (seconds)
  python ../code/design_search/cost_first_search.py control         -> results_costfirst/control_selected.csv, control_report.txt
  python ../code/design_search/cost_first_search.py features        -> results_costfirst/features_cells.csv, features_report.txt (minutes)
  python ../code/design_search/cost_first_search.py shots | device  -> results_costfirst/shots_*, device_*               (5 and 30 minutes on 4 cores)
  python ../code/design_search/cost_first_search.py selftest        -> checks the noise simulation in groups of four qubits (seconds)
features, shots and device need the datasets (data_cache in the current folder, or a download from OpenML)."""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import os
import sys
from pathlib import Path

os.environ.setdefault("QK_LABELS", "teacher")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import t as student

import projected_search as m
import pareto_search as ps
from datasets_cv import BASE_SEED, load_full, resamples
from extended_study import S_WIDE, corrected

RP, OUT = Path("results_projected"), Path("results_costfirst")
PUB = Path("results_leakfix/lfo_refit")
K, EPS, TOL = ["dataset", "resample"], 0.01, 1e-12
CAPS = (4, 8, 12)


# ------------------------------------------------------------------------------------------------ statistics
def pooled(d):
    """Points: mean and 95% interval over splits, and the interval with datasets as units."""
    d = 100 * d.dropna()
    c = corrected(d.groupby(level="resample").mean().values, 1.0, 1 / 9)
    u = d.groupby(level="dataset").mean()
    w = student.ppf(0.975, len(u) - 1) * u.std(ddof=1) / len(u) ** 0.5
    return c["mean"], c["lo"], c["hi"], u.mean() - w, u.mean() + w


def ratio(r):
    v = pooled(np.log(r) / 100)
    return tuple(np.exp(x) for x in v)


def pts(d):
    return "%6.2f [%6.2f, %6.2f]  datasets as units [%6.2f, %6.2f]" % pooled(d)


def times(r):
    if (r == 0).any() or not np.isfinite(r).all():
        return "undefined (zero cost)"
    return "%.1f [%.1f, %.1f]  datasets as units [%.1f, %.1f]" % ratio(r)


# ------------------------------------------------------------------------------------------------ selection
def best(g):
    return g.sort_values(["cv_bacc", "cost_2q", "cost"], ascending=[False, True, True], kind="stable").iloc[0]


def knee(g, eps=EPS):
    g = g[g.cv_bacc >= g.cv_bacc.max() - eps - TOL]
    return g.sort_values(["cost_2q", "cost", "cv_bacc"], ascending=[True, True, False], kind="stable").iloc[0]


def fixed_rules(q):
    """{(method, cap, cz): rows of the largest allowed one-block projected design}"""
    p, out = q[(q.landmarks == "proj") & (q.B == 1)], {}
    for method in ("pca", "pls"):
        for cap in CAPS:
            for cz in (True, False):
                r = p[(p.method == method) & (p.n <= cap) & (p.nocz != cz)]
                out[method, cap, cz] = r[r.n == r.groupby("dataset").n.transform("max")]
    return out


def leave_one_out(F):
    """For every dataset the fixed rule with the highest mean inner-CV accuracy on the other datasets."""
    cv = pd.DataFrame({k: v.groupby("dataset").cv_bacc.mean() for k, v in F.items()})
    pick = {d: cv.drop(d).mean().idxmax() for d in cv.index}
    return pick, pd.concat([F[k][F[k].dataset == d] for d, k in pick.items()])


def quantum(cells):
    q = cells[cells.family == "q"].copy()
    q["landmarks"] = q.landmarks.astype(str)
    q["nocz"] = q.design.str.endswith("_nocz")
    return q


def rules(q, eps=EPS):
    out = {}
    for tag, s in (("", q), ("cz_", q[~q.nocz])):
        fid = s[s.landmarks != "proj"]
        for name, sub, fn in (("q_best", s, best), ("q_knee", s, lambda g: knee(g, eps)), ("f_best", fid, best),
                              ("f_knee", fid, lambda g: knee(g, eps)), ("q_exact", s[s.landmarks == "full"], best)):
            out[tag + name] = pd.DataFrame([fn(g) for _, g in sub.groupby(K)])
    return out


def halving(q):
    """Successive halving, structure = reduction x circuit x (fidelity or projected); rung 0 on 150 points."""
    q = q.assign(st=q.design + np.where(q.landmarks == "proj", "|P", "|F"))
    out, N0, g = [], ps.N0, len(S_WIDE)
    for kk, t in q.groupby(K):
        s = t.drop_duplicates("st").sort_values("cv0", ascending=False, kind="stable")
        r0 = sum((3 * g * N0 * (3 if r.method == "pls" else 1)) if r.landmarks == "proj" else
                 (ps.n_circuits_refit(N0, 0, "full") - N0 * (N0 - 1) // 2 if r.method == "pls" else g * N0 * (N0 - 1) // 2)
                 for r in s.itertuples())
        u = t[t.st.isin(s.st.iloc[:int(np.ceil(len(s) / 2))])]
        b, f = best(u), best(t)
        out.append({**b.to_dict(), "same": b.st == f.st and b.landmarks == f.landmarks,
                    "saved": 1 - (r0 + u.circuits.sum()) / t.circuits.sum()})
    return pd.DataFrame(out)


def do_select():
    OUT.mkdir(exist_ok=True)
    cells = pd.read_csv(RP / "joint_nocz" / "ps_cells.csv", low_memory=False)
    ref = pd.read_csv(RP / "joint_nocz" / "ps_selected.csv")
    q = quantum(cells)
    S = rules(q)
    F = fixed_rules(q)
    pick, loo = leave_one_out(F)
    S.update(fixed=F["pca", 12, False], fixed_cz=F["pca", 12, True], loo=loo, q_sh=halving(q))
    for r in ("rbf_best", "rbf_all", "rbf_pca4", "q_default"):
        S[r] = ref[ref.rule == r]
    cols = K + ["design", "landmarks", "method", "n", "B", "k", "nocz", "s_star", "C_star", "cv_bacc", "test_acc", "test_bacc",
                "test_prec", "test_f1", "test_auc", "circuits", "cost", "cost_2q"]
    pd.concat([v.reindex(columns=cols).assign(rule=r) for r, v in S.items()]).to_csv(OUT / "selected.csv", index=False)
    S = {r: v.set_index(K).sort_index() for r, v in S.items()}
    b = {r: v.test_bacc for r, v in S.items()}
    cell = q.set_index(K + ["design", "landmarks"])

    def twin(t, construction):
        return cell.loc[[(d, r, x.design, construction) for (d, r), x in t.iterrows()]].reset_index().set_index(K).sort_index()

    L = ["ACCURACY (points of balanced accuracy, 95% intervals)"]
    for a, c in (("q_best", "q_default"), ("q_knee", "q_default"), ("fixed", "q_default"), ("q_knee", "q_best"), ("q_knee", "q_exact"),
                 ("q_knee", "cz_q_knee"), ("q_best", "cz_q_best"), ("fixed", "q_knee"), ("fixed", "q_best"), ("fixed", "q_exact"), ("fixed", "cz_q_exact"),
                 ("fixed", "fixed_cz"), ("fixed_cz", "q_knee"), ("q_best", "rbf_best"), ("q_knee", "rbf_best"), ("fixed", "rbf_best"),
                 ("fixed_cz", "rbf_best"), ("fixed", "rbf_all"), ("loo", "rbf_best"), ("loo", "q_knee"), ("f_best", "rbf_best"), ("f_knee", "rbf_best"),
                 ("cz_q_knee", "rbf_best"), ("q_sh", "q_best"), ("q_sh", "rbf_best")):
        L.append(f"  {a:9s} - {c:9s} {pts(b[a] - b[c])}")
    L += ["", "OTHER METRICS, minus rbf_best"]
    for met in ("test_acc", "test_prec", "test_f1", "test_auc"):
        L += [f"  {a:7s} {met:9s} {pts(S[a][met] - S['rbf_best'][met])}" for a in ("q_best", "q_knee", "fixed")]
    L += ["", "COST: ratio of all gates, geometric mean"]
    for a, c in (("q_exact", "q_knee"), ("cz_q_exact", "q_knee"), ("q_exact", "fixed"), ("cz_q_exact", "fixed"), ("cz_q_exact", "fixed_cz"), ("q_best", "q_knee"),
                 ("q_exact", "f_knee"), ("q_knee", "fixed"), ("cz_q_exact", "cz_q_knee")):
        L.append(f"  {a:10s} / {c:10s} {times(S[a].cost / S[c].cost)}")
    L += ["COST: ratio of two-qubit gates (circuits with CZ gates only)"]
    for a, c in (("cz_q_exact", "cz_q_knee"), ("cz_q_exact", "fixed_cz"), ("cz_q_exact", "cz_f_knee")):
        L.append(f"  {a:10s} / {c:10s} {times(S[a].cost_2q / S[c].cost_2q)}")
    L += ["", "WHERE THE SAVING COMES FROM (all gates; same circuit and features, other kernel construction)"]
    for r in ("q_exact", "cz_q_exact"):
        e, t = S[r], twin(S[r], "proj")
        L.append(f"  {r} -> its projected kernel: {times(e.cost / t.cost)}; accuracy {pts(t.test_bacc - e.test_bacc)}")
        L.append(f"     projected kernel - rbf_best {pts(t.test_bacc - b['rbf_best'])}")
        t = twin(S[r], "50")
        L.append(f"  {r} -> its Nystroem kernel, 50 landmarks: {times(e.cost / t.cost)}; accuracy {pts(t.test_bacc - e.test_bacc)}")
    n = q[q.design == "pca_n4_B1"]
    a, c = (n[n.landmarks == x].set_index(K).sort_index() for x in ("full", "proj"))
    L.append(f"  every PCA circuit, exact / projected: {times(a.cost / c.cost)}")
    L.append("  by N (one test point for nine training points): " + ", ".join(
        "%d: %.0f" % (N, 2 * (12 * N * (N - 1) / 2 + N / 9 * N) / (3 * (12 * N + N / 9))) for N in (100, 200, 450, 1000, 2000, 5000)))
    L += ["", "WHAT WAS SELECTED"]
    for r in ("q_best", "q_knee", "f_knee", "q_exact", "cz_q_knee"):
        t = S[r]
        L.append(f"  {r}: no CZ gates {t.nocz.mean():.0%}, projected {(t.landmarks == 'proj').mean():.0%}, one block {(t.B == 1).mean():.0%}, "
                 f"PCA {(t.method == 'pca').mean():.0%}, qubits 4/8/12 " + "/".join(f"{(t.n == n).mean():.0%}" for n in CAPS))
        L.append("     classical closed form (projected, and one block or no CZ gates): "
                 f"{((t.landmarks == 'proj') & ((t.B == 1) | t.nocz)).mean():.0%}; product state (no CZ gates) or closed form: "
                 f"{(t.nocz | ((t.landmarks == 'proj') & (t.B == 1))).mean():.0%}")
        L.append("     " + ", ".join(f"{k} x{v}" for k, v in (t.design + "|" + t.landmarks).value_counts().head(6).items()))
    L.append("  q_knee without CZ gates, by dataset: " + ", ".join(f"{k} {v:.0%}" for k, v in S["q_knee"].nocz.groupby(level=0).mean().items()))
    same = lambda a, c: ((S[a].design + S[a].landmarks) == (S[c].design + S[c].landmarks)).mean()
    L.append(f"  q_knee is q_best in {same('q_knee', 'q_best'):.0%} of splits; candidates per split, quantum: "
             + ", ".join(f"{k} {v}" for k, v in (q.assign(d=q.design + q.landmarks).groupby('dataset').d.nunique()).items()))
    rb = cells[cells.family == "rbf"]
    L.append("  candidates per split, RBF: " + ", ".join(f"{k} {v}" for k, v in (rb.assign(d=rb.design + rb.landmarks.astype(str)).groupby('dataset').d.nunique()).items()))
    L.append("  tuned s, median and quartiles: " + "; ".join("%s %g [%g, %g]" % (r, *S[r].s_star.quantile([.5, .25, .75])) for r in ("q_knee", "q_best", "fixed")))
    L.append("  one gate-count check: q_knee and q_best within 0.01 on the test part, mean per dataset: "
             f"{(((b['q_knee'] - b['q_best']).groupby(level=0).mean()) >= -.01).mean():.0%} of datasets")
    tot, tc = q.groupby(K).cost.sum(), q[~q.nocz].groupby(K).cost_2q.sum()
    L += ["", "COST OF THE SEARCH (all gates, median over splits)",
          f"  search / selected design {(tot / S['q_knee'].cost).median():.0f}; search / fixed {(tot / S['fixed'].cost).median():.0f}; "
          f"search / best exact design {(tot / S['q_exact'].cost).median():.1f}",
          f"  circuits with CZ only, two-qubit gates: search / selected {(tc / S['cz_q_knee'].cost_2q).median():.0f}",
          f"  successive halving: same design {S['q_sh'].same.mean():.0%}, circuits saved {S['q_sh'].saved.median():.0%}"]
    L += ["", "FIXED RULES (no search; mean inner-CV accuracy; accuracy minus rbf_best; minus q_knee; saving in all gates over q_exact)"]
    for (method, cap, cz), v in F.items():
        v = v.set_index(K).sort_index()
        L.append(f"  {method} up to {cap:2d} qubits, {'CZ' if cz else 'no CZ'}: cv {100 * v.groupby(level=0).cv_bacc.mean().mean():.2f}; {pts(v.test_bacc - b['rbf_best'])}; {pts(v.test_bacc - b['q_knee'])}; {times(S['q_exact'].cost / v.cost)}")
    L.append("  chosen by leave-one-dataset-out: " + ", ".join(f"{k} x{v}" for k, v in pd.Series(["%s %d %s" % (a, c, "CZ" if z else "no CZ") for a, c, z in pick.values()]).value_counts().items()))
    Fn = {k: v for k, v in F.items() if not k[2]}
    L.append("  the same among the rules without CZ gates: " + ", ".join(f"{k} x{v}" for k, v in pd.Series([str(v) for v in leave_one_out(Fn)[0].values()]).value_counts().items()))
    L += ["", "MARGIN EPS (all gates over q_exact; no CZ gates; minus rbf_best)"]
    for e_ in (0, .005, .01, .02, .03):
        t = rules(q, e_)["q_knee"].set_index(K).sort_index()
        L.append(f"  {e_:5.3f}: {times(S['q_exact'].cost / t.cost)}; {t.nocz.mean():.0%}; {pts(t.test_bacc - b['rbf_best'])}")
    L += ["", "PER DATASET, minus rbf_best"]
    for d in m.D14:
        L.append(f"  {d:14s} " + " | ".join("%s %5.1f [%5.1f, %5.1f]" % (r, *(100 * corrected((b[r] - b["rbf_best"]).loc[d].values, 1.0, 1 / 9)[x] for x in ("mean", "lo", "hi"))) for r in ("q_best", "q_knee", "fixed")))
    (OUT / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ------------------------------------------------------------------------------------------------ positive control
def do_control():
    """The rules above on the engineered labels; fidelity cells from results_leakfix/control_*, projected from results_projected."""
    L, kept = ["POSITIVE CONTROL, search with and without CZ gates (points)"], []
    for kind in ("teacher", "huang"):
        fid = pd.read_csv(f"results_leakfix/control_{kind}/pc_cells.csv", low_memory=False)
        cells = pd.concat([fid, pd.read_csv(RP / f"control_{kind}" / "cells.csv", low_memory=False)], ignore_index=True)
        ref = pd.read_csv(RP / f"control_{kind}_joint" / "pc_selected.csv")
        ref = ref[ref.rule.isin(["rbf_best", "oracle"])]
        for lab, c in cells.groupby("label"):
            q = quantum(c)
            pub = pd.read_csv(PUB / f"control_{kind}" / "pc_cells.csv", low_memory=False)
            pub = pub[(pub.label == lab) & (pub.family == "q")].set_index(K + ["design", "landmarks"])
            # refit cost of PLS circuits (Eq. 8): the published ratio of each split and construction, same for every PLS design
            pls = q.method.eq("pls") & q.landmarks.ne("proj")
            base = q[pls].design.str.replace("_nocz", "")
            f = pub.loc[list(zip(q[pls].dataset, q[pls]["resample"], base, q[pls].landmarks))]
            for col in ("cost", "cost_2q", "circuits"):
                q[col] = q[col].astype(float)
            r = f.circuits.values / q.loc[pls, "circuits"].values
            for col in ("cost", "cost_2q", "circuits"):
                q.loc[pls, col] *= r
            S = {k: v for k, v in rules(q).items() if k in ("q_best", "q_knee", "f_best")}
            S["fixed"] = fixed_rules(q)["pca", 12, False]
            S.update({r_: ref[(ref.label == lab) & (ref.rule == r_)] for r_ in ("rbf_best", "oracle")})
            b = {k: v.set_index(K).test_bacc.sort_index() for k, v in S.items()}
            L += ["", f"{kind} {lab}: no CZ gates {S['q_knee'].nocz.mean():.0%} (q_knee), {S['q_best'].nocz.mean():.0%} (q_best); "
                      f"projected {(S['q_knee'].landmarks == 'proj').mean():.0%}"]
            L += [f"  {x:8s} - {y:8s} {pts(b[x] - b[y])}" for x, y in (("oracle", "rbf_best"), ("q_best", "rbf_best"), ("q_knee", "rbf_best"),
                  ("fixed", "rbf_best"), ("fixed", "q_best"))]
            kept += [v.assign(rule=k, kind=kind) for k, v in S.items()]
    pd.concat(kept).to_csv(OUT / "control_selected.csv", index=False)
    (OUT / "control_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def features_split(lab, name, ri, Z, y, tr, te):
    """Every kernel construction on the features Z that define the labels; n and B are those of the labelling circuit."""
    import pareto_control as pc
    from qkcommon import fidelity_gram
    from reupload_scaling_study import reupload_states
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.svm import SVC
    X, ytr, yte, N, seed = np.vstack([Z[tr], Z[te]]), y[tr], y[te], len(tr), BASE_SEED + ri
    _, n, B = pc.LABELS[lab]
    sl = pc.S_LABEL[lab]
    rows, rng = [], np.random.default_rng(seed)
    land = {k: np.sort(rng.choice(N, k, replace=False)) for k in ps.LANDMARKS if k < N}

    def add(model, G, cz, circuits, runs):
        cv, s, C = ps.tune(G, ytr, N, seed)
        pred = SVC(kernel="precomputed", C=C).fit(G[s][:N, :N], ytr).predict(G[s][N:, :N])
        g, g2 = m.proj_gates(n, B, cz)
        rows.append(dict(label=lab, dataset=name, resample=ri, model=model, nocz=not cz, cv_bacc=cv, s_star=s, C_star=C,
                         test_bacc=float(balanced_accuracy_score(yte, pred)), cost=runs * circuits * g, cost_2q=runs * circuits * g2))

    for cz in (True, False):
        F = {}
        for s in S_WIDE:
            P = reupload_states(X, s, n, B, cz=cz)
            F[s] = fidelity_gram(P, P)
        if cz:
            add("oracle", {sl: F[sl]}, cz, np.nan, 2)
        add("full", F, cz, ps.n_circuits(N, len(te), "full"), 2)
        for k, l in land.items():
            add(str(k), {s: ps.nystrom_gram(G[:, l], G[np.ix_(l, l)]) for s, G in F.items()}, cz, ps.n_circuits(N, len(te), k), 2)
        add("proj", m.proj_grams(X, N, n, B, cz), cz, m.proj_circuits(N, len(te), False), 1)
    return rows


def do_features():
    import pareto_control as pc
    jobs = []
    for name in pc.DATASETS:
        X, _, _ = load_full(name)
        for lab in ("G41", "G81"):
            Z = pc.global_features(X, lab)
            y, _ = pc.engineered_labels(Z, lab)
            jobs += [(lab, name, ri, Z, y, tr, te) for ri, (tr, te) in enumerate(resamples(y))]
    df = pd.DataFrame(sum(Parallel(-1)(delayed(features_split)(*j) for j in jobs), []))
    df.to_csv(OUT / "features_cells.csv", index=False)
    ref = pd.read_csv(RP / "control_teacher_joint" / "pc_selected.csv")
    L = ["POSITIVE CONTROL ON THE LABELLING FEATURES Z (teacher labels, points)"]
    for lab, d in df.groupby("label"):
        c = d[d.model != "oracle"]
        S = {"q_best": pd.DataFrame([best(g) for _, g in c.groupby(K)]), "q_knee": pd.DataFrame([knee(g) for _, g in c.groupby(K)]),
             "q_best_cz": pd.DataFrame([best(g) for _, g in c[~c.nocz].groupby(K)]),
             "proj": pd.DataFrame([best(g) for _, g in c[c.model == "proj"].groupby(K)]), "oracle": d[d.model == "oracle"]}
        S.update({r: ref[(ref.label == lab) & (ref.rule == r)] for r in ("rbf_best", "rbf_teacher")})
        b = {k: v.set_index(K).test_bacc.sort_index() for k, v in S.items()}
        old = ref[(ref.label == lab) & (ref.rule == "oracle")].set_index(K).test_bacc.sort_index()
        L += ["", f"{lab}: oracle reproduces the published cells to {(old - b['oracle']).abs().max():.1e}; q_best without CZ gates {S['q_best'].nocz.mean():.0%}, q_knee {S['q_knee'].nocz.mean():.0%}"]
        L += [f"  {x:9s} - {y:11s} {pts(b[x] - b[y])}" for x, y in (("oracle", "rbf_best"), ("oracle", "rbf_teacher"), ("q_best", "rbf_best"), ("q_best", "rbf_teacher"),
              ("q_best", "oracle"), ("q_best_cz", "oracle"), ("q_knee", "rbf_best"), ("q_knee", "oracle"), ("proj", "oracle"), ("proj", "rbf_best"))]
        L.append(f"  share of the oracle's advantage over rbf_best: q_best {(b['q_best'] - b['rbf_best']).mean() / (b['oracle'] - b['rbf_best']).mean():.0%}, "
                 f"q_knee {(b['q_knee'] - b['rbf_best']).mean() / (b['oracle'] - b['rbf_best']).mean():.0%}")
    (OUT / "features_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ------------------------------------------------------------------------------------------------ shots
SHOT_RULES = ("fixed", "q_knee", "q_best", "fixed_cz", "f_knee", "q_exact")


def splits(names):
    for name in names:
        X, y, _ = load_full(name)
        for ri, (tr, te) in enumerate(resamples(y, folds=10, repeats=2)):
            yield name, ri, X[tr], X[te], y[tr], y[te]


def do_shots():
    sel = pd.read_csv(OUT / "selected.csv", low_memory=False)
    sel["k"] = sel.k.astype(float)
    row = {(r["rule"], r["dataset"], r["resample"]): r for _, r in sel[sel.rule.isin(SHOT_RULES)].iterrows()}
    jobs = [(*j, {r: row[r, j[0], j[1]] for r in SHOT_RULES}) for j in splits(m.D14)]
    df = pd.DataFrame(sum(Parallel(-1)(delayed(m.shots_split)(*j) for j in jobs), []))
    df.to_csv(OUT / "shots_cells.csv", index=False)
    ex = df[df.shots == 0]
    rbf = sel[sel.rule == "rbf_best"].set_index(K).test_bacc
    L = [f"FINITE SHOTS; exact cells that differ from the search: {(abs(ex.test_bacc - ex.stored_bacc) > 1e-9).mean():.1%}",
         "sampled minus own exact kernel; then minus RBF (points)"]
    for r in SHOT_RULES:
        t = df[df.rule == r].pivot_table(index=K, columns="shots", values="test_bacc")
        ok = {}
        for s in m.SHOTS_P:
            v = pooled(t[s] - t[0])
            ok[s] = v[1] > -100 * m.MARGIN
            L.append(f"  {r:8s} {s:6d}: {pts(t[s] - t[0])} | {pts(t[s] - rbf)}")
        need = next((s for s in m.SHOTS_P if all(ok[u] for u in m.SHOTS_P if u >= s)), None)
        c = ex[ex.rule == r].set_index(K)
        gm = np.exp(np.log(c.cost).groupby(level="dataset").mean().mean())
        L.append(f"  {r}: loss within the margin from {need} shots; all gates per shot {gm:.3g}" + (f"; gate executions {gm * need:.3g}" if need else ""))
    (OUT / "shots_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ------------------------------------------------------------------------------------------------ device noise
def templates(be, n, B, cz, first):
    """projected_search.basis_templates on the physical qubits first, first + 1, ..."""
    from pareto_device import reupload_template
    from qiskit import transpile
    out = {}
    for b in "XYZ":
        qc, a = reupload_template(n, B, "a", cz)
        if b == "Y":
            qc.sdg(range(n))
        if b != "Z":
            qc.h(range(n))
        qc.measure_all()
        out[b] = (transpile(qc, backend=be, optimization_level=3, seed_transpiler=0, initial_layout=list(range(first, first + n))), a)
    return out


def device_split(name, ri, Xtr, Xte, ytr_f, yte_f, rows_, backends, control):
    """projected_search.device_split for projected designs, extended to 12 qubits without CZ gates.  These circuits never couple
    two qubits and every error of the noise models acts on one qubit, so four qubits at a time are simulated exactly."""
    import noisy_control as nc
    import qiskit_ibm_runtime.fake_provider as fp
    from foldtune import tune_infold_subset
    from pareto_device import score
    from pls_reupload_study import reduce
    from qiskit_aer import AerSimulator
    from shots_device_study import _subset, exp_z, run_counts, twoq
    seed = BASE_SEED + ri
    pick = nc.subset if control else _subset
    itr, ite = pick(ytr_f, 40, seed), pick(yte_f, 20, seed)
    ytr, yte, ntr = ytr_f[itr], yte_f[ite], len(itr)
    out, done = [], {}
    for rule, r in rows_.items():
        n, B, k, cz = int(r.n), int(r.B), int(r.k), not bool(r.nocz)
        if str(r.landmarks) != "proj" or (n > 8 and cz):
            out.append(dict(dataset=name, resample=ri, rule=rule, design=r.design, backend="skipped"))
            continue
        if r.design not in done:
            a, b = reduce(r.method, Xtr, Xte, ytr_f, k, seed)
            X = np.vstack([a[itr], b[ite]])
            if r.method == "pls":
                _, s, C = tune_infold_subset(lambda Xa, Xb, ya: reduce("pls", Xa, Xb, ya, k, seed),
                                             lambda F: m.proj_grams(F, len(F), n, B, cz), Xtr, ytr_f, itr, seed)
            else:
                _, s, C = ps.tune(m.proj_grams(X, ntr, n, B, cz), ytr, ntr, seed)
            F = m.coords(X, s, n, B, cz)
            gam = m.projected_gamma(F[:ntr])
            sc = lambda Q: score(m._gauss(Q[:ntr], gam), m._gauss(Q[ntr:], gam, Q[:ntr]), C, ytr, yte)[0]
            ideal, shot, res = sc(F), sc(m.sample_coords(F, 1000, np.random.default_rng([seed, 72]))), []
            for bn in backends:
                be = getattr(fp, bn)()
                sim = AerSimulator.from_backend(be, method="density_matrix")
                sim.set_options(max_parallel_threads=1)
                Fh, g2 = np.zeros((len(X), n, 3)), 0
                for first in (range(0, n, 4) if not cz else [0]):
                    w = 4 if not cz else n
                    part = [i for b_ in range(B) for h in (0, n) for i in range(2 * n * b_ + h + first, 2 * n * b_ + h + first + w)]
                    for i_b, (T, par) in enumerate(templates(be, w, B, cz, first).values()):
                        cn = run_counts(sim, [T.assign_parameters(dict(zip(par, s * x[part]))) for x in X], 1000, seed + 7 * i_b + 1000 * first)
                        Fh[:, first:first + w, i_b] = [exp_z(c, 1000, w) for c in cn]
                        g2 = max(g2, twoq(T))
                res.append(dict(backend=bn, s_star=s, C_star=C, bacc_ideal=ideal, bacc_shotonly=shot,
                                bacc_device=sc(Fh.reshape(len(X), -1)), twoq_per_circuit=g2, circuits=3 * len(X)))
            done[r.design] = res
        out += [dict(dataset=name, resample=ri, rule=rule, design=r.design, **x) for x in done[r.design]]
    return out


def do_device():
    import noisy_control as nc
    import pareto_device as pdv
    from pareto_control import engineered_labels, global_features
    sel = pd.read_csv(OUT / "selected.csv", low_memory=False)
    ctl = pd.read_csv(OUT / "control_selected.csv", low_memory=False)
    jobs, tag = [], []
    for control, names, back, t in ((False, pdv.DATASETS, pdv.BACKENDS, sel),
                                    (True, nc.DATASETS, nc.BACKENDS, ctl[(ctl.kind == "teacher") & (ctl.label == nc.LABEL)])):
        t = t[t.rule.isin(["q_knee", "fixed"])].set_index(["rule"] + K)
        for name in names:
            X, y, _ = load_full(name)
            y = engineered_labels(global_features(X, nc.LABEL), nc.LABEL)[0] if control else y
            for ri, (tr, te) in enumerate(resamples(y, folds=10, repeats=2)[:10]):
                jobs.append((name, ri, X[tr], X[te], y[tr], y[te], {r: t.loc[(r, name, ri)] for r in ("q_knee", "fixed")}, back, control))
                tag.append("control" if control else "natural")
    res = Parallel(-1, verbose=5)(delayed(device_split)(*j) for j in jobs)
    df = pd.DataFrame([dict(labels=t, **r) for t, rows in zip(tag, res) for r in rows])
    df.to_csv(OUT / "device_cells.csv", index=False)
    L = ["DEVICE NOISE MODELS (stored calibration snapshots, not hardware); 40 training and 20 test points, 1000 shots; points",
         "fidelity rows: published cells of the search over circuits with CZ gates"]
    for lab, folder, pub, names in (("natural", "device", PUB / "device" / "pd_cells.csv", ("angle_pca4", "best_exact", "knee_nys")),
                                    ("control", "noisy_teacher", PUB / "noisy_teacher" / "nc_cells.csv", ("oracle", "knee_exact", "knee_nys"))):
        new = df[(df.labels == lab) & (df.backend != "skipped")]
        rbf = pd.read_csv(RP / folder / "device_cells.csv")
        rbf = rbf[rbf.rule == "rbf_best"].set_index(K).bacc_ideal.sort_index()
        old = pd.read_csv(pub).rename(columns={"model": "rule"})
        old = old[old.variant == "raw"] if "variant" in old else old
        L += ["", f"{lab}: skipped {(df[df.labels == lab].backend == 'skipped').sum()} cells; two-qubit gates {new.twoq_per_circuit.max()}"]
        for bn in new.backend.unique():
            for src, rs in ((new, ("fixed", "q_knee")), (old, names)):
                for r in rs:
                    d = src[(src.backend == bn) & (src.rule == r)].set_index(K).sort_index()

                    def ci(v):
                        c = corrected(100 * v.dropna().groupby(level="resample").mean().values, 1.0, 0.5)
                        return "%6.1f [%6.1f, %6.1f]" % (c["mean"], c["lo"], c["hi"])
                    L.append(f"  {bn:15s} {r:10s} ideal {100 * d.bacc_ideal.mean():.1f} shots {100 * d.bacc_shotonly.mean():.1f} device {100 * d.bacc_device.mean():.1f} "
                             f"({len(d)}); device-ideal {ci(d.bacc_device - d.bacc_ideal)}; shots-ideal {ci(d.bacc_shotonly - d.bacc_ideal)}; "
                             f"device-shots {ci(d.bacc_device - d.bacc_shotonly)}; device-RBF {ci(d.bacc_device - rbf.reindex(d.index))}")
                    if src is new:
                        for r2 in names[:1] + names[-1:]:
                            o = old[(old.backend == bn) & (old.rule == r2)].set_index(K).bacc_device
                            L.append(f"        minus {r2} {ci(d.bacc_device - o.reindex(d.index))}")
        L.append(f"  RBF {100 * rbf.mean():.1f} ({len(rbf)})")
    (OUT / "device_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def selftest():
    """Eight qubits, two blocks, no CZ gates: groups of four qubits against the closed form (no noise) and against the
    density matrix of the whole register (noise model); differences must be those of 20000 shots."""
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeSherbrooke
    from shots_device_study import exp_z, run_counts
    n, B, S, be = 8, 2, 20000, FakeSherbrooke()
    X = np.random.default_rng(0).uniform(0, np.pi, (6, 2 * n * B))

    def measure(sim, w):
        out = np.zeros((len(X), n, 3))
        for first in range(0, n, w):
            part = [i for b in range(B) for h in (0, n) for i in range(2 * n * b + h + first, 2 * n * b + h + first + w)]
            for i, (T, p) in enumerate(templates(be, w, B, False, first).values()):
                cn = run_counts(sim, [T.assign_parameters(dict(zip(p, 0.5 * x[part]))) for x in X], S, 5 + i + first + 100 * w)
                out[:, first:first + w, i] = [exp_z(c, S, w) for c in cn]
        return out

    ideal = m.coords(X, 0.5, n, B, False).reshape(len(X), n, 3)
    noisy = AerSimulator.from_backend(be, method="density_matrix")
    a, b, c = measure(AerSimulator(), 4), measure(noisy, 4), measure(noisy, n)
    sd = (2 * np.mean(1 - c ** 2) / S) ** 0.5
    ok = abs(a - ideal).max() < 0.035 and abs((b - c).mean()) < 0.003 and (b - c).std() < 1.2 * sd
    print(f"groups against closed form, max {abs(a - ideal).max():.4f}; groups against register under noise: mean {(b - c).mean():.4f}, "
          f"sd {(b - c).std():.4f} (shots alone {sd:.4f}); SELFTEST {'PASSED' if ok else 'FAILED'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    steps = dict(select=do_select, control=do_control, features=do_features, shots=do_shots, device=do_device, selftest=selftest)
    if step not in steps:
        raise SystemExit(__doc__)
    steps[step]()
