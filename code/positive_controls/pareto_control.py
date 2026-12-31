"""Positive control for the loading-aware search: if the labels contain a quantum advantage, does the search keep it,
or does its preference for cheap (few-qubit, Nystroem) designs throw it away?

PRE-SPECIFIED DESIGN (written to pc_design.txt at the start of every run, before any result is computed)
------------------------------------------------------------------------------------------------------
Datasets: breast_cancer, ionosphere, sonar, spambase (the four real datasets of the Part-1 positive control; capped at
  500 points).  The search sees the RAW features, as in results_pareto: it must find the reduction too.
Engineered labels (Huang et al. 2021; construction of relabel_study.py): global features Z = standardise, PCA to k
  components, then scaled to [0, pi], fitted once on the whole capped dataset (transductive, as in Part 1).
  K_Q = labelling kernel on Z at its labelling bandwidth s_L (on the shared grid); K_C = RBF with gamma = 1/(k Var Z); both
  trace-normalised; S = sqrt(K_Q), M = S (K_C + 0.01 I)^-1 S, v = top eigenvector, label = 1 if (S v)_i > median.
  Label sets:
    G41   re-uploading G(4, 1), k = 8, common min-max (the search's own scaling), s_L = 4   inside the search space
    G81   re-uploading G(8, 1), k = 16, common min-max, s_L = 4                              inside the search space
    IQP4  IQP fidelity kernel, n = 4, per-component min-max, s_L = 1 (Part 1's labels)      OUTSIDE the search space
  Choice of s_L for G, fixed from label geometry only, before any accuracy result of the full run: at s_L = 1 the
  G labels were nearly reproducible by the RBF (geometric difference g = 2.8 on breast cancer, against 11.0 for the
  IQP labels of Part 1), so no advantage could exist; s_L = 4 is the smallest grid bandwidth >= 1 with g > 10 on
  breast cancer (G41: 15.1, G81: 11.0).
Protocol: exactly results_pareto (pareto_search.evaluate_split and select: nested, 20 resamples, inner 3-fold CV
  scored by balanced accuracy, tie rule QK_TIE, same design space, same RBF search with the same budget).
Added references (inside each training fold):
  oracle    the labelling kernel on the transductive features Z at its s_L, C tuned   (how much advantage exists)
  rbf_ext   best RBF design (exact kernels) with the bandwidth grid extended to s = 64 (Part 1: the RBF optimum can
            lie above the shared grid on engineered labels)
Endpoints (balanced accuracy; pooled over the 4 datasets per resample; corrected resampled t, ratio 1/9):
  E1  oracle - rbf_best          advantage exists if lower 95% bound > 0
  E2  q_best - rbf_best          the search finds the advantage if lower bound > 0
  E3  q_knee - rbf_best          the cheap design keeps it if lower bound > 0     (the key test)
  E4  q_sh - rbf_best            successive halving keeps it
  E5  q_knee - q_best            price of the cost rule (non-inferior if lower bound > -0.02)
  E6  q_best - rbf_ext           E2 against the RBF with the extended grid
  Also: share of resamples in which q_best / q_knee use the labelling structure (n, B) and the exact kernel;
  share of the oracle's gain over rbf_best kept by q_best and q_knee.
Expectation stated in advance: an advantage for the oracle on every label set; for G41 and G81 the search finds part
  of it; open whether the 50-landmark designs keep it; little or none for IQP4 (outside the design space).
Outputs (--out): pc_design.txt, pc_labels.csv, pc_cells.csv, pc_selected.csv, pc_paired.csv, pc_report.txt,
  pc_control.png/.pdf
Usage: python positive_controls/pareto_control.py --selftest | --out results_pareto_control --n-jobs 8 [--quick]
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from datasets_cv import BASE_SEED, DatasetSkip, load_full, resamples
from extended_study import S_WIDE, corrected, psd_sqrt, trace_norm
from pareto_search import DROP_NOCZ, REFIT_COST, refit_cost, is_nocz, NOCZ_ONLY, PARTIAL, RBF_K, METHODS, SUPERVISED, evaluate_split, select, tune
from foldtune import tune_infold
from pls_reupload_study import reduce
from qkcommon import fidelity_gram
from qkcommon import states as qk_states
from reupload_scaling_study import reupload_states

DATASETS = ["breast_cancer", "ionosphere", "sonar", "spambase"]
LABELS = {"G41": ("reupload", 4, 1), "G81": ("reupload", 8, 1), "IQP4": ("iqp", 4, 0)}
import os as _os
LABEL_KIND = _os.environ.get("QK_LABELS", "huang").strip().lower()   # "huang" (original) or "teacher"
if LABEL_KIND not in ("huang", "teacher"):
    raise ValueError(f"QK_LABELS must be 'huang' or 'teacher', got {LABEL_KIND!r}")
S_LABEL = {"G41": 4.0, "G81": 4.0, "IQP4": 1.0} if LABEL_KIND == "huang" else {"G41": 4.0, "G81": 4.0, "IQP4": 4.0}
TEACHER_SEED = {"G41": 1000, "G81": 1001, "IQP4": 1002}
LAM = 0.01
S_EXT = S_WIDE + [16.0, 32.0, 64.0]


# --------------------------------------------------------------------------------------------- labels
def global_features(X, label):
    kind, n, B = LABELS[label]
    k = 2 * n * B if kind == "reupload" else n
    Z = StandardScaler().fit_transform(X)
    Z = Z[:, Z.std(0) > 1e-12]
    Z = PCA(n_components=k, random_state=BASE_SEED).fit_transform(Z)
    if kind == "reupload":                                     # common min-max, as in the search
        lo, hi = Z.min(), Z.max()
        return (Z - lo) * (np.pi / (hi - lo))
    return MinMaxScaler(feature_range=(0.0, np.pi)).fit_transform(Z)


def label_states(Z, label, s):
    kind, n, B = LABELS[label]
    return reupload_states(Z, s, n, B) if kind == "reupload" else qk_states(Z, s, "iqp", n)


def engineered_labels(Z, label):
    P = label_states(Z, label, S_LABEL[label])
    KQ = trace_norm(fidelity_gram(P, P))
    d2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    KC = trace_norm(np.exp(-d2 / (Z.shape[1] * Z.var())))
    S = psd_sqrt(KQ)
    M = S @ np.linalg.solve(KC + LAM * np.eye(len(Z)), S)
    w, V = np.linalg.eigh((M + M.T) / 2)
    g = float(np.sqrt(max(w[-1], 0.0)))          # geometric difference g(K_C || K_Q): a property of the two kernels
    if LABEL_KIND == "teacher":
        # teacher-student labels: a random function in the span of the label kernel, f = K_Q a, a ~ N(0, I) with a
        # fixed seed per label set, thresholded at its median.  The RBF kernel takes no part in the construction.
        a = np.random.default_rng(TEACHER_SEED[label]).standard_normal(len(Z))
        f = fidelity_gram(P, P) @ a
        return (f > np.median(f)).astype(int), g
    f = S @ V[:, -1]
    return (f > np.median(f)).astype(int), g


# --------------------------------------------------------------------------------------------- one resample
def evaluate(label, name, ri, Xtr, Xte, ytr, yte, Ztr, Zte):
    seed = BASE_SEED + ri
    ntr = len(ytr)
    rows = evaluate_split(name, ri, Xtr, Xte, ytr, yte)       # the full loading-aware search (results_pareto)
    for r in rows:
        r["label"] = label

    def add(family, design, G):
        cv, s, C = tune(G, ytr, ntr, seed)
        K = G[s]
        pred = SVC(kernel="precomputed", C=C).fit(K[:ntr, :ntr], ytr).predict(K[ntr:, :ntr])
        rows.append(dict(label=label, dataset=name, resample=ri, family=family, design=design, landmarks="full",
                         cv_bacc=cv, s_star=s, C_star=C, test_acc=float((pred == yte).mean()),
                         test_bacc=float(balanced_accuracy_score(yte, pred)), cost=np.nan))

    if not PARTIAL:                                            # the oracle is unchanged; keep it from the first run
        Z = np.vstack([Ztr, Zte])
        P = label_states(Z, label, S_LABEL[label])
        add("oracle", f"oracle_{label}", {S_LABEL[label]: fidelity_gram(P, P)})
    best = None
    for method in METHODS:                                     # RBF with the extended grid, exact kernels
        for k in RBF_K:
            try:
                a, b = reduce(method, Xtr, Xte, ytr, k, seed)
            except ValueError:
                continue
            X = np.vstack([a, b])

            def ext(F):
                D_ = ((F[:, None, :] - F[None, :, :]) ** 2).sum(-1)
                return {s: np.exp(-s * s * D_) for s in S_EXT}

            G = ext(X)
            if method in SUPERVISED:                           # leak fix: reduction refitted in every inner fold
                cv, s, C = tune_infold(lambda Xa, Xb, ya, k=k: reduce(method, Xa, Xb, ya, k, seed), ext, Xtr, ytr, seed)
            else:
                cv, s, C = tune(G, ytr, ntr, seed)
            if best is None or cv > best[0] + 1e-12:
                best = (cv, G, f"rbf_ext_{method}_k{k}")
    add("rbf_ext", best[2], best[1])
    return rows


def pooled_diff(sel, a, b):
    piv = sel.pivot_table(index=["resample", "dataset"], columns="rule", values="test_bacc")
    d = (piv[a] - piv[b]).dropna().groupby(level="resample").mean()
    return corrected(d.values, 1.0, 1.0 / 9.0)


def report(cells, out, info, elapsed):
    sels = []
    for label, g in cells.groupby("label"):
        s = select(g.drop(columns="label"))
        for fam, rule in (("oracle", "oracle"), ("rbf_ext", "rbf_ext")):
            x = g[g.family == fam][["dataset", "resample", "design", "test_acc", "test_bacc"]].assign(rule=rule)
            s = pd.concat([s, x], ignore_index=True)
        sels.append(s.assign(label=label))
    sel = pd.concat(sels, ignore_index=True)
    sel.to_csv(out / "pc_selected.csv", index=False)
    comps = [("E1", "oracle", "rbf_best"), ("E2", "q_best", "rbf_best"), ("E3", "q_knee", "rbf_best"),
             ("E4", "q_sh", "rbf_best"), ("E5", "q_knee", "q_best"), ("E6", "q_best", "rbf_ext")]
    rows = []
    for label in LABELS:
        s = sel[sel.label == label]
        if s.empty:
            continue
        for e, a, b in comps:
            r = corrected_or_nan(s, a, b)
            rows.append(dict(label=label, endpoint=e, model=a, reference=b, **r,
                             detected=bool(r["lo"] > 0) if e != "E5" else None,
                             noninferior=bool(r["lo"] > -0.02) if e == "E5" else None))
        kind, n, B = LABELS[label]
        for rule in ("q_best", "q_knee"):
            t = s[s.rule == rule]
            struct = t.design.str.extract(r"_n(\d+)_B(\d+)").astype(float)
            rows.append(dict(label=label, endpoint=f"structure share {rule}", model=rule, reference=f"n={n},B={B}",
                             mean=float(((struct[0] == n) & (struct[1] == B)).mean()) if kind == "reupload" else np.nan))
            rows.append(dict(label=label, endpoint=f"exact-kernel share {rule}", model=rule, reference="landmarks=full",
                             mean=float((t.landmarks.astype(str) == "full").mean())))
        piv = s.pivot_table(index=["dataset", "resample"], columns="rule", values="test_bacc").mean()
        gain = piv["oracle"] - piv["rbf_best"]
        for rule in ("q_best", "q_knee"):
            rows.append(dict(label=label, endpoint=f"share of oracle gain kept, {rule}", model=rule,
                             reference="oracle - rbf_best", mean=float((piv[rule] - piv["rbf_best"]) / gain)
                             if abs(gain) > 1e-9 else np.nan))
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "pc_paired.csv", index=False)
    acc = sel.pivot_table(index=["label", "dataset"], columns="rule", values="test_bacc", aggfunc="mean")
    freq = (sel[sel.rule.isin(["q_best", "q_knee"])]
            .assign(choice=lambda t: t.design + " m=" + t.landmarks.astype(str))
            .groupby(["label", "rule", "choice"]).size().rename("times").reset_index()
            .sort_values(["label", "rule", "times"], ascending=[True, True, False]).groupby(["label", "rule"]).head(4))
    with open(out / "pc_report.txt", "w") as f:
        f.write(f"Positive control for the loading-aware search (balanced accuracy). run time {elapsed / 60:.1f} min\n\n")
        f.write("Labels\n" + pd.DataFrame(info).to_string(index=False) + "\n\n")
        f.write("ENDPOINTS (pooled over datasets; corrected t, 95% CI)\n")
        f.write(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n\n")
        f.write("MEAN BALANCED ACCURACY PER LABEL SET, DATASET AND RULE\n" +
                acc.to_string(float_format=lambda v: f"{v:.3f}") + "\n\n")
        f.write("MOST FREQUENT SELECTED DESIGNS\n" + freq.to_string(index=False) + "\n")
    return sel, tab


def corrected_or_nan(s, a, b):
    try:
        r = pooled_diff(s, a, b)
        return dict(mean=r["mean"], lo=r["lo"], hi=r["hi"], p=r["p"])
    except Exception:
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, p=np.nan)


def make_figure(tab, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = tab[tab.endpoint.isin(["E1", "E2", "E3", "E4"])]
    labels = [l for l in LABELS if l in set(t.label)]
    names = {"E1": "Oracle (labelling kernel)", "E2": "Search, best design", "E3": "Search, cheapest within 0.01",
             "E4": "Successive halving"}
    cols = {"E1": "#525252", "E2": "#1f77b4", "E3": "#9ecae1", "E4": "#ff7f0e"}
    fig, ax = plt.subplots(figsize=(6.0, 3.4), dpi=150)
    for i, e in enumerate(["E1", "E2", "E3", "E4"]):
        for j, l in enumerate(labels):
            r = t[(t.label == l) & (t.endpoint == e)]
            if r.empty:
                continue
            r = r.iloc[0]
            x = j + (i - 1.5) * 0.18
            ax.errorbar(x, r["mean"], yerr=[[r["mean"] - r.lo], [r.hi - r["mean"]]], fmt="o", ms=4, color=cols[e],
                        mfc=cols[e] if r.lo > 0 else "white", capsize=2, label=names[e] if j == 0 else None)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels({"G41": "G(4,1) labels\n(in design space)", "G81": "G(8,1) labels\n(in design space)",
                        "IQP4": "IQP labels\n(outside design space)"}.get(l, l) for l in labels)
    ax.tick_params(labelsize=7)
    ax.set_ylabel("Balanced accuracy minus\noptimized RBF (95% CI)", fontsize=8)
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "pc_control.png")
    fig.savefig(out / "pc_control.pdf")
    plt.close(fig)


def selftest():
    ok = True
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 30))
    for label in LABELS:
        Z = global_features(X, label)
        y, g = engineered_labels(Z, label)
        if abs(y.mean() - 0.5) > 0.01 or not np.isfinite(g) or Z.min() < -1e-9 or Z.max() > np.pi + 1e-9:
            ok = False
            print(f"FAIL labels {label}: balance {y.mean():.3f}, g {g}")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_pareto_control")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--csv-dir", default=None)
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--reselect", nargs=2, default=None, metavar=("BASE", "NOCZ"),
                    help="merge pc_cells.csv of BASE (first run) and NOCZ (QK_NOCZ_ONLY run), keep the reductions in "
                         "QK_METHODS, take rbf_ext from NOCZ, select again; no computing")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if a.reselect:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        base = pd.read_csv(Path(a.reselect[0]) / "pc_cells.csv")
        nocz = pd.read_csv(Path(a.reselect[1]) / "pc_cells.csv")
        base = base[base.family != "rbf_ext"]
        cells = pd.concat([base, nocz], ignore_index=True)
        keep = (~cells.family.isin(["q", "rbf"])) | cells.method.isin(METHODS) | (cells.design == "rbf_all")
        cells = cells[keep].drop_duplicates(["label", "dataset", "resample", "family", "design", "landmarks"], keep="last")
        if DROP_NOCZ:
            cells = cells[~cells.design.map(is_nocz)]
        if REFIT_COST:
            cells = refit_cost(cells, keys=("label", "dataset", "resample"))
        cells.to_csv(out / "pc_cells.csv", index=False)
        info = pd.read_csv(Path(a.reselect[0]) / "pc_labels.csv").to_dict("records")
        pd.DataFrame(info).to_csv(out / "pc_labels.csv", index=False)
        sel, tab = report(cells, out, info, 0.0)
        make_figure(tab, out)
        (out / "pc_design.txt").write_text(f"RESELECT from {a.reselect}; reductions kept = {METHODS}; circuits without CZ dropped = {DROP_NOCZ}; PLS refit cost counted = {REFIT_COST}; no new computing\n")
        print(f"reselected -> {out / 'pc_report.txt'}")
        return
    names = a.datasets or (["breast_cancer"] if a.quick else DATASETS)
    labels = a.labels or list(LABELS)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pc_design.txt").write_text(__doc__.split("Outputs")[0] + f"\nRUN: datasets = {names}, labels = {labels}, "
                                       f"quick = {a.quick}, grid = {S_WIDE}, label construction (QK_LABELS) = {LABEL_KIND}, "
                                       f"label bandwidths = {S_LABEL}\n")
    jobs, info = [], []
    for name in names:
        try:
            X, _, _ = load_full(name, cache=a.cache, csv_dir=a.csv_dir)
        except DatasetSkip as e:
            info.append(dict(dataset=name, status=f"skipped: {e}"))
            continue
        for label in labels:
            Z = global_features(X, label)
            y, g = engineered_labels(Z, label)
            info.append(dict(label=label, dataset=name, n=len(y), positive_share=float(y.mean()), g_label=g))
            rs = resamples(y, folds=10, repeats=2)
            if a.quick:
                rs = rs[:2]
            jobs += [(label, name, ri, X[tr], X[te], y[tr], y[te], Z[tr], Z[te]) for ri, (tr, te) in enumerate(rs)]
    pd.DataFrame(info).to_csv(out / "pc_labels.csv", index=False)
    print(f"{len(jobs)} resamples", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(evaluate)(*j) for j in jobs)
    elapsed = time.time() - t0
    cells = pd.DataFrame([r for rows in res for r in rows])
    cells.to_csv(out / "pc_cells.csv", index=False)
    if PARTIAL:
        print(f"partial run only, {len(cells)} rows in {elapsed / 60:.1f} min -> {out / 'pc_cells.csv'} (merge with --reselect)")
        return
    sel, tab = report(cells, out, info, elapsed)
    make_figure(tab, out)
    print(f"done in {elapsed / 60:.1f} min -> {out / 'pc_report.txt'}")


if __name__ == "__main__":
    main()
