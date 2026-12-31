"""Figures 5 and 6 of the paper with projected kernels in the search.

  fig_pareto_projected.pdf : accuracy against loading cost (results_projected/joint)
  fig_noise_projected.pdf  : (a) accuracy against shots (results_projected/shots),
                             (b) entangling layouts under device noise (results_onestudy/gdevice, unchanged; next to results_projected)

Usage (from the code folder):  python figures/earlier/make_figures_projected.py [output_folder] [results_projected folder]
Reads only; writes only the two PDF files and PNG copies into the output folder.
"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[2])); import folders  # finds the scripts in the other folders
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from extended_study import corrected

HERE = Path(__file__).resolve().parents[2]          # the folder code/
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "figures_projected"
RP = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "results_projected"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 400})
ORANGE, DARK, PURPLE, GREY = "#C25E00", "#1F3A5F", "#7A5195", "#6B6B6B"


def figure5():
    ps = pd.read_csv(RP / "joint" / "ps_cells.csv", low_memory=False)
    sel = pd.read_csv(RP / "joint" / "ps_selected.csv")
    q = ps[ps.family == "q"].copy()
    q["landmarks"] = q.landmarks.astype(str)
    q["key"] = q.design + "|" + q.landmarks
    cnt = q.groupby("dataset").key.nunique()
    full = cnt[cnt == cnt.max()].index
    d0 = ps[ps.family == "q_default"].set_index(["dataset", "resample"])[["test_bacc", "cost"]]

    def rel(t):
        t = t[t.dataset.isin(full)].merge(d0.reset_index(), on=["dataset", "resample"], suffixes=("", "_def"))
        with np.errstate(divide="ignore"):
            return t.assign(dB=100 * (t.test_bacc - t.test_bacc_def), lr=np.log10(t.cost / t.cost_def))
    P = rel(q).groupby(["key", "n", "landmarks"])[["dB", "lr"]].mean().reset_index()
    P["ratio"] = 10 ** P.lr
    R = rel(sel).groupby("rule")[["dB", "lr"]].mean()
    kind = np.where(P.landmarks == "proj", "projected", np.where(P.landmarks == "full", "exact", "nys"))
    cols = {4: "#8F8F8F", 8: "#5E7FA8", 12: DARK}
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    for k, mk, lab in (("projected", "^", "projected"), ("nys", "o", "Nyström"), ("exact", "s", "exact")):
        for n in (4, 8, 12):
            d = P[(P.n == n) & (kind == k)]
            ax.scatter(d.ratio, d.dB, s=26 if k == "projected" else 20, marker=mk, facecolor="white" if k == "exact" else cols[n],
                       edgecolor=cols[n], lw=1, zorder=3, label=f"{n} qubits, {lab}")
    front, best = [], -1e9
    for _, r in P.sort_values(["ratio", "dB"], ascending=[True, False]).iterrows():
        if r.dB > best:
            front.append(r); best = r.dB
    F = pd.DataFrame(front)
    ax.step(F.ratio, F.dB, where="post", color=ORANGE, lw=1.2, zorder=2)
    ax.axhline(R.loc["rbf_best", "dB"], color=GREY, ls="--", lw=0.9, zorder=1)
    ax.text(70, R.loc["rbf_best", "dB"] + 0.08, "searched RBF kernel (no quantum cost)", color=GREY, fontsize=7, ha="right", va="bottom")
    ax.scatter([1], [0], marker="X", s=45, color="black", zorder=4)
    ax.annotate("default design", (1, 0), (1.25, 0), fontsize=7, va="center")
    for rule, mk, col, lab, xy, ha in (
            ("q_knee", "D", ORANGE, "minimum-cost\n$\\varepsilon$-optimal", (0.03, 4.55), "left"),
            ("q_best", "*", ORANGE, "maximum accuracy", (1.55, 4.62), "left"),
            ("f_knee", "D", "white", "$\\varepsilon$-optimal,\nfidelity only", (0.75, 3.45), "left")):
        x, y = 10 ** R.loc[rule, "lr"], R.loc[rule, "dB"]
        ax.scatter([x], [y], marker=mk, s=85 if mk == "*" else 34, color=col, edgecolor="black", lw=0.7, zorder=5)
        ax.annotate(lab, (x, y), xy, fontsize=7, va="center", ha=ha,
                    arrowprops=None if rule == "q_best" else dict(arrowstyle="-", lw=0.6, color="#444444", shrinkB=4))
        print(rule, "x%.3f" % x, "%.2f" % y)
    print("RBF %.2f" % R.loc["rbf_best", "dB"], "datasets", len(full), "settings", len(P), "front", F[["key", "ratio", "dB"]].round(2).values.tolist())
    ax.set_xscale("log")
    t = [0.05, 0.2, 1, 5, 20, 50]
    ax.set_xticks(t); ax.set_xticklabels([f"{v:g}×" for v in t]); ax.minorticks_off()
    ax.set_xlabel("Loading cost relative to the default design (gate executions)")
    ax.set_ylabel("Balanced accuracy gain over\nthe default design (points)")
    ax.set_xlim(0.025, 80)
    ax.set_ylim(min(-0.6, P.dB.min() - 0.3), 5.7)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=7, handletextpad=0.2, columnspacing=1.2)
    return fig


def figure6():
    s = pd.read_csv(RP / "shots" / "shots_cells.csv")
    s = s[s.shots >= 1000]
    grid = [1000, 2000, 5000, 10000, 20000, 50000]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.0, 2.6), gridspec_kw=dict(wspace=0.55))
    for r, lab, c, m, ls, fx in (("q_knee", "$\\varepsilon$-optimal", ORANGE, "o", "-", 0.95),
                                 ("q_best", "maximum accuracy", PURPLE, "D", "-.", 1.0),
                                 ("f_knee", "$\\varepsilon$-optimal, fidelity only", "#4C8C4A", "^", ":", 1.05),
                                 ("q_exact", "best exact fidelity", DARK, "s", "--", 1.1)):
        per = s[s.rule == r].groupby(["shots", "resample"]).test_bacc.mean().mul(100)
        y, e = [], []
        for g in grid:
            z = corrected(per.loc[g].values, 1.0, 1 / 9)
            y.append(z["mean"]); e.append(z["mean"] - z["lo"])
        a.errorbar(np.array(grid) * fx, y, yerr=e, color=c, marker=m, ms=3.5, lw=1.1, ls=ls, elinewidth=0.6, capsize=0, label=lab)
    a.set_xscale("log"); a.set_xticks([1000, 10000, 50000]); a.set_xticklabels(["1k", "10k", "50k"]); a.minorticks_off()
    a.set_xlabel("Shots per circuit"); a.set_ylabel("Balanced accuracy (%)")
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), fontsize=7)
    gd = pd.read_csv(RP.resolve().parent / "results_onestudy" / "gdevice" / "gd_cells.csv")
    gd["loss"] = 100 * (gd.bacc_device - gd.bacc_ideal)
    rng = np.random.default_rng(0)
    for be, c, m, nm in (("FakeFez", "#2E6DA4", "o", "ibm_fez"), ("FakeSherbrooke", "#B3541E", "^", "ibm_sherbrooke")):
        d = gd[gd.backend == be]
        b.scatter(d.twoq_routed + rng.uniform(-6, 6, len(d)), d.loss, s=6, color=c, alpha=0.25, marker=m, lw=0, zorder=1)
        g = d.groupby("graph").agg(g=("twoq_routed", "mean"), l=("loss", "mean")).loc[["none", "chain", "corr_top", "full"]]
        b.plot(g.g, g.l, color=c, marker=m, ms=5, lw=1.2, zorder=3, label=nm)
    b.axhline(0, color="#BBBBBB", lw=0.7, zorder=0)
    b.set_xlim(-25, 470); b.set_ylim(-75, 15)
    top = b.secondary_xaxis("top"); top.set_xticks([0, 54, 130, 427])
    top.set_xticklabels(["none", "chain", "corr.", "all"], fontsize=7, rotation=55, ha="left", rotation_mode="anchor")
    top.tick_params(length=2)
    b.set_xlabel("Compiled two-qubit gates\nper circuit"); b.set_ylabel("Change in balanced\naccuracy (points)")
    b.legend(loc="upper center", bbox_to_anchor=(0.45, -0.34), fontsize=7)
    for x, l in ((a, "a"), (b, "b")):
        x.text(-0.2, 1.05, l, transform=x.transAxes, fontweight="bold", fontsize=10, va="bottom")
    return fig


if __name__ == "__main__":
    for name, fn in (("fig_pareto_projected", figure5), ("fig_noise_projected", figure6)):
        fig = fn()
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"{name}.{ext}")
        print("written:", OUT / f"{name}.pdf")
