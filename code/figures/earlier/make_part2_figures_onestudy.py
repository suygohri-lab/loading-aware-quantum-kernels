"""Draw the two Part 2 figures of the paper from the result files.

  fig_pareto.pdf : accuracy against loading cost of the searched designs (results_pareto)
  fig_noise.pdf  : (a) accuracy against shots (results_pareto_shots),
                   (b) accuracy lost to device noise against compiled two-qubit gates (results_graph_device)

Usage (from the code folder):  python figures/earlier/make_part2_figures.py [output_folder]
"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[2])); import folders  # finds the scripts in the other folders
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[2]          # the folder code/
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "figures_part2"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.dpi": 400})

# ------------------------------------------------------------------ Pareto front
ps = pd.read_csv(HERE / "results_pareto" / "ps_cells.csv")
sel = pd.read_csv(HERE / "results_pareto" / "ps_selected.csv")
q = ps[ps.family == "q"].copy()
q["key"] = q.design + "|" + q.landmarks.astype(str)
cnt = q.groupby("dataset").key.nunique()
full = cnt[cnt == cnt.max()].index.tolist()          # datasets on which every setting ran
d0 = ps[ps.family == "q_default"].set_index(["dataset", "resample"])[["test_bacc", "cost"]]
qq = q[q.dataset.isin(full)].join(d0, on=["dataset", "resample"], rsuffix="_def")
qq["dB"] = 100 * (qq.test_bacc - qq.test_bacc_def)
qq["lr"] = np.log10(qq.cost / qq.cost_def)
P = qq.groupby(["key", "n", "landmarks"]).agg(dB=("dB", "mean"), lr=("lr", "mean")).reset_index()
P["ratio"] = 10 ** P.lr
s = sel[sel.dataset.isin(full)].join(d0, on=["dataset", "resample"], rsuffix="_def")
s["dB"] = 100 * (s.test_bacc - s.test_bacc_def)
with np.errstate(divide="ignore"):
    s["lr"] = np.log10(s.cost / s.cost_def)
R = s.groupby("rule")[["dB", "lr"]].mean()

cols = {4: "#9C9C9C", 8: "#5E7FA8", 12: "#1F3A5F"}
fig, ax = plt.subplots(figsize=(5.15, 3.1))
for n in (4, 8, 12):
    for ex in (False, True):
        d = P[(P.n == n) & ((P.landmarks == "full") == ex)]
        ax.scatter(d.ratio, d.dB, s=22, marker="s" if ex else "o", facecolor="white" if ex else cols[n],
                   edgecolor=cols[n], lw=1, zorder=3, label=f"{n} qubits, {'exact kernel' if ex else 'Nyström'}")
order = P.sort_values(["ratio", "dB"], ascending=[True, False])
front, best = [], -1e9
for _, r in order.iterrows():
    if r.dB > best:
        front.append(r)
        best = r.dB
F = pd.DataFrame(front)
ax.step(F.ratio, F.dB, where="post", color="#C25E00", lw=1.2, zorder=2)
ax.text(1.32, 0.55, "Pareto front of fixed designs", color="#A34F00", fontsize=7, va="top")
ax.axhline(R.loc["rbf_best", "dB"], color="#6B6B6B", ls="--", lw=0.9, zorder=1)
ax.text(25, R.loc["rbf_best", "dB"] + 0.07, "searched RBF kernel (no quantum cost)", color="#6B6B6B",
        fontsize=7, ha="right", va="bottom")
ax.scatter([1], [0], marker="X", s=45, color="black", zorder=4)
ax.annotate("default design", (1, 0), (1.12, -0.32), fontsize=7)
for rule, mk, lab, xy in [("q_best", "*", "maximum-accuracy design", (0.84, 3.3)),
                          ("q_knee", "D", "minimum-cost\n$\\varepsilon$-optimal design", (0.84, 1.72))]:
    x, y = 10 ** R.loc[rule, "lr"], R.loc[rule, "dB"]
    ax.scatter([x], [y], marker=mk, s=80 if mk == "*" else 34, color="#C25E00", edgecolor="black", lw=0.6, zorder=5)
    ax.annotate(lab, (x, y), xy, fontsize=7, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#444444", shrinkB=4))
ax.set_xscale("log")
ax.set_xticks([1, 2, 5, 10, 20])
ax.set_xticklabels(["1×", "2×", "5×", "10×", "20×"])
ax.set_xlabel("Loading cost relative to the default design (gate executions)")
ax.set_ylabel("Balanced accuracy gain over\nthe default design (points)")
ax.set_ylim(-1.0, 3.6)
ax.set_xlim(0.8, 26)
ax.legend(loc="lower right", ncol=3, fontsize=7, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.2)
ax.set_title("A low-cost design reaches the accuracy of the costlier designs", loc="left")
fig.savefig(OUT / "fig_pareto.pdf")
plt.close(fig)

# ------------------------------------------------------------------ shots and device noise
fs = pd.read_csv(HERE / "results_pareto_shots" / "fs_cells.csv")
f = fs[fs.rule.isin(["q_knee", "q_exact", "q_default"]) & fs.variant.isin(["exact", "plain"])]
S = f.groupby(["rule", "shots"]).test_bacc.mean().mul(100).unstack(0)
gd = pd.read_csv(HERE / "results_onestudy" / "gdevice" / "gd_cells.csv")
gd["loss"] = 100 * (gd.bacc_device - gd.bacc_ideal)

fig, (a, b) = plt.subplots(1, 2, figsize=(5.15, 2.6), gridspec_kw=dict(wspace=0.62))
xs = S.index[S.index > 0]
for r, lab, c, m, ls, dy in [("q_knee", "$\\varepsilon$-optimal", "#C25E00", "o", "-", 0.6),
                              ("q_exact", "best exact", "#1F3A5F", "s", "--", -0.5),
                              ("q_default", "default", "#6B6B6B", "^", ":", 0)]:
    a.plot(xs, S.loc[xs, r], color=c, marker=m, ms=4, lw=1.2, ls=ls)
    a.text(62000, S.loc[50000, r] + dy, lab, color=c, fontsize=7, va="center")
a.set_xscale("log")
a.set_xticks([1000, 10000, 50000])
a.set_xticklabels(["1k", "10k", "50k"])
a.set_xlim(800, 2.6e5)
a.set_ylim(78, 90)
a.set_xlabel("Shots per circuit")
a.set_ylabel("Balanced accuracy (%)")
col = {"FakeFez": "#2E6DA4", "FakeSherbrooke": "#B3541E"}
mk = {"FakeFez": "o", "FakeSherbrooke": "^"}
nm = {"FakeFez": "ibm_fez", "FakeSherbrooke": "ibm_sherbrooke"}
rng = np.random.default_rng(0)
for be in ("FakeFez", "FakeSherbrooke"):
    d = gd[gd.backend == be]
    b.scatter(d.twoq_routed + rng.uniform(-6, 6, len(d)), d.loss, s=6, color=col[be], alpha=0.25,
              marker=mk[be], lw=0, zorder=1)
    m = d.groupby("graph").agg(g=("twoq_routed", "mean"), l=("loss", "mean")).loc[["none", "chain", "corr_top", "full"]]
    b.plot(m.g, m.l, color=col[be], marker=mk[be], ms=5, lw=1.2, zorder=3)
    if be == "FakeFez":
        b.text(m.g.iloc[-1], m.l.iloc[-1] + 9, nm[be], color=col[be], fontsize=7, ha="center", va="bottom")
    else:
        b.text(m.g.iloc[-1] - 10, m.l.iloc[-1] - 8, nm[be], color=col[be], fontsize=7, ha="right", va="center")
b.axhline(0, color="#BBBBBB", lw=0.7, zorder=0)
b.set_xlim(-25, 470)
b.set_ylim(-75, 15)
top = b.secondary_xaxis("top")
top.set_xticks([0, 54, 130, 427])
top.set_xticklabels(["none", "chain", "corr.", "all"], fontsize=7, rotation=55, ha="left", rotation_mode="anchor")
top.tick_params(length=2)
b.set_xlabel("Two-qubit gates per circuit (compiled)")
b.set_ylabel("Accuracy lost to noise (points)")
for ax_, letter in ((a, "a"), (b, "b")):
    ax_.text(-0.18, 1.04, letter, transform=ax_.transAxes, fontweight="bold", fontsize=10, va="bottom")
fig.savefig(OUT / "fig_noise.pdf")
plt.close(fig)
print("written:", OUT / "fig_pareto.pdf", OUT / "fig_noise.pdf")
