"""Figures 1 to 8 and S1 to S3 in the format that IOP Publishing asks for.  Same saved results and same drawing code as
make_figures_v15.py and make_figures_v12.py; no value changes.

  - lettering of at least 8 pt at the printed size (sub- and superscripts are smaller), in a Helvetica-type font
  - panel letters as (a), (b); thousands separated by a thin space, as in the text
  - Fig. S1: one marker for each encoding, so that it can be read without colour
Usage (from the results folder):  python ../code/figures/make_figures_v19.py OUTPUT_FOLDER [Fig1 FigS1 ...]"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import sys
import make_figures_v15 as v
from make_figures_v12 import p, plt, OUT, part
from matplotlib.text import Text

SANS = ["Helvetica", "Arial", "Liberation Sans", "Nimbus Sans"]
FOUND = next(f for f in SANS if f in {e.name for e in __import__("matplotlib.font_manager").font_manager.fontManager.ttflist})
plt.rcParams.update({"font.family": FOUND, "mathtext.fontset": "custom", "mathtext.rm": FOUND, "mathtext.it": FOUND + ":italic",
                     "mathtext.bf": FOUND + ":bold", "mathtext.fallback": "stixsans", "legend.fontsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "axes.labelsize": 8.5})
MIN = 8
ENC_MARK = {"Angle": "o", "IQP": "^", "ZZ": "s", "Amplitude": "D"}


def figure_s1():
    fig = p.figure_d1()
    ax = fig.axes[0]
    for c in ax.containers:
        c.lines[0].set_marker(ENC_MARK[c.get_label().split(",")[0]])
    ax.set_ylim(-10, 2.6)                              # room for the legend below the error bars
    ax.legend(loc="lower right", handletextpad=0.4)
    return fig


def figure4():
    fig = v.figure3()
    fig.set_size_inches(5.35, 3.6)
    fig.subplots_adjust(wspace=1.1)
    return fig


def finish(fig):
    fig.canvas.draw()
    for t in fig.findobj(Text):
        s = t.get_text()
        if s in ("a", "b") and t.get_fontweight() == "bold":
            t.set_text(f"({s})")
        if t.get_fontsize() < MIN:
            t.set_fontsize(MIN)
    for ax in fig.axes:
        lab = [t.get_text() for t in ax.get_xticklabels()]
        if any("," in s for s in lab):
            ax.set_xticks(ax.get_xticks(), [s.replace(",", "\u2009") for s in lab])
    return fig


FIGS = {**v.FIGS, "Fig4": figure4, "FigS1": figure_s1, "FigS2": p.figure_b1, "FigS3": lambda: part(1)}
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("font:", FOUND)
    for name in sys.argv[2:] or FIGS:
        fig = finish(FIGS[name]())
        fig.savefig(OUT / f"{name}.pdf")
        plt.close(fig)
