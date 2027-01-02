"""PNG-only equivalent of scripts/plot_grpo_dtv_storyline_diagnostics.py."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

OUT = Path(__file__).resolve().parent / "results"
W, H = 5.9, 5.2
BLUE, ORANGE, RED, GRAY = "#1F5AA6", "#F28E2B", "#D62728", "#4D4D4D"
# Shared by the three standalone 4 x 4 GRPO panels.
GRPO_GRID = dict(color="#DCDCDC", linewidth=.7, alpha=.38)
STYLES = {
    "Vanilla": (BLUE, "#BDD7F7", "-"),
    "DTV": (ORANGE, "#FAD7A0", "-"),
    "DTV-Loo": (RED, "#F5B5B5", "-"),
    "Random": (GRAY, "#C7C7C7", "--"),
}
RATES = np.linspace(0, .5, 21)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 24, "axes.labelsize": 26,
    "axes.titlesize": 24, "xtick.labelsize": 24, "ytick.labelsize": 24,
    "legend.fontsize": 20, "axes.linewidth": 1, "figure.dpi": 300,
})


def axes(fig, index, rows, cols):
    row, col = divmod(index, cols)
    ax = fig.add_axes([(col+.18)/cols, (rows-row-1+.20)/rows, .78/cols, .76/rows])
    ax.tick_params(direction="out", length=3, width=.8)
    ax.xaxis.labelpad = 10
    ax.set_box_aspect(.90)
    ax.set_axisbelow(True)
    ax.grid(True, alpha=.20, linewidth=.7)
    for spine in ax.spines.values():
        spine.set_linewidth(.9)
    return ax


def curve(ax, values, ylabel, xlabel="Noise rate (%)", ci=None, legend=None,
          limits=None, ticks=None):
    """Values and optional half intervals have shape [noise, method]."""
    for k, (name, (color, fill, ls)) in enumerate(STYLES.items()):
        y = values[:, k]
        if ci is not None:
            ax.fill_between(RATES*100, y-ci[:, k], y+ci[:, k],
                            color=fill, alpha=.4, lw=0)
        ax.plot(RATES*100, y, color=color, ls=ls, lw=1, label=name,
                zorder=7 if name == "Random" else 6-k)
    ax.set(xlim=(0, 50), xticks=range(0, 51, 10), xlabel=xlabel, ylabel=ylabel)
    if limits is not None:
        ax.set_ylim(limits)
    if ticks is None:
        ax.yaxis.set_major_locator(MaxNLocator(5))
    else:
        ax.set_yticks(ticks)
    if ax.get_ylim()[0] < 0 < ax.get_ylim()[1]:
        ax.axhline(0, color="black", alpha=.55, lw=.9)
    if legend:
        ax.legend(loc=legend, frameon=False, borderaxespad=.35, labelspacing=.2,
                  handlelength=1.35, handletextpad=.4)


def _single_legend(ax, renderer):
    """Choose a clear corner after measuring the plotted lines and actual font."""
    paths = [line.get_transform().transform_path(line.get_path()) for line in ax.lines]
    for size in (18, 16, 14):
        for loc in ("lower left", "upper right", "upper left", "lower right",
                    "center left", "center right", "upper center", "lower center",
                    *[(x, y) for x in (.03, .60) for y in (.55, .45, .25, .15, .65)]):
            legend = ax.legend(loc=loc, frameon=False, fontsize=size, borderaxespad=.32,
                               labelspacing=.19, handlelength=1.45, handletextpad=.4)
            box = legend.get_window_extent(renderer).padded(5)
            if (ax.bbox.contains(*box.min) and ax.bbox.contains(*box.max)
                    and not any(path.intersects_bbox(box, filled=False) for path in paths)):
                return
    raise ValueError(f"No clear legend position for {ax.get_ylabel()}")


def _save(path, panels, draw, cols, standalone=False):
    """Render on a fresh canvas, with a legend for every standalone curve."""

    rows = len(panels)//cols
    assert rows*cols == len(panels)
    fig = plt.figure(figsize=(W*cols, H*rows))
    for i, key in enumerate(panels):
        ax = axes(fig, i, rows, cols)
        draw(ax, key)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for i, ax in enumerate(fig.axes):
        if standalone and panels[i] != "geometry":
            _single_legend(ax, renderer)
        # Avoid clipping fallback fonts while preserving axes size and position.
        box = ax.get_tightbbox(renderer)
        left = (i % cols)*W*fig.dpi
        bottom = (rows-1-i//cols)*H*fig.dpi
        if box.x0 < left-6:
            ax.tick_params(axis="y", labelsize=22, pad=2)
            box = ax.get_tightbbox(renderer)
        if box.x0 < left+8:
            ax.yaxis.labelpad -= (left+8-box.x0)*72/fig.dpi
        if box.y0 < bottom+8:
            ax.xaxis.labelpad -= (bottom+8-box.y0)*72/fig.dpi
        box = ax.get_tightbbox(renderer)
        for label in ax.get_yticklabels():
            if label.get_window_extent(renderer).overlaps(ax.yaxis.label.get_window_extent(renderer)):
                raise ValueError(f"Y labels overlap in {panels[i]}")
        if (box.x0 < left or box.y0 < bottom or box.x1 > left+W*fig.dpi
                or box.y1 > bottom+H*fig.dpi):
            raise ValueError(f"Panel {panels[i]} crosses its canvas: {box}")
    fig.savefig(path)
    plt.close(fig)


def render(folder, name, panels, draw, cols=3, layout="both"):
    """Keep composite panels unchanged and independently draw each single plot."""
    folder.mkdir(parents=True, exist_ok=True)
    if layout not in ("both", "single", "combined"):
        raise ValueError(layout)
    if layout != "single":
        _save(folder / (name+".png"), panels, draw, cols)
    if layout != "combined":
        for key in panels:
            _save(folder / (key+".png"), [key], draw, 1, standalone=True)


def read_curves(path, group_key, groups, metrics):
    """Restore the seed/mode x noise x method grid, independent of CSV row order."""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    grid = {(row[group_key], float(row["noise"]), row["method"]): row for row in rows}
    expected = [(str(g), rate, method) for g in groups for rate in RATES for method in STYLES]
    if len(grid) != len(rows) or grid.keys() != set(expected):
        raise ValueError(f"Missing, extra or duplicate observations in {path}")
    shape = (len(groups), len(RATES), len(STYLES))
    return {key: np.array([float(grid[i][key]) for i in expected]).reshape(shape)
            for key in metrics}
