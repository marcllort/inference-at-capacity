"""Small print-friendly plotting helpers. Figures need no network or private fonts."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

PAPER = "#FAF9F4"
INK = "#142C35"
MUTED = "#4F6569"
GRID = "#D4DCD7"
GREEN = "#007467"
RUST = "#B54019"
BLUE = "#3659A8"
GOLD = "#A86E01"
plt.rcParams.update(
    {
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "text.color": INK,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": GRID,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "ytick.major.size": 0,
        "xtick.major.size": 0,
        "xtick.major.pad": 8,
        "ytick.major.pad": 6,
        "axes.labelcolor": MUTED,
        "axes.axisbelow": True,
        "font.size": 10.5,
        "axes.titlepad": 14,
        "grid.color": GRID,
        "grid.linewidth": 0.65,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "lines.solid_capstyle": "round",
        "savefig.dpi": 165,
        "axes.unicode_minus": False,
    }
)


def sheet(section, title, sub, rows=1, cols=2, height=None, width=12):
    height = height or (5.55 if rows == 1 else 8.3)
    fig, axes = plt.subplots(rows, cols, figsize=(width, height), squeeze=False)
    fig.subplots_adjust(
        left=0.085,
        right=0.955,
        top=1 - 1.82 / height,
        bottom=0.99 / height,
        hspace=0.57,
        wspace=0.27,
    )
    fig.text(
        0.05,
        1 - 0.34 / height,
        section.upper(),
        color=GREEN,
        fontsize=9.7,
        fontweight="bold",
    )
    fig.text(0.05, 1 - 0.77 / height, title, fontsize=19, weight="bold")
    fig.text(0.05, 1 - 1.08 / height, sub, fontsize=11, color=MUTED)
    for ax in axes.flat:
        ax.grid(axis="y")
        ax.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
    return fig, list(axes.flat)


def finish(fig, path, note):
    fig.text(0.05, 0.24 / fig.get_figheight(), note, fontsize=9.4, color=MUTED)
    for t in fig.texts:
        if t.get_window_extent(fig.canvas.get_renderer()).x1 > fig.bbox.x1 * 0.985:
            raise ValueError(f"Caption overflow: {t.get_text()}")
    Path(path).parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def series(ax, x, y, color=GREEN, label=None, marker="o", **kw):
    ax.plot(
        x,
        y,
        marker=marker,
        ms=6.6,
        lw=2.4,
        color=color,
        markeredgecolor=PAPER,
        markeredgewidth=1.1,
        label=label,
        **kw,
    )


def axis(ax, x, title, xlabel="Concurrent clients", bottom=0, top=None):
    ax.set_title(title, loc="left")
    ax.set_xticks(x, [f"{n:g}" for n in x])
    ax.set_xlabel(xlabel, labelpad=9, fontsize=9.8)
    ax.set_xlim(min(x) - (max(x) - min(x)) * 0.055, max(x) + (max(x) - min(x)) * 0.055)
    if bottom is not None or top is not None:
        ax.set_ylim(bottom=bottom, top=top)
