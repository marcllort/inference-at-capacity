"""Contrast the whole-window business metric with the common request positions."""

import csv
from pathlib import Path

from chart import BLUE, GREEN, MUTED, PAPER, RUST, finish, sheet


def data(name):
    with (Path("results") / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def draw():
    whole = data("windows")
    prefix = data("window-positions")
    n = sum(int(r["n"]) for r in whole)
    blocks = int(whole[0]["blocks"])
    fig, (left, right) = sheet(
        "21    /    Qwen4   •   8 clients   •   Run length",
        "Same service, different launch decision?",
        f"{n:,} timed requests in {blocks} counterbalanced blocks. Each run starts with eight clients at once.",
        height=5.8,
        width=12.4,
    )
    left.set_title("Share meeting both latency limits", loc="left")
    x = list(range(len(whole)))
    height = [float(r["pass_pct"]) for r in whole]
    colors = [GREEN if v >= 95 else BLUE for v in height]
    left.bar(x, height, width=0.57, color=colors)
    left.axhline(95, color=RUST, ls=(0, (4, 3)), lw=1.3)
    left.text(-0.41, 99, "95% floor", color=RUST, weight="bold", size=9.4)
    for i, (r, h) in enumerate(zip(whole, height, strict=True)):
        left.text(
            i,
            h - 11,
            f"{h:.2f}%",
            color=PAPER,
            va="center",
            ha="center",
            weight="bold",
            fontsize=13,
        )
        left.text(
            i,
            h - 20,
            f"{r['passed']} / {r['n']}",
            color=PAPER,
            va="center",
            ha="center",
            fontsize=9.5,
        )
    left.set_xticks(x, [r["count"] for r in whole])
    left.set_xlim(-0.52, len(x) - 0.48)
    left.set_yticks([0, 25, 50, 75, 100], [f"{k}%" for k in (0, 25, 50, 75, 100)])
    left.set_ylim(0, 110)
    left.set_xlabel("Scored requests per run", labelpad=9)
    right.set_title("First text by request position  /  ms", loc="left")
    pos = [int(r["position"]) for r in prefix]
    med = [float(r["median_first_ms"]) for r in prefix]
    lo = [float(r["min_first_ms"]) for r in prefix]
    hi = [float(r["max_first_ms"]) for r in prefix]
    top = max(1100, max(hi) * 1.20)
    right.set_ylim(0, top)
    right.axvspan(0.5, 8.5, facecolor=BLUE, alpha=0.055)
    right.axvline(8.5, color=MUTED, lw=0.8, ls=":")
    right.axhline(750, color=RUST, lw=1.3, ls=(0, (4, 3)))
    right.text(16.2, 775, "750 ms", ha="right", color=RUST, weight="bold", size=9.4)
    right.vlines(pos, lo, hi, colors=MUTED, lw=1.6)
    right.scatter(
        pos,
        med,
        c=[BLUE if i <= 8 else GREEN for i in pos],
        edgecolor=PAPER,
        s=44,
        lw=0.7,
        zorder=3,
    )
    for start, label, col in [(4.5, "Initial eight", BLUE), (12.5, "Refills", GREEN)]:
        right.text(
            start, top * 0.92, label, ha="center", weight="bold", color=col, size=10
        )
    right.set_xlim(0.5, 16.5)
    right.set_xticks([1, 4, 8, 9, 12, 16])
    right.set_xlabel("Position in the client list", labelpad=9)
    fig.subplots_adjust(wspace=0.29, left=0.086, right=0.958)
    finish(
        fig,
        "figures/windows.png",
        f"The gate requires first text ≤750 ms and generation ≤35 ms/token on average. Dots and bars show medians and ranges over {blocks * len(whole)} trials.",
    )


if __name__ == "__main__":
    draw()
