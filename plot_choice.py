"""Show format and service gates plus each confusion matrix."""

import csv
import json
import math
from pathlib import Path
from statistics import median

from matplotlib.colors import LinearSegmentedColormap

from chart import BLUE, GREEN, INK, PAPER, RUST, finish, sheet
from routing.choice import LETTERS


def data(suffix):
    with open(Path("results") / ("choice" + suffix + ".csv")) as f:
        return list(csv.DictReader(f))


def draw():
    groups = data("")
    confusion = data("-confusion")
    fig, axes = sheet(
        "19    /    vLLM   •   Structured output   •   Rotating queue assignments",
        "What does a valid letter tell us about the route?",
        "Read each matrix by row. One row contains 48 tickets with the same correct letter across four balanced directories.",
        height=6.9,
    )
    fig.subplots_adjust(left=0.095, right=0.959, bottom=0.242, top=0.715, wspace=0.28)
    colors = LinearSegmentedColormap.from_list("count", [PAPER, "#80C6B9", GREEN])
    for i, (ax, g) in enumerate(zip(axes, groups)):
        headers = list(LETTERS) + ["Invalid"]
        rows = [r for r in confusion if r["mode"] == g["mode"]]
        values = [[int(r[h]) for h in (*LETTERS, "invalid")] for r in rows]
        ax.grid(False)
        ax.imshow(
            values, cmap=colors, vmin=0, vmax=48, aspect="auto", interpolation="nearest"
        )
        ax.set_xticks(range(len(headers)), headers)
        ax.set_yticks(range(4), list(LETTERS))
        ax.set_ylabel("Expected queue")
        ax.set_xlabel("Returned queue", labelpad=7)
        ax.set_title(["Free completion", "Constrained to A, B, C or D"][i], loc="left")
        for a, row in enumerate(values):
            for b, n in enumerate(row):
                clr = PAPER if n >= 35 else (RUST if n and a != b else INK)
                ax.text(
                    b,
                    a,
                    str(n),
                    ha="center",
                    va="center",
                    color=clr,
                    weight="bold",
                    fontsize=13,
                )
        text = (
            f"{g['form']} valid   /   {g['exact']} correct   /   {g['good']} within 6 s"
        )
        ax.text(
            0.5,
            -0.32,
            text,
            ha="center",
            va="center",
            transform=ax.transAxes,
            color=[BLUE, GREEN][i],
            weight="bold",
            fontsize=10.4,
        )
    finish(
        fig,
        "figures/choice.png",
        "Each arm receives 192 offers. The deadline requires a correct result. Invalid includes truncations, transport errors and malformed output.",
    )


def diagnostic():
    rows = [
        json.loads(line)
        for line in Path("results/diagnostic/positions.jsonl").read_text().splitlines()
    ]
    targets = {r["ticket"]: r["target"] for r in data_diagnostic()}
    fig, axes = sheet(
        "20    /    Next-token scores    •    vLLM    •    Four single-token choices",
        "Why did 192 different tickets go to B?",
        "The first position favored the opening reasoning marker. This diagnostic compares only A, B, C and D at that position.",
        height=6.16,
    )
    fig.subplots_adjust(left=0.085, right=0.958, wspace=0.31, bottom=0.233)
    ax = axes[0]
    r = rows[0]
    score = [math.exp(r["scores"][k]["logp"]) for k in LETTERS]
    pct = [100 * x / sum(score) for x in score]
    bars = ax.bar(list(LETTERS), pct, color=[BLUE, RUST, BLUE, GREEN], width=0.62)
    ax.bar_label(bars, fmt="%.1f%%", padding=5, fontsize=10.5, weight="bold")
    ax.set_ylim(0, 59)
    ax.set_title(
        f"Ticket {r['ticket']}   /   correct route {targets[r['ticket']]}", loc="left"
    )
    ax.set_xlabel("Candidate at position one")
    ax.set_ylabel("Share of the four letters’ mass  /  %")
    ax = axes[1]
    ax.set_title("Lead over the next legal letter", loc="left")
    ax.axhline(0, color=INK, lw=1, ls="--")
    for x, label in enumerate(LETTERS):
        group = [r for r in rows if targets[r["ticket"]] == label]
        vals = [
            r["scores"]["B"]["logp"] - max(r["scores"][k]["logp"] for k in "ACD")
            for r in group
        ]
        rank = sorted(vals)
        ax.scatter(
            [x + 0.49 * (j / (len(vals) - 1) - 0.5) for j in range(len(vals))],
            rank,
            color=RUST,
            edgecolor=PAPER,
            alpha=0.81,
            linewidth=0.48,
            s=21,
        )
        ax.hlines(median(vals), x - 0.32, x + 0.32, lw=2.1, color=INK, zorder=3)
    ax.set_xlabel("Correct queue   /   48 offers per group")
    ax.set_ylabel("Log probability margin for B  /  nats")
    ax.set_ylim(-0.024, 0.72)
    ax.set_xlim(-0.48, 3.48)
    ax.set_xticks(range(len(LETTERS)), list(LETTERS))
    finish(
        fig,
        "figures/diagnostic.png",
        f"Combined first-ticket probability for A–D was {sum(score):.2e}. Dots show sorted margins, bars show medians. Positive means B led.",
    )


def data_diagnostic():
    with open("results/diagnostic-tickets.csv") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    draw()
    diagnostic()
