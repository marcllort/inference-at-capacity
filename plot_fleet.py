"""Measured slot placements, held-out replays and simulated cost frontiers."""

import csv
from collections import defaultdict
from chart import (
    GREEN,
    RUST,
    BLUE,
    GOLD,
    PAPER,
    INK,
    MUTED,
    axis,
    series,
    sheet,
    finish,
)

LAYOUTS = {
    "separate": ("", RUST, "Separate"),
    "unified": ("-unified", GREEN, "Unified"),
}


def read(name):
    with open(name) as f:
        return list(csv.DictReader(f))


def slots():
    rows = read("results/placement.csv")
    fig, (l, r) = sheet(
        "05   /   Matched placement test     •     Qwen4-35B-A3B",
        "Four active slots can have very different costs",
        "Each dot is the median of eight blocks. Every treatment uses the same four prompts within a block and 48 generated tokens each.",
    )
    fig.subplots_adjust(left=0.117, wspace=0.31)
    subset = [row for row in rows if row["layout"] == "separate"]
    names = [row["slots"].replace(" ", "   ") for row in subset]
    for ax in (l, r):
        ax.grid(False)
        ax.grid(axis="x")
        ax.set_yticks(range(5), names)
        ax.set_ylim(4.5, -0.5)
        ax.tick_params(axis="y", labelsize=10)
        ax.set_xlabel("Seconds", labelpad=9)
    for m, (layout, (_, color, title)) in enumerate(LAYOUTS.items()):
        sub = [row for row in rows if row["layout"] == layout]
        for ax, field, factor in [(l, "wave_s", 1), (r, "decode_ms", 0.001)]:
            x = [float(row[field]) * factor for row in sub]
            y = [i + 0.12 * (2 * m - 1) for i in range(len(x))]
            ax.scatter(x, y, s=54, color=color, marker=["o", "s"][m], zorder=4)
            ax.hlines(y, [0] * len(x), x, color=color, alpha=0.55, lw=2)
            if field == "wave_s":
                ax.hlines(
                    y,
                    [float(row["min_s"]) for row in sub],
                    [float(row["max_s"]) for row in sub],
                    color=color,
                    lw=2.2,
                )
            for i, v in enumerate(x):
                ax.text(
                    v + 0.095,
                    y[i],
                    f"{v:.2f}",
                    va="center",
                    color=color,
                    fontsize=9.6,
                    weight="bold",
                )
        fig.text(
            0.63 + 0.147 * m,
            0.745,
            ["●   ", "■   "][m] + title,
            color=color,
            fontsize=10.4,
            weight="bold",
        )
    l.set_title("Four-request completion time", loc="left")
    r.set_title("Server decode time per request", loc="left")
    l.set_xlim(0, 3.2)
    r.set_xlim(0, 2.7)
    finish(
        fig,
        "figures/slots.png",
        "Rows identify slot IDs. Circles show separate KV storage. Squares show unified storage with the same 2,048-token limit per slot.",
    )


def validate():
    fig, (l, r) = sheet(
        "06   /   Model validation     •     One physical GPU",
        "Does the simulator predict the latency tail?",
        "p95 completion time for the same arrivals on the GPU and in 40 single-replica replays. Whiskers cover simulated p10 to p90.",
    )
    fig.subplots_adjust(left=0.104, wspace=0.31)
    for ax, (layout, (suffix, c, title)) in zip([l, r], LAYOUTS.items()):
        data = [
            row
            for row in read("projections" + suffix + "/holdout.csv")
            if row["field"] == "e2e_s_p95"
        ]
        ax.set_title(title + " KV storage  /  seconds", loc="left")
        ax.set_xticks(
            range(len(data)),
            [row["seed"] + (" *" if i > 1 else "") for i, row in enumerate(data)],
        )
        ax.set_xlabel("Arrival trace seed", labelpad=9)
        ax.set_ylim(0, 40 if not suffix else 14)
        ax.set_xlim(-0.48, len(data) - 0.52)
        for i, row in enumerate(data):
            mean = float(row["projected"])
            obs = float(row["observed"])
            ax.vlines(
                i, min(obs, mean), max(obs, mean), color=MUTED, lw=1, linestyle="dashed"
            )
            ax.errorbar(
                i,
                mean,
                yerr=[[mean - float(row["p10"])], [float(row["p90"]) - mean]],
                fmt="s",
                markersize=7,
                linewidth=1.6,
                capsize=6,
                color=c,
                label="Simulated" if i == 0 else "",
            )
            ax.scatter(
                i,
                obs,
                s=54,
                zorder=3,
                color=INK,
                label="Measured" if i == 0 else "",
                edgecolor=PAPER,
            )
            ax.text(
                i + 0.09,
                (mean + obs) / 2,
                f"{float(row['relative_pct']):+.1f}%",
                color=c,
                va="center",
                fontsize=9.4,
                weight="bold",
            )
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(
            handles, labels, ncol=2, loc="upper left", bbox_to_anchor=(-0.04, 1.04)
        )
    finish(
        fig,
        "figures/validation.png",
        "* New traces after changing KV layout. Labels show signed prediction error relative to measured p95. Scales differ. No fleet runs on hardware.",
    )


def fleet():
    fig, (left, right) = sheet(
        "07   /   Simulation     •     30 traffic seeds per point     •     Unified KV profiles",
        "A release decision under a simulated replica outage",
        "Two classes share a bounded queue. Each scenario sees the same 15-minute sales event. Prices assume $1 per paid GPU-hour.",
    )
    fig.subplots_adjust(left=0.089, wspace=0.29)
    db = defaultdict(list)
    for row in read("projections-unified/fleet.csv"):
        db[row["scenario"]].append(row)
    for tag, label, c, marker in [
        ("steady", "Healthy", BLUE, "o"),
        ("outage", "Outage", RUST, "s"),
        ("deadline", "Earliest deadline", GOLD, "^"),
        ("scale-out", "Reactive scaling", GREEN, "D"),
    ]:
        sub = db[tag]
        x = [int(r["base"]) for r in sub]
        for ax, key in [(left, "worse_class_p10"), (right, "cost_per_1k_good")]:
            series(ax, x, [float(r[key]) for r in sub], c, label, marker=marker)
    left.axhline(95, color=MUTED, lw=1, ls="--")
    left.annotate(
        "95% floor",
        (2, 95),
        xytext=(2, -13),
        textcoords="offset points",
        color=MUTED,
        fontsize=9,
    )
    axis(
        left,
        x,
        "Lower class p10 attainment  /  %",
        "GPUs ready at start",
        bottom=max(0, left.get_ylim()[0] - 1),
        top=102,
    )
    axis(right, x, "Median $ per 1,000 in-budget responses", "GPUs ready at start")
    for ax in (left, right):
        ax.set_xticks([2, 4, 6, 8, 10, 12])
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.07),
        ncol=4,
        fontsize=10.5,
    )
    fig.subplots_adjust(bottom=0.29)
    finish(
        fig,
        "figures/fleet.png",
        "All scenarios except Healthy lose one GPU for 90 s. Deadline and scaling each change one policy relative to Outage. No automatic scale-in.",
    )


if __name__ == "__main__":
    slots()
    validate()
    fleet()
