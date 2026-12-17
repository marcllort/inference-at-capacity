"""Plots from checked raw results. Run python analyze.py first."""

import csv
from collections import defaultdict
from pathlib import Path
from chart import GREEN, RUST, BLUE, MUTED, INK, PAPER, sheet, finish, axis, series
from analyze import read, summarize
from matplotlib.colors import LinearSegmentedColormap


def records():
    data = defaultdict(list)
    with open("results/summary.csv") as table:
        for row in csv.DictReader(table):
            data[row["run"]].append(
                {k: float(v) for k, v in row.items() if v and k not in ("run", "mode")}
            )
    return data


def vals(rows, key):
    return [r[key] for r in rows]


def label(ax, x, y, s, color, dy=12, align="center"):
    ax.annotate(
        s,
        (x, y),
        xytext=(0, dy),
        textcoords="offset points",
        ha=align,
        color=color,
        weight="bold",
        fontsize=10,
    )


def concurrency(rows):
    x = vals(rows, "level")
    a = next(r for r in rows if r["level"] == 8)
    b = rows[-1]
    fig, (left, right) = sheet(
        "01   /   Qwen4-35B-A3B     •     8 slots     •     RTX 3090",
        "Eight more clients, almost no additional throughput",
        "One GPU, fixed server configuration. Each point covers three 48-request trials with 192 input and 96 output tokens.",
    )
    series(left, x, vals(rows, "tok_s"), GREEN, "All output")
    series(left, x, vals(rows, "good_tok_s"), RUST, "Meets both budgets", marker="s")
    axis(left, x, "Output tokens per second", top=342)
    left.legend(
        loc="upper left", ncol=2, bbox_to_anchor=(-0.04, 1.04), columnspacing=1.0
    )
    label(left, 8, a["tok_s"], f"{a['tok_s']:.0f}", GREEN)
    label(left, 16, b["tok_s"], f"{b['tok_s']:.0f}", GREEN)
    label(left, 8, a["good_tok_s"], f"{a['good_tok_s']:.0f}", RUST, -20, "right")
    label(left, 16, b["good_tok_s"], f"{b['good_tok_s']:.0f}", RUST, 9)
    series(right, x, [v / 1000 for v in vals(rows, "ttft95_ms")], BLUE)
    axis(right, x, "p95 time to first text  /  seconds", top=4.35)
    right.axhline(0.75, lw=1, color=RUST, ls="--")
    right.text(16, 0.88, "750 ms budget", ha="right", color=RUST, fontsize=9.5)
    for r in [a, b]:
        label(
            right,
            r["level"],
            r["ttft95_ms"] / 1000,
            f"{r['ttft95_ms'] / 1000:.2f} s",
            BLUE,
            align="right",
        )
    finish(
        fig,
        "figures/capacity.png",
        "Budgets per response  •  First text ≤ 750 ms and average generation time ≤ 35 ms/token. Closed loop, warm start, prompt cache off.",
    )


def resources(rows):
    x = vals(rows, "level")
    fig, axes = sheet(
        "02   /   Qwen4-35B-A3B     •     GPU telemetry",
        "Board measurements and the user experience",
        "The process serves eight slots. GPU counters cover the whole board, including display activity.",
        rows=2,
    )
    for ax, (key, title, color, top, div) in zip(
        axes,
        [
            ("gpu_pct", "GPU busy time  /  %", GREEN, 100, 1),
            ("mean_mib", "Board memory in use  /  GiB", BLUE, 24, 1024),
            ("e2e95_ms", "p95 time to completion  /  seconds", RUST, 6.6, 1000),
            ("j_per_token", "Board energy  /  J per output token", GREEN, 3, 1),
        ],
    ):
        y = [v / div for v in vals(rows, key)]
        series(ax, x, y, color)
        axis(ax, x, title, top=top)
        for i in [0, len(x) - 1]:
            label(
                ax,
                x[i],
                y[i],
                f"{y[i]:.2f}",
                color,
                9 if y[i] / top < 0.88 else -17,
                "left" if i == 0 else "right",
            )
    finish(
        fig,
        "figures/resources.png",
        "200 ms NVML polling. Energy comes from the cumulative board counter. GPU busy time measures time with active kernels.",
    )


def budgets():
    _, g = read(Path("results/qwen4-concurrency"))
    x = sorted(g)
    thresholds = [150, 250, 500, 750, 1000, 2000, 4000]
    v = [[summarize(g[k], ttft=t)["good_req_s"] for k in x] for t in thresholds]
    fig, (ax,) = sheet(
        "03   /   Sensitivity     •     Qwen4-35B-A3B",
        "The service budget changes the capacity decision",
        "Completed requests per second meeting both the row’s first-text limit and a fixed 35 ms/token generation budget.",
        cols=1,
        height=6.5,
    )
    fig.subplots_adjust(left=0.16, right=0.94)
    ax.grid(False)
    ax.imshow(
        v,
        cmap=LinearSegmentedColormap.from_list("heat", [PAPER, "#8ECDC0", "#005448"]),
        aspect="auto",
        vmin=0,
        vmax=max(max(row) for row in v),
    )
    ax.set_xticks(
        range(len(x)), [(f"{n} clients" if n != 1 else "1 client") for n in x]
    )
    ax.set_yticks(range(len(v)), [f"{t:,} ms" for t in thresholds])
    ax.set_title(
        "First-text limit   ↓                                              Concurrent clients   →",
        loc="left",
    )
    for i, row in enumerate(v):
        for j, value in enumerate(row):
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=12,
                weight="bold" if value == max(row) else "normal",
                color=PAPER if value >= 2.1 else INK,
            )
    finish(
        fig,
        "figures/budgets.png",
        "Each cell re-scores the same raw traces. Bold marks the largest measured value in that row. Close results may be within run variation.",
    )


def rates(rows):
    x = vals(rows, "level")
    fig, (left, right) = sheet(
        "04   /   Scheduled arrivals     •     Qwen4-35B-A3B",
        "What changes when clients stop waiting?",
        "A fixed clock launches requests. Each trial includes 48 scheduled requests and drains outstanding work before the clock stops.",
    )
    left.plot(x, x, color=MUTED, ls="--", lw=1, label="Offered")
    series(left, x, vals(rows, "req_s"), GREEN, "Completed")
    series(left, x, vals(rows, "good_req_s"), RUST, "In budget", marker="s")
    axis(
        left, x, "Requests per second", "Offered requests per second", top=max(x) * 1.18
    )
    left.legend(loc="upper left", fontsize=9)
    series(right, x, [v / 1000 for v in vals(rows, "ttft95_ms")], BLUE, "First text")
    series(
        right,
        x,
        [v / 1000 for v in vals(rows, "e2e95_ms")],
        RUST,
        "Completion",
        marker="s",
    )
    axis(right, x, "p95 latency  /  seconds", "Offered requests per second")
    right.legend(loc="upper left")
    finish(
        fig,
        "figures/rates.png",
        "Short finite bursts with regular arrivals. The cold start and warmup are excluded. No steady-state capacity claim.",
    )


if __name__ == "__main__":
    data = records()
    concurrency(data["qwen4-concurrency"])
    resources(data["qwen4-concurrency"])
    budgets()
    if "qwen4-rate" in data:
        rates(data["qwen4-rate"])
