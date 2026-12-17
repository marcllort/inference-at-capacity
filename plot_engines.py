"""Serving comparisons from audited summaries. Keep hardware and format visible."""

import csv
from pathlib import Path
from chart import GREEN, RUST, BLUE, INK, sheet, finish
from plot import records

ENGINES = [
    ("engine-llama", "llama.cpp", GREEN),
    ("engine-vllm", "vLLM", RUST),
    ("engine-sglang", "SGLang", BLUE),
]


def table(name):
    with (Path("results") / name).open() as f:
        return list(csv.DictReader(f))


def groups(ax, names, values, category, colors, unit, k=1, render=None, ranges=None):
    """Bar groups share a zero baseline. Whiskers cover actual trial range."""
    w = 0.79 / len(names)
    max_val = max(y for arr in values for y in arr)
    if ranges:
        max_val = max(max_val, max(z[1] for arr in ranges for z in arr))
    for j, (label, vals, color) in enumerate(zip(names, values, colors, strict=True)):
        xs = [i + w * (j - (len(names) - 1) / 2) for i in range(len(category))]
        ax.bar(xs, vals, width=w * 0.92, color=color, label=label, zorder=2)
        for i, (x, y) in enumerate(zip(xs, vals, strict=True)):
            top = y
            if ranges:
                lo, hi = ranges[j][i]
                ax.vlines(x, lo, hi, color=INK, lw=1.5, zorder=4)
                ax.hlines(
                    [lo, hi], x - w * 0.2, x + w * 0.2, color=INK, lw=1.3, zorder=4
                )
                top = hi
            tag = render(y) if render else f"{y:,.{k}f}"
            ax.annotate(
                tag,
                (x, top),
                xytext=(
                    0,
                    16
                    if len(names) == 3
                    and j == 1
                    and abs(y - values[2][i]) < 0.08 * max_val
                    else 5,
                ),
                textcoords="offset points",
                ha="center",
                fontsize=9.6,
                color=color,
                weight="bold",
            )
    ax.set_xticks(range(len(category)), category)
    ax.set_ylim(0, max_val * 1.25 if max_val else 1)
    ax.set_xlim(-0.52, len(category) - 0.48)
    ax.set_title(unit, loc="left")


def key(fig, ax, ncol=3, bottom=0.092):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=ncol,
        loc="center",
        bbox_to_anchor=(0.50, bottom),
        columnspacing=2,
        handlelength=1,
    )


def engines(data):
    fig, axes = sheet(
        "08    /    Serving engines     •     VibeThinker-3B     •     Q8_0 GGUF",
        "Identical output across three engines, different serving rates",
        "One RTX 3090. Identical prompt IDs, 192 input and 96 output tokens. Each bar covers three 32-request trials.",
        height=5.95,
    )
    fig.subplots_adjust(bottom=0.222)
    names = [e[1] for e in ENGINES]
    colors = [e[2] for e in ENGINES]
    for j, (field, title) in enumerate(
        [
            ("tok_s", "Output tokens per second"),
            ("ttft95_ms", "p95 time to first text   /   ms"),
        ]
    ):
        values = [[r[field] for r in data[run]] for run, _, _ in ENGINES]
        ranges = (
            [
                [(r["min_tok_s"], r["max_tok_s"]) for r in data[run]]
                for run, _, _ in ENGINES
            ]
            if not j
            else None
        )
        groups(
            axes[j],
            names,
            values,
            ["1 client", "4 clients", "8 clients"],
            colors,
            title,
            k=0,
            ranges=ranges,
        )
    key(fig, axes[0], bottom=0.104)
    finish(
        fig,
        "figures/engines.png",
        "Whiskers show observed throughput ranges. These builds use different kernels and schedulers. No Qwen4 timings enter this comparison.",
    )


def cache(data):
    phases = {(x["run"], int(float(x["level"]))): x for x in table("phases.csv")}
    fig, axes = sheet(
        "09    /    Prefix reuse     •     vLLM     •     Q8_0 GGUF",
        "Move the changing fields and repeat the cache test",
        "The job ID comes after or before a long shared passage. One client and four clients, 1,024 input and 32 output tokens each.",
        height=6.1,
    )
    fig.subplots_adjust(bottom=0.218, wspace=0.265)
    for i, (prefix, heading) in enumerate(
        [("cache", "Long shared prefix"), ("low", "Early unique ID")]
    ):
        names = ["Prefix cache off", "Prefix cache on"]
        values = [
            [r["ttft95_ms"] / 1e3 for r in data[prefix + "-" + suffix]]
            for suffix in ("off", "on")
        ]
        rates = [float(phases[prefix + "-on", n]["client_hit_pct"]) for n in (1, 4)]
        cats = [
            f"{n} client{'s' if n > 1 else ''}\n{rate:.1f}% cached when on"
            for n, rate in zip((1, 4), rates)
        ]
        groups(
            axes[i],
            names,
            values,
            cats,
            [BLUE, GREEN],
            heading + "   /   p95 first text, s",
            k=2,
        )
    ceiling = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(0, ceiling)
    key(fig, axes[0], ncol=2, bottom=0.09)
    finish(
        fig,
        "figures/cache.png",
        "Cached shares use token-level API usage. Each comparison matches all token IDs across off and on. Warmup traffic is excluded from scoring.",
    )


def native(data):
    fig, axes = sheet(
        "10    /    vLLM     •     VibeThinker-3B     •     One GPU",
        "Which change moves throughput inside one serving engine?",
        "Left, change the weight representation and loader in eager mode. Right, keep those FP16 files and switch decode graphs.",
        height=5.95,
    )
    fig.subplots_adjust(bottom=0.244, wspace=0.28)
    for ax, (runs, names, colors, title) in zip(
        axes,
        [
            (
                ("engine-vllm", "float-eager"),
                ["GGUF", "Reconstructed FP16"],
                [RUST, GREEN],
                "Weight path   /   output tok/s",
            ),
            (
                ("float-no-graph", "float-graph"),
                ["Graphs off", "Decode graphs"],
                [BLUE, GREEN],
                "CUDA graphs   /   output tok/s",
            ),
        ],
    ):
        vals = [[r["tok_s"] for r in data[run]] for run in runs]
        ranges = [[(r["min_tok_s"], r["max_tok_s"]) for r in data[run]] for run in runs]
        groups(
            ax,
            names,
            vals,
            ["1 client", "4 clients", "8 clients"],
            colors,
            title,
            k=0,
            ranges=ranges,
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.137), ncol=2)
    for ax in axes:
        ax.set_ylim(0, max(a.get_ylim()[1] for a in axes))
    finish(
        fig,
        "figures/execution.png",
        "Same stored Q8_0 source. The FP16 files contain rounded, reconstructed values. Whiskers show the three-trial range at each load.",
    )


if __name__ == "__main__":
    data = records()
    engines(data)
    cache(data)
    native(data)
