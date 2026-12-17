"""Show kernel sums and event-interval microbenchmarks with honest denominators."""

from collections import defaultdict
from statistics import median
from matplotlib.ticker import FixedLocator, FuncFormatter
from plot_engines import table
from chart import GREEN, RUST, BLUE, MUTED, PAPER, finish, series, sheet

PATHS = [("profile", "GGUF", RUST), ("fprofile", "FP16", GREEN)]


def profile():
    fig, axes = sheet(
        "14    /    Torch profiler     •     Eager vLLM     •     1,024 input tokens",
        "How much kernel work arrives before the second token?",
        "Four paired traces per format. Dots show individual samples. Bars mark medians. These profiler runs are separate from latency tests.",
        height=5.8,
    )
    fig.subplots_adjust(bottom=0.211, wspace=0.31)
    for i, ax in enumerate(axes):
        ax.set_title(
            [
                "One output token   /   summed kernel ms",
                "15 more tokens   /   extra kernel ms per token",
            ][i],
            loc="left",
        )
        max_y = 0
        for j, (run, name, c) in enumerate(PATHS):
            if i == 0:
                vals = [
                    float(r["sum_ms"])
                    for r in table(run + "/totals.csv")
                    if r["label"].endswith("01")
                ]
            else:
                vals = [
                    float(r["incremental_kernel_ms_per_token"])
                    for r in table(run + "/paired.csv")
                ]
            if len(vals) != 4:
                raise ValueError("unmatched profiles")
            mid = median(vals)
            max_y = max(max_y, max(vals))
            ax.scatter(
                [j + (k - 1.5) * 0.084 for k in range(4)],
                vals,
                color=c,
                s=62,
                edgecolor=PAPER,
                lw=1,
                zorder=3,
            )
            ax.hlines(mid, j - 0.23, j + 0.23, lw=2.5, color=c)
            ax.annotate(
                f"{mid:,.2f}",
                (j, max(vals)),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                color=c,
                weight="bold",
            )
        ax.set_xticks([0, 1], ["Q8_0 GGUF", "Reconstructed FP16"])
        ax.set_xlim(-0.48, 1.48)
        ax.set_ylim(0, 1.24 * max_y)
    finish(
        fig,
        "figures/profile.png",
        "Kernel durations can overlap. The right panel subtracts matched one-token sums from 16-token sums and divides by 15. No end-to-end times shown.",
    )


def micro():
    fig, axes = sheet(
        "15    /    Triton     •     RMSNorm     •     FP16 input with 2,048 columns",
        "Does a fused kernel beat the native operation?",
        "Median microseconds per invocation. Whiskers cover the 10th to 90th percentiles over 21 blocks. Vertical scales are logarithmic.",
        height=6,
    )
    fig.subplots_adjust(bottom=0.24, wspace=0.23)
    rows = table("micro.csv")
    db = defaultdict(list)
    for r in rows:
        db[r["execution"], r["method"]].append(r)
    lo = min(float(r["p10_us"]) for r in rows) * 0.76
    hi = max(float(r["p90_us"]) for r in rows) * 1.24
    ticks = [
        x for x in [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000] if lo <= x <= hi
    ]
    for ax, mode, title in zip(
        axes,
        ("eager", "graph"),
        ("Eager launches   /   μs", "16 calls per graph replay   /   μs"),
    ):
        ax.set_title(title, loc="left")
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
        ax.set_xlim(-0.17, 3.17)
        ax.set_xticks(range(4), ["1", "8", "128", "1,024"])
        ax.set_xlabel("Input rows", labelpad=9)
        for j, (name, c, label, shape) in enumerate(
            [
                ("eager-fp32", MUTED, "FP32 expression", "^"),
                ("torch", BLUE, "PyTorch native", "s"),
                ("triton", GREEN, "Triton fused", "o"),
            ]
        ):
            data = sorted(db[mode, name], key=lambda r: int(r["rows"]))
            xs = [x + (j - 1) * 0.038 for x in range(len(data))]
            series(ax, xs, [float(r["median_us"]) for r in data], c, label, shape)
            for x, r in zip(xs, data):
                low, high = map(float, (r["p10_us"], r["p90_us"]))
                ax.vlines(x, low, high, lw=1.6, color=c, zorder=4)
                ax.hlines([low, high], x - 0.033, x + 0.033, lw=1.4, color=c, zorder=4)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="center", ncol=3, bbox_to_anchor=(0.5, 0.10))
    finish(
        fig,
        "figures/rmsnorm.png",
        "CUDA events wrap 128 calls per block. Row counts are discrete categories. Inputs are reused. The serving kernel was never replaced.",
    )


def activity():
    # Keep every gap. Integrate the union analytically, then bin for display.
    import math
    from matplotlib.colors import LinearSegmentedColormap
    from chart import INK

    fig, (ax,) = sheet(
        "19    /    vLLM     •     Torch profiler     •     FP16",
        "More kernel launches in a shorter time window",
        "One prompt, 16 generated tokens. Each pair uses the same IDs. Darker cells mean more of a 1 ms bin had a kernel running.",
        cols=1,
        height=6.45,
    )
    fig.subplots_adjust(left=0.15, right=0.974, bottom=0.229, top=0.737)
    ax.grid(visible=False)
    cmap = LinearSegmentedColormap.from_list("coverage", ["#F8DBBA", "#82AF99", GREEN])
    ys, labels = [], []
    for arm, (run, label) in enumerate((("ngprofile", "Off"), ("gprofile", "Replay"))):
        rows = defaultdict(list)
        for e in table(run + "/events.csv"):
            if e["label"].endswith("16"):
                rows[e["label"]].append(e)
        durations = {r["label"]: r for r in table(run + "/totals.csv")}
        for i, k in enumerate(sorted(rows)):
            end = 0
            d = durations[k]
            bins = [0.0] * int(math.ceil(float(d["span_ms"])))
            for e in rows[k]:
                t = float(e["start_us"]) / 1000
                t1 = t + float(e["duration_us"]) / 1000
                t0 = max(end, t)
                if t1 <= t0:
                    continue
                for index in range(math.floor(t0), math.ceil(t1)):
                    bins[index] += max(0, min(t1, index + 1) - max(t0, index))
                end = t1
            if abs(sum(bins) - float(d["union_ms"])) > 0.001:
                raise ValueError("coverage does not match the offline union")
            y = 7 - (2 * i + arm) - 0.25 * i
            ax.imshow(
                [bins],
                cmap=cmap,
                extent=[0, len(bins), y - 0.355, y + 0.355],
                vmin=0,
                vmax=1,
                interpolation="nearest",
                aspect="auto",
                resample=False,
            )
            ax.text(
                len(bins) + 9,
                y,
                f"{float(d['span_ms']):.0f} ms",
                color=INK,
                va="center",
                fontsize=9.6,
                weight="bold",
            )
            ys.append(y)
            labels.append(f"{'ABCD'[i]}   /   {label}")
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, 690)
    ax.set_ylim(min(ys) - 0.7, max(ys) + 0.7)
    ax.set_xlabel("Milliseconds from the first recorded kernel", labelpad=8)
    fig.text(0.32, 0.10, "No captured kernel", fontsize=9.5, ha="right", color=RUST)
    scale = fig.add_axes([0.34, 0.101, 0.31, 0.021])
    scale.imshow([list(range(101))], cmap=cmap, aspect="auto")
    scale.axis("off")
    fig.text(0.67, 0.10, "Full bin covered", fontsize=9.5, color=GREEN)
    finish(
        fig,
        "figures/activity.png",
        "Blank space follows the last kernel. A gap can contain copies, synchronization, CPU or profiler work. These are separate from client latency runs.",
    )


if __name__ == "__main__":
    profile()
    micro()
    activity()
